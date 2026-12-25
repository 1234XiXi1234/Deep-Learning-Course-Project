#!/usr/bin/env bash
# Autonomous Fail-Safe Overnight Queue Daemon for Slurm A800 GPU Node
# Supports DUAL MODE seamlessly:
#   - Mode A (Laptop powered off): Runs all queued jobs in queue/queue.txt autonomously until 09:45 CST,
#     with a sibling 09:50 CST hard watchdog guaranteeing the GPU is 0 MiB / 0% / 0 apps before 10:00 AM!
#   - Mode B (Laptop awake): Local 4-agent reviewer writes a short-lived queue/PAUSE_UNTIL (<300s) between jobs,
#     pulls results, inspects images, optionally edits queue/queue.txt, and clears PAUSE_UNTIL to resume!
#     If laptop dies mid-review, PAUSE_UNTIL auto-expires in <= 5 min -> ZERO deadlock!

set -uo pipefail

export TZ="Asia/Shanghai"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DIFFUSERS_OFFLINE=1

BASE="${LDM_WORK_DIR:-$HOME/ldm_exp}"
PY="${PYTHON_BIN:-python}"
JOB_ID="${SLURM_JOB_ID:-YOUR_JOB_ID}"
GPU_NODE="${GPU_NODE:-gpu0}"
ACTIVE_STEP_WAIT="${ACTIVE_STEP_WAIT:-NONE}"

CODE="$BASE/code"
DATA="$BASE/data"
WEIGHTS="$BASE/weights/stage1"
CLIP_DIR="$BASE/weights/clip-vit-base-patch32"
OUT="$BASE/outputs"
TORCH_HOME="$BASE/torch_cache"
LOGS="$BASE/logs"
QDIR="$BASE/queue"
export TORCH_HOME="$TORCH_HOME"

mkdir -p "$LOGS" "$OUT" "$QDIR"
STATUS_TSV="$LOGS/overnight_status.tsv"
COMPLETED_LOG="$QDIR/completed.log"
QUEUE_FILE="$QDIR/queue.txt"
PAUSE_FILE="$QDIR/PAUSE_UNTIL"

# Hard deadlines: 2026-12-25 09:45:00 CST (soft/job stop), 09:50:00 CST (unconditional watchdog kill)
HARD_DEADLINE_EPOCH=$(date -d "2026-12-25 09:45:00" +%s)
WATCHDOG_KILL_EPOCH=$(date -d "2026-12-25 09:50:00" +%s)

log() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] $*"
}

# Single-instance lock
exec 9>"$LOGS/overnight.lock"
if ! flock -n 9; then
    log "[ERROR] Another overnight queue daemon is already running! Exiting."
    exit 1
fi

# Spawn sibling 09:50 CST hard watchdog (cancels ONLY our ov_* steps, NEVER touches foreign jobs!)
(
    while true; do
        now=$(date +%s)
        if (( now >= WATCHDOG_KILL_EPOCH )); then
            echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] [WATCHDOG 09:50] Enforcing hard cutoff before 10:00 AM!" >> "$LOGS/watchdog_0950.log"
            for sid in $(squeue --steps -j "$JOB_ID" -h -o "%i %j" 2>/dev/null | awk '$2 ~ /^ov_/ {print $1}'); do
                echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] [WATCHDOG] scancel $sid" >> "$LOGS/watchdog_0950.log"
                scancel "$sid" 2>/dev/null || true
            done
            if [ -f "$LOGS/overnight_master.pid" ]; then
                mpid=$(cat "$LOGS/overnight_master.pid" 2>/dev/null || true)
                [ -n "${mpid:-}" ] && kill -TERM "$mpid" 2>/dev/null || true
            fi
            sleep 5
            srun --jobid="$JOB_ID" --overlap --nodes=1 --ntasks=1 --nodelist="$GPU_NODE" --immediate=10 \
                nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader </dev/null >> "$LOGS/watchdog_0950.log" 2>&1 || true
            echo "[$(date '+%Y-%m-%d %H:%M:%S %Z')] [WATCHDOG] Done." >> "$LOGS/watchdog_0950.log"
            exit 0
        fi
        sleep 60
    done
) </dev/null >/dev/null 2>&1 &
WATCHDOG_PID=$!
log "Started sibling 09:50 CST watchdog (PID=$WATCHDOG_PID), HARD_DEADLINE=2026-12-25 09:45:00 CST"

cleanup() {
    log "[CLEANUP] Sweeping any remaining ov_* steps..."
    for sid in $(squeue --steps -j "$JOB_ID" -h -o "%i %j" 2>/dev/null | awk '$2 ~ /^ov_/ {print $1}'); do
        scancel "$sid" 2>/dev/null || true
    done
    kill "$WATCHDOG_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

check_gpu_clean_once() {
    local out mem util apps
    out=$(timeout 25s srun --jobid="$JOB_ID" --overlap --nodes=1 --ntasks=1 --nodelist="$GPU_NODE" --immediate=10 \
        bash -c 'nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; echo "---"; nvidia-smi --query-compute-apps=pid --format=csv,noheader' </dev/null 2>/dev/null) || return 1
    mem=$(echo "$out" | head -n1 | awk -F',' '{gsub(/[^0-9]/,"",$1); print $1}')
    util=$(echo "$out" | head -n1 | awk -F',' '{gsub(/[^0-9]/,"",$2); print $2}')
    apps=$(echo "$out" | sed -n '/^---$/,$p' | tail -n +2 | tr -d '[:space:]')
    if [ "${mem:-999}" = "0" ] && [ -z "${apps:-}" ]; then
        return 0
    fi
    log "[GPU BUSY] mem=${mem:-?}MiB util=${util:-?}% apps='${apps:-}'"
    return 1
}

wait_for_active_t2i() {
    if [ "$ACTIVE_STEP_WAIT" = "NONE" ] || [ -z "$ACTIVE_STEP_WAIT" ]; then
        log "No active step to wait for; verifying GPU is clean..."
        check_gpu_clean_once && return 0
        sleep 5
        check_gpu_clean_once && return 0
        log "[ABORT] GPU not clean at startup! Exiting."
        exit 1
    fi
    log "Waiting safely for active step ${ACTIVE_STEP_WAIT} (train_t2i.py) to finish..."
    while true; do
        if (( $(date +%s) >= HARD_DEADLINE_EPOCH )); then
            log "[DEADLINE] Reached 09:45 CST while waiting. Exiting cleanly."
            exit 0
        fi
        state=$(squeue -j "$JOB_ID" -h -o "%T" 2>/dev/null | tr -d '[:space:]')
        if [ "$state" != "RUNNING" ]; then
            log "[ABORT] Slurm job $JOB_ID is not RUNNING (state='$state'). Exiting."
            exit 0
        fi
        active=$(squeue --steps -j "$JOB_ID" -h -o "%i" 2>/dev/null | grep -F "$ACTIVE_STEP_WAIT" || true)
        if [ -z "$active" ]; then
            log "Step ${ACTIVE_STEP_WAIT} has exited! Running 3 consecutive clean GPU probes..."
            ok=0
            for _ in 1 2 3; do
                if check_gpu_clean_once; then
                    ok=$((ok + 1))
                else
                    ok=0
                    break
                fi
                sleep 5
            done
            if (( ok == 3 )); then
                log "Confirmed 3x clean GPU probes (0 MiB / 0 apps). Ready to start overnight queue!"
                return 0
            fi
        fi
        sleep 30
    done
}

honor_soft_pause() {
    # Respects short-lived local 4-agent review pause (hard-capped at 300s from now -> NEVER deadlocks!)
    local max_wait=300
    local waited=0
    while [ -f "$PAUSE_FILE" ] && (( waited < max_wait )); do
        local until_ts now
        until_ts=$(tr -d '[:space:]' < "$PAUSE_FILE" 2>/dev/null || echo 0)
        now=$(date +%s)
        if ! [[ "$until_ts" =~ ^[0-9]+$ ]] || (( now >= until_ts )); then
            rm -f "$PAUSE_FILE"
            break
        fi
        log "[SOFT_PAUSE] Local 4-agent review active (expires in $((until_ts - now))s, cap $((max_wait - waited))s)..."
        sleep 10
        waited=$((waited + 10))
    done
    rm -f "$PAUSE_FILE"
}

run_ov_job() {
    local tag="$1"
    local hard_cap_sec="$2"
    local min_viable_sec="$3"
    local need_disk_check="$4"
    shift 4

    if grep -qxF "$tag" "$COMPLETED_LOG" 2>/dev/null; then
        log "[SKIP_DONE] $tag already completed."
        return 0
    fi

    # Soft handoff pause window for live local 4-agent review
    honor_soft_pause

    # Re-verify tag is still in queue.txt (live review might have removed/reordered it!)
    if ! grep -qxF "$tag" "$QUEUE_FILE" 2>/dev/null; then
        log "[SKIP_REMOVED] $tag was removed from queue.txt by live review."
        return 0
    fi

    # Disk safety guard (max 6,800 MB for training jobs)
    if [ "$need_disk_check" = "1" ]; then
        local used_mb
        used_mb=$(du -sm "$BASE" | awk '{print $1}')
        if (( used_mb > 6800 )); then
            log "[SKIP_DISK] $tag skipped: $BASE uses ${used_mb} MB > 6800 MB safety ceiling."
            echo "$tag" >> "$COMPLETED_LOG"
            return 0
        fi
    fi

    # Wall-clock remaining budget
    local now remain eff_hard eff_soft slurm_mins
    now=$(date +%s)
    remain=$(( HARD_DEADLINE_EPOCH - now - 120 ))
    if (( remain < min_viable_sec )); then
        log "[SKIP_TIME] $tag needs >=${min_viable_sec}s, only ${remain}s left before 09:45 CST."
        echo "$tag" >> "$COMPLETED_LOG"
        return 0
    fi
    eff_hard=$(( remain < hard_cap_sec ? remain : hard_cap_sec ))
    eff_soft=$(( eff_hard - 360 ))
    (( eff_soft < 60 )) && eff_soft=60
    local deadline_arg=$(( now + eff_soft ))
    slurm_mins=$(( (eff_hard + 59) / 60 ))

    # Pre-launch foreign GPU guard
    if ! check_gpu_clean_once; then
        sleep 10
        if ! check_gpu_clean_once; then
            log "[ABORT_FOREIGN_GPU_USER] $GPU_NODE is occupied by another process! Aborting queue safely."
            exit 0
        fi
    fi

    local t_start rc=0
    t_start=$(date '+%H:%M:%S')
    log "============================================================"
    log "[LAUNCH] $tag | hard_cap=${eff_hard}s (${slurm_mins}m) | soft_deadline=$(date -d "@$deadline_arg" '+%H:%M:%S')"
    log "============================================================"

    # Replace placeholder __DEADLINE__ if present in args
    local final_args=()
    for a in "$@"; do
        if [ "$a" = "__DEADLINE__" ]; then
            final_args+=("$deadline_arg")
        else
            final_args+=("$a")
        fi
    done

    timeout --signal=TERM --kill-after=30s "$(( eff_hard + 30 ))" \
        srun --jobid="$JOB_ID" --overlap --exact --nodes=1 --ntasks=1 --gres=gpu:1 \
            --nodelist="$GPU_NODE" --job-name="ov_${tag}" --time="$slurm_mins" \
            --immediate=10 \
            "$PY" -uB "${final_args[@]}" </dev/null > "$LOGS/phase_${tag}.log" 2>&1
    rc=$?

    # Targeted sweep ONLY for our ov_${tag} step
    for sid in $(squeue --steps -j "$JOB_ID" -h -o "%i %j" 2>/dev/null | awk -v nm="ov_${tag}" '$2 == nm {print $1}'); do
        scancel "$sid" 2>/dev/null || true
    done
    sleep 5

    local clean_after="YES"
    if ! check_gpu_clean_once; then
        sleep 8
        check_gpu_clean_once || clean_after="NO"
    fi

    local t_end
    t_end=$(date '+%H:%M:%S')
    printf "%s\t%s\t%s\trc=%d\tgpu_clean=%s\n" "$tag" "$t_start" "$t_end" "$rc" "$clean_after" >> "$STATUS_TSV"
    log "[FINISH] $tag | rc=$rc | gpu_clean=$clean_after | log=$LOGS/phase_${tag}.log"

    # Mark attempted regardless of rc so a failed job never infinite-loops the queue!
    echo "$tag" >> "$COMPLETED_LOG"
    if [ "$clean_after" != "YES" ]; then
        log "[ABORT_GPU_NOT_CLEAN] $GPU_NODE did not return to 0 MiB after $tag! Stopping queue safely."
        exit 0
    fi
}

dispatch_job() {
    local job="$1"
    case "$job" in
        job0_eval_t2i)
            run_ov_job "job0_eval_t2i" 900 300 0 \
                "$CODE/eval_t2i_from_ckpt.py" \
                --data-dir "$DATA" --weights-dir "$WEIGHTS" --clip-dir "$CLIP_DIR" \
                --ft-decoder-ckpt "$OUT/decoder_finetune_gan/vqf4_decoder_ft_gan_best.pt" \
                --out-dir "$OUT" --torch-home "$TORCH_HOME" --dpm-steps 25
            ;;
        job1_rigor_demos)
            run_ov_job "job1_rigor_demos" 3000 900 0 \
                "$CODE/ov_job1_rigor_demos.py" \
                --data-dir "$DATA" --weights-dir "$WEIGHTS" --clip-dir "$CLIP_DIR" \
                --out-dir "$OUT" --torch-home "$TORCH_HOME" --n-samples 3000
            # After Job 1 (last user of vq-f8), free ~381 MB strictly inside $BASE to keep quota ultra-safe!
            rm -f "$DATA/latents_vqf8_train.pt" "$WEIGHTS/vq-f8/model.ckpt" 2>/dev/null || true
            log "[DISK_CLEAN] Freed vq-f8 cache after Job 1 -> $(du -sh "$BASE" | awk '{print $1}')"
            ;;
        job2_decoder_ablation)
            run_ov_job "job2_decoder_ablation" 4200 1500 1 \
                "$CODE/ov_job2_decoder_ablation.py" \
                --data-dir "$DATA" --weights-dir "$WEIGHTS" \
                --ldm4-ckpt "$OUT/ldm4_vqf4_minsnr5/checkpoints/best_ema.pt" \
                --out-dir "$OUT" --torch-home "$TORCH_HOME" \
                --n-gen-samples 3000 --deadline-epoch __DEADLINE__
            ;;
        job3_ldm_sr4x)
            run_ov_job "job3_ldm_sr4x" 6000 2400 1 \
                "$CODE/ov_job3_sr4x.py" \
                --data-dir "$DATA" --weights-dir "$WEIGHTS" \
                --warm-start-ckpt "$OUT/ldm4_vqf4_minsnr5/checkpoints/best_ema.pt" \
                --out-dir "$OUT" --torch-home "$TORCH_HOME" \
                --total-steps 60000 --batch-size 64 --lr 1e-4 --dpm-steps 25 \
                --deadline-epoch __DEADLINE__
            ;;
        job4_ldm_inpaint)
            run_ov_job "job4_ldm_inpaint" 7200 2700 1 \
                "$CODE/ov_job4_inpaint.py" \
                --data-dir "$DATA" --weights-dir "$WEIGHTS" \
                --warm-start-ckpt "$OUT/ldm4_vqf4_minsnr5/checkpoints/best_ema.pt" \
                --out-dir "$OUT" --torch-home "$TORCH_HOME" \
                --total-steps 50000 --batch-size 64 --lr 1e-4 --dpm-steps 25 \
                --deadline-epoch __DEADLINE__
            ;;
        job5_klf4_ldm4)
            if [ ! -f "$WEIGHTS/kl-f4/model.ckpt" ]; then
                log "[SKIP_DEP] job5_klf4_ldm4 skipped: $WEIGHTS/kl-f4/model.ckpt not found."
                echo "job5_klf4_ldm4" >> "$COMPLETED_LOG"
                return 0
            fi
            run_ov_job "job5_klf4_ldm4" 6000 2400 1 \
                "$CODE/ov_job5_klf4_and_scaling.py" \
                --task klf4 --data-dir "$DATA" --weights-dir "$WEIGHTS" \
                --out-dir "$OUT" --torch-home "$TORCH_HOME" \
                --total-steps 60000 --batch-size 64 --lr 1e-4 \
                --deadline-epoch __DEADLINE__
            ;;
        job6_ldm4_scaling180k)
            run_ov_job "job6_ldm4_scaling180k" 10800 1800 1 \
                "$CODE/ov_job5_klf4_and_scaling.py" \
                --task scaling180k --data-dir "$DATA" --weights-dir "$WEIGHTS" \
                --warm-start-ckpt "$OUT/ldm4_vqf4_minsnr5/checkpoints/best_ema.pt" \
                --out-dir "$OUT" --torch-home "$TORCH_HOME" \
                --total-steps 120000 --batch-size 64 --lr 1e-4 \
                --deadline-epoch __DEADLINE__
            ;;
        *)
            log "[WARN] Unknown job tag in queue.txt: '$job'"
            echo "$job" >> "$COMPLETED_LOG"
            ;;
    esac
}

# Initialize default queue if missing
if [ ! -s "$QUEUE_FILE" ]; then
    cat > "$QUEUE_FILE" << 'QEOF'
job1_rigor_demos
job2_decoder_ablation
job3_ldm_sr4x
job4_ldm_inpaint
job5_klf4_ldm4
job6_ldm4_scaling180k
QEOF
fi
touch "$COMPLETED_LOG" "$STATUS_TSV"

log "=== OVERNIGHT QUEUE DAEMON STARTED (PID=$$) ==="
log "Default queue: $(tr '\n' ' ' < "$QUEUE_FILE")"

wait_for_active_t2i

# Dynamic loop: re-reads queue.txt after EVERY job so live 4-agent review can add/reorder jobs!
while true; do
    if (( $(date +%s) >= HARD_DEADLINE_EPOCH )); then
        log "[DEADLINE] Reached 09:45 CST. Queue exiting cleanly."
        break
    fi
    next_job=""
    while IFS= read -r line; do
        j=$(echo "$line" | sed 's/#.*//' | tr -d '[:space:]')
        [ -z "$j" ] && continue
        if ! grep -qxF "$j" "$COMPLETED_LOG" 2>/dev/null; then
            next_job="$j"
            break
        fi
    done < "$QUEUE_FILE"

    if [ -z "$next_job" ]; then
        log "=== ALL QUEUED JOBS COMPLETED! ==="
        break
    fi
    dispatch_job "$next_job"
done

log "Final GPU verification:"
srun --jobid="$JOB_ID" --overlap --nodes=1 --ntasks=1 --nodelist="$GPU_NODE" --immediate=10 \
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader </dev/null || true
log "=== OVERNIGHT_QUEUE_ALL_DONE ==="
