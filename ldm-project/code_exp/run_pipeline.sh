#!/usr/bin/env bash
set -euo pipefail

BASE="${LDM_WORK_DIR:-$HOME/ldm_exp}"
PY="${PYTHON_BIN:-python}"
JOB_ID="${SLURM_JOB_ID:-YOUR_JOB_ID}"
GPU_NODE="${GPU_NODE:-gpu0}"
CODE="$BASE/code"
DATA="$BASE/data"
WEIGHTS="$BASE/weights/stage1"
OUT="$BASE/outputs"
TORCH_HOME="$BASE/torch_cache"
LOGS="$BASE/logs"

mkdir -p "$LOGS" "$OUT"
export TORCH_HOME="$TORCH_HOME"

check_gpu_clean() {
    local mem util apps
    mem=$(srun --jobid="$JOB_ID" --overlap --nodes=1 --ntasks=1 --nodelist="$GPU_NODE" \
        nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d '[:space:]')
    util=$(srun --jobid="$JOB_ID" --overlap --nodes=1 --ntasks=1 --nodelist="$GPU_NODE" \
        nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d '[:space:]')
    apps=$(srun --jobid="$JOB_ID" --overlap --nodes=1 --ntasks=1 --nodelist="$GPU_NODE" \
        nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr -d '[:space:]')
    echo "[GPU CHECK] memory.used=${mem}MiB util=${util}% apps='${apps}'"
    if [ "${mem}" != "0" ] || [ -n "${apps}" ]; then
        echo "[ERROR] ${GPU_NODE} is NOT idle! Aborting to avoid collision."
        exit 1
    fi
}

run_on_gpu2() {
    local tag="$1"
    shift
    echo "============================================================"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] LAUNCHING PHASE: $tag"
    echo "============================================================"
    check_gpu_clean
    srun --jobid="$JOB_ID" --overlap --exact --nodes=1 --ntasks=1 --gres=gpu:1 --nodelist="$GPU_NODE" --immediate=10 \
        "$PY" -uB "$@"
    sleep 2
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] FINISHED PHASE: $tag"
    check_gpu_clean
}

PHASE="${1:-all}"

if [ "$PHASE" = "smoke" ]; then
    run_on_gpu2 "smoke_ldm4" "$CODE/train_diffusion.py" \
        --mode ldm4 --run-name _smoke_ldm4 \
        --data-dir "$DATA" --weights-dir "$WEIGHTS" --out-dir "$OUT" --torch-home "$TORCH_HOME" \
        --smoke-test
    run_on_gpu2 "smoke_pixel" "$CODE/train_diffusion.py" \
        --mode pixel --run-name _smoke_pixel \
        --data-dir "$DATA" --weights-dir "$WEIGHTS" --out-dir "$OUT" --torch-home "$TORCH_HOME" \
        --smoke-test
    exit 0
fi

if [ "$PHASE" = "all" ] || [ "$PHASE" = "ldm4" ]; then
    run_on_gpu2 "ldm4_base" "$CODE/train_diffusion.py" \
        --mode ldm4 --run-name ldm4_vqf4_base \
        --data-dir "$DATA" --weights-dir "$WEIGHTS" --out-dir "$OUT" --torch-home "$TORCH_HOME" \
        --total-steps 60000 --batch-size 64 --lr 1e-4 --warmup-steps 1000 --ema-decay 0.999 \
        --min-snr-gamma 0.0 --eval-steps 5000,10000,20000,40000,60000 \
        --eval-fid-samples 1000 --final-fid-samples 3000 --ddim-steps 50
fi

if [ "$PHASE" = "all" ] || [ "$PHASE" = "ldm4_minsnr" ]; then
    run_on_gpu2 "ldm4_minsnr5" "$CODE/train_diffusion.py" \
        --mode ldm4 --run-name ldm4_vqf4_minsnr5 \
        --data-dir "$DATA" --weights-dir "$WEIGHTS" --out-dir "$OUT" --torch-home "$TORCH_HOME" \
        --total-steps 60000 --batch-size 64 --lr 1e-4 --warmup-steps 1000 --ema-decay 0.999 \
        --min-snr-gamma 5.0 --eval-steps 5000,10000,20000,40000,60000 \
        --eval-fid-samples 1000 --final-fid-samples 3000 --ddim-steps 50
fi

if [ "$PHASE" = "all" ] || [ "$PHASE" = "ldm8" ]; then
    run_on_gpu2 "ldm8_base" "$CODE/train_diffusion.py" \
        --mode ldm8 --run-name ldm8_vqf8_base \
        --data-dir "$DATA" --weights-dir "$WEIGHTS" --out-dir "$OUT" --torch-home "$TORCH_HOME" \
        --total-steps 60000 --batch-size 64 --lr 1e-4 --warmup-steps 1000 --ema-decay 0.999 \
        --min-snr-gamma 0.0 --eval-steps 5000,10000,20000,40000,60000 \
        --eval-fid-samples 1000 --final-fid-samples 3000 --ddim-steps 50
fi

if [ "$PHASE" = "all" ] || [ "$PHASE" = "pixel" ]; then
    run_on_gpu2 "pixel_ddpm" "$CODE/train_diffusion.py" \
        --mode pixel --run-name pixel_ddpm_base \
        --data-dir "$DATA" --weights-dir "$WEIGHTS" --out-dir "$OUT" --torch-home "$TORCH_HOME" \
        --total-steps 60000 --batch-size 64 --lr 1e-4 --warmup-steps 1000 --ema-decay 0.999 \
        --min-snr-gamma 0.0 --eval-steps 5000,10000,20000,40000,60000 \
        --eval-fid-samples 1000 --final-fid-samples 3000 --ddim-steps 50
fi

if [ "$PHASE" = "all" ] || [ "$PHASE" = "samplers" ]; then
    # Pick the better LDM-4 checkpoint (base vs minsnr5) automatically
    BEST_LDM4=$("$PY" -c "
import json
b = json.load(open('$OUT/ldm4_vqf4_base/metrics.json'))['best_fid']
m = json.load(open('$OUT/ldm4_vqf4_minsnr5/metrics.json'))['best_fid']
print('$OUT/ldm4_vqf4_minsnr5/checkpoints/best_ema.pt' if m <= b else '$OUT/ldm4_vqf4_base/checkpoints/best_ema.pt')
")
    echo "[INFO] Selected best LDM-4 ckpt for sampler & decoder benchmarks: $BEST_LDM4"
    run_on_gpu2 "sampler_benchmark" "$CODE/eval_samplers.py" \
        --ldm4-ckpt "$BEST_LDM4" \
        --ldm8-ckpt "$OUT/ldm8_vqf8_base/checkpoints/best_ema.pt" \
        --pixel-ckpt "$OUT/pixel_ddpm_base/checkpoints/best_ema.pt" \
        --data-dir "$DATA" --weights-dir "$WEIGHTS" --out-dir "$OUT" --torch-home "$TORCH_HOME" \
        --n-fid-samples 3000
fi

if [ "$PHASE" = "all" ] || [ "$PHASE" = "decoder_ft" ]; then
    BEST_LDM4=$("$PY" -c "
import json
b = json.load(open('$OUT/ldm4_vqf4_base/metrics.json'))['best_fid']
m = json.load(open('$OUT/ldm4_vqf4_minsnr5/metrics.json'))['best_fid']
print('$OUT/ldm4_vqf4_minsnr5/checkpoints/best_ema.pt' if m <= b else '$OUT/ldm4_vqf4_base/checkpoints/best_ema.pt')
")
    run_on_gpu2 "decoder_finetune" "$CODE/finetune_decoder.py" \
        --data-dir "$DATA" --weights-dir "$WEIGHTS" --ldm4-ckpt "$BEST_LDM4" \
        --out-dir "$OUT" --torch-home "$TORCH_HOME" \
        --epochs 8 --batch-size 64 --lr 2e-5 --perc-weight 0.15 --n-gen-samples 3000
fi

echo "============================================================"
echo "[$(date '+%Y-%m-%d %H:%M:%S')] ALL REQUESTED PHASES COMPLETED CLEANLY!"
echo "============================================================"
