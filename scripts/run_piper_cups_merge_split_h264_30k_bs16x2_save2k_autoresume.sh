#!/bin/sh
set -eu

cd /data_all/gzr1/code/Isaac-GR00T-n1.5

RUN_ID="${RUN_ID:-gr00t_n15_record_p3_cups_merge_split_h264_gpu45_bs16x2_total32_30k_save2k_autoresume_$(date +%Y%m%d_%H%M%S)}"
OUT="${OUT:-/data_all/gzr1/code/Isaac-GR00T-n1.5/outputs/$RUN_ID}"
LOGDIR="${LOGDIR:-/data_all/gzr1/code/Isaac-GR00T-n1.5/logs/$RUN_ID}"
mkdir -p "$OUT" "$LOGDIR"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-4,5}"
export IS_TORCHRUN=1
export WANDB_PROJECT="${WANDB_PROJECT:-gr00t-record-p3-cups}"
export WANDB_NAME="${WANDB_NAME:-$RUN_ID}"
export WANDB_DIR="$OUT"

attempt=0
while [ ! -d "$OUT/checkpoint-30000" ]; do
    latest=""
    if ls "$OUT"/checkpoint-* >/dev/null 2>&1; then
        latest="$(find "$OUT" -maxdepth 1 -type d -name 'checkpoint-*' | sort -V | tail -n 1)"
    fi

    resume_arg=""
    if [ -n "$latest" ]; then
        resume_arg="--resume $latest"
        echo "Resuming from $latest" | tee -a "$LOGDIR/autoresume.log"
    else
        echo "Starting fresh run in $OUT" | tee -a "$LOGDIR/autoresume.log"
    fi

    set +e
    /data_all/gzr1/code/Isaac-GR00T-n1.5/.venv/bin/torchrun --standalone --nproc_per_node=2 \
        /data_all/gzr1/code/Isaac-GR00T-n1.5/scripts/gr00t_finetune.py \
        --dataset-path /data_all/gzr1/code/Isaac-GR00T-n1.5/demo_data/record_p3_cups_merge_gr00t_split_h264 \
        --output-dir "$OUT" \
        --data-config examples.Piper.cups_data_config:PiperCupsDataConfig \
        --embodiment-tag new_embodiment \
        --base-model-path nvidia/GR00T-N1.5-3B \
        --video-backend torchvision_av \
        --batch-size 16 \
        --gradient-accumulation-steps 1 \
        --learning-rate 1e-5 \
        --warmup-ratio 0.1 \
        --weight-decay 1e-5 \
        --max-steps 30000 \
        --save-steps 2000 \
        --save-start-steps 0 \
        --save-total-limit -1 \
        --dataloader-num-workers 0 \
        --dataloader-prefetch-factor 2 \
        --num-gpus 2 \
        --tune-projector \
        --tune-diffusion-model \
        --report-to wandb \
        $resume_arg >> "$LOGDIR/train.log" 2>&1
    rc=$?
    set -e

    if [ -d "$OUT/checkpoint-30000" ]; then
        echo "Training reached checkpoint-30000" | tee -a "$LOGDIR/autoresume.log"
        exit 0
    fi

    attempt=$((attempt + 1))
    echo "Training exited with code $rc; restart attempt $attempt after 60s" | tee -a "$LOGDIR/autoresume.log"
    sleep 60
done
