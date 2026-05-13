#!/bin/bash

set -euo pipefail

ROOT_DIR="/data_all/gzr1/code/Isaac-GR00T-n1.5"
TORCHRUN_BIN="${ROOT_DIR}/.venv/bin/torchrun"
SCRIPT_PATH="${ROOT_DIR}/scripts/gr00t_finetune.py"
DATASET_PATH="${ROOT_DIR}/demo_data/record_p3_cups_gr00t"

GPU_LIST="${GPU_LIST:-0,1}"
NUM_GPUS="${NUM_GPUS:-2}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACC="${GRAD_ACC:-2}"
MAX_STEPS="${MAX_STEPS:-2000}"
SAVE_STEPS="${SAVE_STEPS:-250}"
LEARNING_RATE="${LEARNING_RATE:-1e-5}"
WARMUP_RATIO="${WARMUP_RATIO:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-gr00t_n15_record_p3_cups_gpu01_${RUN_ID}}"
OUTPUT_DIR="${OUTPUT_DIR:-${ROOT_DIR}/outputs/${RUN_NAME}}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/logs/${RUN_NAME}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/train.log}"
PID_FILE="${PID_FILE:-${LOG_DIR}/train.pid}"

mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}"
cd "${ROOT_DIR}"

export PYTHONUNBUFFERED=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export CUDA_VISIBLE_DEVICES="${GPU_LIST}"
export PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export WANDB_PROJECT="${WANDB_PROJECT:-gr00t-record-p3-cups}"
export WANDB_NAME="${WANDB_NAME:-${RUN_NAME}}"

setsid env IS_TORCHRUN=1 "${TORCHRUN_BIN}" \
  --standalone \
  --nproc_per_node="${NUM_GPUS}" \
  "${SCRIPT_PATH}" \
  --dataset-path "${DATASET_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --data-config "examples.Piper.cups_data_config:PiperCupsDataConfig" \
  --embodiment-tag "new_embodiment" \
  --base-model-path "nvidia/GR00T-N1.5-3B" \
  --video-backend "torchvision_av" \
  --batch-size "${BATCH_SIZE}" \
  --gradient-accumulation-steps "${GRAD_ACC}" \
  --learning-rate "${LEARNING_RATE}" \
  --warmup-ratio "${WARMUP_RATIO}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --max-steps "${MAX_STEPS}" \
  --save-steps "${SAVE_STEPS}" \
  --num-gpus "${NUM_GPUS}" \
  --tune-projector \
  --tune-diffusion-model \
  --report-to tensorboard \
  > "${LOG_FILE}" 2>&1 < /dev/null &

PID="$!"
echo "${PID}" > "${PID_FILE}"
echo "RUN_NAME=${RUN_NAME}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "LOG_FILE=${LOG_FILE}"
echo "PID=${PID}"
