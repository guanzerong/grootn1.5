#!/bin/bash

set -euo pipefail

ROOT_DIR="/data_all/gzr1/code/Isaac-GR00T-n1.5"
PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
TORCHRUN_BIN="${ROOT_DIR}/.venv/bin/torchrun"
SCRIPT_PATH="${ROOT_DIR}/scripts/gr00t_finetune.py"
DATASET_PATH="/data_all/gzr1/openpi/datasets/robomimic_ph__lift_can_square_toolhang_lerobot"

GPU_LIST="${GPU_LIST:-6,7}"
NUM_GPUS="${NUM_GPUS:-2}"
BATCH_SIZE="${BATCH_SIZE:-64}"
GRAD_ACC="${GRAD_ACC:-1}"
MAX_STEPS="${MAX_STEPS:-20000}"
SAVE_STEPS="${SAVE_STEPS:-2000}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${RUN_NAME:-gr00t_n15_robomimic_ph_lcsth_${RUN_ID}}"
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
export WANDB_PROJECT="${WANDB_PROJECT:-gr00t-robomimic-ph-fourtasks}"
export WANDB_ENTITY="${WANDB_ENTITY:-2021210118-harbin-institute-of-technology}"
export WANDB_NAME="${WANDB_NAME:-${RUN_NAME}}"

setsid env IS_TORCHRUN=1 "${TORCHRUN_BIN}" \
  --standalone \
  --nproc_per_node="${NUM_GPUS}" \
  "${SCRIPT_PATH}" \
  --dataset-path "${DATASET_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --data-config "examples.Libero.custom_data_config:LiberoDataConfig" \
  --embodiment-tag "new_embodiment" \
  --base-model-path "nvidia/GR00T-N1.5-3B" \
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
  --report-to wandb \
  > "${LOG_FILE}" 2>&1 < /dev/null &

PID="$!"
echo "${PID}" > "${PID_FILE}"
echo "RUN_NAME=${RUN_NAME}"
echo "OUTPUT_DIR=${OUTPUT_DIR}"
echo "LOG_FILE=${LOG_FILE}"
echo "PID=${PID}"
