#!/bin/bash
set -eu
cd "$(dirname "$0")"
base=$PWD
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPUS:-1,2} NUMPY_MADVISE_HUGEPAGE=0 PYTHONUNBUFFERED=1 MUJOCO_GL=egl OMP_NUM_THREADS=4
export WANDB_MODE=online WANDB_RUN_GROUP=proprio10-parallel-test
IFS=, read -ra ids <<< "$CUDA_VISIBLE_DEVICES"
dir="$base/logs/parallel93/$1"
mkdir -p "$base/logs/parallel93"
mkdir "$dir";cd "$dir"
trap 'echo failed > status' ERR
echo testing >status
"$base/supermimic/.venv/bin/python" -m torch.distributed.run --standalone --nproc-per-node=${#ids[@]} "$base/parallel93.py" "${2:-200}" >train.log 2>&1
echo done >status
