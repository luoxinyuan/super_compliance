#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 NUMPY_MADVISE_HUGEPAGE=0 PYTHONUNBUFFERED=1 MUJOCO_GL=egl OMP_NUM_THREADS=4
export WANDB_MODE=online WANDB_RUN_GROUP=proprio10-teacher-student
dir="$base/logs/ts93/$1"
mkdir -p "$base/logs/ts93"
mkdir "$dir";cd "$dir"
trap 'echo failed > "$dir/status"' ERR
echo teacher >status
P="$base/supermimic/.venv/bin/python"
"$P" -m torch.distributed.run --standalone --nproc-per-node=2 "$base/parallel93.py" "${2:-12000}" "${3:-3000}" >train.log 2>&1
echo evaluating >status
cd "$base"
CUDA_VISIBLE_DEVICES=1 "$P" evaluate_ts93.py "$dir" >"$dir/eval.log" 2>&1
echo done >"$dir/status"
