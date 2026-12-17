#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
P=$base/supermimic/.venv/bin/python
dir=$base/logs/ts93/${1:?run}
mkdir "$dir"
trap 'echo failed > "$dir/status"' ERR
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 MUJOCO_GL=egl OMP_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 PYTHONUNBUFFERED=1 WANDB_MODE=online WANDB_RUN_GROUP=proprio10-teacher-student
"$P" prepare_ft93.py "$dir"
cd "$dir"
echo training >status
"$P" -m torch.distributed.run --standalone --nproc-per-node=2 train.py 6000 >train.log 2>&1
echo evaluating >status
cd "$base"
CUDA_VISIBLE_DEVICES=1 MODE=estimated SEED=11 ESTIMATOR=$dir/estimator.pt "$P" evaluate_force.py "$dir/student.pt" >"$dir/eval.log" 2>&1
echo done >"$dir/status"
