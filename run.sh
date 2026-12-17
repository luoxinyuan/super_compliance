#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH SUPER_MIMIC_ROOT
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 MUJOCO_GL=egl
export WANDB_PROJECT=force-mimic-exp3
mode=${1:-smoke}
case "$mode" in
  smoke) steps=31; save=30; split=train; export WANDB_MODE=disabled;;
  pilot) steps=12001; save=1000; split=train;;
  full) steps=12001; save=1000; split=full;;
  *) exit 2;;
esac
exec supermimic/.venv/bin/python -m supermimic.scripts.train SuperMimic-GenCoord-G1 --motion-file "$PWD/motions/$split" --runner.run-name "official-gt-$mode" --runner.wandb-project "$WANDB_PROJECT" --runner.max-iterations "$steps" --runner.save-interval "$save" --num-envs 4096
