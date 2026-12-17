#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH SUPER_MIMIC_ROOT
export PYTHONUNBUFFERED=1 CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 MUJOCO_GL=egl
mode=${1:-smoke}
case "$mode" in
  smoke) steps=51; save=50; split=force_val; export WANDB_MODE=disabled;;
  full) steps=12001; save=1000; split=force_train;;
  *) exit 2;;
esac
exec supermimic/.venv/bin/python -m supermimic.scripts.train SuperMimic-GenCoord-G1 --motion-file "$PWD/motions/$split" --runner.force-guided True --runner.run-name "official-10kp-$mode" --runner.wandb-project force-mimic-exp3 --runner.max-iterations "$steps" --runner.save-interval "$save" --num-envs 4096
