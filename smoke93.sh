set -eu
cd "$(dirname "$0")"
base=$PWD
mkdir -p logs/check93
cd logs/check93
export CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl WANDB_MODE=disabled
"$base/supermimic/.venv/bin/python" -m supermimic.scripts.train SuperMimic-GenCoord-G1 --motion-file "$base/motions/force_val" --runner.force-guided True --runner.actor-obs proprio --runner.history-length 10 --runner.max-iterations 51 --runner.save-interval 50 --num-envs 4096 >train.log 2>&1
