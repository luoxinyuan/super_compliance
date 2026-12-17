#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
base=$PWD
gpu=$1
k=$2
case $gpu:$k in 3:12|4:30|5:60|6:100|7:320) ;; *) exit 2;; esac
out="$base/logs/proprio10_1217/${k}k"
mkdir -p "$(dirname "$out")"
mkdir "$out"
cd "$out"
trap 'echo failed > status' ERR
unset PYTHONPATH SUPER_MIMIC_ROOT WANDB_RUN_ID WANDB_RESUME
export NUMPY_MADVISE_HUGEPAGE=0
export CUDA_VISIBLE_DEVICES=$gpu CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MUJOCO_GL=egl WANDB_MODE=online WANDB_RUN_GROUP=proprio10-1217
P="$base/supermimic/.venv/bin/python"
echo training > status
date -Is > started
"$P" -m supermimic.scripts.train SuperMimic-GenCoord-G1 --motion-file "$base/motions/force_train" --runner.force-guided True --runner.actor-obs proprio --runner.history-length 10 --runner.run-name "proprio10-10kp-${k}k-gpu$gpu" --runner.wandb-project force-mimic-exp3 --runner.max-iterations "$((k*1000+1))" --runner.save-interval 1000 --num-envs 4096 >train.log 2>&1
folder=$(awk '/Logging to logs/{print $NF;exit}' train.log)
cp "$folder/actor.pt" actor.pt
date -Is > trained
echo evaluating > status
cd "$base"
for mode in force blind zero; do
 MODE=$mode "$P" evaluate_force.py "$out/actor.pt" >"$out/eval_$mode.log" 2>&1
done
echo done > "$out/status"
