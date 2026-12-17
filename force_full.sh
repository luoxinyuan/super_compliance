#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}" OMP_NUM_THREADS=4 MUJOCO_GL=egl
name="${1:-official_force10_v1}"
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]]
out="logs/$name"
mkdir "$out"
trap 'echo failed > "$out/status"' ERR
echo training > "$out/status"
./train_force.sh full > "$out/train.log" 2>&1
folder=$(awk '/Logging to logs/{print $NF;exit}' "$out/train.log")
cp "$folder/actor.pt" "$out/actor.pt"
echo evaluating > "$out/status"
for mode in force blind zero; do
 MODE=$mode supermimic/.venv/bin/python evaluate_force.py "$out/actor.pt" >"$out/eval_$mode.log" 2>&1
done
echo done > "$out/status"
