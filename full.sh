#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
./run.sh full > logs/full.log 2>&1 || { echo failed > logs/full.status; exit 1; }
echo trained >logs/full.status
folder=$(awk '/Logging to logs/{print $NF;exit}' logs/full.log)
cp "$folder/actor.pt" snapshots/full_final.pt
OMP_NUM_THREADS=4 MUJOCO_GL=egl supermimic/.venv/bin/python evaluate.py snapshots/full_final.pt > logs/full_eval.log 2>&1
echo evaluated >logs/full.status
