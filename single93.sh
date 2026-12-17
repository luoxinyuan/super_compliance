#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export EXP3=$PWD CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${1:?physical GPU}" MUJOCO_GL=egl OMP_NUM_THREADS=4 NUMPY_MADVISE_HUGEPAGE=0 PYTHONUNBUFFERED=1 WANDB_MODE=online
budget=${2:?teacher budget}
export TEACHER_DIR=$EXP3/logs/proprio10_1217/$budget
export WANDB_RUN_GROUP=proprio10-single-$budget
dir=$EXP3/logs/ts93/single_$budget
P=$EXP3/supermimic/.venv/bin/python
mkdir "$dir"
trap 'echo failed > "$dir/status"' ERR
mkdir "$dir/ft"
cp distill_single93.py ts93.py "$dir/"
"$P" prepare_ft93.py "$dir/ft"
sed -i "s|runner.restore(root/\"logs/ts93/full12k\")|runner.restore(Path.cwd().parent)|;s/10kp-p93-StudentRL-/10kp-p93-$budget-StudentRL-/" "$dir/ft/train.py"
sed -i "s@folder,=source.glob('logs/\*/\*')@folder,=Path('$TEACHER_DIR').glob('logs/*/*')@" "$dir/ft/finetune.py"
grep -q 'runner.restore(Path.cwd().parent)' "$dir/ft/train.py"
grep -q "$TEACHER_DIR" "$dir/ft/finetune.py"
for f in actor.pt world_model.pt critic.pt;do test -s "$TEACHER_DIR"/logs/*/*/"$f";done
cmp "$TEACHER_DIR"/logs/*/*/actor.pt "$TEACHER_DIR"/actor.pt
cd "$dir"
echo estimator >status
"$P" -m torch.distributed.run --standalone --nproc-per-node=1 distill_single93.py >distill.log 2>&1
echo finetuning >status
cd ft
"$P" -m torch.distributed.run --standalone --nproc-per-node=1 train.py 6000 >train.log 2>&1
echo evaluating >"$dir/status"
cd "$EXP3"
for path in "$dir/ft" "$dir";do
 MODE=estimated SEED=11 ESTIMATOR=$path/estimator.pt "$P" evaluate_force.py "$path/student.pt" >"$path/eval.log" 2>&1
done
echo done >"$dir/status"
