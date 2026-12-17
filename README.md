# super_compliance

Force-guided whole-body compliance for the Unitree G1. A Teacher learns motion tracking from synthesized forces at up to three of ten body sites. The Student estimates forces from proprioception, learns from the Teacher, and is fine-tuned with reinforcement learning. At inference, it needs no motion reference or external force sensor.

## Setup

On Linux with Git, uv and a compatible NVIDIA driver, run `bash setup.sh`. This installs Python 3.13 dependencies and applies the local changes in [overrides](overrides) to pinned versions of [SuperMimic](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b) and [MJLab](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5).

## Training

Motion data, precomputed force caches and checkpoints are excluded. Training expects packed 50 Hz G1 data in `motions/force_train` and `motions/force_val`. With the project's retargeted AMASS and BoneSeed shards and 10-point caches in `~/force_mimic_exp3/data`, run [pack.py](pack.py) with `train val full`, then [prepare_force.py](prepare_force.py) using `supermimic/.venv/bin/python`.

Log in to W&B, then run these two stages in order on GPUs 1 and 2.

```bash
bash teacher_student93.sh full12k 12000 3000
bash finetune93.sh ft6k
```

The scripts evaluate the Student on 64 clips. Results and checkpoints are saved under `logs/ts93/`. For an existing single-GPU Teacher, see [single93.sh](single93.sh).

## Interactive MuJoCo

With `student.pt` and `estimator.pt` in `logs/ts93/ft6k/`, run `bash interactive/start.sh` and open [localhost:8765](http://127.0.0.1:8765/). Press Space to start, drag the robot with the left mouse button, and press R to reset. See the [viewer guide](interactive/README.md) for remote access and policy selection.
