# super_compliance

Force-guided whole-body compliance for the Unitree G1. A Teacher learns motion tracking from synthesized forces at up to three of ten body sites. The Student estimates forces from proprioception, learns from the Teacher, and is fine-tuned with reinforcement learning. At inference, it needs no motion reference or external force sensor.

## [Play in the browser](https://luoxinyuan.github.io/super_compliance/)

Open the link in a recent browser with WebGL 2 and WebAssembly SIMD. No server setup, GPU compute stack or Python environment is needed. The page runs MuJoCo and ONNX Runtime locally. The first visit loads about 50 MB. Choose a fine-tuned Student in the top right (single-GPU 60k by default, single-GPU 12k or dual-GPU 12k). Only the selected model is fetched. Each Student includes its own force estimator.

[Open the 320k Teacher](https://luoxinyuan.github.io/super_compliance/?policy=teacher320) or select it from the same menu. The Teacher receives actual applied forces and proprioception. A drag applies force at the exact grab point and uses the matching training channel for that link (including the same wrist or shoulder). For other links it uses the closest of ten training sites. The channel stays fixed until release. The Teacher views previous forces in the pelvis frame. Its panel shows the mapped site and hides the blue estimate arrow. Neither policy uses a motion reference.

Drag a body part to pull it (30 N limit). Release to unload. Drag the background to orbit, scroll to zoom, Space to pause, R to reset and F to follow. Orange shows the applied force and blue shows the nearest site's estimated force. The Student receives proprioception and estimates its own forces, with no mouse force or motion target as policy input.

For a local copy, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory docs` at the repository root and open http://127.0.0.1:8000/ . The self-contained docs folder also works with other static HTTP servers. Opening index.html as a file will not work.

To regenerate the assets from trained checkpoints, install fast-simplification and onnx in the training environment and run `supermimic/.venv/bin/python interactive/export_page.py`. Export the Teacher separately with `supermimic/.venv/bin/python interactive/export_teacher.py [path/to/actor.pt]`. See [runtime credits](docs/NOTICE.txt).

## Training setup

On Linux with Git, uv and a compatible NVIDIA driver, run `bash setup.sh`. This installs Python 3.13 dependencies and applies the local changes in [overrides](overrides) to pinned versions of [SuperMimic](https://github.com/HybridRobotics/supermimic/tree/278681ec185fe031a30c63b17cd6ca0eb9102f1b) and [MJLab](https://github.com/HybridRobotics/mjlab_research/tree/379c55e88b1dec73f93943e524a879b2ebbf45c5).

## Training

Training motion data, force caches and raw PyTorch checkpoints are excluded. Training expects packed 50 Hz G1 data in `motions/force_train` and `motions/force_val`. With the project's retargeted AMASS and BoneSeed shards and 10-point caches in `~/force_mimic_exp3/data`, run [pack.py](pack.py) with `train val full`, then [prepare_force.py](prepare_force.py) using `supermimic/.venv/bin/python`.

Log in to W&B, then run these two stages in order on GPUs 1 and 2.

```bash
bash teacher_student93.sh full12k 12000 3000
bash finetune93.sh ft6k
```

The scripts evaluate the Student on 64 clips. Results and checkpoints are saved under `logs/ts93/`. For an existing single-GPU Teacher, see [single93.sh](single93.sh).

## Python interactive MuJoCo (optional)

With `student.pt` and `estimator.pt` in `logs/ts93/ft6k/`, run `bash interactive/start.sh` and open [localhost:8765](http://127.0.0.1:8765/). Press Space to start, drag the robot with the left mouse button, and press R to reset. See the [viewer guide](interactive/README.md) for remote access and policy selection.
