# super_compliance

Force-guided whole-body compliance for the Unitree G1. A Teacher learns motion tracking from synthesized forces at up to three body sites at a time. The Student estimates forces from proprioception, learns from the Teacher, and is fine-tuned with reinforcement learning. At inference, it needs no motion reference or external force sensor.

## [Play in the browser](https://luoxinyuan.github.io/super_compliance/)

Open the link in a recent browser with WebGL 2 and WebAssembly SIMD. No server setup, GPU compute stack or Python environment is needed. The page runs MuJoCo and ONNX Runtime locally. The first visit loads about 50 MB. The top-right menu includes three 10-site Students (single-GPU 60k, single-GPU 12k and dual-GPU 12k). Only the selected model is fetched. Each Student includes its own force estimator.

The default [Ground Teacher 60k · 16KP](https://luoxinyuan.github.io/super_compliance/?policy=ground60) was trained from scratch. It adds both thighs, the chest and the abdomen to the 12-site layout. Drag the torso to guide the nearest of the chest, abdomen and upper back. Try [starting on the floor](https://luoxinyuan.github.io/super_compliance/?policy=ground60&pose=supine) and lifting an ankle.

[Ground Student · 16KP](https://luoxinyuan.github.io/super_compliance/?policy=groundStudent60) uses the 60k Ground Teacher, 12k force-estimator updates, 3k distillation steps and 6k RL fine-tuning steps. It estimates forces from proprioception, including in the floor poses. The mouse only applies force through MuJoCo. Use the menu to compare it with the default Teacher. To export the Student, run `supermimic/.venv/bin/python interactive/export_page.py --ground-student ground16/student60/ft/step_06000`.

[A · Proprio MLP · 60k · 16KP](https://luoxinyuan.github.io/super_compliance/?policy=proprioA60) was trained from scratch without distillation. It uses ten frames of proprioception. Dragging applies a physical force in MuJoCo. The policy receives no force input or motion reference, so only the orange applied-force arrow is shown. Try [starting on the floor](https://luoxinyuan.github.io/super_compliance/?policy=proprioA60&pose=supine).

Compare the three **Response Students** at [2%](https://luoxinyuan.github.io/super_compliance/?policy=responseStudent02), [10%](https://luoxinyuan.github.io/super_compliance/?policy=responseStudent10) and [20%](https://luoxinyuan.github.io/super_compliance/?policy=responseStudent20) with the original Ground Student. Each uses the same 16 sites and training budget. The percentage is the allowed increase over the best motion reconstruction loss when choosing where to apply forces during training. Among eligible sets, the selector favors the largest predicted change in proprioceptive observations per newton. Each model includes its own estimator. Export all three with `supermimic/.venv/bin/python interactive/export_page.py --response-students`.

[Ground Teacher 12k](https://luoxinyuan.github.io/super_compliance/?policy=ground12) and [Ground Teacher 30k](https://luoxinyuan.github.io/super_compliance/?policy=ground30) are two checkpoints of the same force-guided run initialized from the 320k Teacher. Both include two additional ankle channels. Choose Standing, [On back](https://luoxinyuan.github.io/super_compliance/?policy=ground60&pose=supine) or Face down in the footer. Changing pose resets and pauses the simulation. Reset view recenters the camera on a low pose. Try pulling a wrist or ankle. The robot can remain on the floor without an automatic reset.

[Ground Teacher · 320k · 16KP](https://luoxinyuan.github.io/super_compliance/?policy=groundTeacher320) is the completed 320k Ground Teacher, continuing the ground-motion training from the 60k checkpoint. It uses the 16-site force layout and ground-truth applied-force history.

[Open the 320k Teacher](https://luoxinyuan.github.io/super_compliance/?policy=teacher320) or select it from the same menu. The Teacher receives actual applied forces and proprioception. A drag applies force at the exact grab point and uses the matching training channel for that link (including the same wrist or shoulder). For other links it uses the closest training site. The channel stays fixed until release. The Teacher views previous forces in the pelvis frame. Its panel shows the mapped site and hides the blue estimate arrow. Neither policy uses a motion reference.

Drag a body part to pull it (30 N limit). Release to unload. Drag the background to orbit, scroll to zoom, Space to pause, R to reset and F to follow. Orange shows the applied force and blue shows the nearest site's estimated force. The Student receives proprioception and estimates its own forces, with no mouse force or motion target as policy input.

For a local copy, run `python3 -m http.server 8000 --bind 127.0.0.1 --directory docs` at the repository root and open http://127.0.0.1:8000/ . The self-contained docs folder also works with other static HTTP servers. Opening index.html as a file will not work.

To regenerate the assets from trained checkpoints, install fast-simplification and onnx in the training environment and run `supermimic/.venv/bin/python interactive/export_page.py`. Export the Teacher separately with `supermimic/.venv/bin/python interactive/export_teacher.py [path/to/actor.pt] [docs/output.onnx]`. See [runtime credits](docs/NOTICE.txt).

## [Human Study](https://luoxinyuan.github.io/super_compliance/?study)

Choose a single task or the five-task pilot. **Use browser** supports mouse dragging and two simultaneous touch inputs. Release the mouse while holding Shift to leave a spring anchored, then drag a second point. Scroll during a drag to change depth. Escape or **Release all** removes all springs. **Use VR** needs HTTPS, an immersive WebXR session with local floor tracking and two tracked controllers. Aim a ray and hold the trigger to grab. Move the controller or tilt the stick for depth. Point and click the in-world buttons to start, end, rate or advance. The simulator provides visual feedback, without physical resistance.

Each trial starts from a reset pose and runs for up to 45 simulation seconds. Hold the goal continuously for 0.5 s. Targets are visual annotations, excluded from policy inputs. These are pilot thresholds and should be fixed before collecting study data.

| Task | Goal |
| --- | --- |
| Reaching | Right hand within 10 cm of the target while standing, both ankles within 18 cm horizontally of their start positions. |
| Navigation | Stand within 25 cm of a point 1 m ahead with pelvis heading within 25° of a 90° left turn. |
| Posing | Stand with both hands within 13 cm of shoulder-height targets relative to the pelvis heading. |
| Crouching | Pass the visual gate with head marker at or below 1.14 m and pelvis between 0.30 and 0.63 m. Stand beyond the line. No collision forces from the gate. |
| Ground | Default roll from supine to prone. Lying down from standing and rising from supine are separate options. |

Standing requires pelvis height ≥ 65 cm, torso up-axis vertical component ≥ 0.8 and both ankle origins below 13 cm. Floor poses use low pelvis and trunk positions and the torso forward axis aligned with the requested vertical direction. See [scoring](docs/study-tasks.js) for the full tests. A trial may succeed under active guidance. Success does not imply a stable pose after release.

The comparison modes shuffle task blocks and policy order within each block. The trial UI masks policy names. Ground Teacher 60k and Ground Student 60k + FT 6k form the pair. The three-policy option adds A. The fourth model is SoftMimic Static Stand at 60 N/m, included only in reaching and posing. Teacher 320k is available independently. Keep desktop and headset data separate. Do not pool scores across different task sets.

**Data** stays in the current browser. Save the session CSV and full JSON after finishing. The setup screen can download or delete all local trials. Use a dedicated browser profile for study data. The random session ID links trials without requesting a participant name. Optional ratings run from 1 (not at all) to 7 (very much), with higher effort indicating more effort. The CSV includes simulated duration, active wall time, manual terminations, dual-grab duration, peak single-grab force and the time integral of summed force magnitudes. The JSON adds 50 Hz pose and task measurements plus per-grab 200 Hz contact records (tick zero is the initial state). Springs use 80 N/m, 4 N·s/m point damping and a 30 N cap per grab. Force values are simulated loads, not measured human effort. The Teacher receives summed forces per mapped site. The Student always uses its estimator.

For local regression tests serve docs/ over HTTP and run `python interactive/test_study.py http://127.0.0.1:8000/` and `python interactive/test_page_drag.py http://127.0.0.1:8000/` with Playwright Chromium installed.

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
