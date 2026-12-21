# MANUKA35 · 16KP Ground Teacher · 60k

Standalone package for the force-guided MANUKA35 teacher trained from scratch for 60,000 updates. It uses the 35-DOF MANUKA35 rig and 16 ordered force application points. The teacher receives proprioceptive history and applied external-force history; it does not receive motion references. The checkpoint is the final `actor_60000.pt` from the completed run.

## Files

- `actor_60000.pt`: PyTorch actor state dict, about 51 MB.
- `policy.py`: independent PyTorch inference wrapper.
- `manuka35.xml`: standalone MuJoCo model with floor, sensors, actuators and initial keyframe.
- `manuka35_mjlab.xml`: model variant used inside MJLab (floor, actuators and keyframe are supplied by the environment).
- `actuators.json`, `control.json`, `joint_names.json`: torque/PD data, policy order, default joint targets and action scales.
- `points.json`: ordered 16 force points. Each point gives an MJCF body name and local offset in meters.
- `init.json`, `neutral_fk.json`: reset pose and reference forward-kinematics values.
- `manuka35.json`, `body_map.json`, `measurements.json`, `skeleton.json`: rig metadata and the retargeted skeleton map.

## Inference contract

Install PyTorch, NumPy and MuJoCo in a Python environment. For actor inference, only PyTorch is required. Run `python policy.py` for a shape and finite-value check.

```python
import torch
from policy import Teacher

policy = Teacher().eval()
history = torch.zeros(1, 10, 111)
forces = torch.zeros(1, 17, 16, 3)
with torch.inference_mode():
    raw_action = policy(history, forces)  # [1, 35]
```

Control runs at 50 Hz. `history` is `[B,10,111]`, oldest first. Each frame contains pelvis-frame projected gravity (3), pelvis angular velocity (3), joint positions relative to `control.json` defaults (35), joint velocities (35), and previous raw policy action (35). At reset, repeat the first sensor frame ten times and set previous action to zero.

`forces` is `[B,17,16,3]`, newest completed control interval first, in newtons. It contains the external guidance force at each force point expressed in the pelvis frame measured at that interval's final physics substep. Do not put ground reaction forces in this tensor. Fill unavailable history and inactive points with zero. The wrapper selects history offsets 0, 1, 2, 4, 8, and 16 and divides forces by 10 internally.

The returned `[B,35]` is a raw action. Set joint targets in policy order to `default_rad + scale * raw_action` using `control.json`; map those targets to simulator control order with `actuators.json`. Physics runs at 200 Hz with four substeps per 50 Hz action. Do not add a second PD controller: the XML already defines position actuators.

## Standalone simulation

```bash
python -m pip install numpy torch mujoco
python simulate.py --viewer
python simulate.py --site 1 --force 10 0 0
```

`--site` is zero-based according to `points.json`; the sample force is world-frame, applied to that site. `simulate.py` is a sanity demonstration, not a benchmark, and uses nominal physics.

The model uses simplified collision geometry and mass/inertia assumptions; it contains no character meshes or textures. Training data, optimizer state, and the full training environment are not included.
