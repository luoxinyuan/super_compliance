# Silver35 · 16KP Teacher · 60k

Original PyTorch actor state dict at update 60,000. The deployed branch uses proprioception and ground-truth external forces. The reference curriculum is complete (alpha = 1). This is a 35-DOF simulation policy, incompatible with the 29-DOF G1 web demo. This package includes the standalone MuJoCo physics skeleton. Character meshes, textures, training data and optimizer state are excluded.

With Python and PyTorch installed, run `python policy.py` for a CPU shape and finiteness check. For inference use float32 tensors on the same device as the model.

```python
from policy import Teacher
import torch

model = Teacher().eval()
with torch.inference_mode():
    action = model(history, forces)
```

- Control rate 50 Hz. `history` has shape [B,10,111], oldest first. Each frame contains projected gravity in pelvis coordinates (3), pelvis angular velocity (3), joint angles relative to the default pose (35), joint velocities (35), and previous raw action (35). Repeat the first observation at reset. The previous action starts at zero.
- `forces` has shape [B,17,16,3], newest completed interval first. Use the applied guidance force at the last substep of each interval in newtons, expressed in that interval's pelvis frame. Exclude ground reactions. Zero-fill unavailable history and inactive sites. The wrapper selects and scales the six historical samples internally.
- Output [B,35] contains raw actions. Position targets in radians are default angle + scale × action. See control.json for the ordered parameters, joint_names.json for joint order and points.json for the 16 body names and local offsets in meters.

## Standalone MuJoCo simulation

Run in this directory with a Python environment containing NumPy, PyTorch and MuJoCo. No MJLab, CUDA or external model files are required. Tested headless with MuJoCo 4.0.1.

```bash
python -m pip install numpy torch mujoco
python simulate.py
python simulate.py --force 0 0 0
python simulate.py --viewer
```

On macOS launch the viewer with `mjpython simulate.py --viewer`. The viewer displays the scripted test. Use `--site 1 --force 10 0 0` for a forward left-hand pull in world coordinates (the default). Sites are zero-based indices in points.json. The example ramps from rest to the requested force at 0.5–1 s, holds through 2.5 s and releases by 3 s. The Teacher receives the applied force history. Arbitrary viewer perturbations are not included in this history.

- silver35.xml includes the floor, rigid bodies, collisions, sensors, position actuators and standing keyframe. Reset with `mj_resetDataKeyframe` at `init_state`. Physics runs at 200 Hz with four substeps per policy action.
- actuators.json follows policy order. Use each row's zero-based ctrl_index for MuJoCo. The XML implements Kp (Nm/rad), Kd (Nm·s/rad), symmetric torque limits (Nm) and armature (kg·m²). Set position targets in radians once per control step. Applying an extra PD loop would duplicate the servo.
- The CPU demo uses nominal physics and a deterministic initial state. GPU training uses domain randomization. Results can vary with the physics backend.
