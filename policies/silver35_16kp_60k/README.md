# Silver35 · 16KP Teacher · 60k

Original PyTorch actor state dict at update 60,000. The deployed branch uses proprioception and ground-truth external forces. The reference curriculum is complete (alpha = 1). This is a 35-DOF simulation policy, incompatible with the 29-DOF G1 web demo. The character assets, simulator, training data and optimizer state are excluded.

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
- Output [B,35] contains raw actions. Position targets in radians are default angle + scale × action. See control.json for the ordered parameters, joint_names.json for joint order and points.json for the 16 body names and local offsets in meters. A matching dynamics model is required to reproduce the simulation.
