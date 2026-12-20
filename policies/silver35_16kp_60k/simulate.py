"""Standalone CPU example for the 16-site Silver35 Teacher."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time

import mujoco as mj
import numpy as np
import torch

from policy import Teacher

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE / name).read_text())


@torch.inference_mode()
def run(args):
    torch.set_num_threads(1)
    net = Teacher()
    m = mj.MjModel.from_xml_path(str(HERE / "silver35.xml"))
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("init_state").id)
    mj.mj_forward(m, d)
    names = read("joint_names.json")
    motors = read("actuators.json")
    control = read("control.json")
    ctrl = np.array([a["ctrl_index"] for a in motors])
    q0 = np.array([c["default_rad"] for c in control])
    scale = np.array([c["scale"] for c in control])
    assert len(names) == len(set(ctrl)) == m.nu == 35
    assert [m.joint(j).name for j in m.actuator_trnid[ctrl, 0]] == names
    assert names == [c["name"] for c in control] == [a["joint"] for a in motors]
    np.testing.assert_allclose(d.qpos[7:], q0)
    np.testing.assert_allclose(d.ctrl[ctrl], q0)
    sites = read("points.json")
    bodies = [m.body(p["body"]).id for p in sites]
    offsets = np.array([p["offset"] for p in sites])
    pelvis = m.body("pelvis").id
    action = np.zeros(35)
    forces = np.zeros((17, 16, 3), np.float32)
    applied = np.zeros((16, 3))
    start = d.qpos[:3].copy()
    min_z = start[2]
    if args.viewer:
        from mujoco.viewer import launch_passive
        context = launch_passive(m, d)
    else:
        context = nullcontext()
    with context as viewer:
        if viewer:
            viewer.cam.distance = 3.0
            viewer.cam.azimuth = 125
        clock = time.monotonic()
        for step in range(round(args.seconds * 50)):
            if viewer and not viewer.is_running():
                break
            R = d.xmat[pelvis].reshape(3, 3)
            obs = np.concatenate((-R[2], d.sensor("imu_ang_vel").data,
                                  d.qpos[7:] - q0, d.qvel[6:], action)).astype(np.float32)
            if step == 0:
                history = np.tile(obs, (10, 1))
            else:
                history[:-1] = history[1:]
                history[-1] = obs
            action = net(torch.from_numpy(history[None]), torch.from_numpy(forces[None]))[0].numpy()
            d.ctrl[ctrl] = q0 + scale * action
            # Ramp up from 0.5 to 1 s, hold until 2.5 s, release by 3 s.
            t = step / 50
            applied[args.site] = np.asarray(args.force) * max(0., min(1., 2*t-1, 6-2*t))
            for _ in range(4):
                d.xfrc_applied[:] = 0
                for i in np.flatnonzero(applied.any(axis=1)):
                    b = bodies[i]
                    point = d.xpos[b] + d.xmat[b].reshape(3, 3) @ offsets[i]
                    d.xfrc_applied[b, :3] += applied[i]
                    d.xfrc_applied[b, 3:] += np.cross(point - d.xipos[b], applied[i])
                mj.mj_step(m, d)
                mj.mj_forward(m, d)
            forces[1:] = forces[:-1]
            forces[0] = applied @ d.xmat[pelvis].reshape(3, 3)
            if not np.isfinite(d.qpos).all() or abs(d.time - (step+1)/50) > 1e-6:
                raise RuntimeError("Invalid state or simulation reset")
            min_z = min(min_z, d.qpos[2])
            if viewer:
                viewer.cam.lookat[:] = d.qpos[:3]
                viewer.sync()
                time.sleep(max(0., clock + d.time - time.monotonic()))
    print(f"time={d.time:.2f}s  dx={d.qpos[0]-start[0]:.3f}m  "
          f"min_height={min_z:.3f}m  final_height={d.qpos[2]:.3f}m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer", action="store_true")
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--site", type=int, choices=range(16), default=1)
    parser.add_argument("--force", nargs=3, type=float, default=[10., 0., 0.],
                        help="World-frame force in N (x y z)")
    run(parser.parse_args())
