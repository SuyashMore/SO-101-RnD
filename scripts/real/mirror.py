"""Show a real arm's pose in the MuJoCo viewer. No movement commands are sent.

    mjpython -m scripts.real.mirror --arm leader
    mjpython -m scripts.real.mirror --arm follower    # torque off: move it by hand, and support it
"""

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer

from scripts.real.arms import JOINTS, open_bus, read

SCENE = Path(__file__).resolve().parents[2] / "so101/model/reach_scene.xml"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--arm", choices=["leader", "follower"], default="leader")
args = parser.parse_args()

# Not so101.env.load_model: this only poses the arm (no contacts, so no jaw pads needed), and so101.env
# pulls in gymnasium's MuJoCo extras, which the lerobot env doesn't have.
model = mujoco.MjModel.from_xml_path(str(SCENE))
data = mujoco.MjData(model)

bus = open_bus(args.arm)
try:
    bus.disable_torque()
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            pose = read(bus)
            with viewer.lock():
                for j in JOINTS:
                    lo, hi = model.joint(j).range
                    value = lo + (hi - lo) * pose[j] / 100 if j == "gripper" else math.radians(pose[j])
                    data.qpos[model.joint(j).qposadr[0]] = min(hi, max(lo, value))
                mujoco.mj_forward(model, data)
            viewer.sync()
            time.sleep(1 / 60)
finally:
    bus.disconnect()
