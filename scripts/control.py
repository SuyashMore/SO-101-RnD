import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from so101.ik import IK_JOINTS, PositionIK
from so101.reach import MODEL_PATH

FPS = 60
STUCK_DIST = 0.01  # m; beyond this the warm-started solve is retried from random poses
EASE_IN = 2.0  # s to glide from the start pose onto the path, so the arm doesn't jump to it
TRAIL_RGBA = np.array([0.1, 0.9, 0.3, 1.0], dtype=np.float32)


def parse_args():
    p = argparse.ArgumentParser(description="Drive the SO-101 arm by hand in the MuJoCo viewer.")
    p.add_argument("--model", default=str(MODEL_PATH), help="MJCF scene; must have the mocap body 'target'")
    p.add_argument("--sliders", action="store_true",
                   help="no IK: set each joint with the Control panel sliders (runs under plain python)")
    g = p.add_argument_group("--rectangle: the tip traces an upright rectangle in front of the arm, in a loop")
    g.add_argument("--rectangle", action="store_true")
    g.add_argument("--center", type=float, nargs=3, default=[0.25, 0.0, 0.15], metavar=("X", "Y", "Z"),
                   help="rectangle centre in m (x = forward from the base, z = height)")
    g.add_argument("--size", type=float, nargs=2, default=[0.16, 0.12], metavar=("W", "H"),
                   help="side-to-side width and height in m")
    g.add_argument("--speed", type=float, default=0.05, help="tip speed along the path in m/s")
    return p.parse_args()


def rectangle(center, size, speed):
    """Return path(t) -> target position, going around the rectangle at `speed` m/s. The rectangle stands
    upright in the y-z plane at x = center[0], facing the arm: the tip moves side to side and up and down."""
    (cx, cy, cz), (w, h) = center, size
    corners = np.array([[cy - w / 2, cz + h / 2], [cy + w / 2, cz + h / 2],  # (y, z), clockwise from top left
                        [cy + w / 2, cz - h / 2], [cy - w / 2, cz - h / 2]])
    sides = [w, h, w, h]
    perimeter = sum(sides)

    def path(t):
        s = (speed * t) % perimeter
        for i, side in enumerate(sides):
            if s <= side:
                yz = corners[i] + (corners[(i + 1) % 4] - corners[i]) * s / side
                return np.array([cx, *yz])
            s -= side

    return path


class Trail:
    """Line drawn behind a point in the viewer's user scene: one capsule per `min_step` m moved, the
    oldest overwritten once there are `max_segments` (a few laps), so each frame adds at most one geom."""

    def __init__(self, scn, max_segments=1500, min_step=0.001):
        self.scn, self.max_segments, self.min_step = scn, max_segments, min_step
        self.last, self.count = None, 0

    def add(self, point):
        if self.last is not None and np.linalg.norm(point - self.last) < self.min_step:
            return
        if self.last is not None:
            geom = self.scn.geoms[self.count % self.max_segments]
            mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                                np.eye(3).flatten(), TRAIL_RGBA)
            mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.002, self.last, point)
            self.count += 1
            self.scn.ngeom = min(self.count, self.max_segments)
        self.last = point


def run_ik(model, data, path=None):
    """The gripper tip follows the red target ball. Without `path`, move the ball by hand: double-click
    it, then Ctrl+right-drag (Ctrl+Shift+right-drag for up/down). With `path` (t in s -> position),
    the ball follows it and the tip leaves a green trail. wrist_roll and gripper stay on their sliders."""
    ik = PositionIK(model)
    act_ids = [model.actuator(j).id for j in IK_JOINTS]
    q = data.qpos[ik.qpos_ids].copy()
    start = ik.site_pos(q)
    data.mocap_pos[0] = start  # start the target at the tip, so nothing moves until it's dragged
    max_steps = round(0.1 / model.opt.timestep)  # after a stall (e.g. window dragged), don't fast-forward
    rng = np.random.default_rng()
    retried_at = None  # target the restarts last ran for; an unreachable target shouldn't retry every frame
    with mujoco.viewer.launch_passive(model, data) as viewer:
        trail = Trail(viewer.user_scn)
        last_frame = time.time()
        while viewer.is_running():
            frame_start = time.time()
            # step as much sim time as wall time has passed, so the sim runs in real time at any frame rate
            nstep = int(np.clip(round((frame_start - last_frame) / model.opt.timestep), 1, max_steps))
            last_frame = frame_start
            # hold the viewer lock only to read/write data: the UI thread needs it to handle the mouse
            with viewer.lock():
                if path is not None:
                    blend = min(data.time / EASE_IN, 1.0)
                    t = max(data.time - EASE_IN, 0.0)
                    data.mocap_pos[0] = (1 - blend) * start + blend * path(t)
                target = data.mocap_pos[0].copy()
            q, dist = ik.solve(target, q)
            if dist > STUCK_DIST and (retried_at is None or np.linalg.norm(target - retried_at) > STUCK_DIST):
                q, dist = ik.solve(target, q, iters=100, restarts=8, rng=rng)
                retried_at = target
            with viewer.lock():
                data.ctrl[act_ids] = q
                mujoco.mj_step(model, data, nstep=nstep)
                tip = data.site_xpos[ik.site].copy()
                if path is not None and data.time > EASE_IN:
                    trail.add(tip)
            viewer.set_texts((None, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT, "target\ntip\nIK error\ntracking error",
                              f"{np.round(target, 3)}\n{np.round(tip, 3)}\n{dist * 100:.1f} cm"
                              f"\n{np.linalg.norm(target - tip) * 100:.1f} cm"))
            viewer.sync()
            time.sleep(max(0.0, 1 / FPS - (time.time() - frame_start)))


if __name__ == "__main__":
    args = parse_args()
    model = mujoco.MjModel.from_xml_path(args.model)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    if args.sliders:
        mujoco.viewer.launch(model, data)  # blocks until the window is closed
    else:
        run_ik(model, data, rectangle(args.center, args.size, args.speed) if args.rectangle else None)
