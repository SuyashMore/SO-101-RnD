from pathlib import Path

import time

import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv

MODEL_PATH = Path(__file__).resolve().parent / "model" / "reach_scene.xml"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
OBJECT_BIT = 2  # contype/conaffinity bit of free objects (the cube); see load_model
# Jaw pads as (centre, half-size) boxes in the gripperframe site's axes: x toward the fingertips, z the way
# the moving jaw closes. Measured from the meshes: the fixed jaw's inner face is the plane z = 0 over the
# last ~4 cm of finger, the moving jaw's (at gripper angle 0, where it's parallel) z = 0.0158.
FIXED_PAD = ((-0.012, 0.0, -0.002), (0.018, 0.007, 0.002))
MOVING_PAD = ((-0.0115, 0.0, 0.0178), (0.0185, 0.007, 0.002))


def _quat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=float))
    return m.reshape(3, 3)


def load_model(path=MODEL_PATH):
    """MjModel of the scene at `path` with flat collision pads on the gripper jaws. Load scenes with this
    rather than MjModel.from_xml_path.

    MuJoCo collides a mesh as its convex hull, and the jaws' hulls bulge into the gap between the fingers
    (the fixed jaw's by 1 cm at 2 cm from the tip), a V that squeezes a held object out past the
    fingertips. So free objects (bodies with a freejoint, e.g. the cube) collide with box pads on the
    jaws' real inner faces instead of with the two jaw meshes, and with everything else as before.
    Nothing else changes: the arm and the floor collide with each other as they did.
    """
    model = load_spec(path).compile()
    free_bodies = model.jnt_bodyid[model.jnt_type == mujoco.mjtJoint.mjJNT_FREE]
    jaw_meshes = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                  and model.mesh(model.geom_dataid[g]).name.startswith(("wrist_roll_follower", "moving_jaw"))]
    for g in np.flatnonzero((model.geom_contype > 0) | (model.geom_conaffinity > 0)):
        if np.isin(model.geom_bodyid[g], free_bodies):
            model.geom_contype[g] = model.geom_conaffinity[g] = OBJECT_BIT  # objects: not the jaw meshes
        elif g not in jaw_meshes:
            model.geom_conaffinity[g] |= OBJECT_BIT  # everything else still collides with objects
    return model


def load_spec(path=MODEL_PATH):
    """MjSpec of the scene at `path` with the jaw pads added (see load_model), not yet compiled: for
    variants of the model, e.g. so101.mjx's."""
    spec = mujoco.MjSpec.from_file(str(path))
    site, jaw = spec.site("gripperframe"), spec.body("moving_jaw_so101_v1")
    site_pos, site_rot = np.array(site.pos), _quat(site.quat)  # site in the gripper body
    jaw_pos, jaw_rot = np.array(jaw.pos), _quat(jaw.quat)  # moving jaw in the gripper body, at gripper angle 0
    jaw_quat = np.zeros(4)
    mujoco.mju_negQuat(jaw_quat, np.asarray(jaw.quat, dtype=float))
    mujoco.mju_mulQuat(jaw_quat, jaw_quat, np.asarray(site.quat, dtype=float))
    for name, body, (centre, half) in (("fixed_jaw_pad", spec.body("gripper"), FIXED_PAD),
                                       ("moving_jaw_pad", jaw, MOVING_PAD)):
        pos = site_pos + site_rot @ centre  # in the gripper body
        quat = site.quat
        if body is jaw:
            pos, quat = jaw_rot.T @ (pos - jaw_pos), jaw_quat
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, quat=quat, size=half, group=3,
                      contype=OBJECT_BIT, conaffinity=OBJECT_BIT, rgba=[0.9, 0.5, 0.1, 1], solref=[0.004, 1],
                      condim=4)  # 4: torsional friction too, or a cube held at two points spins about them
    return spec


class SO101Env(MujocoEnv):
    """Shared base of the SO-101 envs: the scene, the action convention and collision checks.

    Action: one value in [-1, 1] per ARM_JOINTS, mapped linearly onto the ctrlrange of the arm's
    position actuators (absolute joint targets, like the real STS3215 servos), then with
    `control_gripper` the gripper in [-1, 1] (-1 closed, 1 open); otherwise the gripper is held at the
    middle of its range. Subclasses implement `_get_obs`, `reset_model` and `step` (calling `_act`).

    With `ramp_ctrl`, the joint targets ramp linearly over each control step from the last step's targets
    to the new ones, like a servo's motion profile; without it the stiff servos lurch to each new target and
    ring, 20 times a second, so the arm judders even when the targets follow a smooth path.

    With render_mode "human", the window redraws `view_fps` times a second of sim time (not just once
    per control step) and plays back at `playback_speed` x real time (gymnasium's viewer would draw as
    fast as it can).
    """

    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 20}

    def __init__(self, obs_size, frame_skip=25, control_gripper=False, ramp_ctrl=True, view_fps=60,
                 playback_speed=1.0, **kwargs):  # 0.002s timestep, frame_skip 25 -> 20 Hz control
        self.control_gripper = control_gripper
        self.ramp_ctrl = ramp_ctrl
        self._ctrl_from = None  # joint targets the next step ramps from; None: the joints' positions
        self.view_fps, self.playback_speed = view_fps, playback_speed
        self._frame_due = None  # wall time the next "human" frame should show
        self._n_act = len(ARM_JOINTS) + control_gripper
        obs_space = spaces.Box(-np.inf, np.inf, shape=(obs_size,), dtype=np.float64)
        super().__init__(
            str(MODEL_PATH),
            frame_skip,
            obs_space,
            default_camera_config=dict(distance=1.2, azimuth=140, elevation=-30, lookat=np.array([0.1, 0.0, 0.15])),
            **kwargs,
        )
        self._qpos_ids = [self.model.joint(j).qposadr[0] for j in ARM_JOINTS]
        self._qvel_ids = [self.model.joint(j).dofadr[0] for j in ARM_JOINTS]
        self._gripper_qpos = self.model.joint("gripper").qposadr[0]
        self._gripper_qvel = self.model.joint("gripper").dofadr[0]
        self._tip = self.model.site("gripperframe").id
        self._arm_bodies = np.flatnonzero(self.model.body_rootid == self.model.body("base").id)
        self._floor = self.model.geom("floor").id
        self._geom_is_arm = np.isin(self.model.geom_bodyid, self._arm_bodies)
        self._ctrl_qpos = self.model.jnt_qposadr[self.model.actuator_trnid[:, 0]]  # each actuator's joint

    def _initialize_simulation(self):
        model = load_model(self.fullpath)
        # as MujocoEnv does: only grow the offscreen framebuffer
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, self.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, self.height)
        return model, mujoco.MjData(model)

    def _set_action_space(self):
        # MujocoEnv would expose raw ctrlrange for all 6 actuators; we expose the 5 arm joints (+ gripper) in [-1, 1]
        low, high = self.model.actuator_ctrlrange.T
        self._ctrl_mid, self._ctrl_half = (high + low) / 2, (high - low) / 2
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self._n_act,), dtype=np.float32)
        return self.action_space

    def _act(self, action):
        """Apply `action` (see class docstring) and simulate one control step."""
        action = np.clip(action, -1.0, 1.0)
        ctrl = self._ctrl_mid.copy()  # without control_gripper, the gripper stays at the middle of its range
        ctrl[: self._n_act] += action * self._ctrl_half[: self._n_act]
        start = self.data.qpos[self._ctrl_qpos] if self._ctrl_from is None else self._ctrl_from
        self._ctrl_from = ctrl
        if self.ramp_ctrl:  # one row of targets per physics step
            ctrls = start + np.linspace(0, 1, self.frame_skip + 1)[1:, None] * (ctrl - start)
        else:
            ctrls = np.broadcast_to(ctrl, (self.frame_skip, len(ctrl)))
        if self.render_mode != "human":
            self._simulate(ctrls)
            return
        # in chunks of ~1/view_fps s of sim, each drawn and held until its time comes
        frames = max(1, round(self.frame_skip * self.model.opt.timestep * self.view_fps))
        bounds = np.linspace(0, self.frame_skip, frames + 1).round().astype(int)
        for i, j in zip(bounds[:-1], bounds[1:]):
            self._simulate(ctrls[i:j])
            n = j - i
            self.render()
            now = time.time()
            if self._frame_due is None or now - self._frame_due > 0.2:  # first frame, or far behind: restart the clock
                self._frame_due = now
            self._frame_due += n * self.model.opt.timestep / self.playback_speed
            time.sleep(max(0.0, self._frame_due - now))

    def _simulate(self, ctrls):
        """One physics step per row of `ctrls`, as MujocoEnv.do_simulation does for a fixed ctrl."""
        for c in ctrls:
            self.data.ctrl[:] = c
            mujoco.mj_step(self.model, self.data)
        mujoco.mj_rnePostConstraint(self.model, self.data)  # contact forces etc. (do_simulation does this too)

    def reset(self, **kwargs):
        self._ctrl_from = None
        return super().reset(**kwargs)

    def _tip_pos(self):
        return self.data.site_xpos[self._tip].copy()

    def _collisions(self):
        """(self_collision, ground_collision) from the current contacts."""
        self_hit = ground_hit = False
        geom_is_arm = self._geom_is_arm
        floor = self._floor
        for c in self.data.contact[: self.data.ncon]:
            arm1 = geom_is_arm[c.geom1]
            arm2 = geom_is_arm[c.geom2]
            if arm1 and arm2:
                self_hit = True
            elif (arm1 or arm2) and (c.geom1 == floor or c.geom2 == floor):
                ground_hit = True
        return self_hit, ground_hit

    def _arm_contact(self, data):
        """Whether any contact in `data` involves the arm (the cube resting on the floor doesn't count)."""
        geom_is_arm = self._geom_is_arm
        for c in data.contact[: data.ncon]:
            if geom_is_arm[c.geom1] or geom_is_arm[c.geom2]:
                return True
        return False
