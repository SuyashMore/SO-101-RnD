from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv

MODEL_PATH = Path(__file__).resolve().parent / "model" / "reach_scene.xml"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class SO101ReachEnv(MujocoEnv):
    """Move the SO-101 gripper tip (site "gripperframe") to a random target.

    Action: 5 values in [-1, 1], mapped linearly onto the ctrlrange of the arm's position actuators
    (absolute joint targets, like the real STS3215 servos). The gripper is held at the middle of its
    range, or with `control_gripper` it's a 6th value in [-1, 1] (-1 closed, 1 open).
    Obs: arm joint angles and velocities, tip position, target position and tip->target vector, then
    with `control_gripper` the gripper angle.
    Reward: -distance (m), + `success_bonus` per step within `success_dist`. Wrap in
    so101.wrappers.ActionRatePenalty to also penalise jitter, in whatever action space the policy uses.
    Info: distance, success, and self_collision / ground_collision (bool): whether the arm touches
    itself / the floor at the end of the step.

    Targets are sampled by forward kinematics of a random joint configuration, so every target is
    reachable; configurations in collision or with the tip below `min_target_height` are resampled.
    """

    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 20}

    def __init__(
        self,
        frame_skip=25,  # 0.002s timestep -> 20 Hz control
        success_dist=0.02,
        success_bonus=1.0,
        min_target_height=0.03,
        control_gripper=False,
        **kwargs,
    ):
        self.success_dist = success_dist
        self.success_bonus = success_bonus
        self.min_target_height = min_target_height
        self.control_gripper = control_gripper
        self._n_act = len(ARM_JOINTS) + control_gripper
        obs_space = spaces.Box(-np.inf, np.inf, shape=(19 + control_gripper,), dtype=np.float64)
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
        self._tip = self.model.site("gripperframe").id
        self._fk_data = mujoco.MjData(self.model)  # scratch copy for sampling targets
        self._target = np.zeros(3)
        self._arm_bodies = np.flatnonzero(self.model.body_rootid == self.model.body("base").id)
        self._floor = self.model.geom("floor").id

    def _set_action_space(self):
        # MujocoEnv would expose raw ctrlrange for all 6 actuators; we expose the 5 arm joints (+ gripper) in [-1, 1]
        low, high = self.model.actuator_ctrlrange.T
        self._ctrl_mid, self._ctrl_half = (high + low) / 2, (high - low) / 2
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self._n_act,), dtype=np.float32)
        return self.action_space

    def _tip_pos(self):
        return self.data.site_xpos[self._tip].copy()

    def _collisions(self):
        """(self_collision, ground_collision) from the current contacts."""
        self_hit = ground_hit = False
        for c in self.data.contact[: self.data.ncon]:
            on_arm = np.isin(self.model.geom_bodyid[[c.geom1, c.geom2]], self._arm_bodies)
            if on_arm.all():
                self_hit = True
            elif on_arm.any() and self._floor in (c.geom1, c.geom2):
                ground_hit = True
        return self_hit, ground_hit

    def _get_obs(self):
        tip = self._tip_pos()
        return np.concatenate([
            self.data.qpos[self._qpos_ids],
            self.data.qvel[self._qvel_ids],
            tip,
            self._target,
            self._target - tip,
            self.data.qpos[[self._gripper_qpos]] if self.control_gripper else [],
        ])

    def _sample_target(self):
        low, high = self.model.jnt_range[[self.model.joint(j).id for j in ARM_JOINTS]].T
        while True:
            self._fk_data.qpos[self._qpos_ids] = self.np_random.uniform(low, high)
            mujoco.mj_fwdPosition(self.model, self._fk_data)  # kinematics + collision detection
            pos = self._fk_data.site_xpos[self._tip]
            # a config with contacts (arm in the floor or in itself) can't be reached by the real arm
            if pos[2] > self.min_target_height and self._fk_data.ncon == 0:
                return pos.copy()

    def reset_model(self):
        qpos = self.init_qpos.copy()
        qpos[self._qpos_ids] += self.np_random.uniform(-0.1, 0.1, size=len(ARM_JOINTS))
        self._target = self._sample_target()
        self.data.mocap_pos[0] = self._target
        self.set_state(qpos, self.init_qvel)
        return self._get_obs()

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        ctrl = self._ctrl_mid.copy()  # without control_gripper, the gripper stays at the middle of its range
        ctrl[: self._n_act] += action * self._ctrl_half[: self._n_act]
        self.do_simulation(ctrl, self.frame_skip)

        dist = np.linalg.norm(self._target - self._tip_pos())
        success = dist < self.success_dist
        reward = -dist + self.success_bonus * success
        self_collision, ground_collision = self._collisions()
        info = dict(distance=dist, success=float(success),
                    self_collision=self_collision, ground_collision=ground_collision)
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, False, False, info


gym.register(id="SO101Reach-v0", entry_point=SO101ReachEnv, max_episode_steps=200)
