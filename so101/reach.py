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
    (absolute joint targets, like the real STS3215 servos). The gripper is held at its zero.
    Obs: arm joint angles and velocities, tip position, target position and tip->target vector.
    Reward: -distance (m), + `success_bonus` per step within `success_dist`, - `action_rate_weight`
    * |change in action|^2 so the policy doesn't jitter between targets.

    Targets are sampled by forward kinematics of a random joint configuration, so every target is
    reachable; configurations in collision or with the tip below `min_target_height` are resampled.
    """

    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 20}

    def __init__(
        self,
        frame_skip=25,  # 0.002s timestep -> 20 Hz control
        success_dist=0.02,
        success_bonus=1.0,
        action_rate_weight=0.01,
        min_target_height=0.03,
        **kwargs,
    ):
        self.success_dist = success_dist
        self.success_bonus = success_bonus
        self.action_rate_weight = action_rate_weight
        self.min_target_height = min_target_height
        obs_space = spaces.Box(-np.inf, np.inf, shape=(19,), dtype=np.float64)
        super().__init__(
            str(MODEL_PATH),
            frame_skip,
            obs_space,
            default_camera_config=dict(distance=1.2, azimuth=140, elevation=-30, lookat=np.array([0.1, 0.0, 0.15])),
            **kwargs,
        )
        self._qpos_ids = [self.model.joint(j).qposadr[0] for j in ARM_JOINTS]
        self._qvel_ids = [self.model.joint(j).dofadr[0] for j in ARM_JOINTS]
        self._tip = self.model.site("gripperframe").id
        self._fk_data = mujoco.MjData(self.model)  # scratch copy for sampling targets
        self._target = np.zeros(3)
        self._last_action = np.zeros(len(ARM_JOINTS))

    def _set_action_space(self):
        # MujocoEnv would expose raw ctrlrange for all 6 actuators; we expose the 5 arm joints in [-1, 1]
        low, high = self.model.actuator_ctrlrange.T
        self._ctrl_mid, self._ctrl_half = (high + low) / 2, (high - low) / 2
        self.action_space = spaces.Box(-1.0, 1.0, shape=(len(ARM_JOINTS),), dtype=np.float32)
        return self.action_space

    def _tip_pos(self):
        return self.data.site_xpos[self._tip].copy()

    def _get_obs(self):
        tip = self._tip_pos()
        return np.concatenate([
            self.data.qpos[self._qpos_ids],
            self.data.qvel[self._qvel_ids],
            tip,
            self._target,
            self._target - tip,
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
        self._last_action = np.zeros(len(ARM_JOINTS))
        return self._get_obs()

    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        ctrl = self._ctrl_mid.copy()  # gripper stays at the middle of its range
        ctrl[: len(ARM_JOINTS)] += action * self._ctrl_half[: len(ARM_JOINTS)]
        self.do_simulation(ctrl, self.frame_skip)

        dist = np.linalg.norm(self._target - self._tip_pos())
        success = dist < self.success_dist
        action_rate = np.sum(np.square(action - self._last_action))
        self._last_action = action
        reward = -dist + self.success_bonus * success - self.action_rate_weight * action_rate
        info = dict(distance=dist, success=float(success), action_rate=action_rate)
        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, False, False, info


gym.register(id="SO101Reach-v0", entry_point=SO101ReachEnv, max_episode_steps=200)
