import gymnasium as gym
import mujoco
import numpy as np

from so101.env import ARM_JOINTS, MODEL_PATH, SO101Env  # noqa: F401  (re-exported)


class SO101ReachEnv(SO101Env):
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
    reachable; configurations with the arm in collision or with the tip below `min_target_height` are
    resampled.
    """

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
        super().__init__(19 + control_gripper, frame_skip, control_gripper, **kwargs)
        self._fk_data = mujoco.MjData(self.model)  # scratch copy for sampling targets
        self._target = np.zeros(3)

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
            # a config with arm contacts (arm in the floor or in itself) can't be reached by the real arm
            if pos[2] > self.min_target_height and not self._arm_contact(self._fk_data):
                return pos.copy()

    def reset_model(self):
        qpos = self.init_qpos.copy()
        qpos[self._qpos_ids] += self.np_random.uniform(-0.1, 0.1, size=len(ARM_JOINTS))
        self._target = self._sample_target()
        self.data.mocap_pos[0] = self._target
        self.set_state(qpos, self.init_qvel)
        return self._get_obs()

    def step(self, action):
        self._act(action)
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
