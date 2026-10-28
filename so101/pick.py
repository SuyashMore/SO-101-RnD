import gymnasium as gym
import numpy as np

from so101.env import ARM_JOINTS, SO101Env
from so101.goals import CUBE_HALF, GOALS, CubeState

# Grasp point in the gripperframe site's axes (x toward the fingertips, z the way the moving jaw closes;
# the site is on the fixed jaw's inner face, 6 mm short of the tips): midway between the jaws when
# they're open ~4.5 cm, and 8 mm up from the fingertips, so a cube centred on it sits between the jaw
# pads (see so101.env.load_model) with the tips still 7 mm off the floor.
GRASP_POINT = np.array([-0.002, 0.0, 0.0225])

_OBS_SIZES = dict(qpos=6, qvel=6, grasp=3, cube_pos=3, cube_quat=4, cube_vel=3, grasp_to_cube=3, yaw_err=2,
                  contacts=2, goal=3, cube_to_goal=3)
_ends = np.cumsum(list(_OBS_SIZES.values())).tolist()
OBS = {name: slice(end - size, end) for (name, size), end in zip(_OBS_SIZES.items(), _ends)}  # SO101PickEnv obs layout
# (then the goal's extra obs, if it has any)


def _yaw(mat):
    """Yaw (rad) of the x axis of a 3x3 rotation matrix."""
    return np.arctan2(mat[1, 0], mat[0, 0])


class SO101PickEnv(SO101Env):
    """Move the cube to a goal (so101.goals, e.g. carry it to a point in the air), scored by a reward.

    Action: 6 values in [-1, 1], one per ARM_JOINTS then the gripper (-1 closed, 1 open), mapped onto
    the actuators' ctrlrange: the SO101ReachEnv(control_gripper=True) convention, so TipActionWrapper
    works on it unchanged.

    Obs (38 values, then the goal's extra obs; so101.pick.OBS has the slice of each by name):
    - qpos, qvel: the 5 arm joints and the gripper (angle, velocity)
    - grasp: the grasp point, between the jaws (GRASP_POINT)
    - cube_pos, cube_quat, cube_vel: cube position, orientation (w, x, y, z) and linear velocity
    - grasp_to_cube: cube_pos - grasp
    - yaw_err: sin, cos of 4 * (cube yaw - jaw closing axis yaw); the cube looks the same every 90 deg,
      so this is 0 rad (sin 0, cos 1) whenever a pair of faces is square to the jaws
    - contacts: fixed jaw touching the cube, moving jaw touching the cube (0 or 1)
    - goal, cube_to_goal: the goal's target position and target - cube_pos

    `goal` is a name in so101.goals.GOALS or a factory (a Goal class, or a functools.partial of one with
    other settings); `reward` a name in that goal's `rewards` or a Reward factory. Defaults: carry, sparse.
    The goal decides success, the reward the reward and (with `terminates`) whether success ends the episode.
    Info: success (latched: done at some point), reward_terms (what the reward was summed from),
    cube_to_goal (m), grasped (both jaws touch the cube), lifted, self_collision, ground_collision (arm vs
    itself / the floor; the cube's contacts don't count).

    Each reset puts the cube flat at any yaw, `cube_dist` m from the base (uniform over the area) and
    `cube_angle` rad to the side, and the arm near its home pose; the goal samples its target (the red
    ball). The default area is where the gripper can point straight down at the cube (within ~0.3 m)
    without the wrist hitting the shoulder (beyond ~0.17 m).
    """

    def __init__(self, frame_skip=25, cube_dist=(0.18, 0.30), cube_angle=(-np.pi / 4, np.pi / 4), goal="carry",
                 reward="sparse", **kwargs):
        self.goal = (GOALS[goal] if isinstance(goal, str) else goal)()
        rewards = self.goal.rewards
        if isinstance(reward, str) and reward not in rewards:
            raise ValueError(f"reward must be one of {list(rewards)} or a Reward factory, not {reward!r}")
        self.reward = (rewards[reward] if isinstance(reward, str) else reward)()
        self.cube_dist, self.cube_angle = cube_dist, cube_angle
        super().__init__(_ends[-1] + self.goal.extra_obs, frame_skip, control_gripper=True, **kwargs)
        m = self.model
        cube = m.joint("cube")
        self._cube_qpos, self._cube_qvel = cube.qposadr[0], cube.dofadr[0]
        self._cube_body = m.body("cube").id
        self._cube_geom = m.geom("cube").id
        self._fixed_pad, self._moving_pad = m.geom("fixed_jaw_pad").id, m.geom("moving_jaw_pad").id
        self._arm_qpos = self._qpos_ids + [self._gripper_qpos]
        self._arm_qvel = self._qvel_ids + [self._gripper_qvel]

    def _grasp_pos(self):
        return self.data.site_xpos[self._tip] + self.data.site_xmat[self._tip].reshape(3, 3) @ GRASP_POINT

    def _contact_pairs(self):
        return {frozenset((c.geom1, c.geom2)) for c in self.data.contact[: self.data.ncon]}

    def _jaw_contacts(self, pairs=None):
        """(fixed jaw, moving jaw) touching the cube: the cube collides with the jaws' pads (see load_model)."""
        pairs = self._contact_pairs() if pairs is None else pairs
        return (frozenset((self._cube_geom, self._fixed_pad)) in pairs,
                frozenset((self._cube_geom, self._moving_pad)) in pairs)

    def _get_obs(self):
        grasp = self._grasp_pos()
        cube = self.data.xpos[self._cube_body]
        jaw_axis = self.data.site_xmat[self._tip].reshape(3, 3)[:, 2]
        yaw_err = 4 * (_yaw(self.data.xmat[self._cube_body].reshape(3, 3)) - np.arctan2(jaw_axis[1], jaw_axis[0]))
        return np.concatenate([
            self.data.qpos[self._arm_qpos],
            self.data.qvel[self._arm_qvel],
            grasp,
            cube,
            self.data.xquat[self._cube_body],
            self.data.qvel[self._cube_qvel: self._cube_qvel + 3],
            cube - grasp,
            [np.sin(yaw_err), np.cos(yaw_err)],
            np.array(self._jaw_contacts(), dtype=float),
            self.goal.target,
            self.goal.target - cube,
            self.goal.observe(self._cube_state()),
        ])

    def _cube_state(self):
        pairs = self._contact_pairs()
        return CubeState(grasp=self._grasp_pos(), cube=self.data.xpos[self._cube_body].copy(),
                         cube_mat=self.data.xmat[self._cube_body].reshape(3, 3).copy(),
                         cube_velocity=self.data.qvel[self._cube_qvel: self._cube_qvel + 3].copy(),
                         jaw_contacts=self._jaw_contacts(pairs),
                         cube_on_floor=frozenset((self._cube_geom, self._floor)) in pairs,
                         arm_on_floor=self._collisions()[1])

    def _sample_spot(self):
        """Random (x, y), uniform over the area `cube_dist` m from the base and `cube_angle` rad to the side."""
        r = np.sqrt(self.np_random.uniform(*np.square(self.cube_dist)))
        angle = self.np_random.uniform(*self.cube_angle)
        return r * np.cos(angle), r * np.sin(angle)

    def reset_model(self):
        qpos, qvel = self.init_qpos.copy(), self.init_qvel.copy()
        qpos[self._qpos_ids] += self.np_random.uniform(-0.1, 0.1, size=len(ARM_JOINTS))
        x, y = self._sample_spot()
        yaw = self.np_random.uniform(-np.pi, np.pi)
        qpos[self._cube_qpos: self._cube_qpos + 7] = [x, y, CUBE_HALF, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.goal.reset(self.np_random, self._sample_spot, np.array([x, y, CUBE_HALF]))
        self.reward.reset()
        self.data.mocap_pos[0] = self.goal.target
        self.set_state(qpos, qvel)
        return self._get_obs()

    def step(self, action):
        self._act(action)
        state = self._cube_state()
        self.goal.update(state)
        reward, terms = self.reward(state, self.goal)
        self_collision, ground_collision = self._collisions()
        info = dict(success=float(self.goal.success), reward_terms=terms, cube_to_goal=state.to(self.goal.target),
                    grasped=state.grasped, lifted=state.lifted, self_collision=self_collision,
                    ground_collision=ground_collision)
        return self._get_obs(), float(reward), self.reward.terminates and self.goal.success, False, info


gym.register(id="SO101Pick-v0", entry_point=SO101PickEnv, max_episode_steps=200)
