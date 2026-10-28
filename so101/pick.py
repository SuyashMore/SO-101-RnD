import gymnasium as gym
import mujoco
import numpy as np

from so101.env import ARM_JOINTS, SO101Env
from so101.goals import CUBE_HALF, GOALS, CubeState

_SNAPSHOT = mujoco.mjtState.mjSTATE_INTEGRATION  # what snapshot() saves: everything mj_step depends on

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
    without the wrist hitting the shoulder (beyond ~0.17 m). Or, with probability `start_prob`, a reset
    starts from one of `start_states` instead (snapshot()s, e.g. part way through a scripted pick, with the
    cube held), so a policy practises the later stages before it can reach them itself.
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
        self.start_states = []  # snapshot()s that resets start from, with probability start_prob
        self.start_prob = 0.0

    def _grasp_pos(self):
        return self.data.site_xpos[self._tip] + self.data.site_xmat[self._tip].reshape(3, 3) @ GRASP_POINT

    def _contact_pairs(self):
        return {frozenset((c.geom1, c.geom2)) for c in self.data.contact[: self.data.ncon]}

    def _cube_contacts(self):
        """(fixed_hit, moving_hit, floor_hit) with the cube."""
        fixed_hit = moving_hit = floor_hit = False
        cg, fp, mp, fl = self._cube_geom, self._fixed_pad, self._moving_pad, self._floor
        for c in self.data.contact[: self.data.ncon]:
            g1, g2 = c.geom1, c.geom2
            if g1 == cg:
                if g2 == fp: fixed_hit = True
                elif g2 == mp: moving_hit = True
                elif g2 == fl: floor_hit = True
            elif g2 == cg:
                if g1 == fp: fixed_hit = True
                elif g1 == mp: moving_hit = True
                elif g1 == fl: floor_hit = True
        return fixed_hit, moving_hit, floor_hit

    def _jaw_contacts(self, pairs=None):
        """(fixed jaw, moving jaw) touching the cube: the cube collides with the jaws' pads (see load_model)."""
        if pairs is not None:
            return (frozenset((self._cube_geom, self._fixed_pad)) in pairs,
                    frozenset((self._cube_geom, self._moving_pad)) in pairs)
        fixed_hit, moving_hit, _ = self._cube_contacts()
        return (fixed_hit, moving_hit)

    def _get_obs(self, state=None):
        if state is None:
            state = self._cube_state()
        cube = state.cube
        grasp = state.grasp
        jaw_axis = self.data.site_xmat[self._tip].reshape(3, 3)[:, 2]
        yaw_err = 4 * (_yaw(state.cube_mat) - np.arctan2(jaw_axis[1], jaw_axis[0]))
        return np.concatenate([
            self.data.qpos[self._arm_qpos],
            self.data.qvel[self._arm_qvel],
            grasp,
            cube,
            self.data.xquat[self._cube_body],
            self.data.qvel[self._cube_qvel: self._cube_qvel + 3],
            cube - grasp,
            [np.sin(yaw_err), np.cos(yaw_err)],
            np.array(state.jaw_contacts, dtype=float),
            self.goal.target,
            self.goal.target - cube,
            self.goal.observe(state),
        ])

    def _jaw_gap(self):
        """m between the pads' inner faces, along the jaw closing axis (from the pad centres, so approximate
        once the moving jaw has swung open: ~0.5 cm shut, ~5.5 cm at the scripted pick's opening)."""
        z = self.data.site_xmat[self._tip].reshape(3, 3)[:, 2]
        centres = self.data.geom_xpos[self._moving_pad] - self.data.geom_xpos[self._fixed_pad]
        return float(centres @ z - self.model.geom_size[self._fixed_pad, 2] - self.model.geom_size[self._moving_pad, 2])

    def _cube_state(self, contacts=None, arm_on_floor=None, self_collision=None):
        if contacts is None:
            contacts = self._cube_contacts()
        if arm_on_floor is None or self_collision is None:
            self_collision, arm_on_floor = self._collisions()
        fixed_hit, moving_hit, floor_hit = contacts
        pointing_down = float(-self.data.site_xmat[self._tip][6])
        return CubeState(grasp=self._grasp_pos(), cube=self.data.xpos[self._cube_body].copy(),
                         cube_mat=self.data.xmat[self._cube_body].reshape(3, 3).copy(),
                         cube_velocity=self.data.qvel[self._cube_qvel: self._cube_qvel + 3].copy(),
                         jaw_contacts=(fixed_hit, moving_hit),
                         cube_on_floor=floor_hit,
                         arm_on_floor=arm_on_floor,
                         pointing_down=pointing_down,
                         self_collision=self_collision,
                         jaw_gap=self._jaw_gap())

    def _sample_spot(self):
        """Random (x, y), uniform over the area `cube_dist` m from the base and `cube_angle` rad to the side."""
        r = np.sqrt(self.np_random.uniform(*np.square(self.cube_dist)))
        angle = self.np_random.uniform(*self.cube_angle)
        return r * np.cos(angle), r * np.sin(angle)

    def snapshot(self):
        """The sim state and the goal's target now, for `start_states`."""
        state = np.empty(mujoco.mj_stateSize(self.model, _SNAPSHOT))
        mujoco.mj_getState(self.model, self.data, state, _SNAPSHOT)
        return state, self.goal.target.copy()

    def set_start_prob(self, p):
        self.start_prob = p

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
        if self.start_states and self.np_random.random() < self.start_prob:
            state, target = self.start_states[self.np_random.integers(len(self.start_states))]
            mujoco.mj_setState(self.model, self.data, state, _SNAPSHOT)
            mujoco.mj_forward(self.model, self.data)
            self.goal.target = target.copy()
            self.data.mocap_pos[0] = target
        return self._get_obs()

    def step(self, action):
        self._act(action)
        self_collision, ground_collision = self._collisions()
        state = self._cube_state(arm_on_floor=ground_collision, self_collision=self_collision)
        self.goal.update(state)
        reward, terms = self.reward(state, self.goal)
        info = dict(success=float(self.goal.success), reward_terms=terms, cube_to_goal=state.to(self.goal.target),
                    grasped=state.grasped, lifted=state.lifted, self_collision=self_collision,
                    ground_collision=ground_collision)
        return self._get_obs(state), float(reward), self.reward.terminates and self.goal.success, False, info


gym.register(id="SO101Pick-v0", entry_point=SO101PickEnv, max_episode_steps=200)
