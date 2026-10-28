"""so101.rl's tasks as functional MJX envs: reset and step are pure JAX functions, so a batch of envs is
one jax.vmap and a rollout one jax.lax.scan, on whatever device JAX has (GPU if there is one, else CPU).

A task's env is the env plus TipActionWrapper (delta mode) of so101.rl.make_env, as one: same action,
obs layout, reward and info. It's built from the CPU env and wrapper for the task, and takes every setting
from them (the goal and reward instances, cube area, frame skip, step sizes, IK solver), so the two can't
drift apart. What differs is the physics' collision geometry (see so101.mjx.model) and float32.

    env = Env("carry.staged")
    state, obs = jax.jit(env.reset)(jax.random.PRNGKey(0))
    state, obs, reward, terminated, truncated, info = jax.jit(env.step)(state, action)
"""

from typing import NamedTuple

import gymnasium as gym
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco import mjx

from so101.env import ARM_JOINTS
from so101.goals import CUBE_HALF
from so101.mjx.goals import CubeState, GoalState, twins
from so101.mjx.ik import IKState, TipIK
from so101.mjx.model import check_model, load_model
from so101.pick import GRASP_POINT, _SNAPSHOT
from so101.rl import TASKS
from so101.wrappers import TipActionWrapper


class EnvState(NamedTuple):
    data: mjx.Data
    ik: IKState
    pose: jax.Array  # tip pose the last joint targets give (what delta actions move from)
    ctrl_from: jax.Array  # joint targets the next step ramps from
    goal: GoalState  # the reach task keeps its target here too
    t: jax.Array  # steps so far this episode


class Env:
    """`task` (a so101.rl.TASKS key) as pure functions; see the module docstring.

    `physics` is a so101.mjx.model.PHYSICS preset: "match" (the CPU sim's) or "fast" (for training).

    reset(rng, start_prob=0) -> (state, obs). With start states (`start_states`: (qpos, qvel, target)
    arrays, one row each, e.g. from `start_states_from`), a reset starts from a random one with
    probability `start_prob`, as SO101PickEnv does.
    step(state, action) -> (state, obs, reward, terminated, truncated, info). Truncated at the task's
    time limit; info has success, self_collision, ground_collision, ik_error, and for the cube tasks
    grasped, lifted, cube_to_goal and reward_terms.
    """

    def __init__(self, task, start_states=None, physics="match"):
        t = TASKS[task]
        self.task = task
        cpu = gym.make(t.env_id, **t.env_kwargs)
        self.max_steps = cpu.spec.max_episode_steps
        wrapper = TipActionWrapper(cpu, solver=t.solver, mode="delta", max_move=t.max_move, max_turn=t.max_turn)
        self.cpu = env = cpu.unwrapped
        self.pick = hasattr(env, "goal")
        m = env.model

        self.physics = physics
        self.mj_model = load_model(physics=physics)
        self.mx = mjx.put_model(self.mj_model)
        self._check = mjx.put_model(check_model())
        self._data0 = mjx.make_data(self.mx)
        self._check0 = mjx.make_data(self._check)
        self.ik = TipIK(wrapper.solver)

        # action -> joint targets (TipActionWrapper.action, then SO101Env._act)
        self.n_pose = len(wrapper._pose_low)
        self.gripper = wrapper.gripper
        self.action_size = self.n_pose + int(self.gripper)
        self.action_low, self.action_high = (np.asarray(b, dtype=np.float32) for b in (wrapper.action_space.low,
                                                                                         wrapper.action_space.high))
        self.pose_low, self.pose_high = jp.array(wrapper._pose_low), jp.array(wrapper._pose_high)
        self.step_size = jp.array(wrapper._step_size)
        self.q_hold = jp.array(wrapper._q)
        self.solver_cols = jp.array(wrapper._solver_cols)
        self.solver_qpos = jp.array(wrapper._solver_qpos)
        self.arm_mid, self.arm_half = jp.array(wrapper._ctrl_mid), jp.array(wrapper._ctrl_half)
        self.ctrl_mid, self.ctrl_half = jp.array(env._ctrl_mid), jp.array(env._ctrl_half)
        self.n_act = env._n_act
        self.ctrl_qpos = jp.array(env._ctrl_qpos)
        # physics steps per control step: the CPU env's control rate at this model's timestep
        self.frame_skip = round(env.frame_skip * m.opt.timestep / self.mj_model.opt.timestep)
        self.ramp = jp.linspace(0, 1, self.frame_skip + 1)[1:, None] if env.ramp_ctrl else jp.ones((self.frame_skip, 1))

        self.init_qpos = jp.array(env.init_qpos)
        self.qpos_ids, self.qvel_ids = jp.array(env._qpos_ids), jp.array(env._qvel_ids)
        self.tip = env._tip
        self.floor = env._floor
        self.geom_is_arm = jp.array(env._geom_is_arm)
        if self.pick:
            self.goal_obj, self.reward_obj = env.goal, env.reward
            self._goal_reset, self._goal_update, self._reward = twins(env.goal, env.reward)
            self.terminates = env.reward.terminates
            self.cube_dist, self.cube_angle = env.cube_dist, env.cube_angle
            self.cube_qpos, self.cube_qvel = env._cube_qpos, env._cube_qvel
            self.cube_body, self.cube_geom = env._cube_body, env._cube_geom
            self.fixed_pad, self.moving_pad = env._fixed_pad, env._moving_pad
            self.pad_half = float(m.geom_size[env._fixed_pad, 2] + m.geom_size[env._moving_pad, 2])
            self.arm_qpos, self.arm_qvel = jp.array(env._arm_qpos), jp.array(env._arm_qvel)
            self.start_states = None if start_states is None else tuple(jp.array(a) for a in start_states)
        else:
            self.success_dist, self.success_bonus = env.success_dist, env.success_bonus
            self.control_gripper = env.control_gripper
            self.gripper_qpos = env._gripper_qpos
            self.targets = jp.array(reach_targets(env))
        self.obs_size = wrapper.observation_space.shape[0]
        cpu.close()

    # --- reset

    def _sample_spot(self, rng):
        k1, k2 = jax.random.split(rng)
        r = jp.sqrt(jax.random.uniform(k1, (), minval=self.cube_dist[0] ** 2, maxval=self.cube_dist[1] ** 2))
        angle = jax.random.uniform(k2, (), minval=self.cube_angle[0], maxval=self.cube_angle[1])
        return jp.stack([r * jp.cos(angle), r * jp.sin(angle)])

    def reset(self, rng, start_prob=0.0):
        k_arm, k_spot, k_yaw, k_goal, k_start, k_pick = jax.random.split(rng, 6)
        qpos = self.init_qpos.at[self.qpos_ids].add(jax.random.uniform(k_arm, (len(ARM_JOINTS),), minval=-0.1,
                                                                       maxval=0.1))
        qvel = jp.zeros(self.mx.nv)
        if self.pick:
            xy = self._sample_spot(k_spot)
            yaw = jax.random.uniform(k_yaw, (), minval=-jp.pi, maxval=jp.pi)
            cube = jp.append(xy, CUBE_HALF)
            qpos = qpos.at[self.cube_qpos: self.cube_qpos + 7].set(
                jp.concatenate([cube, jp.stack([jp.cos(yaw / 2), 0.0, 0.0, jp.sin(yaw / 2)])]))
            goal = self._goal_reset(self.goal_obj, k_goal, self._sample_spot, cube)
            if self.start_states is not None:
                s_qpos, s_qvel, s_target = self.start_states
                i = jax.random.randint(k_pick, (), 0, len(s_qpos))
                use = jax.random.uniform(k_start) < start_prob
                qpos, qvel = jp.where(use, s_qpos[i], qpos), jp.where(use, s_qvel[i], qvel)
                goal = goal._replace(target=jp.where(use, s_target[i], goal.target))
        else:
            target = self.targets[jax.random.randint(k_goal, (), 0, len(self.targets))]
            goal = GoalState(target=target, success=jp.array(False), held_for=jp.array(0, jp.int32),
                             phi=jp.array(jp.nan, jp.float32))
        data = self._data0.replace(qpos=qpos, qvel=qvel, mocap_pos=goal.target[None])
        data = mjx.forward(self.mx, data)
        ik, pose = self.ik.reset(qpos[self.solver_qpos])
        state = EnvState(data=data, ik=ik, pose=pose, ctrl_from=qpos[self.ctrl_qpos], goal=goal,
                         t=jp.array(0, jp.int32))
        return state, self._obs(state, self._cube_state(data) if self.pick else None)

    # --- step

    def step(self, state, action):
        a = jp.clip(action[: self.n_pose], -1.0, 1.0)
        target = jp.clip(state.pose + a * self.step_size, self.pose_low, self.pose_high)
        ik, q_sol, pose = self.ik.follow(state.ik, target)
        arm = (self.q_hold.at[self.solver_cols].set(q_sol) - self.arm_mid) / self.arm_half
        if self.gripper:  # open fraction [0, 1] -> [-1, 1] over the gripper's ctrlrange
            arm = jp.append(arm, 2 * jp.clip(action[-1], 0.0, 1.0) - 1)
        ctrl = self.ctrl_mid.at[: self.n_act].add(jp.clip(arm, -1.0, 1.0) * self.ctrl_half[: self.n_act])
        ctrls = state.ctrl_from + self.ramp * (ctrl - state.ctrl_from)
        data, _ = jax.lax.scan(lambda d, c: (mjx.step(self.mx, d.replace(ctrl=c)), None), state.data, ctrls)

        self_collision, ground_collision = self._self_collision(data), self._ground_collision(data)
        t = state.t + 1
        info = dict(self_collision=self_collision, ground_collision=ground_collision,
                    ik_error=jp.linalg.norm(target[:3] - pose[:3]))
        if self.pick:
            s = self._cube_state(data, self_collision, ground_collision)
            goal, progress = self._goal_update(self.goal_obj, state.goal, s)
            goal, reward, terms = self._reward(self.reward_obj, self.goal_obj, goal, progress, s)
            terminated = goal.success & self.terminates
            info.update(success=goal.success, grasped=s.grasped, lifted=s.lifted, cube_to_goal=s.to(goal.target),
                        reward_terms=terms)
        else:
            s, goal = None, state.goal
            dist = jp.linalg.norm(goal.target - data.site_xpos[self.tip])
            success = dist < self.success_dist
            reward = -dist + self.success_bonus * success
            terminated = jp.array(False)
            info.update(success=success, distance=dist)
        state = EnvState(data=data, ik=ik, pose=pose, ctrl_from=ctrl, goal=goal, t=t)
        return state, self._obs(state, s), reward.astype(jp.float32), terminated, t >= self.max_steps, info

    # --- measurements, as SO101Env / SO101PickEnv make them

    def _contacts(self, data):
        c = data._impl.contact
        return c.geom[:, 0], c.geom[:, 1], c.dist < 0

    def _touching(self, data, a, b):
        g1, g2, on = self._contacts(data)
        return jp.any(on & (((g1 == a) & (g2 == b)) | ((g1 == b) & (g2 == a))))

    def _ground_collision(self, data):
        g1, g2, on = self._contacts(data)
        arm1, arm2 = self.geom_is_arm[g1], self.geom_is_arm[g2]
        return jp.any(on & ((arm1 & (g2 == self.floor)) | (arm2 & (g1 == self.floor))))

    def _self_collision(self, data):
        d = mjx.kinematics(self._check, self._check0.replace(qpos=data.qpos))
        d = mjx.collision(self._check, d)
        return jp.any(d._impl.contact.dist < 0)

    def _cube_state(self, data, self_collision=None, ground_collision=None):
        if self_collision is None:
            self_collision, ground_collision = self._self_collision(data), self._ground_collision(data)
        site_mat = data.site_xmat[self.tip]
        z = site_mat[:, 2]
        centres = data.geom_xpos[self.moving_pad] - data.geom_xpos[self.fixed_pad]
        return CubeState(grasp=data.site_xpos[self.tip] + site_mat @ jp.array(GRASP_POINT),
                         cube=data.xpos[self.cube_body], cube_mat=data.xmat[self.cube_body],
                         cube_velocity=data.qvel[self.cube_qvel: self.cube_qvel + 3],
                         fixed_hit=self._touching(data, self.cube_geom, self.fixed_pad),
                         moving_hit=self._touching(data, self.cube_geom, self.moving_pad),
                         cube_on_floor=self._touching(data, self.cube_geom, self.floor),
                         arm_on_floor=ground_collision, pointing_down=-site_mat[2, 0],
                         self_collision=self_collision, jaw_gap=centres @ z - self.pad_half)

    def _obs(self, state, s):
        d = state.data
        if not self.pick:
            tip, target = d.site_xpos[self.tip], state.goal.target
            parts = [d.qpos[self.qpos_ids], d.qvel[self.qvel_ids], tip, target, target - tip]
            if self.control_gripper:
                parts.append(d.qpos[self.gripper_qpos][None])
            return jp.concatenate(parts + [state.pose])
        jaw_axis = d.site_xmat[self.tip][:, 2]
        yaw_err = 4 * (jp.arctan2(s.cube_mat[1, 0], s.cube_mat[0, 0]) - jp.arctan2(jaw_axis[1], jaw_axis[0]))
        target = state.goal.target
        return jp.concatenate([
            d.qpos[self.arm_qpos], d.qvel[self.arm_qvel], s.grasp, s.cube, d.xquat[self.cube_body],
            d.qvel[self.cube_qvel: self.cube_qvel + 3], s.cube - s.grasp, jp.stack([jp.sin(yaw_err), jp.cos(yaw_err)]),
            jp.stack([s.fixed_hit, s.moving_hit]).astype(jp.float32), target, target - s.cube, state.pose])


def reach_targets(env, n=20_000, seed=0):
    """`n` targets from SO101ReachEnv's own sampler (collision-free poses, tip above its min height), for
    the MJX reach task to draw from: the rejection sampling needs mesh collisions that MJX doesn't have."""
    env.np_random = np.random.default_rng(seed)
    return np.array([env._sample_target() for _ in range(n)])


def start_states_from(snapshots, model):
    """so101.pick snapshot()s -> (qpos, qvel, target) arrays for Env's start_states."""
    data = mujoco.MjData(model)
    qpos, qvel, target = [], [], []
    for state, goal_target in snapshots:
        mujoco.mj_setState(model, data, state, _SNAPSHOT)
        qpos.append(data.qpos.copy())
        qvel.append(data.qvel.copy())
        target.append(goal_target)
    return np.array(qpos), np.array(qvel), np.array(target)
