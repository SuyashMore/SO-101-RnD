import gymnasium as gym
import numpy as np
from gymnasium import spaces

from so101.ik import PositionIK
from so101.reach import ARM_JOINTS

# reachable tip positions span about x -0.34..0.48, y +-0.43, z 0.03..0.53 m; the box's corners are out of reach
WORKSPACE_LOW = (-0.35, -0.45, 0.0)
WORKSPACE_HIGH = (0.48, 0.45, 0.55)
REACH_TOL = 0.01  # m; info["reachable"] needs the solver's pose this close to the requested position
TURN_TOL = 0.05  # rad; ... and, with orientation, its pitch and roll this close


def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class TipActionWrapper(gym.ActionWrapper, gym.utils.RecordConstructorArgs):
    """Act with a gripper tip target instead of joint targets; a TipSolver turns it into joint targets.

    Action, in this order (values in [-1, 1] unless noted):
    - x, y, z. With mode "absolute", a position in the box `low`..`high` (m, world frame). With "delta",
      a move of up to `max_move` m, kept inside the box.
    - pitch, roll, only with an orientation solver (e.g. PoseIK). "absolute": an angle in `pitch_range` /
      `roll_range` (rad). "delta": a turn of up to `max_turn` rad, kept inside those ranges.
    - gripper, only if the env has `control_gripper`: how far it's open, in [0, 1] (0 closed, 1 fully
      open). Absolute in both modes.
    Deltas move from the pose the previous joint targets give (the solver's answer, not the lagging
    arm), so pushing past the edge of the reach doesn't wind up a target that the arm then has to come
    back from. Out-of-reach targets are fine: the solver stops at the closest pose it can get to.

    Obs: the env's, then the pose the last joint targets give (what "delta" moves from; at reset, the
    arm's pose), 3 or 5 values.

    `solver` makes the TipSolver from the env's model: PositionIK (default; drives the 4 joints other
    than wrist_roll), PoseIK, a functools.partial of either with other settings, or your own. It's a
    factory rather than a solver so each env (including copies made from its spec) gets its own. Arm
    joints the solver doesn't drive are held: wrist_roll at `wrist_roll` rad, any other at 0.

    Adds to info: "ik_error", the distance (m) from the requested position to the solver's pose;
    with orientation, "pitch_error" and "roll_error" (rad); and "reachable", whether those are within
    `reach_tol` / `turn_tol`. PoseIK misses ~0.2% of reachable poses (PositionIK ~none; see
    PositionIK.follow), so reachable=False occasionally means it gave up.

    Wraps an env with SO101ReachEnv's action convention: one value in [-1, 1] per ARM_JOINTS (+ gripper),
    mapped onto that actuator's ctrlrange.
    """

    def __init__(self, env, solver=PositionIK, mode="absolute", low=WORKSPACE_LOW, high=WORKSPACE_HIGH, max_move=0.02,
                 pitch_range=(-np.pi / 2, np.pi / 2), roll_range=(-np.pi / 2, np.pi / 2), max_turn=0.1,
                 wrist_roll=0.0, reach_tol=REACH_TOL, turn_tol=TURN_TOL):
        gym.utils.RecordConstructorArgs.__init__(
            self, solver=solver, mode=mode, low=low, high=high, max_move=max_move, pitch_range=pitch_range,
            roll_range=roll_range, max_turn=max_turn, wrist_roll=wrist_roll, reach_tol=reach_tol, turn_tol=turn_tol)
        super().__init__(env)
        if mode not in ("absolute", "delta"):
            raise ValueError(f"mode must be 'absolute' or 'delta', not {mode!r}")
        model = env.unwrapped.model
        self.solver = solver(model)
        self.mode = mode
        self.orientation = self.solver.orientation
        self.gripper = env.action_space.shape[0] == len(ARM_JOINTS) + 1
        n_pose = 5 if self.orientation else 3
        self._pose_low = np.r_[low, pitch_range[0], roll_range[0]][:n_pose]
        self._pose_high = np.r_[high, pitch_range[1], roll_range[1]][:n_pose]
        self._step_size = np.r_[[max_move] * 3, max_turn, max_turn][:n_pose]
        self.reach_tol, self.turn_tol = reach_tol, turn_tol
        self.action_space = spaces.Box(np.r_[-np.ones(n_pose), np.zeros(int(self.gripper))].astype(np.float32),
                                       np.ones(n_pose + int(self.gripper), dtype=np.float32))
        n_obs = env.observation_space.shape[0] + n_pose
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(n_obs,), dtype=np.float64)

        ctrl_low, ctrl_high = model.actuator_ctrlrange[[model.actuator(j).id for j in ARM_JOINTS]].T
        self._ctrl_mid, self._ctrl_half = (ctrl_high + ctrl_low) / 2, (ctrl_high - ctrl_low) / 2
        self._solver_cols = [ARM_JOINTS.index(j) for j in self.solver.joints]
        self._solver_qpos = model.jnt_qposadr[[model.joint(j).id for j in self.solver.joints]]
        self._q = np.zeros(len(ARM_JOINTS))  # joint targets in rad; the solver overwrites its joints each step
        self._q[ARM_JOINTS.index("wrist_roll")] = wrist_roll
        self.pose = None  # tip pose the last joint targets give; "delta" moves from here
        self._target = None

    def target(self, action):
        """Tip pose that `action` asks for (in "delta" mode, from the current `pose`)."""
        a = np.clip(action[: len(self._pose_low)], -1.0, 1.0)
        if self.mode == "absolute":
            return self._pose_low + (a + 1) / 2 * (self._pose_high - self._pose_low)
        return np.clip(self.pose + a * self._step_size, self._pose_low, self._pose_high)

    def to_action(self, pos, pitch=None, roll=None, gripper=1.0):
        """Inverse of `target`: the action that asks for tip position `pos` (m) and, with orientation,
        `pitch` / `roll` (rad; None keeps the current one), with the gripper `gripper` open (ignored if
        the env doesn't control it). In "delta" mode that's the step toward them, at most one step's
        worth, so the tip goes in a straight line: it stalls where that line leaves the reach (e.g. over
        the base on the way to a target behind it), which absolute mode jumps across. For scripted
        targets; call after `reset`."""
        goal = self.pose.copy()
        goal[:3] = pos
        if self.orientation:
            goal[3:] = [self.pose[3] if pitch is None else pitch, self.pose[4] if roll is None else roll]
        if self.mode == "absolute":
            a = 2 * (goal - self._pose_low) / (self._pose_high - self._pose_low) - 1
        else:
            move = goal - self.pose
            move[3:] = _wrap(move[3:])
            a = np.clip(move / self._step_size, -1.0, 1.0)
        return np.r_[a, [gripper][: self.gripper]].astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.pose = self.solver.reset(self.env.unwrapped.data.qpos[self._solver_qpos])
        return np.concatenate([obs, self.pose]), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(self.action(action))
        obs = np.concatenate([obs, self.pose])
        info["ik_error"] = np.linalg.norm(self._target[:3] - self.pose[:3])
        info["reachable"] = info["ik_error"] < self.reach_tol
        if self.orientation:
            info["pitch_error"], info["roll_error"] = np.abs(_wrap(self._target[3:] - self.pose[3:]))
            info["reachable"] &= max(info["pitch_error"], info["roll_error"]) < self.turn_tol
        return obs, reward, terminated, truncated, info

    def action(self, action):
        self._target = self.target(action)
        q_now = self.env.unwrapped.data.qpos[self._solver_qpos]
        q, self.pose = self.solver.follow(self._target, q_now, rng=self.np_random)
        self._q[self._solver_cols] = q
        arm = (self._q - self._ctrl_mid) / self._ctrl_half
        if self.gripper:  # open fraction [0, 1] -> [-1, 1] over the gripper's ctrlrange (low end closed)
            arm = np.append(arm, 2 * np.clip(action[-1], 0.0, 1.0) - 1)
        return arm.astype(np.float32)


class ActionRatePenalty(gym.Wrapper, gym.utils.RecordConstructorArgs):
    """Penalise jitter: reward -= `weight` * |action - previous action|^2, in the wrapped env's action
    space, so put it outermost (on joint targets, tip poses, or whatever the policy outputs). Appends
    the previous action to the obs, since the reward now depends on it (zeros at reset, and the first
    step isn't penalised). Adds info["action_rate"]."""

    def __init__(self, env, weight=0.01):
        gym.utils.RecordConstructorArgs.__init__(self, weight=weight)
        super().__init__(env)
        self.weight = weight
        act = env.action_space
        self.observation_space = spaces.Box(np.r_[env.observation_space.low, act.low],
                                            np.r_[env.observation_space.high, act.high], dtype=np.float64)
        self._prev = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev = None
        return np.concatenate([obs, np.zeros(self.action_space.shape)]), info

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["action_rate"] = 0.0 if self._prev is None else float(np.sum(np.square(action - self._prev)))
        self._prev = action
        return np.concatenate([obs, action]), reward - self.weight * info["action_rate"], terminated, truncated, info
