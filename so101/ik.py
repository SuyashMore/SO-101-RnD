import hashlib
import itertools
from pathlib import Path
from typing import Protocol, Sequence

import mujoco
import numpy as np

# wrist_roll barely moves the tip and the gripper not at all, so position IK uses the other four
IK_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]
STUCK_DIST = 0.01  # m; beyond this `follow` retries the warm-started solve from a better start
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "reach_maps"
_reach_maps = {}  # ReachMaps already loaded, shared by solvers on identical models


class ReachMap:
    """Where a solver can get to, as grid cells of size `cell` over pose values, each with a joint
    configuration that puts the pose in it: a start for the solver that's already near a solution.

    Built from random configurations; the cells they land in are grown by one cell all round (taking
    a neighbour's configuration), so it errs toward "reachable". Use it to skip hopeless searches,
    not to promise a target is reachable.
    """

    def __init__(self, cell, origin, seed_index, seeds):
        self.cell, self.origin = cell, origin
        self.seed_index = seed_index  # per cell: row of `seeds`, or -1 out of reach
        self.seeds = seeds

    @classmethod
    def build(cls, points, qs, cell):
        """From poses `points` (n, len(cell)) of joint configurations `qs` (n, joints)."""
        cell = np.asarray(cell, dtype=float)
        idx = np.floor(points / cell).astype(int)
        origin = idx.min(0) - 1  # one empty cell of padding on each side, so np.roll wraps in nothing
        found = np.full(idx.max(0) - origin + 2, -1, dtype=np.int32)
        found[tuple((idx - origin).T)] = np.arange(len(points))
        seed_index = found.copy()
        for shift in itertools.product((-1, 0, 1), repeat=found.ndim):
            shifted = np.roll(found, shift, axis=tuple(range(found.ndim)))
            fill = (seed_index < 0) & (shifted >= 0)
            seed_index[fill] = shifted[fill]
        used = np.unique(seed_index[seed_index >= 0])  # keep only the configurations a cell points to
        renumber = np.zeros(len(points), dtype=np.int32)
        renumber[used] = np.arange(len(used))
        return cls(cell, origin, np.where(seed_index >= 0, renumber[seed_index], -1).astype(np.int32), qs[used])

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            return cls(f["cell"], f["origin"], f["seed_index"], f["seeds"])

    def save(self, path):
        np.savez_compressed(path, cell=self.cell, origin=self.origin, seed_index=self.seed_index, seeds=self.seeds)

    def seed(self, point):
        """Joint configuration to start solving for `point` from, or None if it's out of reach."""
        i = np.floor(np.asarray(point) / self.cell).astype(int) - self.origin
        if np.any(i < 0) or np.any(i >= self.seed_index.shape):
            return None
        k = self.seed_index[tuple(i)]
        return None if k < 0 else self.seeds[k]

    def __contains__(self, point):
        return self.seed(point) is not None


class TipSolver(Protocol):
    """Turns gripper tip targets into joint targets, one call per control step. PositionIK and PoseIK
    are two; anything with these members can replace them in TipActionWrapper (smoother, faster, ...).

    Targets and poses are [x, y, z] (m, world frame), or [x, y, z, pitch, roll] (rad) with `orientation`;
    see PoseIK for what pitch and roll mean.
    """

    joints: Sequence[str]  # joints it returns targets for, in this order; the caller holds the rest
    orientation: bool  # whether targets and poses include pitch and roll

    def reset(self, q):
        """Start from joint angles `q` (for `joints`), the arm's pose at the start of an episode.
        Return the tip pose there."""

    def follow(self, target, q, rng=None):
        """Return (joint targets for `joints`, the tip pose they give). `q` is where the arm's joints are
        now, for solvers that use feedback. The pose differs from `target` when that is out of reach."""


class PositionIK:
    """Damped least-squares IK that puts the site `site` at a 3D target position. Implements TipSolver.

    Solves on its own MjData (kinematics only, no physics), so the result is a set of joint angles
    to send to the position actuators, not a state to write into the simulation. Each solve starts
    from the previous answer, so the arm moves smoothly when the target is dragged.
    Targets out of reach are fine: the damping makes it stop at the closest point it can get to.
    For a moving target, `reset` to the arm's pose and then call `follow` each step.

    `reach` is a ReachMap built from `reach_samples` random configurations the first time, then loaded
    from CACHE_DIR (keyed by the arm's geometry, so a changed model gets a new map).
    """

    orientation = False
    reach_cell = (0.02, 0.02, 0.02)  # ReachMap cell; its length is how many pose values the map covers

    def __init__(self, model, site="gripperframe", joints=IK_JOINTS, damping=0.05, max_step=0.2,
                 reach_samples=200_000, restarts=0):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(site).id
        self.joints = list(joints)
        ids = [model.joint(j).id for j in joints]
        self.qpos_ids = model.jnt_qposadr[ids]
        self.dof_ids = model.jnt_dofadr[ids]
        self.low, self.high = model.jnt_range[ids].T
        self.damping = damping
        self.max_step = max_step  # rad per joint per iteration, keeps big jumps from overshooting
        self._jac = np.zeros((3, model.nv))
        self._err_buf = np.empty(3)
        self._J_buf = np.empty((3, len(ids)))
        self._eye = damping**2 * np.eye(3)
        self.q = np.zeros(len(ids))  # last answer of `follow`
        self._retried_at = None  # target the retries last ran for
        self.restarts = restarts  # random starts tried when the ReachMap's start fails too
        self.reach = self._reach_map(reach_samples) if reach_samples else None

    def _reach_map(self, n):
        """ReachMap from `n` random joint configurations: from memory, CACHE_DIR, or built and saved there."""
        m = self.model
        key = hashlib.sha1(repr((type(self).__name__, self.joints, self.site, n, self.reach_cell)).encode())
        for a in (m.body_pos, m.body_quat, m.jnt_pos, m.jnt_axis, m.jnt_range, m.site_pos, m.site_quat):
            key.update(a.tobytes())
        path = CACHE_DIR / f"{type(self).__name__}-{key.hexdigest()[:16]}.npz"
        if path not in _reach_maps:
            if path.exists():
                _reach_maps[path] = ReachMap.load(path)
            else:
                qs = np.random.default_rng(0).uniform(self.low, self.high, (n, len(self.low)))
                points = np.array([self.pose(q)[: len(self.reach_cell)] for q in qs])
                _reach_maps[path] = ReachMap.build(points, qs, self.reach_cell)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{np.random.randint(1 << 30)}.tmp.npz")  # parallel envs may build at once
                _reach_maps[path].save(tmp)
                tmp.replace(path)
        return _reach_maps[path]

    def reset(self, q):
        """Start `follow` from joint angles `q` (for `joints`), e.g. the arm's current pose; return the
        tip pose there."""
        self.q = np.array(q, dtype=float)
        self._retried_at = None
        return self.pose(self.q)

    def follow(self, target, q=None, rng=None):
        """Return (joint angles, tip pose they give) for a target that moves between calls.

        Solves from the previous answer, not from `q` (the arm's measured joints): the arm lags its
        targets, and starting from where it is would feed that lag back into the answer. If the answer
        ends more than STUCK_DIST away (joint limits can trap it, e.g. when reaching behind the base
        needs the arm folded the other way), it retries from the ReachMap's configuration for the
        target, then from `restarts` random ones; a target the map says is out of reach isn't retried.
        A target is retried once, not on every call, until it moves STUCK_DIST, so an unreachable one
        doesn't cost a search every step. A retry can switch arm pose, so the answer may jump.
        """
        target = np.asarray(target, dtype=float)
        q, err = self.solve(target, self.q, iters=10)
        if err > STUCK_DIST and (self._retried_at is None or np.linalg.norm(target - self._retried_at) > STUCK_DIST):
            self._retried_at = target
            seed = self.reach.seed(target[: len(self.reach_cell)]) if self.reach else self.q
            if seed is not None:
                q2, err2 = self.solve(target, seed, iters=20)
                if err2 < err:
                    q, err = q2, err2
                if err > STUCK_DIST and self.restarts:
                    q, err = self.solve(target, q, iters=20, restarts=self.restarts, rng=rng)
        self.q = q
        return q, self.pose(q)

    def site_pos(self, q):
        self.data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy()

    def pose(self, q):
        """Tip pose at joint angles `q`."""
        return self.site_pos(q)

    def solve(self, target, q_init, iters=20, tol=1e-4, restarts=0, rng=None):
        """Return (joint angles, remaining error to target in m).

        Joint limits can trap the solver short of a reachable target; `restarts` > 0 then retries from
        random configurations and keeps the best. Restarts can land in a different arm pose (e.g.
        elbow up vs down), so the result may jump away from `q_init`.
        """
        q, err = self._descend(target, q_init, iters, tol)
        rng = rng or np.random.default_rng()
        for _ in range(restarts):
            if err < tol:
                break
            q2, err2 = self._descend(target, rng.uniform(self.low, self.high), iters, tol)
            if err2 < err:
                q, err = q2, err2
        return q, err

    def _task(self, target, q):
        """Error (target - actual) at joint angles `q`, and its Jacobian over the solved joints."""
        self._err_buf[:] = target - self.site_pos(q)
        mujoco.mj_comPos(self.model, self.data)  # mj_jacSite needs the com-based quantities
        mujoco.mj_jacSite(self.model, self.data, self._jac, None, self.site)
        self._J_buf[:, :] = self._jac[:, self.dof_ids]
        return self._err_buf, self._J_buf

    def _descend(self, target, q_init, iters, tol):
        q = np.array(q_init, dtype=float)
        eye = self._eye
        for _ in range(iters):
            err, J = self._task(target, q)
            err_norm = float(np.linalg.norm(err))
            if err_norm < tol:
                return q, err_norm
            dq = J.T @ np.linalg.solve(J @ J.T + eye, err)
            q = np.clip(q + np.clip(dq, -self.max_step, self.max_step), self.low, self.high)
        err, _ = self._task(target, q)
        return q, float(np.linalg.norm(err))


class PoseIK(PositionIK):
    """PositionIK that also sets the gripper's pitch and roll: targets are [x, y, z, pitch, roll].

    The arm has 5 joints, so where the tip goes fixes the gripper's heading; pitch and roll are what's
    left. pitch is the angle of the gripper's pointing axis (wrist_roll's axis, toward the tip) below
    horizontal, in the arm's vertical plane: 0 points straight out, pi/2 down, -pi/2 up. roll is the
    wrist_roll angle, which spins the gripper about that axis without changing pitch, so it's set
    directly (clipped to the joint range) and the other 4 joints solve position + pitch. Pitch error
    counts as `pitch_weight` m per rad, which sets the trade-off when both can't be met; the default
    makes STUCK_DIST also mean 0.05 rad of pitch, so `follow` retries when pitch is that far off.
    """

    orientation = True
    reach_cell = (0.02, 0.02, 0.02, 0.2)  # x, y, z, pitch; roll is set directly so it's always reachable

    def __init__(self, model, site="gripperframe", pitch_weight=0.2, **kwargs):
        self.pitch_weight = pitch_weight
        roll = model.joint("wrist_roll").id
        self._roll_axis = roll  # data.xaxis row
        self._roll_qpos = model.jnt_qposadr[roll]
        self.roll_low, self.roll_high = model.jnt_range[roll]
        self._lift_axis = model.joint("shoulder_lift").id  # normal of the arm's vertical plane
        self._jacr = np.zeros((3, model.nv))
        super().__init__(model, site, IK_JOINTS, **kwargs)  # last: it builds the ReachMap, which uses pose()
        self.joints = IK_JOINTS + ["wrist_roll"]
        self._err_buf = np.empty(4)
        self._J_buf = np.empty((4, len(self.dof_ids)))
        self._eye = self.damping**2 * np.eye(4)

    def reset(self, q):
        self.data.qpos[self._roll_qpos] = np.clip(q[4], self.roll_low, self.roll_high)
        return super().reset(q[:4])

    def follow(self, target, q=None, rng=None):
        self.data.qpos[self._roll_qpos] = np.clip(target[4], self.roll_low, self.roll_high)
        q, pose = super().follow(target, rng=rng)
        return np.append(q, pose[4]), pose

    def pose(self, q):
        pose = np.empty(5)
        pose[:3] = self.site_pos(q)
        pose[3], pose[4] = self._pitch(), self.data.qpos[self._roll_qpos]
        return pose

    def _pitch(self):
        """Gripper pitch in self.data's current kinematics."""
        px, py, pz = -self.data.xaxis[self._roll_axis]  # wrist_roll's axis points from the tip back to the wrist
        nx, ny, _ = self.data.xaxis[self._lift_axis]  # plane normal; forward along the arm is n x z = (ny, -nx, 0)
        return np.arctan2(-pz, px * ny - py * nx)

    def _task(self, target, q):
        pos = self.site_pos(q)
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_jacSite(self.model, self.data, self._jac, self._jacr, self.site)
        pitch_err = (target[3] - self._pitch() + np.pi) % (2 * np.pi) - np.pi
        # pitch turns at the gripper's angular velocity about the plane normal
        pitch_jac = self.data.xaxis[self._lift_axis] @ self._jacr[:, self.dof_ids]
        self._err_buf[:3] = target[:3] - pos
        self._err_buf[3] = self.pitch_weight * pitch_err
        self._J_buf[:3, :] = self._jac[:, self.dof_ids]
        self._J_buf[3, :] = self.pitch_weight * pitch_jac
        return self._err_buf, self._J_buf
