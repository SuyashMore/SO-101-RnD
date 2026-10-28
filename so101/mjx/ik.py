"""so101.ik's tip solvers (PositionIK, PoseIK) in JAX, to run inside a jitted, vmapped env step.

Same damped least-squares steps, warm start, ReachMap retry and settings as the CPU solver they're made
from (which also builds or loads the ReachMap), so a target gives the same joint targets to float32
precision. What can't branch per env runs both ways and picks: the retry from the ReachMap's start is
always computed, and used where the CPU solver would have used it.
"""

from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np

from so101.ik import STUCK_DIST, PoseIK


def _axis_rotation(axis, angle):
    """Rotation matrix of `angle` about unit `axis` (Rodrigues)."""
    k = jp.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return jp.eye(3) + jp.sin(angle) * k + (1 - jp.cos(angle)) * k @ k


class IKState(NamedTuple):
    q: jax.Array  # last answer, for the solved joints (PositionIK's 4; PoseIK's 4, roll is set directly)
    roll: jax.Array  # PoseIK: wrist_roll the last answer was solved with (0 for PositionIK)
    retried_at: jax.Array  # target the ReachMap retry last ran for
    retried: jax.Array  # whether it has run since reset


class TipIK:
    """JAX twin of a so101.ik PositionIK or PoseIK `solver`. Functions are pure: reset(q) -> (state, pose),
    follow(state, target) -> (state, joint targets, pose), with q, targets and poses as for the CPU solver.

    Kinematics are its own: the chain of bodies from the world to the tip site, each placed and turned by
    its hinge as mj_kinematics does, from the solver's model; the Jacobian is jax.jacfwd of that. A few
    dozen fused operations, where MJX's general kinematics (every body, geom and site in the scene, then
    com_pos and jac) cost ~20x more per IK iteration on the CPU."""

    def __init__(self, solver):
        m = solver.model
        self.orientation = solver.orientation
        self.joints = solver.joints
        self.low, self.high = jp.array(solver.low), jp.array(solver.high)
        self.damping, self.max_step = solver.damping, solver.max_step
        self.reach_dims = len(solver.reach_cell)
        r = solver.reach
        self.cell, self.origin = jp.array(r.cell), jp.array(r.origin)
        self.seed_index, self.seeds = jp.array(r.seed_index), jp.array(r.seeds)
        self.n = 4 if self.orientation else 3  # task dims: position (+ weighted pitch)
        solved = list(solver.qpos_ids)
        roll_qpos = int(solver._roll_qpos) if self.orientation else None
        if self.orientation:
            assert isinstance(solver, PoseIK)
            self.pitch_weight = solver.pitch_weight
            self.roll_low, self.roll_high = float(solver.roll_low), float(solver.roll_high)
        # the chain, root first: per body its pos / rotation in the parent, then its hinge if it has one
        # (anchor and axis in the body, qpos0, and where its angle comes from: a solved joint, roll, or qpos0)
        self._chain, b = [], int(m.site_bodyid[solver.site])
        while b:
            jnt = None
            if m.body_jntnum[b]:
                assert m.body_jntnum[b] == 1 and m.jnt_type[m.body_jntadr[b]] == 3, "hinge chains only"
                j = int(m.body_jntadr[b])
                a = int(m.jnt_qposadr[j])
                src = solved.index(a) if a in solved else ("roll" if a == roll_qpos else None)
                jnt = (j, m.jnt_pos[j].copy(), m.jnt_axis[j].copy(), float(m.qpos0[a]), src)
            mat = np.zeros(9)
            mujoco.mju_quat2Mat(mat, m.body_quat[b])
            self._chain.insert(0, (m.body_pos[b].copy(), mat.reshape(3, 3), jnt))
            b = int(m.body_parentid[b])
        self._site_pos = m.site_pos[solver.site].copy()
        self._roll_jnt = int(solver._roll_axis) if self.orientation else None
        self._lift_jnt = int(solver._lift_axis) if self.orientation else None

    def _fk(self, q, roll):
        """(tip site position, joint axes in the world by joint id) at solved joints `q` and `roll`."""
        pos, rot, axes = jp.zeros(3), jp.eye(3), {}
        for body_pos, body_rot, jnt in self._chain:
            pos, rot = pos + rot @ body_pos, rot @ body_rot
            if jnt is not None:
                j, anchor, axis, qpos0, src = jnt
                angle = q[src] if isinstance(src, int) else roll if src == "roll" else qpos0
                world_anchor, axes[j] = pos + rot @ anchor, rot @ axis
                rot = rot @ _axis_rotation(jp.asarray(axis), angle - qpos0)
                pos = world_anchor - rot @ anchor
        return pos + rot @ self._site_pos, axes

    def _pitch(self, axes):
        px, py, pz = -axes[self._roll_jnt]
        nx, ny = axes[self._lift_jnt][0], axes[self._lift_jnt][1]
        return jp.arctan2(-pz, px * ny - py * nx)

    def _task_value(self, q, roll):
        """What the task drives toward its target: position, then weighted pitch."""
        pos, axes = self._fk(q, roll)
        return jp.append(pos, self.pitch_weight * self._pitch(axes)) if self.orientation else pos

    def _pose(self, q, roll):
        pos, axes = self._fk(q, roll)
        return jp.concatenate([pos, jp.stack([self._pitch(axes), roll])]) if self.orientation else pos

    def _task(self, target, q, roll):
        """Error (target - actual) and its Jacobian over the solved joints, as the CPU solver's _task."""
        value, J = self._task_value(q, roll), jax.jacfwd(self._task_value)(q, roll)
        err = target[:3] - value[:3]
        if self.orientation:
            pitch_err = (target[3] - value[3] / self.pitch_weight + jp.pi) % (2 * jp.pi) - jp.pi
            err = jp.append(err, self.pitch_weight * pitch_err)
        return err, J

    def _descend(self, target, q, roll, iters, tol=1e-4):
        """`iters` DLS steps from `q`; once within `tol` it stops moving (the CPU solver returns there)."""
        eye = self.damping**2 * jp.eye(self.n)

        def body(_, q):
            err, J = self._task(target, q, roll)
            dq = J.T @ jp.linalg.solve(J @ J.T + eye, err)
            stepped = jp.clip(q + jp.clip(dq, -self.max_step, self.max_step), self.low, self.high)
            return jp.where(jp.linalg.norm(err) < tol, q, stepped)

        q = jax.lax.fori_loop(0, iters, body, q)
        return q, jp.linalg.norm(self._task(target, q, roll)[0])

    def _seed(self, point):
        """(ReachMap start for `point`, whether it has one)."""
        i = jp.floor(point / self.cell).astype(jp.int32) - self.origin
        inside = jp.all((i >= 0) & (i < jp.array(self.seed_index.shape)))
        k = self.seed_index[tuple(jp.clip(i, 0, jp.array(self.seed_index.shape) - 1))]
        return self.seeds[jp.maximum(k, 0)], inside & (k >= 0)

    def reset(self, q):
        """Start from the arm's joint angles `q` (for `joints`); -> (state, tip pose there)."""
        roll = jp.clip(q[4], self.roll_low, self.roll_high) if self.orientation else jp.zeros(())
        q4 = jp.asarray(q[: len(self.low)], dtype=self.low.dtype)
        state = IKState(q=q4, roll=roll, retried_at=jp.zeros(5 if self.orientation else 3), retried=jp.array(False))
        return state, self._pose(q4, roll)

    def follow(self, state, target):
        """-> (state, joint targets for `joints`, the tip pose they give), as the CPU solver's follow."""
        roll = jp.clip(target[4], self.roll_low, self.roll_high) if self.orientation else state.roll
        q, err = self._descend(target, state.q, roll, iters=10)
        seed, has_seed = self._seed(target[: self.reach_dims])
        q2, err2 = self._descend(target, seed, roll, iters=20)
        retry = (err > STUCK_DIST) & (~state.retried | (jp.linalg.norm(target - state.retried_at) > STUCK_DIST))
        q = jp.where(retry & has_seed & (err2 < err), q2, q)
        state = IKState(q=q, roll=roll, retried_at=jp.where(retry, target, state.retried_at),
                        retried=state.retried | retry)
        out = jp.append(q, roll) if self.orientation else q
        return state, out, self._pose(q, roll)
