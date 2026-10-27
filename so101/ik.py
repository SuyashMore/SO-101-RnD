import mujoco
import numpy as np

# wrist_roll barely moves the tip and the gripper not at all, so position IK uses the other four
IK_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]


class PositionIK:
    """Damped least-squares IK that puts the site `site` at a 3D target position.

    Solves on its own MjData (kinematics only, no physics), so the result is a set of joint angles
    to send to the position actuators, not a state to write into the simulation. Each solve starts
    from the previous answer, so the arm moves smoothly when the target is dragged.
    Targets out of reach are fine: the damping makes it stop at the closest point it can get to.
    """

    def __init__(self, model, site="gripperframe", joints=IK_JOINTS, damping=0.05, max_step=0.2):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = model.site(site).id
        ids = [model.joint(j).id for j in joints]
        self.qpos_ids = model.jnt_qposadr[ids]
        self.dof_ids = model.jnt_dofadr[ids]
        self.low, self.high = model.jnt_range[ids].T
        self.damping = damping
        self.max_step = max_step  # rad per joint per iteration, keeps big jumps from overshooting
        self._jac = np.zeros((3, model.nv))

    def site_pos(self, q):
        self.data.qpos[self.qpos_ids] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy()

    def solve(self, target, q_init, iters=20, tol=1e-4, restarts=0, rng=None):
        """Return (joint angles for IK_JOINTS, remaining distance to target in m).

        Joint limits can trap the solver short of a reachable target; `restarts` > 0 then retries from
        random configurations and keeps the best. Restarts can land in a different arm pose (e.g.
        elbow up vs down), so the result may jump away from `q_init`.
        """
        q, dist = self._descend(target, q_init, iters, tol)
        rng = rng or np.random.default_rng()
        for _ in range(restarts):
            if dist < tol:
                break
            q2, dist2 = self._descend(target, rng.uniform(self.low, self.high), iters, tol)
            if dist2 < dist:
                q, dist = q2, dist2
        return q, dist

    def _descend(self, target, q_init, iters, tol):
        q = np.array(q_init, dtype=float)
        for _ in range(iters):
            err = target - self.site_pos(q)
            if np.linalg.norm(err) < tol:
                break
            mujoco.mj_comPos(self.model, self.data)  # mj_jacSite needs the com-based quantities
            mujoco.mj_jacSite(self.model, self.data, self._jac, None, self.site)
            J = self._jac[:, self.dof_ids]
            dq = J.T @ np.linalg.solve(J @ J.T + self.damping**2 * np.eye(3), err)
            q = np.clip(q + np.clip(dq, -self.max_step, self.max_step), self.low, self.high)
        return q, np.linalg.norm(target - self.site_pos(q))
