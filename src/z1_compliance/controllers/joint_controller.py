"""Basic joint-space posture controller and differential IK solver for Unitree Z1."""

from __future__ import annotations

import mujoco
import numpy as np

from z1_compliance.sim.z1_sim import Z1PushSim


class JointHoldController:
    """Simple joint-space posture hold / smooth interpolation controller."""

    def __init__(self, target_qpos: np.ndarray) -> None:
        self.target_qpos = np.asarray(target_qpos, dtype=np.float64).copy()

    def set_target(self, target_qpos: np.ndarray) -> None:
        self.target_qpos = np.asarray(target_qpos, dtype=np.float64).copy()

    def compute(self, current_qpos: np.ndarray, max_step: float = 0.05) -> np.ndarray:
        delta = np.clip(self.target_qpos - current_qpos, -max_step, max_step)
        return current_qpos + delta


class DifferentialIKController:
    """Damped Least-Squares (DLS) Cartesian IK keeping the pusher vertical downward.

    For planar pushing, the desired end-effector orientation keeps the pusher shaft
    pointing straight down (-Z in world frame, i.e., ee_tip local +X = world -Z).
    """

    def __init__(
        self,
        sim: Z1PushSim,
        damping: float = 0.05,
        pos_weight: float = 1.0,
        ori_weight: float = 0.35,
        nullspace_weight: float = 0.05,
        max_dq_step: float = 0.12,
    ) -> None:
        self.sim = sim
        self.damping = float(damping)
        self.pos_weight = float(pos_weight)
        self.ori_weight = float(ori_weight)
        self.nullspace_weight = float(nullspace_weight)
        self.max_dq_step = float(max_dq_step)
        self.q_nominal = np.asarray(
            sim.config.scene.arm_home_qpos, dtype=np.float64
        ).copy()

    def solve_step(
        self,
        target_pos: np.ndarray,
        current_qpos: np.ndarray | None = None,
        n_iters: int = 4,
    ) -> np.ndarray:
        """Compute joint targets q_cmd that move ee_tip to target_pos with vertical pusher."""
        model = self.sim.model
        # Use a scratch MjData so IK iterations never disturb live physics state
        if not hasattr(self, "_ik_data"):
            self._ik_data = mujoco.MjData(model)

        q = (
            self.sim.data.qpos[self.sim.arm_qpos_adr].copy()
            if current_qpos is None
            else np.asarray(current_qpos, dtype=np.float64).copy()
        )
        target_pos = np.asarray(target_pos, dtype=np.float64)
        desired_x_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        jacp = np.zeros((3, model.nv), dtype=np.float64)
        jacr = np.zeros((3, model.nv), dtype=np.float64)
        arm_dofs = self.sim.arm_dof_adr
        arm_qadr = self.sim.arm_qpos_adr
        limits = self.sim.joint_limits

        for _ in range(n_iters):
            self._ik_data.qpos[:] = self.sim.data.qpos[:]
            self._ik_data.qpos[arm_qadr] = q
            mujoco.mj_kinematics(model, self._ik_data)
            mujoco.mj_comPos(model, self._ik_data)

            ee_pos = self._ik_data.site_xpos[self.sim.ee_site_id]
            ee_mat = self._ik_data.site_xmat[self.sim.ee_site_id].reshape(3, 3)

            pos_err = target_pos - ee_pos
            # Align local +X axis (column 0 of ee_mat) with world -Z
            cur_x_axis = ee_mat[:, 0]
            ori_err = np.cross(cur_x_axis, desired_x_axis)

            mujoco.mj_jacSite(model, self._ik_data, jacp, jacr, self.sim.ee_site_id)
            Jp = jacp[:, arm_dofs]
            Jr = jacr[:, arm_dofs]

            J = np.vstack([self.pos_weight * Jp, self.ori_weight * Jr])
            err = np.concatenate([self.pos_weight * pos_err, self.ori_weight * ori_err])

            # Damped Least-Squares: dq = J^T (J J^T + lambda^2 I)^-1 err
            jjt = J @ J.T + (self.damping ** 2) * np.eye(6)
            j_pinv = J.T @ np.linalg.solve(jjt, np.eye(6))
            dq_task = j_pinv @ err

            # Nullspace posture regularization
            null_proj = np.eye(6) - j_pinv @ J
            dq_null = self.nullspace_weight * (null_proj @ (self.q_nominal - q))

            dq = np.clip(dq_task + dq_null, -self.max_dq_step, self.max_dq_step)
            q = np.clip(q + dq, limits[:, 0], limits[:, 1])

        return q
