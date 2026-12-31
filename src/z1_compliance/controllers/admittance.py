"""Cartesian Planar Admittance Controller (push-frame anisotropic M-B-K dynamics)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AdmittanceParams:
    """Admittance parameters expressed in the task (push) frame.

    Parallel axis (par): aligned with desired push direction.
    Perpendicular axis (perp): lateral axis orthogonal to push direction in XY plane.
    """

    m_par: float = 1.5      # virtual mass along push direction (kg)
    b_par: float = 25.0     # virtual damping along push direction (Ns/m)
    k_par: float = 120.0    # virtual stiffness along push direction (N/m)
    m_perp: float = 1.5     # virtual mass lateral (kg)
    b_perp: float = 30.0    # virtual damping lateral (Ns/m)
    k_perp: float = 180.0   # virtual stiffness lateral (N/m)


class PlanarAdmittanceController:
    """2D Cartesian Admittance Controller with online parameter adaptation.

    Dynamics in world XY frame with push-frame rotated (M, B, K):
        M_w * x_e_ddot + B_w * x_e_dot + K_w * x_e = F_ext_xy - F_des_xy
    where x_cmd_xy = x_des_xy + x_e.

    Note on sign convention:
    F_ext_xy is the external contact force acting ON the pusher tool (opposite to
    the pushing motion when pushing against a block). Thus F_ext_xy pushes x_e
    backward (yielding compliantly to contact resistance).
    """

    def __init__(
        self,
        params: AdmittanceParams | None = None,
        max_offset: float = 0.08,
        max_vel: float = 0.5,
    ) -> None:
        self.params = params or AdmittanceParams()
        self.max_offset = float(max_offset)
        self.max_vel = float(max_vel)

        self.x_e = np.zeros(2, dtype=np.float64)
        self.dx_e = np.zeros(2, dtype=np.float64)

    def reset(self) -> None:
        self.x_e[:] = 0.0
        self.dx_e[:] = 0.0

    def set_params(self, params: AdmittanceParams) -> None:
        self.params = params

    def step(
        self,
        x_des_xy: np.ndarray,
        f_ext_xy: np.ndarray,
        push_dir_xy: np.ndarray,
        dt: float,
        f_des_xy: np.ndarray | None = None,
        substeps: int = 5,
    ) -> np.ndarray:
        """Integrate admittance ODE and return compliant reference XY position."""
        norm = float(np.linalg.norm(push_dir_xy))
        if norm > 1e-6:
            u_par = push_dir_xy / norm
        else:
            u_par = np.array([1.0, 0.0], dtype=np.float64)
        u_perp = np.array([-u_par[1], u_par[0]], dtype=np.float64)
        R = np.column_stack([u_par, u_perp])  # task-frame -> world-frame

        f_net_world = np.asarray(f_ext_xy, dtype=np.float64)
        if f_des_xy is not None:
            f_net_world = f_net_world - np.asarray(f_des_xy, dtype=np.float64)

        # Transform state & force into push frame for diagonal M, B, K integration
        xe_task = R.T @ self.x_e
        dxe_task = R.T @ self.dx_e
        f_task = R.T @ f_net_world

        m = np.array([max(self.params.m_par, 0.2), max(self.params.m_perp, 0.2)])
        b = np.array([max(self.params.b_par, 1.0), max(self.params.b_perp, 1.0)])
        k = np.array([max(self.params.k_par, 5.0), max(self.params.k_perp, 5.0)])

        h = float(dt) / max(int(substeps), 1)
        for _ in range(max(int(substeps), 1)):
            ddxe = (f_task - b * dxe_task - k * xe_task) / m
            dxe_task = np.clip(dxe_task + h * ddxe, -self.max_vel, self.max_vel)
            xe_task = np.clip(xe_task + h * dxe_task, -self.max_offset, self.max_offset)

        # Rotate back to world XY
        self.x_e = R @ xe_task
        self.dx_e = R @ dxe_task
        return np.asarray(x_des_xy, dtype=np.float64) + self.x_e
