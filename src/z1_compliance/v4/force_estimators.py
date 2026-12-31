"""V4 Interaction Force Estimators: Oracle, Dynamics Residual, and De Luca GMO.

All low-pass filters are parameterized by physical cutoff frequency `fc_hz`
and timestep `dt` — zero hardcoded dt constants.
"""

from __future__ import annotations

from dataclasses import dataclass
import mujoco as mj
import numpy as np


def lpf_alpha(dt: float, fc_hz: float) -> float:
    """First-order RC low-pass filter alpha = (2*pi*fc*dt) / (1 + 2*pi*fc*dt)."""
    if fc_hz <= 0.0:
        return 1.0
    omega_dt = 2.0 * np.pi * float(fc_hz) * float(dt)
    return float(np.clip(omega_dt / (1.0 + omega_dt), 1e-5, 1.0))


@dataclass
class ForceEstimate:
    """Standardized 3D external force estimate acting ON the tool/end-effector (world frame)."""

    raw_xyz: np.ndarray       # Unfiltered estimate (or raw truth for Oracle) in N
    filtered_xyz: np.ndarray  # Low-pass filtered at fc_hz in N
    tau_ext: np.ndarray       # Estimated joint external torque (6,) in Nm (zeros for Oracle)


class OracleForceEstimator:
    """Ground-truth contact + applied external wrench reader (for ablation/eval)."""

    def __init__(self, fc_hz: float = 20.0) -> None:
        self.fc_hz = float(fc_hz)
        self.filtered = np.zeros(3, dtype=np.float64)
        self.raw = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.filtered[:] = 0.0
        self.raw[:] = 0.0

    def update(self, raw_force_xyz: np.ndarray, dt: float) -> ForceEstimate:
        self.raw = np.asarray(raw_force_xyz, dtype=np.float64).copy()
        a = lpf_alpha(dt, self.fc_hz)
        self.filtered += a * (self.raw - self.filtered)
        return ForceEstimate(
            raw_xyz=self.raw.copy(),
            filtered_xyz=self.filtered.copy(),
            tau_ext=np.zeros(6, dtype=np.float64),
        )


class DynamicsResidualEstimator:
    """Legacy V3 velocity-difference dynamics residual estimator (for fair ablation).

    Fixes the hardcoded alpha=0.022 by computing alpha(dt, fc_hz).
    Supports both legacy 2D Jacobian (use_3d_jac=False) and improved 3D Jacobian.
    """

    def __init__(
        self,
        model: mj.MjModel,
        ee_site_id: int,
        fc_hz: float = 20.0,
        damping: float = 0.04,
        use_3d_jac: bool = False,
        tool_mass: float = 0.12,
    ) -> None:
        self.model = model
        self.ee_site_id = int(ee_site_id)
        self.fc_hz = float(fc_hz)
        self.damping = float(damping)
        self.use_3d_jac = bool(use_3d_jac)
        self.tool_mass = float(tool_mass)

        self.prev_qvel = np.zeros(7, dtype=np.float64)
        self.filtered = np.zeros(3, dtype=np.float64)
        self.raw = np.zeros(3, dtype=np.float64)
        self.tau_ext = np.zeros(6, dtype=np.float64)
        self._ma = np.zeros(model.nv, dtype=np.float64)
        self._acc = np.zeros(model.nv, dtype=np.float64)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)

    def reset(self, data: mj.MjData) -> None:
        self.prev_qvel[:] = data.qvel[:7]
        self.filtered[:] = 0.0
        self.raw[:] = 0.0
        self.tau_ext[:] = 0.0

    def update(
        self,
        data: mj.MjData,
        dt: float,
        rng: np.random.Generator | None = None,
        noise_std: float = 0.0,
        bias_xy: np.ndarray | None = None,
    ) -> ForceEstimate:
        m = self.model
        dv = data.qvel[:7] - self.prev_qvel
        self._acc[:7] = dv / max(float(dt), 1e-6)
        mj.mj_mulM(m, data, self._ma, self._acc)

        # Actuator velocity damping term integrated implicitly in implicitfast
        residual = (
            self._ma[:6]
            + data.qfrc_bias[:6]
            + m.dof_damping[:6] * data.qvel[:6]
            + m.dof_frictionloss[:6] * np.tanh(data.qvel[:6] / 0.018)
            - data.actuator_force[:6]
            - m.actuator_biasprm[:6, 2] * dv[:6]
        )
        self.prev_qvel[:] = data.qvel[:7]

        mj.mj_jacSite(m, data, self._jacp, None, self.ee_site_id)
        if self.tool_mass > 0.0:
            # Subtract known tool weight torque so residual estimates external contact only
            tau_tool_g = self._jacp[:, :6].T @ (self.tool_mass * m.opt.gravity)
            residual = residual - tau_tool_g

        self.tau_ext[:] = residual
        if self.use_3d_jac:
            J = self._jacp[:, :6]
            f_xyz = np.linalg.solve(
                J @ J.T + (self.damping ** 2) * np.eye(3), J @ residual
            )
        else:
            J = self._jacp[:2, :6]
            f_xy = np.linalg.solve(
                J @ J.T + (self.damping ** 2) * np.eye(2), J @ residual
            )
            f_xyz = np.array([f_xy[0], f_xy[1], 0.0], dtype=np.float64)

        if bias_xy is not None:
            f_xyz[:2] += bias_xy
        if rng is not None and noise_std > 0.0:
            f_xyz[:2] += rng.normal(0.0, noise_std, size=2)

        self.raw[:] = f_xyz
        a = lpf_alpha(dt, self.fc_hz)
        self.filtered += a * (self.raw - self.filtered)
        return ForceEstimate(
            raw_xyz=self.raw.copy(),
            filtered_xyz=self.filtered.copy(),
            tau_ext=self.tau_ext.copy(),
        )


class GeneralizedMomentumObserver:
    """De Luca Generalized Momentum Observer (GMO) with 3D linear Jacobian projection.

    No joint acceleration differentiation (qddot) anywhere.
    Dynamics (arm DOFs 0..5, coupled with gripper DOF 6):
        M_{6x7} qddot + C qdot + g + tau_pass = tau_act + tau_g_tool + tau_ext_block
    Using p = M_{6x7} qdot_{0:7} and beta = qfrc_bias - Mdot * qdot:
        pdot = tau_act + tau_g_tool + tau_ext_block - beta - tau_pass
    Observer:
        r_k = K_O * (p_k - p_0 - integral(tau_act + tau_g_tool - beta - tau_pass + r))
    which converges to tau_ext_block with first-order bandwidth K_O = 2*pi*obs_hz.

    Note: Because `mj_fullM` returns M(q) directly from the current state,
    real hardware replaces (M, beta, tau_act) with Pinocchio + z1_sdk LOWSTATE feedback.
    """

    def __init__(
        self,
        model: mj.MjModel,
        ee_site_id: int,
        obs_hz: float = 20.0,
        fc_hz: float = 25.0,
        damping: float = 0.04,
        tool_mass: float = 0.12,
        n_coupled: int = 7,
    ) -> None:
        self.model = model
        self.ee_site_id = int(ee_site_id)
        self.obs_hz = float(obs_hz)
        self.fc_hz = float(fc_hz)
        self.damping = float(damping)
        self.tool_mass = float(tool_mass)
        self.n_coupled = int(min(n_coupled, model.nv))

        self.M_full = np.zeros((model.nv, model.nv), dtype=np.float64)
        self.prev_M = np.zeros((6, self.n_coupled), dtype=np.float64)
        self.prev_qvel = np.zeros(6, dtype=np.float64)
        self.p0 = np.zeros(6, dtype=np.float64)
        self.z = np.zeros(6, dtype=np.float64)
        self.r = np.zeros(6, dtype=np.float64)

        self.raw = np.zeros(3, dtype=np.float64)
        self.filtered = np.zeros(3, dtype=np.float64)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._initialized = False

    def reset(self, data: mj.MjData) -> None:
        mj.mj_fullM(self.model, data, self.M_full)
        M_sub = self.M_full[:6, : self.n_coupled]
        self.prev_M[:] = M_sub
        self.prev_qvel[:] = data.qvel[:6]
        self.p0[:] = M_sub @ data.qvel[: self.n_coupled]
        self.z[:] = 0.0
        self.r[:] = 0.0
        self.raw[:] = 0.0
        self.filtered[:] = 0.0
        self._initialized = True

    def update(
        self,
        data: mj.MjData,
        dt: float,
        rng: np.random.Generator | None = None,
        noise_std: float = 0.0,
        bias_xy: np.ndarray | None = None,
        tau_bias: np.ndarray | None = None,
    ) -> ForceEstimate:
        if not self._initialized:
            self.reset(data)

        m = self.model
        dt = max(float(dt), 1e-6)
        mj.mj_fullM(m, data, self.M_full)
        M_sub = self.M_full[:6, : self.n_coupled]
        qv_c = data.qvel[: self.n_coupled]
        qv_6 = data.qvel[:6]

        # Generalized momentum p_k = M(q_k) * qdot_k
        p_k = M_sub @ qv_c

        # Coriolis-centrifugal + gravity minus Mdot*qdot:
        # beta = g + C*qdot - Mdot*qdot = qfrc_bias - Mdot*qdot
        Mdot = (M_sub - self.prev_M) / dt
        beta = data.qfrc_bias[:6] - Mdot @ qv_c

        # Passive joint viscous damping & smoothed Coulomb friction
        tau_pass = (
            m.dof_damping[:6] * qv_6
            + m.dof_frictionloss[:6] * np.tanh(qv_6 / 0.018)
        )

        # Actuator torque including implicitfast velocity bias update
        dv_6 = qv_6 - self.prev_qvel
        tau_act = data.actuator_force[:6] + m.actuator_biasprm[:6, 2] * dv_6
        if tau_bias is not None:
            tau_act = tau_act + tau_bias

        # Known T-tool gravity contribution (expressed using ee_tip Jacobian,
        # never reading the free body's ground-truth pose)
        mj.mj_jacSite(m, data, self._jacp, None, self.ee_site_id)
        tau_g_tool = self._jacp[:, :6].T @ (self.tool_mass * m.opt.gravity)

        # First-order momentum observer update (unconditionally stable implicit Euler)
        # z_k = z_{k-1} + dt * (pdot_model + r_k),  r_k = K_O * (p_k - p0 - z_k)
        # => r_k = (K_O / (1 + K_O * dt)) * (p_k - p0 - z_{k-1} - dt * pdot_model)
        ko = 2.0 * np.pi * self.obs_hz
        pdot_model = tau_act + tau_g_tool - beta - tau_pass
        denom = 1.0 + ko * dt
        r_new = (ko / denom) * (p_k - self.p0 - self.z - dt * pdot_model)
        self.z = self.z + dt * (pdot_model + r_new)
        self.r = r_new

        self.prev_M[:] = M_sub
        self.prev_qvel[:] = qv_6

        # 3D linear Jacobian damped least squares projection (decouples F_z from F_xy!)
        J = self._jacp[:, :6]
        f_xyz = np.linalg.solve(
            J @ J.T + (self.damping ** 2) * np.eye(3), J @ self.r
        )

        if bias_xy is not None:
            f_xyz[:2] += bias_xy
        if rng is not None and noise_std > 0.0:
            f_xyz[:2] += rng.normal(0.0, noise_std, size=2)

        self.raw[:] = f_xyz
        a = lpf_alpha(dt, self.fc_hz)
        self.filtered += a * (self.raw - self.filtered)
        return ForceEstimate(
            raw_xyz=self.raw.copy(),
            filtered_xyz=self.filtered.copy(),
            tau_ext=self.r.copy(),
        )
