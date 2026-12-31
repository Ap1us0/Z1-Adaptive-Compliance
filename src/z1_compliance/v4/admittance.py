"""V4 Passivity-Constrained Variable Cartesian Planar Admittance Controller.

Features:
  - Push-frame anisotropic M-B-K dynamics stored in world XY (continuous across replans).
  - Designed for 500 Hz inner loop execution (also supports 50 Hz ablation).
  - Displacement anti-windup: zeroes outward velocity when hitting +/- max_offset.
  - Time-varying stiffness stability & passivity layer:
      1. Minimum damping ratio enforcement (zeta >= min_damping_ratio).
      2. Kronander & Billard (IEEE T-RO 2016) local asymptotic stability Kdot bound.
      3. Energy Tank tracking damping dissipation vs energy injected by stiffness increases.
"""

from __future__ import annotations

import numpy as np

# Fixed virtual mass (kg) per thesis proposal
VIRTUAL_MASS = 1.5

# [B_u, K_u, B_v, K_v] expressed in task push frame (u = parallel, v = lateral)
GAIN_LOW = np.array([25.0, 120.0, 25.0, 150.0], dtype=np.float64)
GAIN_HIGH = np.array([160.0, 1400.0, 160.0, 1500.0], dtype=np.float64)
GAIN_INITIAL = np.array([75.0, 600.0, 80.0, 750.0], dtype=np.float64)
GAIN_RATE = np.array([6.0, 60.0, 6.0, 60.0], dtype=np.float64)  # per 20 ms policy tick

# Fixed reference presets in V4 expanded range
V4_FIXED_PRESETS: dict[str, np.ndarray] = {
    "Fixed-Soft": np.array([45.0, 220.0, 50.0, 300.0], dtype=np.float64),
    "Fixed-Medium": np.array([75.0, 600.0, 80.0, 750.0], dtype=np.float64),
    "Fixed-Stiff": np.array([115.0, 1200.0, 120.0, 1300.0], dtype=np.float64),
}


def compute_kb_max_kdot(m: float, b: float, k: float) -> float:
    """Kronander & Billard (2016) sufficient upper bound on dK/dt for stability.

    Using Lyapunov candidate V = 0.5*m*dx^2 + 0.5*k*x^2 + alpha*m*x*dx,
    dV/dt < 0 requires:
      0 < alpha < min(sqrt(k/m), b/m)
      dK/dt < 2*alpha*k - (alpha*b)^2 / (2*(b - alpha*m))
    Returns the maximum over valid alpha (conservative closed-form grid search).
    """
    m = max(float(m), 0.1)
    b = max(float(b), 1.0)
    k = max(float(k), 1.0)
    a_max = min(np.sqrt(k / m), b / m)
    if a_max <= 1e-6:
        return 0.0
    alphas = np.linspace(1e-5 * a_max, 0.98 * a_max, 64)
    vals = 2.0 * alphas * k - (alphas * b) ** 2 / (2.0 * (b - alphas * m))
    return float(max(0.0, np.max(vals)))


class PassivePlanarAdmittance:
    """2D Cartesian admittance controller with anti-windup and Energy Tank passivity."""

    def __init__(
        self,
        initial_gains: np.ndarray | None = None,
        mass: float = VIRTUAL_MASS,
        max_offset: float = 0.06,
        max_vel: float = 0.35,
        use_passivity: bool = True,
        min_damping_ratio: float = 0.60,
        tank_init: float = 0.50,
        tank_min: float = 0.02,
        tank_max: float = 2.00,
        tank_eta: float = 0.80,
    ) -> None:
        self.mass = float(mass)
        self.max_offset = float(max_offset)
        self.max_vel = float(max_vel)
        self.use_passivity = bool(use_passivity)
        self.min_damping_ratio = float(min_damping_ratio)
        self.tank_init = float(tank_init)
        self.tank_min = float(tank_min)
        self.tank_max = float(tank_max)
        self.tank_eta = float(tank_eta)

        self.gains = (
            GAIN_INITIAL.copy()
            if initial_gains is None
            else np.asarray(initial_gains, dtype=np.float64).copy()
        )
        self.x_e = np.zeros(2, dtype=np.float64)
        self.dx_e = np.zeros(2, dtype=np.float64)
        self.tank_energy = self.tank_init
        self.passivity_clips = 0
        self.saturation_events = 0
        self._last_u = np.array([1.0, 0.0], dtype=np.float64)

    def reset(self, initial_gains: np.ndarray | None = None) -> None:
        self.x_e[:] = 0.0
        self.dx_e[:] = 0.0
        self.tank_energy = self.tank_init
        self.passivity_clips = 0
        self.saturation_events = 0
        self.gains = (
            GAIN_INITIAL.copy()
            if initial_gains is None
            else np.asarray(initial_gains, dtype=np.float64).copy()
        )
        self._last_u = np.array([1.0, 0.0], dtype=np.float64)

    def set_gains(self, gains: np.ndarray) -> None:
        self.gains = np.clip(np.asarray(gains, dtype=np.float64), GAIN_LOW, GAIN_HIGH)

    def task_state(self, push_dir_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (x_e, dx_e) projected into the task (u, v) frame."""
        R = self._task_rotation(push_dir_xy)
        return R.T @ self.x_e, R.T @ self.dx_e

    def apply_gain_update(
        self, raw_action: np.ndarray, dt_policy: float = 0.02
    ) -> np.ndarray:
        """Apply normalized 4D increment [dBu, dKu, dBv, dKv] with stability projection."""
        a = np.asarray(raw_action, dtype=np.float64)
        if a.shape != (4,) or not np.all(np.isfinite(a)):
            raise ValueError("Expected 4 finite action increments")
        a = np.clip(a, -1.0, 1.0)
        scale = dt_policy / 0.02
        old = self.gains.copy()
        proposed = np.clip(old + a * (GAIN_RATE * scale), GAIN_LOW, GAIN_HIGH)

        if not self.use_passivity:
            self.gains = proposed
            return self.gains.copy()

        clipped = False
        bu, ku, bv, kv = proposed

        # 1. Minimum damping ratio guard: B_i >= 2 * zeta_min * sqrt(M * K_i)
        for idx, (b_val, k_val) in enumerate([(bu, ku), (bv, kv)]):
            b_req = 2.0 * self.min_damping_ratio * np.sqrt(self.mass * k_val)
            if b_val < b_req:
                # Raise damping if within bounds, else reduce stiffness
                if b_req <= GAIN_HIGH[2 * idx]:
                    b_val = min(b_req, GAIN_HIGH[2 * idx])
                else:
                    k_cap = (b_val / (2.0 * self.min_damping_ratio)) ** 2 / self.mass
                    k_val = float(np.clip(k_cap, GAIN_LOW[2 * idx + 1], k_val))
                clipped = True
            if idx == 0:
                bu, ku = b_val, k_val
            else:
                bv, kv = b_val, k_val

        # 2. Kronander-Billard local stability rate bound on positive dK
        max_dku = 0.85 * compute_kb_max_kdot(self.mass, old[0], old[1]) * dt_policy
        max_dkv = 0.85 * compute_kb_max_kdot(self.mass, old[2], old[3]) * dt_policy
        if ku - old[1] > max_dku:
            ku = old[1] + max_dku
            clipped = True
        if kv - old[3] > max_dkv:
            kv = old[3] + max_dkv
            clipped = True

        # 3. Energy Tank budget for energy injected by stiffness increase: 0.5 * dK * x_e^2
        xe_task, _ = self.task_state(self._last_u)
        dku_pos = max(0.0, ku - old[1])
        dkv_pos = max(0.0, kv - old[3])
        e_req = 0.5 * (dku_pos * xe_task[0] ** 2 + dkv_pos * xe_task[1] ** 2)
        available = max(0.0, self.tank_energy - self.tank_min)
        if e_req > available and e_req > 1e-12:
            ratio = available / e_req
            ku = old[1] + dku_pos * ratio
            kv = old[3] + dkv_pos * ratio
            e_req = available
            clipped = True
        self.tank_energy = float(
            np.clip(self.tank_energy - e_req, self.tank_min, self.tank_max)
        )

        if clipped:
            self.passivity_clips += 1
        self.gains = np.clip(
            np.array([bu, ku, bv, kv], dtype=np.float64), GAIN_LOW, GAIN_HIGH
        )
        return self.gains.copy()

    @staticmethod
    def _task_rotation(push_dir_xy: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(push_dir_xy))
        if norm > 1e-6:
            u_par = push_dir_xy / norm
        else:
            u_par = np.array([1.0, 0.0], dtype=np.float64)
        u_perp = np.array([-u_par[1], u_par[0]], dtype=np.float64)
        return np.column_stack([u_par, u_perp])

    def step(
        self,
        x_des_xy: np.ndarray,
        f_ext_xy: np.ndarray,
        push_dir_xy: np.ndarray,
        dt: float,
        substeps: int = 1,
    ) -> np.ndarray:
        """Integrate admittance ODE and return compliant reference XY position."""
        u = np.asarray(push_dir_xy, dtype=np.float64)
        norm = float(np.linalg.norm(u))
        self._last_u = u / norm if norm > 1e-6 else np.array([1.0, 0.0], dtype=np.float64)
        R = self._task_rotation(self._last_u)

        xe_task = R.T @ self.x_e
        dxe_task = R.T @ self.dx_e
        f_task = R.T @ np.asarray(f_ext_xy, dtype=np.float64)

        bu, ku, bv, kv = self.gains
        m = np.array([self.mass, self.mass], dtype=np.float64)
        b = np.array([bu, bv], dtype=np.float64)
        k = np.array([ku, kv], dtype=np.float64)

        n_sub = max(int(substeps), 1)
        h = float(dt) / n_sub
        for _ in range(n_sub):
            ddxe = (f_task - b * dxe_task - k * xe_task) / m
            dxe_task = np.clip(dxe_task + h * ddxe, -self.max_vel, self.max_vel)
            xe_new = xe_task + h * dxe_task

            # Anti-windup at position bounds: zero outward velocity to prevent bounce-back
            for i in range(2):
                if xe_new[i] > self.max_offset:
                    xe_new[i] = self.max_offset
                    if dxe_task[i] > 0.0:
                        dxe_task[i] = 0.0
                    self.saturation_events += 1
                elif xe_new[i] < -self.max_offset:
                    xe_new[i] = -self.max_offset
                    if dxe_task[i] < 0.0:
                        dxe_task[i] = 0.0
                    self.saturation_events += 1
            xe_task = xe_new

            # Recharge energy tank from virtual damping dissipation
            dissipated = self.tank_eta * float(np.sum(b * dxe_task * dxe_task)) * h
            self.tank_energy = float(
                np.clip(self.tank_energy + dissipated, self.tank_min, self.tank_max)
            )

        self.x_e = R @ xe_task
        self.dx_e = R @ dxe_task
        return np.asarray(x_des_xy, dtype=np.float64) + self.x_e

    @property
    def normalized_tank(self) -> float:
        return float(
            np.clip(
                (self.tank_energy - self.tank_min) / max(self.tank_max - self.tank_min, 1e-6),
                0.0,
                1.0,
            )
        )
