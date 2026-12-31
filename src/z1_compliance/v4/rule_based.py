"""Rule-Based Adaptive Admittance Controller (strong classical non-RL baseline).

Uses ONLY deployable signals identical to those available to the RL Actor:
  - filtered external force in push frame (F_u, F_v)
  - force rate dF_u / dt
  - admittance displacement x_e in push frame
  - current gains [B_u, K_u, B_v, K_v]
Outputs normalized 4D increment a_t in [-1, 1]^4 subject to the exact same
rate limits and Energy Tank passivity layer as the RL policy.
"""

from __future__ import annotations

import numpy as np

from z1_compliance.v4.admittance import GAIN_HIGH, GAIN_INITIAL, GAIN_LOW, GAIN_RATE


class RuleBasedAdaptivePolicy:
    """Classical heuristic variable admittance baseline.

    Rules:
      1. High impact (|dF_u/dt| > df_impact) or force spike (-F_u > f_spike):
         soften stiffness K_u rapidly and raise damping B_u to absorb shock.
      2. Sustained steady high pushing resistance (-F_u > f_steady, low |dF_u/dt|,
         large yield |x_e,u|): stiffen K_u smoothly to avoid stalling / under-pushing.
      3. Lateral force |F_v| or lateral yield |x_e,v|: raise B_v and adjust K_v
         to suppress oscillation and yaw drift.
      4. Free space (|F| < 1.0 N): relax gently back toward nominal medium gains.
    """

    def __init__(
        self,
        f_spike: float = 16.0,
        f_steady: float = 6.0,
        df_impact: float = 25.0,
    ) -> None:
        self.f_spike = float(f_spike)
        self.f_steady = float(f_steady)
        self.df_impact = float(df_impact)

    def reset(self) -> None:
        pass

    def act(
        self,
        force_world_xy: np.ndarray,
        dforce_world_xy: np.ndarray,
        xe_world_xy: np.ndarray,
        gains: np.ndarray,
        u_dir: np.ndarray,
    ) -> np.ndarray:
        u = u_dir / max(float(np.linalg.norm(u_dir)), 1e-6)
        v = np.array([-u[1], u[0]], dtype=np.float64)

        f_resist = float(-force_world_xy @ u)   # positive when block pushes back
        f_lat = float(force_world_xy @ v)
        df_resist = float(-dforce_world_xy @ u)
        xe_u = float(-xe_world_xy @ u)          # positive yielding back
        xe_v = float(abs(xe_world_xy @ v))

        f_norm = float(np.linalg.norm(force_world_xy))
        a = np.zeros(4, dtype=np.float64)  # [dBu, dKu, dBv, dKv]

        if df_resist > self.df_impact or f_resist > self.f_spike:
            # Impact / overload: soften K_u and boost B_u
            a[0] = 0.85
            a[1] = -0.95
        elif f_resist > self.f_steady and xe_u > 0.008 and abs(df_resist) < 18.0:
            # Sustained heavy pushing: raise K_u to overcome friction, moderate B_u
            a[0] = 0.30
            a[1] = 0.65
        elif f_norm < 1.0:
            # Free space: relax gently toward nominal initial gains
            diff = (GAIN_INITIAL - gains) / (GAIN_RATE * 10.0)
            a[0] = np.clip(diff[0], -0.4, 0.4)
            a[1] = np.clip(diff[1], -0.4, 0.4)
        else:
            # Moderate steady pushing: maintain critical-like damping
            a[0] = 0.10
            a[1] = 0.10

        # Lateral axis rule
        if abs(f_lat) > 3.5 or xe_v > 0.008:
            a[2] = 0.60
            a[3] = 0.40 if abs(f_lat) < 10.0 else -0.35
        elif f_norm < 1.0:
            a[2] = np.clip((GAIN_INITIAL[2] - gains[2]) / (GAIN_RATE[2] * 10.0), -0.3, 0.3)
            a[3] = np.clip((GAIN_INITIAL[3] - gains[3]) / (GAIN_RATE[3] * 10.0), -0.3, 0.3)

        return np.clip(a, -1.0, 1.0)
