"""V4 Gymnasium Environment for Z1 Adaptive Compliance Control.

Key RL fixes over V2/V3:
  1. Actor observation contains force history (4-frame ring buffer of force/error)
     + force derivative dF/dt + admittance offset/vel + normalized tank energy.
     Strictly deployable — zero ground-truth block or contact privileged data.
  2. Critic privileged observation includes ALL randomized physical parameters:
     block pose (canonical quaternion w>=0), linvel, angvel, target delta, mass,
     3D size, current surface friction, COM offset, GMO noise/bias, delay, and
     active external disturbance force.
  3. Clean time-limit handling:
     - `terminated` = success OR protection OR out-of-bounds OR grip_loss OR table_hit
     - `truncated`  = step limit reached (training uses `done_for_bootstrap = terminated`,
       preserving Bellman value bootstrapping without cliff -15 penalty!)
  4. Impact-aware reward using unfiltered raw step peak + force rate + gentle time cost.
"""

from __future__ import annotations

from collections import deque
import gymnasium as gym
from gymnasium import spaces
import numpy as np

from z1_compliance.v4.admittance import GAIN_INITIAL, GAIN_LOW, GAIN_HIGH
from z1_compliance.v4.benchmarks import V4Scenario
from z1_compliance.v4.sim import Z1V4Sim, V4StepMetrics


def canonical_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return -q if q[0] < 0.0 else q


class Z1V4PushEnv(gym.Env):
    """Arbitrary-direction planar pushing with 500 Hz inner loop & GMO feedback."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        domain_randomization: bool = True,
        estimator_type: str = "gmo",
        inner_freq_hz: float = 500.0,
        policy_freq_hz: float = 50.0,
        max_steps: int = 260,
        fixed_gains: np.ndarray | None = None,
        use_passivity: bool = True,
        dynamic_events: bool = True,
        force_safe_N: float = 16.0,
    ) -> None:
        super().__init__()
        self.domain_randomization = bool(domain_randomization)
        self.max_steps = int(max_steps)
        self.fixed_gains = (
            None if fixed_gains is None else np.asarray(fixed_gains, dtype=np.float64).copy()
        )
        self.dynamic_events = bool(dynamic_events)
        self.force_safe_N = float(force_safe_N)

        self.sim = Z1V4Sim(
            inner_freq_hz=inner_freq_hz,
            policy_freq_hz=policy_freq_hz,
            estimator_type=estimator_type,
            gravity_ff=True,
            use_passivity=use_passivity,
        )

        # Current frame (31) + 3 prior compact force/error frames (3 * 8 = 24) = 55 dims
        self.actor_obs_dim = 55
        # Privileged extra (27 dims):
        # block_pos(3) + block_quat(4) + block_lv(3) + block_av(3) + target_delta(2)
        # + mass(1) + size(3) + current_mu(1) + com(2) + noise(1) + bias(2) + delay(1) + dist_active(2) -> 28 dims
        self.privileged_dim = 28
        self.critic_obs_dim = self.actor_obs_dim + self.privileged_dim

        self.observation_space = spaces.Box(-np.inf, np.inf, (self.actor_obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)

        self._force_hist: deque[np.ndarray] = deque(maxlen=4)
        self._prev_force_xy = np.zeros(2, dtype=np.float64)
        self._action_queue: deque[np.ndarray] = deque()
        self._delay_steps = 0
        self._prev_dist = 0.13
        self._prev_raw_peak = 0.0
        self._step = 0
        self._last_metrics: V4StepMetrics | None = None

    def _sample_scenario(self) -> V4Scenario:
        r = self.np_random
        if not self.domain_randomization:
            bx = float(r.uniform(0.325, 0.345))
            by = float(r.uniform(-0.02, 0.02))
            ang = float(r.uniform(-np.pi, np.pi))
            tx = float(np.clip(bx + 0.13 * np.cos(ang), 0.23, 0.49))
            ty = float(np.clip(by + 0.13 * np.sin(ang), -0.18, 0.18))
            return V4Scenario(
                scenario_id=0,
                regime="Nominal-Train",
                mass=0.85,
                size=[0.045, 0.045, 0.035],
                friction=0.40,
                init_pos=[bx, by, 0.035],
                init_yaw=float(r.uniform(-0.35, 0.35)),
                target_pos=[tx, ty, 0.001],
                approach_speed=0.12,
                push_speed=0.15,
                max_steps=self.max_steps,
            )

        mass = float(r.uniform(0.25, 2.50))
        hx = float(r.uniform(0.036, 0.056))
        hy = float(r.uniform(0.036, 0.056))
        hz = float(r.uniform(0.028, 0.044))
        mu = float(r.uniform(0.15, 0.85))
        bx = float(r.uniform(0.315, 0.350))
        by = float(r.uniform(-0.035, 0.035))
        yaw = float(r.uniform(-0.6, 0.6))
        for _ in range(25):
            dist = float(r.uniform(0.10, 0.16))
            ang = float(r.uniform(-np.pi, np.pi))
            tx = bx + dist * np.cos(ang)
            ty = by + dist * np.sin(ang)
            if 0.23 <= tx <= 0.49 and -0.18 <= ty <= 0.18:
                break
        else:
            tx, ty = float(np.clip(bx + 0.12, 0.24, 0.48)), float(np.clip(by, -0.15, 0.15))

        approach_speed = float(r.uniform(0.08, 0.24))
        push_speed = float(r.uniform(0.13, 0.22))
        noise = float(r.uniform(0.0, 0.35))
        bias = r.uniform(-0.8, 0.8, size=2).tolist()
        delay = int(r.integers(0, 2))
        com = r.uniform(-0.004, 0.004, size=2).tolist()

        # Dynamic in-episode events (friction shift or external pulse)
        shift_to = None
        shift_t = 1.0
        dist_amp = 0.0
        dist_mode = "none"
        dist_t = 0.7
        if self.dynamic_events:
            ev = float(r.random())
            if ev < 0.25:
                shift_to = float(r.uniform(0.18, 0.85))
                shift_t = float(r.uniform(0.7, 1.2))
            elif ev < 0.45:
                dist_mode = "lateral"
                dist_amp = float(r.choice([-1.0, 1.0]) * r.uniform(6.0, 13.0))
                dist_t = float(r.uniform(0.6, 1.0))
            elif ev < 0.65:
                dist_mode = "opposing"
                dist_amp = float(r.uniform(8.0, 16.0))
                dist_t = float(r.uniform(0.6, 1.0))

        return V4Scenario(
            scenario_id=0,
            regime="DR-Train",
            mass=mass,
            size=[hx, hy, hz],
            friction=mu,
            init_pos=[bx, by, hz],
            init_yaw=yaw,
            target_pos=[tx, ty, 0.001],
            com_offset=com,
            approach_speed=approach_speed,
            push_speed=push_speed,
            friction_shift_to=shift_to,
            friction_shift_time=shift_t,
            disturbance_amp_N=dist_amp,
            disturbance_dir_mode=dist_mode,
            disturbance_t_start=dist_t,
            disturbance_duration=0.45,
            ft_noise_std=noise,
            ft_bias_xy=bias,
            action_delay_steps=delay,
            max_steps=self.max_steps,
        )

    def _encode_obs(self, m: V4StepMetrics) -> tuple[np.ndarray, np.ndarray]:
        f_xy = m.est_force_xyz[:2]
        df_xy = (f_xy - self._prev_force_xy) / max(self.sim.policy_dt, 1e-6)
        self._prev_force_xy = f_xy.copy()
        u = self.sim.planner.u

        gain_norm = (m.gains - GAIN_LOW) / (GAIN_HIGH - GAIN_LOW) * 2.0 - 1.0
        # 31-dim current deployable frame
        cur = np.concatenate(
            [
                m.qpos / 3.0,                          # 6
                m.qvel / 2.5,                          # 6
                (m.ee_pos - m.nominal_pos) / 0.05,     # 3
                m.xe_xy / 0.05,                        # 2
                m.dxe_xy / 0.25,                       # 2
                f_xy / 20.0,                           # 2
                np.clip(df_xy / 120.0, -3.0, 3.0),     # 2
                gain_norm,                             # 4
                u,                                     # 2
                [m.tank_norm, float(self._step) / self.max_steps],  # 2 (total=31)
            ]
        ).astype(np.float32)

        compact = np.concatenate(
            [
                f_xy / 20.0,                           # 2
                np.clip(df_xy / 120.0, -3.0, 3.0),     # 2
                m.xe_xy / 0.05,                        # 2
                (m.ee_pos[:2] - m.nominal_pos[:2]) / 0.05,  # 2 (total=8)
            ]
        ).astype(np.float32)
        if len(self._force_hist) == 0:
            for _ in range(4):
                self._force_hist.append(compact.copy())
        else:
            self._force_hist.append(compact.copy())
        hist_flat = np.concatenate(list(self._force_hist)[:3]).astype(np.float32)  # 24
        actor = np.concatenate([cur, hist_flat]).astype(np.float32)  # 55

        # Full privileged state for Asymmetric Critic (28 dims)
        sc = self.sim.scenario
        b_quat = canonical_quat(
            self.sim.data.qpos[self.sim.block_qpos_adr + 3 : self.sim.block_qpos_adr + 7]
        )
        priv = np.concatenate(
            [
                m.block_pos,                                           # 3
                b_quat,                                                # 4
                m.block_linvel,                                        # 3
                m.block_angvel / 5.0,                                  # 3
                (m.target_pos[:2] - m.block_pos[:2]) / 0.15,           # 2
                [sc.mass / 2.0],                                       # 1
                np.asarray(sc.size, dtype=np.float64) / 0.05,          # 3
                [self.sim.current_friction],                           # 1
                np.asarray(sc.com_offset, dtype=np.float64) / 0.005,   # 2
                [sc.ft_noise_std / 0.5],                               # 1
                np.asarray(sc.ft_bias_xy, dtype=np.float64) / 1.0,     # 2
                [float(sc.action_delay_steps) / 2.0],                  # 1
                self.sim.active_disturbance_xy / 15.0,                 # 2 (total=28)
            ]
        ).astype(np.float32)
        critic = np.concatenate([actor, priv]).astype(np.float32)  # 83
        return actor, critic

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        if "scenario" in opts:
            sc = opts["scenario"]
        else:
            sc = self._sample_scenario()

        init_g = self.fixed_gains if self.fixed_gains is not None else GAIN_INITIAL
        m = self.sim.reset(sc, seed=int(seed or 0), initial_gains=init_g)

        self._delay_steps = int(sc.action_delay_steps) if self.fixed_gains is None else 0
        self._action_queue = deque([np.zeros(4, dtype=np.float64) for _ in range(self._delay_steps)])
        self._force_hist.clear()
        self._prev_force_xy[:] = m.est_force_xyz[:2]
        self._prev_dist = float(np.linalg.norm(m.target_pos[:2] - m.block_pos[:2]))
        self._prev_raw_peak = 0.0
        self._step = 0
        self._last_metrics = m

        actor, critic = self._encode_obs(m)
        return actor, {
            "critic_obs": critic,
            "scenario": sc,
            "is_success": False,
            "dist_to_target": self._prev_dist,
        }

    def step(self, action):
        a = np.asarray(action, dtype=np.float64)
        if a.shape != (4,) or not np.all(np.isfinite(a)):
            raise ValueError("Expected 4 finite action increments")
        self._action_queue.append(np.clip(a, -1.0, 1.0))
        eff_action = self._action_queue.popleft()

        old_gains = self.sim.admittance.gains.copy()
        prev_raw = self.sim.raw_peak_N
        prev_vel = self._last_metrics.ee_vel.copy() if self._last_metrics else np.zeros(3)

        m = self.sim.step_policy(eff_action, apply_action=(self.fixed_gains is None))
        self._last_metrics = m
        self._step += 1

        dist = float(np.linalg.norm(m.target_pos[:2] - m.block_pos[:2]))
        f_step_raw = float(np.linalg.norm(m.true_force_xyz[:2]))
        new_raw_jump = max(0.0, self.sim.raw_peak_N - prev_raw)
        track = float(np.linalg.norm(m.ee_pos - m.cmd_pos))
        d_gain_norm = float(np.sum(((m.gains - old_gains) / np.array([6.0, 60.0, 6.0, 60.0])) ** 2))

        x, y, z = m.block_pos
        out = (not (0.12 < x < 0.72 and abs(y) < 0.42 and z > 0.0)) if self.sim.scenario.mode == "push" else False
        failed_phys = self.sim.protect_triggered or self.sim.grip_lost or self.sim.table_hits > 0 or out
        success = (
            self.sim.scenario.mode == "push"
            and self.sim.stable_time_s >= 0.30
            and not failed_phys
        )
        terminated = bool(success or failed_phys)
        truncated = bool(self._step >= self.max_steps and not terminated)

        # Impact-aware reward WITHOUT cliff penalty on time truncation!
        reward = (
            45.0 * (self._prev_dist - dist)
            - 0.020                                                             # gentle time cost
            - 0.025 * (track / 0.015) ** 2                                      # tracking error
            - 0.10 * (max(0.0, f_step_raw - self.force_safe_N) / 8.0) ** 2     # high force penalty
            - 0.04 * (max(0.0, new_raw_jump - 10.0) / 10.0) ** 2               # impact spike penalty
            - 0.004 * d_gain_norm                                               # smooth gain modulation
            - 0.015 * (self.sim.max_slip_m / 0.010) ** 2                        # discourage grip slip
            + (15.0 if success else -12.0 if (terminated and not success) else 0.0)
        )
        self._prev_dist = dist
        self._prev_raw_peak = self.sim.raw_peak_N

        actor, critic = self._encode_obs(m)
        info = self.sim.episode_summary()
        info.update(
            critic_obs=critic,
            is_success=bool(success),
            dist_to_target=dist,
            gains=m.gains.copy(),
            phase=m.phase,
            result=(
                "success"
                if success
                else "grip_loss"
                if self.sim.grip_lost
                else "table"
                if self.sim.table_hits > 0
                else "protection"
                if self.sim.protect_triggered
                else "bounds"
                if out
                else "timeout"
                if truncated
                else "running"
            ),
        )
        return actor, float(reward), terminated, truncated, info
