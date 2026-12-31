"""Gymnasium environment for Unitree Z1 Adaptive Compliant Planar Pushing.

Supports:
  - Phase 2: Standard SAC (actor and critic both use `obs`)
  - Phase 3: Asymmetric Actor-Critic (`obs` for Actor, `info['critic_obs']` for Critic)
             with full Domain Randomization (mass, size, friction, pose, direction, F/T noise, delay).
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from z1_compliance import policy_io
from z1_compliance.controllers import (
    AdmittanceParams,
    DifferentialIKController,
    PlanarAdmittanceController,
    PlanarPushPlanner,
)
from z1_compliance.sim import Z1PushSim
from z1_compliance.utils import load_config


class Z1CompliantPushEnv(gym.Env):
    """Arbitrary-direction planar compliant pushing with online admittance adaptation."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    # B_u, K_u, B_v, K_v. Fixed 1.5 kg virtual inertia.
    LOW, HIGH = policy_io.LOW, policy_io.HIGH
    INITIAL, RATE = policy_io.INITIAL, policy_io.RATE

    def __init__(
        self,
        config=None,
        domain_randomization=False,
        max_steps=250,
        force_safe_limit=18.0,
        fixed_admittance=None,
        fixed_speed_scale=1.0,
        sim_class=Z1PushSim,
    ):
        super().__init__()
        self.cfg = (
            load_config(config)
            if config is None or isinstance(config, (str, Path))
            else config
        )
        self.domain_randomization = domain_randomization
        self.max_steps = max_steps
        self.force_safe_limit = force_safe_limit
        self.fixed_admittance = fixed_admittance
        self.sim = sim_class(self.cfg)
        self.ik = DifferentialIKController(
            self.sim, damping=0.025, nullspace_weight=0.005
        )
        self.admittance = PlanarAdmittanceController(max_offset=0.045, max_vel=0.24)
        self.planner = PlanarPushPlanner(0.115 * fixed_speed_scale)
        self.actor_obs_dim = 54
        self.privileged_dim = 19
        self.critic_obs_dim = self.actor_obs_dim + self.privileged_dim
        self.observation_space = spaces.Box(
            -np.inf, np.inf, (self.actor_obs_dim,), np.float32
        )
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.dt = self.sim.control_dt
        self.base_noise = self.cfg.sensor.ft_noise_std_force

    def _observe(self, s):
        # Two samples of proprioception, errors relative to nominal, filtered force and gains.
        actor, self.history = policy_io.encode(
            s.qpos,
            s.qvel,
            s.ee_pos,
            s.ee_vel,
            self.nominal,
            self.nom_vel,
            s.wrench.force_world,
            self.gains,
            self.planner.u,
            self.history,
        )
        b = self.sim.current_block_cfg
        priv = np.concatenate(
            (
                s.block_pos,
                s.block_quat,
                s.block_linvel,
                s.block_angvel,
                (s.target_pos[:2] - s.block_pos[:2]) / 0.15,
                [b.mass / 2, b.friction[0]],
                self.com / 0.005,
            )
        )
        return actor, np.concatenate((actor, priv)).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        opts = options or {}
        sim = self.sim
        dr = opts.get("randomize", self.domain_randomization) and not (
            "block_cfg" in opts or "target_cfg" in opts
        )
        self.cfg.sensor.ft_noise_std_force = opts.get("ft_noise", self.base_noise)
        self.com = (
            self.np_random.uniform(-0.004, 0.004, 2)
            if dr
            else np.array(opts.get("com", [0.0, 0.0]))
        )
        sim.model.body_ipos[sim.block_body_id, :2] = self.com
        for attempt in range(32):
            if dr:
                sim.sample_domain_randomization(self.np_random)
                b, t = sim.current_block_cfg, sim.current_target_cfg
                delay = sim.current_action_delay
            else:
                b, t = (
                    opts.get("block_cfg", self.cfg.block),
                    opts.get("target_cfg", self.cfg.target),
                )
                delay = opts.get("delay", 0)
            self.nominal = self.planner.reset(
                np.array(b.init_pos), np.array(t.pos), b.size, b.init_yaw
            )
            self.nom_vel = np.zeros(3)
            q = self.ik.solve_step(
                self.nominal, np.array(self.cfg.scene.arm_home_qpos), n_iters=45
            )
            q = self.planner.align(q, True)
            if dr:
                if (
                    np.linalg.norm(np.subtract(t.pos[:2], b.init_pos[:2]))
                    <= t.tolerance
                ):
                    continue
                # Screen sampled path in Cartesian space before running an episode.
                end = np.r_[
                    np.array(t.pos[:2]) - min(b.size[:2]) * self.planner.u,
                    self.nominal[2],
                ]
                reachable = True
                qtest = q.copy()
                for point in np.linspace(self.nominal, end, 4):
                    qtest = self.planner.align(
                        self.ik.solve_step(point, qtest, n_iters=12)
                    )
                    err = self.ik._ik_data.site_xpos[sim.ee_site_id] - point
                    if np.linalg.norm(err) > 0.004 or abs(qtest[5]) > 2.75:
                        reachable = False
                        break
                if not reachable:
                    continue
            s = sim.reset(
                qpos=q,
                block_cfg=b,
                target_cfg=t,
                rng=self.np_random,
                settle_steps=20,
                randomize=False,
            )
            if not dr or (
                not s.in_contact and np.linalg.norm(s.ee_pos - self.nominal) < 0.008
            ):
                break
        else:
            raise RuntimeError("Failed to sample a reachable, separated start")
        sim.current_action_delay = int(delay)
        self.queue = deque([np.zeros(4) for _ in range(delay)])
        self.gains = self.INITIAL.copy()
        if self.fixed_admittance:
            p = self.fixed_admittance
            self.gains = np.array([p.b_par, p.k_par, p.b_perp, p.k_perp])
        self.admittance.reset()
        self.history = None
        self.n = self.stable = self.limits = self.torque_limits = (
            self.workspace_clips
        ) = 0
        self.peak = self.force_sum = self.jerk_sq = self.track_sq = self.offset_sq = 0.0
        self.prev_acc = np.zeros(3)
        self.dist = np.linalg.norm(s.target_pos[:2] - s.block_pos[:2])
        self._last_state = s
        actor, c = self._observe(s)
        return actor, dict(
            critic_obs=c,
            privileged=sim.get_privileged_params(),
            dist_to_target=self.dist,
            is_success=False,
        )

    def step(self, action):
        s, dt = self._last_state, self.dt
        a = np.asarray(action, dtype=float)
        if a.shape != (4,) or not np.isfinite(a).all():
            raise ValueError("Expected four finite increments")
        self.queue.append(np.clip(a, -1, 1))
        effective_action = self.queue.popleft()
        old = self.gains
        if self.fixed_admittance is None:
            self.gains = policy_io.update_gains(old, effective_action)
        bu, ku, bv, kv = self.gains
        params = AdmittanceParams(1.5, bu, ku, 1.5, bv, kv)
        self.admittance.set_params(params)
        tol = self.sim.current_target_cfg.tolerance
        ref = self.planner.step(s, dt, tol)
        self.nom_vel = (ref - self.nominal) / dt
        self.nominal = ref
        cmd = ref.copy()
        cmd[:2] = self.admittance.step(
            ref[:2], s.wrench.force_world[:2], self.planner.u, dt
        )
        # Outer workspace guard. Normal planning uses the smaller screened workspace.
        self.raw_command = cmd.copy()
        cmd = np.clip(cmd, [0.135, -0.36, 0.024], [0.625, 0.36, 0.30])
        self.workspace_clips += int(np.any(self.raw_command != cmd))
        self.command = cmd
        q = self.planner.align(self.ik.solve_step(cmd, n_iters=3))
        self.requested_velocity = (q - s.ctrl) / dt
        dq = np.clip(q - s.ctrl, -2.5 * dt, 2.5 * dt)
        applied = self.sim.set_joint_target(s.ctrl + dq)
        self.applied_velocity = (applied - s.ctrl) / dt
        self.limits += int(np.max(np.abs(q - applied)) > 1e-7)
        z = self.sim.step(start_ctrl=s.ctrl)
        self.torque_limits += int(self.sim.max_torque_ratio >= 0.99999)
        self._last_state = z
        self.n += 1
        dist = np.linalg.norm(z.target_pos[:2] - z.block_pos[:2])
        f = np.linalg.norm(z.wrench.force_world[:2])
        self.peak = max(self.peak, self.sim.step_peak)
        self.force_sum += f
        acc = (z.ee_vel - s.ee_vel) / dt
        jerk = np.linalg.norm(acc - self.prev_acc) / dt if self.n > 1 else 0.0
        self.prev_acc = acc
        track = np.linalg.norm(z.ee_pos - cmd)
        self.track_sq += track**2
        self.offset_sq += np.sum((cmd - ref) ** 2)
        self.jerk_sq += jerk**2
        x, y, h = z.block_pos
        out = not (0.12 < x < 0.72 and abs(y) < 0.42 and h > 0.0)
        protect = (
            self.sim.max_joint_speed > 4.0
            or self.sim.step_force > 55
            or np.linalg.norm(z.ee_vel) > 1.0
        )
        settled = (
            self.planner.phase == "hold"
            and not z.in_contact
            and self.sim.step_peak == 0
            and dist <= tol
            and np.linalg.norm(z.block_linvel) < 0.01
            and np.linalg.norm(z.block_angvel) < 0.15
        )
        self.stable = self.stable + 1 if settled else 0
        success = self.stable * dt >= 0.3 and not (protect or out)
        term = bool(success or protect or out)
        trunc = self.n >= self.max_steps and not term
        reward = (
            50 * (self.dist - dist)
            - 0.025 * dist / 0.13
            - 0.025 * (track / 0.015) ** 2
            - 0.08 * (max(0.0, self.sim.step_force - self.force_safe_limit) / 8) ** 2
            - 0.004 * min((jerk / 30) ** 2, 25)
            - 0.003 * np.sum(((self.gains - old) / self.RATE) ** 2)
            + (15 if success else -15 if term or trunc else 0)
        )
        self.dist = dist
        obs, c = self._observe(z)
        info = dict(
            critic_obs=c,
            dist_to_target=dist,
            is_success=bool(success),
            force_norm=f,
            peak_force=self.peak,
            mean_force=self.force_sum / self.n,
            steps=self.n,
            admittance_params=params,
            phase=self.planner.phase,
            tracking_rmse=np.sqrt(self.track_sq / self.n),
            offset_rms=np.sqrt(self.offset_sq / self.n),
            jerk_rms=np.sqrt(self.jerk_sq / max(1, self.n - 1)),
            speed_clips=self.limits,
            workspace_clips=self.workspace_clips,
            torque_clips=self.torque_limits,
            replans=self.planner.replans,
            result="success"
            if success
            else "protection"
            if protect
            else "bounds"
            if out
            else "timeout"
            if trunc
            else "running",
        )
        return obs, float(reward), term, trunc, info
