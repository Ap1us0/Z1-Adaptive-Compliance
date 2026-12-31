"""V4 MuJoCo Simulation Engine with true 500 Hz Inner Admittance + Gravity FF Loop.

Decouples frequencies cleanly:
  - Physics integration (MuJoCo): 2000 Hz (dt = 0.0005 s, configurable for sensitivity tests)
  - Force feedback update (Oracle / Residual / GMO): every physics step (2000 Hz)
  - Inner loop (admittance + DLS-IK + gravity/vel FF + speed clip):
      default 500 Hz (inner_period_steps = 4 at dt=0.0005 s), or 50 Hz for ablation!
  - Outer RL / Rule-Based policy: 50 Hz (control_dt = 0.02 s)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco as mj
import numpy as np

from z1_compliance.utils.config import quat_to_yaw, yaw_to_quat
from z1_compliance.v4.admittance import PassivePlanarAdmittance, GAIN_INITIAL
from z1_compliance.v4.force_estimators import (
    DynamicsResidualEstimator,
    ForceEstimate,
    GeneralizedMomentumObserver,
    OracleForceEstimator,
)
from z1_compliance.v4.planner import FreeSpaceProbePlanner, V4PushPlanner
from z1_compliance.v4.benchmarks import V4Scenario

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_V4_XML = ROOT / "assets/scenes/v4_t_paddle.xml"


@dataclass
class V4StepMetrics:
    time: float
    ee_pos: np.ndarray
    ee_vel: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    nominal_pos: np.ndarray
    cmd_pos: np.ndarray
    block_pos: np.ndarray
    block_yaw: float
    block_linvel: np.ndarray
    block_angvel: np.ndarray
    target_pos: np.ndarray
    est_force_xyz: np.ndarray
    est_force_raw_xyz: np.ndarray
    true_force_xyz: np.ndarray
    in_contact: bool
    phase: str
    gains: np.ndarray
    xe_xy: np.ndarray
    dxe_xy: np.ndarray
    tank_norm: float


class Z1V4Sim:
    """High-fidelity Z1 + free-body T-paddle sim with 500 Hz inner compliance loop."""

    def __init__(
        self,
        xml_path: str | Path = DEFAULT_V4_XML,
        timestep: float = 0.0005,
        inner_freq_hz: float = 500.0,
        policy_freq_hz: float = 50.0,
        estimator_type: str = "gmo",  # "oracle" | "residual" | "residual_3d" | "gmo"
        gravity_ff: bool = True,
        use_passivity: bool = True,
        force_fc_hz: float = 20.0,
    ) -> None:
        assert estimator_type in ("oracle", "residual", "residual_3d", "gmo")
        self.xml_path = Path(xml_path)
        self.model = mj.MjModel.from_xml_path(str(self.xml_path))
        self.model.opt.timestep = float(timestep)
        self.data = mj.MjData(self.model)
        self._ik_data = mj.MjData(self.model)
        self._g_data = mj.MjData(self.model)

        self.inner_freq_hz = float(inner_freq_hz)
        self.policy_freq_hz = float(policy_freq_hz)
        self.estimator_type = estimator_type
        self.gravity_ff = bool(gravity_ff)
        self.force_fc_hz = float(force_fc_hz)

        # Cache IDs
        self.ee_site_id = self.model.site("ee_tip").id
        self.wrist_body_id = self.model.body("link06").id
        self.stator_body_id = self.model.body("gripperStator").id
        self.jaw_body_id = self.model.body("gripperMover").id
        self.tool_body_id = self.model.body("t_tool").id
        self.block_body_id = self.model.body("push_block").id
        self.block_geom_id = self.model.geom("block_geom").id
        self.table_geom_id = self.model.geom("table_top").id
        self.target_body_id = self.model.body("target_zone").id
        self.block_qpos_adr = int(self.model.jnt_qposadr[self.model.joint("block_freejoint").id])
        self.block_dof_adr = int(self.model.jnt_dofadr[self.model.joint("block_freejoint").id])
        self.tool_qpos_adr = int(self.model.jnt_qposadr[self.model.joint("tool_free").id])
        self.tool_dof_adr = int(self.model.jnt_dofadr[self.model.joint("tool_free").id])
        self.joint_limits = self.model.jnt_range[:6].copy()
        self.torque_limits = self.model.actuator_forcerange[:6, 1].copy()
        self.kp = self.model.actuator_gainprm[:6, 0].copy()
        self.kd = -self.model.actuator_biasprm[:6, 2].copy()
        self.base_tool_mass = float(self.model.body_mass[self.tool_body_id])
        self.base_tool_inertia = self.model.body_inertia[self.tool_body_id].copy()
        self.base_stator_mass = float(self.model.body_mass[self.stator_body_id])
        self.base_stator_inertia = self.model.body_inertia[self.stator_body_id].copy()
        self.home_q = np.array([0.0, 1.45, -1.10, 1.2208, 0.0, 0.0], dtype=np.float64)

        # Controllers
        self.admittance = PassivePlanarAdmittance(use_passivity=use_passivity)
        self.planner: V4PushPlanner | FreeSpaceProbePlanner = V4PushPlanner()

        # Force estimators: always track Oracle for evaluation ground truth
        self.oracle = OracleForceEstimator(fc_hz=self.force_fc_hz)
        self.residual_est = DynamicsResidualEstimator(
            self.model,
            self.ee_site_id,
            fc_hz=self.force_fc_hz,
            use_3d_jac=(estimator_type == "residual_3d"),
            tool_mass=self.base_tool_mass,
        )
        self.gmo_est = GeneralizedMomentumObserver(
            self.model,
            self.ee_site_id,
            obs_hz=20.0,
            fc_hz=25.0,
            tool_mass=self.base_tool_mass,
        )

        # Reusable scratch arrays
        self._jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        self._tau_g_full = np.zeros(self.model.nv, dtype=np.float64)
        self._cached_tau_g = np.zeros(6, dtype=np.float64)
        self._rng = np.random.default_rng(0)

        # Episode tracking state (all time-based, zero dt hardcoding!)
        self.scenario = V4Scenario(scenario_id=0, regime="Nominal")
        self.nominal_pos = np.array([0.35, 0.0, 0.05], dtype=np.float64)
        self.cmd_pos = self.nominal_pos.copy()
        self.q_des = self.home_q.copy()
        self.dq_des = np.zeros(6, dtype=np.float64)
        self.last_est = ForceEstimate(np.zeros(3), np.zeros(3), np.zeros(6))
        self.last_oracle = ForceEstimate(np.zeros(3), np.zeros(3), np.zeros(6))
        self.in_contact = False
        self.prev_contact = False
        self.episode_time = 0.0
        self.step_count = 0

        # Cumulative metrics
        self.raw_peak_N = 0.0
        self.filt_peak_N = 0.0
        self.est_peak_N = 0.0
        self.est_err_sq = 0.0
        self.est_count = 0
        self.contact_count = 0
        self.max_slip_m = 0.0
        self.max_angle_rad = 0.0
        self.gap_time_s = 0.0
        self.max_gap_time_s = 0.0
        self.table_hits = 0
        self.grip_lost = False
        self.bypass_contacts = 0
        self.speed_clips = 0
        self.workspace_clips = 0
        self.torque_sat_time_s = 0.0
        self.max_joint_speed = 0.0
        self.max_track_err_q = 0.0
        self.track_sq = 0.0
        self.offset_sq = 0.0
        self.jerk_sq = 0.0
        self.jerk_n = 0
        self.prev_ee_vel = np.zeros(3, dtype=np.float64)
        self.prev_ee_acc = np.zeros(3, dtype=np.float64)
        self.stable_time_s = 0.0
        self.protect_triggered = False
        self.protect_reason = ""
        self.active_disturbance_xy = np.zeros(2, dtype=np.float64)
        self.current_friction = 0.40
        self.friction_shifted = False

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def policy_dt(self) -> float:
        return 1.0 / self.policy_freq_hz

    def set_surface_friction(self, mu: float) -> None:
        mu = float(np.clip(mu, 0.05, 1.5))
        self.model.geom_friction[self.block_geom_id, 0] = mu
        self.model.geom_friction[self.table_geom_id, 0] = mu
        self.current_friction = mu

    def _compute_gravity_torque(self, q6: np.ndarray) -> np.ndarray:
        """Pure gravity compensation torque for arm joints 0..5 (no collision detection)."""
        self._g_data.qpos[:] = self.data.qpos[:]
        self._g_data.qpos[:6] = q6
        self._g_data.qvel[:] = 0.0
        mj.mj_kinematics(self.model, self._g_data)
        mj.mj_comPos(self.model, self._g_data)
        mj.mj_crb(self.model, self._g_data)
        mj.mj_rne(self.model, self._g_data, 0, self._tau_g_full)
        return self._tau_g_full[:6].copy()

    def _apply_joint_cmd(
        self,
        q_des: np.ndarray,
        dq_des: np.ndarray,
        recompute_gravity: bool = False,
    ) -> None:
        q_des = np.clip(q_des, self.joint_limits[:, 0], self.joint_limits[:, 1])
        if self.gravity_ff:
            if recompute_gravity:
                self._cached_tau_g[:] = self._compute_gravity_torque(self.data.qpos[:6])
            self.data.ctrl[:6] = q_des + (self.kd / self.kp) * dq_des + self._cached_tau_g / self.kp
        else:
            self.data.ctrl[:6] = q_des

    def solve_ik(
        self,
        target_pos: np.ndarray,
        current_q: np.ndarray | None = None,
        n_iters: int = 4,
        damping: float = 0.025,
    ) -> np.ndarray:
        q = self.data.qpos[:6].copy() if current_q is None else np.asarray(current_q, dtype=np.float64).copy()
        desired_x = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(n_iters):
            self._ik_data.qpos[:] = self.data.qpos[:]
            self._ik_data.qpos[:6] = q
            mj.mj_kinematics(self.model, self._ik_data)
            mj.mj_comPos(self.model, self._ik_data)
            ee_pos = self._ik_data.site_xpos[self.ee_site_id]
            ee_mat = self._ik_data.site_xmat[self.ee_site_id].reshape(3, 3)
            pos_err = target_pos - ee_pos
            ori_err = np.cross(ee_mat[:, 0], desired_x)
            mj.mj_jacSite(self.model, self._ik_data, self._jacp, self._jacr, self.ee_site_id)
            J = np.vstack([self._jacp[:, :6], 0.35 * self._jacr[:, :6]])
            err = np.concatenate([pos_err, 0.35 * ori_err])
            jjt = J @ J.T + (damping ** 2) * np.eye(6)
            j_pinv = J.T @ np.linalg.solve(jjt, np.eye(6))
            dq_task = j_pinv @ err
            null_proj = np.eye(6) - j_pinv @ J
            dq_null = 0.005 * (null_proj @ (self.home_q - q))
            dq = np.clip(dq_task + dq_null, -0.10, 0.10)
            q = np.clip(q + dq, self.joint_limits[:, 0], self.joint_limits[:, 1])
        return q

    def _read_contacts_and_truth(self) -> tuple[bool, np.ndarray]:
        m, d = self.model, self.data
        touch = False
        force_xyz = np.zeros(3, dtype=np.float64)
        fingers = set()
        w = np.empty(6, dtype=np.float64)

        for i in range(d.ncon):
            c = d.contact[i]
            g, h = int(c.geom1), int(c.geom2)
            a, b = int(m.geom_bodyid[g]), int(m.geom_bodyid[h])
            if g == self.table_geom_id or h == self.table_geom_id:
                if self.block_body_id not in (a, b):
                    self.table_hits += 1
                continue
            if self.tool_body_id in (a, b):
                fingers.update({a, b} & {self.wrist_body_id, self.stator_body_id, self.jaw_body_id})
            if self.block_body_id not in (a, b):
                continue
            other = b if a == self.block_body_id else a
            if other in (self.wrist_body_id, self.stator_body_id, self.jaw_body_id, self.tool_body_id):
                touch = True
                mj.mj_contactForce(m, d, i, w)
                # Force acting ON pusher/tool is opposite to force ON block
                sgn = 1.0 if a == self.block_body_id else -1.0
                f_w = c.frame.reshape(3, 3).T @ w[:3]
                force_xyz += sgn * f_w
                if other != self.tool_body_id:
                    self.bypass_contacts += 1

        # Include any direct external wrench applied to t_tool (for free-space release probes)
        force_xyz += d.xfrc_applied[self.tool_body_id, :3]

        # Grip integrity check (time-based, zero dt hardcoding!)
        has_stator = (self.wrist_body_id in fingers) or (self.stator_body_id in fingers)
        has_mover = self.jaw_body_id in fingers
        if has_stator and has_mover:
            self.gap_time_s = 0.0
        else:
            self.gap_time_s += self.dt
            self.max_gap_time_s = max(self.max_gap_time_s, self.gap_time_s)

        slip = float(np.linalg.norm(d.xpos[self.tool_body_id] - d.site_xpos[self.ee_site_id]))
        R_rel = d.xmat[self.tool_body_id].reshape(3, 3) @ d.xmat[self.wrist_body_id].reshape(3, 3).T
        ang = float(np.arccos(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)))
        self.max_slip_m = max(self.max_slip_m, slip)
        self.max_angle_rad = max(self.max_angle_rad, ang)
        if slip > 0.015 or ang > 0.35 or self.gap_time_s >= 0.05:
            self.grip_lost = True

        return touch, force_xyz

    def _active_feedback(self, data: mj.MjData, raw_truth: np.ndarray, dt: float) -> ForceEstimate:
        oracle_est = self.oracle.update(raw_truth, dt)
        self.last_oracle = oracle_est
        bias = np.asarray(self.scenario.ft_bias_xy, dtype=np.float64)
        noise = float(self.scenario.ft_noise_std)
        if self.estimator_type == "oracle":
            return oracle_est
        if self.estimator_type in ("residual", "residual_3d"):
            return self.residual_est.update(data, dt, rng=self._rng, noise_std=noise, bias_xy=bias)
        return self.gmo_est.update(data, dt, rng=self._rng, noise_std=noise, bias_xy=bias)

    def _apply_disturbance(self, t: float) -> None:
        sc = self.scenario
        self.data.xfrc_applied[self.block_body_id, :] = 0.0
        self.data.xfrc_applied[self.tool_body_id, :] = 0.0
        self.active_disturbance_xy[:] = 0.0

        if sc.disturbance_amp_N == 0.0:
            return
        t0 = sc.disturbance_t_start
        dur = sc.disturbance_duration
        if not (t0 <= t <= t0 + dur):
            return
        # Smooth sin^2 pulse
        amp = sc.disturbance_amp_N * float(np.sin(np.pi * (t - t0) / max(dur, 1e-6)) ** 2)
        if sc.disturbance_dir_mode == "lateral":
            u = self.planner.u
            d_xy = np.array([-u[1], u[0]], dtype=np.float64) * amp
            self.data.xfrc_applied[self.block_body_id, :2] = d_xy
            self.active_disturbance_xy = d_xy
        elif sc.disturbance_dir_mode == "opposing":
            u = self.planner.u
            d_xy = -u * amp
            self.data.xfrc_applied[self.block_body_id, :2] = d_xy
            self.active_disturbance_xy = d_xy
        elif sc.disturbance_dir_mode == "fixed":
            rad = np.deg2rad(sc.disturbance_angle_deg)
            d_xy = np.array([np.cos(rad), np.sin(rad)], dtype=np.float64) * amp
            self.data.xfrc_applied[self.tool_body_id, :2] = d_xy
            self.active_disturbance_xy = d_xy

    def reset(
        self,
        scenario: V4Scenario,
        seed: int = 0,
        initial_gains: np.ndarray | None = None,
    ) -> V4StepMetrics:
        self._rng = np.random.default_rng(seed)
        self.scenario = scenario
        mj.mj_resetData(self.model, self.data)

        # Configure block mass/inertia/size/friction/COM
        m_blk = float(scenario.mass)
        hx, hy, hz = [float(v) for v in scenario.size]
        lx, ly, lz = 2.0 * hx, 2.0 * hy, 2.0 * hz
        ix = m_blk * (ly * ly + lz * lz) / 12.0
        iy = m_blk * (lx * lx + lz * lz) / 12.0
        iz = m_blk * (lx * lx + ly * ly) / 12.0
        self.model.body_mass[self.block_body_id] = m_blk
        self.model.body_inertia[self.block_body_id] = [ix, iy, iz]
        self.model.body_ipos[self.block_body_id, :2] = scenario.com_offset
        self.model.geom_size[self.block_geom_id] = [hx, hy, hz]
        self.model.geom_aabb[self.block_geom_id, 3:] = [hx, hy, hz]
        self.model.geom_rbound[self.block_geom_id] = float(np.linalg.norm([hx, hy, hz]))
        self.set_surface_friction(scenario.friction)
        self.friction_shifted = False

        # Optional extra payload mounted on gripperStator (keeps t_tool mass clean)
        pay = float(scenario.extra_payload_kg)
        self.model.body_mass[self.stator_body_id] = self.base_stator_mass + pay
        self.model.body_inertia[self.stator_body_id] = (
            self.base_stator_inertia + 0.4 * pay * (0.025 ** 2)
        )

        # Target visual marker
        self.model.body_pos[self.target_body_id] = scenario.target_pos
        self.model.geom("target_ring").size[0] = scenario.tolerance
        mj.mj_setConst(self.model, self.data)

        # Reset planner
        if scenario.mode == "push":
            self.planner = V4PushPlanner(
                approach_speed=scenario.approach_speed,
                push_speed=scenario.push_speed,
            )
            self.nominal_pos = self.planner.reset(
                np.asarray(scenario.init_pos, dtype=np.float64),
                np.asarray(scenario.target_pos, dtype=np.float64),
                scenario.size,
                scenario.init_yaw,
            )
        else:
            self.planner = FreeSpaceProbePlanner(tracking=(scenario.mode == "payload"))
            self.nominal_pos = self.planner.reset()

        self.cmd_pos = self.nominal_pos.copy()

        # Place block cleanly (far away during free-space probes)
        if scenario.mode == "push":
            bx, by, bz = scenario.init_pos
            self.data.qpos[self.block_qpos_adr : self.block_qpos_adr + 3] = [bx, by, max(bz, hz)]
            self.data.qpos[self.block_qpos_adr + 3 : self.block_qpos_adr + 7] = yaw_to_quat(scenario.init_yaw)
        else:
            self.data.qpos[self.block_qpos_adr : self.block_qpos_adr + 3] = [0.85, 0.35, hz]
            self.data.qpos[self.block_qpos_adr + 3 : self.block_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.block_dof_adr : self.block_dof_adr + 6] = 0.0

        # Solve initial IK & align wrist roll
        q0 = self.planner.align(self.solve_ik(self.nominal_pos, self.home_q, n_iters=45), initial=True)
        self.data.qpos[:6] = q0
        self.data.qvel[:6] = 0.0
        self.data.qpos[6] = -0.117
        self.data.qvel[6] = 0.0
        self.data.ctrl[6] = 0.0
        self.q_des = q0.copy()
        self.dq_des = np.zeros(6, dtype=np.float64)
        mj.mj_forward(self.model, self.data)

        # Place free-body T-tool inside fingers before closing settle
        self.data.qpos[self.tool_qpos_adr : self.tool_qpos_adr + 3] = self.data.site_xpos[self.ee_site_id]
        self.data.qpos[self.tool_qpos_adr + 3 : self.tool_qpos_adr + 7] = self.data.xquat[self.wrist_body_id]
        self.data.qvel[self.tool_dof_adr : self.tool_dof_adr + 6] = 0.0
        self._apply_joint_cmd(q0, np.zeros(6), recompute_gravity=True)
        mj.mj_forward(self.model, self.data)

        # Reset controllers & estimators
        self.admittance.reset(initial_gains=initial_gains if initial_gains is not None else GAIN_INITIAL)
        self.oracle.reset()
        self.residual_est.reset(self.data)
        self.gmo_est.reset(self.data)

        # Time-based settle (0.04 s regardless of dt!)
        n_settle = max(1, int(round(0.04 / self.dt)))
        for s_i in range(n_settle):
            self._apply_joint_cmd(q0, np.zeros(6), recompute_gravity=(s_i % 4 == 0))
            mj.mj_step(self.model, self.data)
            self.residual_est.update(self.data, self.dt)
            self.gmo_est.update(self.data, self.dt)

        # Zero counters after settle
        self.episode_time = 0.0
        self.step_count = 0
        self.raw_peak_N = 0.0
        self.filt_peak_N = 0.0
        self.est_peak_N = 0.0
        self.est_err_sq = 0.0
        self.est_count = 0
        self.contact_count = 0
        self.in_contact = False
        self.prev_contact = False
        self.max_slip_m = 0.0
        self.max_angle_rad = 0.0
        self.gap_time_s = 0.0
        self.max_gap_time_s = 0.0
        self.table_hits = 0
        self.grip_lost = False
        self.bypass_contacts = 0
        self.speed_clips = 0
        self.workspace_clips = 0
        self.torque_sat_time_s = 0.0
        self.max_joint_speed = 0.0
        self.max_track_err_q = 0.0
        self.track_sq = 0.0
        self.offset_sq = 0.0
        self.jerk_sq = 0.0
        self.jerk_n = 0
        self.prev_ee_vel = self._ee_linvel()
        self.prev_ee_acc = np.zeros(3, dtype=np.float64)
        self.stable_time_s = 0.0
        self.protect_triggered = False
        self.protect_reason = ""
        self.last_est = ForceEstimate(np.zeros(3), np.zeros(3), np.zeros(6))
        self.last_oracle = ForceEstimate(np.zeros(3), np.zeros(3), np.zeros(6))
        return self.get_metrics()

    def _ee_linvel(self) -> np.ndarray:
        mj.mj_jacSite(self.model, self.data, self._jacp, None, self.ee_site_id)
        return self._jacp[:, :6] @ self.data.qvel[:6]

    def step_policy(self, action: np.ndarray, apply_action: bool = True) -> V4StepMetrics:
        """Advance one outer policy period (e.g. 20 ms at 50 Hz).

        Runs the inner loop (planner + admittance + DLS-IK + gravity FF) at `inner_freq_hz`
        (default 500 Hz) and MuJoCo + force estimation at 1/dt (default 2000 Hz).
        """
        dt_pol = self.policy_dt
        if apply_action:
            self.admittance.apply_gain_update(action, dt_policy=dt_pol)

        n_phys = max(1, int(round(dt_pol / self.dt)))
        inner_every = max(1, int(round((1.0 / self.inner_freq_hz) / self.dt)))
        inner_dt = inner_every * self.dt

        for sub in range(n_phys):
            # Optional mid-episode friction shift
            if (
                self.scenario.friction_shift_to is not None
                and not self.friction_shifted
                and self.episode_time >= self.scenario.friction_shift_time
            ):
                self.set_surface_friction(self.scenario.friction_shift_to)
                self.friction_shifted = True

            self._apply_disturbance(self.episode_time)

            # Inner control update (500 Hz default, or 50 Hz for ablation)
            if sub % inner_every == 0:
                bpos = self.data.qpos[self.block_qpos_adr : self.block_qpos_adr + 3]
                byaw = quat_to_yaw(self.data.qpos[self.block_qpos_adr + 3 : self.block_qpos_adr + 7])
                epos = self.data.site_xpos[self.ee_site_id]
                if isinstance(self.planner, V4PushPlanner):
                    self.nominal_pos = self.planner.step(
                        bpos, byaw, epos, self.last_est.filtered_xyz[:2], inner_dt, self.scenario.tolerance
                    )
                else:
                    self.nominal_pos = self.planner.step(dt=inner_dt)

                cmd = self.nominal_pos.copy()
                cmd[:2] = self.admittance.step(
                    self.nominal_pos[:2],
                    self.last_est.filtered_xyz[:2],
                    self.planner.u,
                    dt=inner_dt,
                    substeps=1,
                )
                clipped = np.clip(cmd, [0.13, -0.35, 0.025], [0.60, 0.35, 0.32])
                if np.any(clipped != cmd):
                    self.workspace_clips += 1
                self.cmd_pos = clipped

                q_ik = self.planner.align(self.solve_ik(self.cmd_pos, self.q_des, n_iters=3))
                dq_raw = q_ik - self.q_des
                max_dq = 2.5 * inner_dt
                dq = np.clip(dq_raw, -max_dq, max_dq)
                if float(np.max(np.abs(dq_raw - dq))) > 1e-7:
                    self.speed_clips += 1
                self.dq_des = dq / inner_dt
                self.q_des = np.clip(self.q_des + dq, self.joint_limits[:, 0], self.joint_limits[:, 1])

            self._apply_joint_cmd(
                self.q_des,
                self.dq_des,
                recompute_gravity=(sub % inner_every == 0),
            )
            mj.mj_step(self.model, self.data)
            self.episode_time += self.dt

            touch, raw_truth = self._read_contacts_and_truth()
            self.prev_contact = self.in_contact
            self.in_contact = touch
            if touch and not self.prev_contact:
                self.contact_count += 1

            est = self._active_feedback(self.data, raw_truth, self.dt)
            self.last_est = est

            # Metrics (unfiltered raw, 20 Hz filtered truth, and estimator)
            if touch or float(np.linalg.norm(raw_truth[:2])) > 0.2:
                rn = float(np.linalg.norm(raw_truth[:2]))
                fn = float(np.linalg.norm(self.last_oracle.filtered_xyz[:2]))
                en = float(np.linalg.norm(est.filtered_xyz[:2]))
                self.raw_peak_N = max(self.raw_peak_N, rn)
                self.filt_peak_N = max(self.filt_peak_N, fn)
                self.est_peak_N = max(self.est_peak_N, en)
                if touch:
                    diff = self.last_oracle.filtered_xyz[:2] - est.filtered_xyz[:2]
                    self.est_err_sq += float(diff @ diff)
                    self.est_count += 1

            # Safety checks (independent of force estimator alone!)
            js = float(np.max(np.abs(self.data.qvel[:6])))
            self.max_joint_speed = max(self.max_joint_speed, js)
            q_err = float(np.max(np.abs(self.q_des - self.data.qpos[:6])))
            self.max_track_err_q = max(self.max_track_err_q, q_err)
            if float(np.max(np.abs(self.data.actuator_force[:6]) / self.torque_limits)) >= 0.9999:
                self.torque_sat_time_s += self.dt
            if not self.protect_triggered:
                if js > 4.5:
                    self.protect_triggered = True
                    self.protect_reason = "joint_speed"
                elif q_err > 0.22:
                    self.protect_triggered = True
                    self.protect_reason = "tracking_error"
                elif float(np.linalg.norm(est.filtered_xyz[:2])) > 55.0:
                    self.protect_triggered = True
                    self.protect_reason = "est_force"

        self.step_count += 1
        m = self.get_metrics()
        # Policy-rate tracking/offset/jerk metrics
        tr = float(np.linalg.norm(m.ee_pos - m.cmd_pos))
        self.track_sq += tr * tr
        self.offset_sq += float(np.sum((m.cmd_pos[:2] - m.nominal_pos[:2]) ** 2))
        acc = (m.ee_vel - self.prev_ee_vel) / dt_pol
        if self.step_count > 1:
            jerk = float(np.linalg.norm(acc - self.prev_ee_acc) / dt_pol)
            self.jerk_sq += jerk * jerk
            self.jerk_n += 1
        self.prev_ee_vel = m.ee_vel.copy()
        self.prev_ee_acc = acc.copy()

        # Settling check for push tasks
        if self.scenario.mode == "push":
            dist = float(np.linalg.norm(m.target_pos[:2] - m.block_pos[:2]))
            settled = (
                self.planner.phase == "hold"
                and not self.in_contact
                and dist <= self.scenario.tolerance
                and float(np.linalg.norm(m.block_linvel)) < 0.012
                and float(np.linalg.norm(m.block_angvel)) < 0.15
            )
            self.stable_time_s = self.stable_time_s + dt_pol if settled else 0.0

        return m

    def get_metrics(self) -> V4StepMetrics:
        bpos = self.data.qpos[self.block_qpos_adr : self.block_qpos_adr + 3].copy()
        byaw = quat_to_yaw(self.data.qpos[self.block_qpos_adr + 3 : self.block_qpos_adr + 7])
        blv = self.data.qvel[self.block_dof_adr : self.block_dof_adr + 3].copy()
        bav = self.data.qvel[self.block_dof_adr + 3 : self.block_dof_adr + 6].copy()
        return V4StepMetrics(
            time=self.episode_time,
            ee_pos=self.data.site_xpos[self.ee_site_id].copy(),
            ee_vel=self._ee_linvel(),
            qpos=self.data.qpos[:6].copy(),
            qvel=self.data.qvel[:6].copy(),
            nominal_pos=self.nominal_pos.copy(),
            cmd_pos=self.cmd_pos.copy(),
            block_pos=bpos,
            block_yaw=byaw,
            block_linvel=blv,
            block_angvel=bav,
            target_pos=self.model.body_pos[self.target_body_id].copy(),
            est_force_xyz=self.last_est.filtered_xyz.copy(),
            est_force_raw_xyz=self.last_est.raw_xyz.copy(),
            true_force_xyz=self.last_oracle.filtered_xyz.copy(),
            in_contact=self.in_contact,
            phase=self.planner.phase,
            gains=self.admittance.gains.copy(),
            xe_xy=self.admittance.x_e.copy(),
            dxe_xy=self.admittance.dx_e.copy(),
            tank_norm=self.admittance.normalized_tank,
        )

    def episode_summary(self) -> dict[str, Any]:
        n = max(1, self.step_count)
        dist_cm = 100.0 * float(
            np.linalg.norm(
                self.model.body_pos[self.target_body_id, :2]
                - self.data.qpos[self.block_qpos_adr : self.block_qpos_adr + 2]
            )
        )
        est_rmse = float(np.sqrt(self.est_err_sq / self.est_count)) if self.est_count else 0.0
        return {
            "raw_peak_N": float(self.raw_peak_N),
            "filt_peak_N": float(self.filt_peak_N),
            "est_peak_N": float(self.est_peak_N),
            "est_rmse_N": est_rmse,
            "final_dist_cm": dist_cm,
            "tracking_mm": 1000.0 * float(np.sqrt(self.track_sq / n)),
            "offset_mm": 1000.0 * float(np.sqrt(self.offset_sq / n)),
            "jerk_rms": float(np.sqrt(self.jerk_sq / max(1, self.jerk_n))),
            "contact_count": int(self.contact_count),
            "slip_mm": 1000.0 * float(self.max_slip_m),
            "angle_deg": float(np.degrees(self.max_angle_rad)),
            "max_gap_ms": 1000.0 * float(self.max_gap_time_s),
            "table_hits": int(self.table_hits),
            "grip_lost": bool(self.grip_lost),
            "bypass_contacts": int(self.bypass_contacts),
            "passivity_clips": int(self.admittance.passivity_clips),
            "saturation_events": int(self.admittance.saturation_events),
            "torque_sat_ms": 1000.0 * float(self.torque_sat_time_s),
            "protect_triggered": bool(self.protect_triggered),
            "protect_reason": self.protect_reason,
            "steps": int(self.step_count),
        }
