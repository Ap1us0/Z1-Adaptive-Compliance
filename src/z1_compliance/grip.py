"""V3 closed-jaw / friction-grasped paddle experiment. Separate truth and feedback."""

import mujoco as mj
import numpy as np
from z1_compliance.sim import Z1PushSim
from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.controllers import PlanarPushPlanner
from z1_compliance.sensors.ft_sensor import WrenchReading
from z1_compliance.utils import load_config


class Residual:
    """Planar estimate from joint states, actuator effort and robot dynamics.
    No contact or constraint readings. Ignore virtual wrench sensor channels.
    """

    def __init__(self, sim):
        self.s = sim
        self.reset()

    def reset(self):
        self.prev = self.s.data.qvel[:7].copy()
        self.f = np.zeros(3)
        self.t = -1.0
        self.ma = np.zeros(self.s.model.nv)
        self.acc = np.zeros_like(self.ma)
        self.j = np.zeros((3, len(self.ma)))

    def read(self, rng=None):
        s = self.s
        m, d = s.model, s.data
        if self.t != d.time:
            self.t = d.time
            dv = d.qvel[:7] - self.prev
            self.acc[:7] = dv / s.dt
            mj.mj_mulM(m, d, self.ma, self.acc)
            # implicitfast integrates the viscous terms at the end of the step.
            residual = (
                self.ma[:6]
                + d.qfrc_bias[:6]
                + m.dof_damping[:6] * d.qvel[:6]
                + m.dof_frictionloss[:6] * np.tanh(d.qvel[:6] / 0.018)
                - d.actuator_force[:6]
                - m.actuator_biasprm[:6, 2] * dv[:6]
            )
            self.prev[:] = d.qvel[:7]
            mj.mj_jacSite(m, d, self.j, None, s.ee_site_id)
            J = self.j[:2, :6]
            raw = np.linalg.solve(J @ J.T + 0.0016 * np.eye(2), J @ residual)
            if rng is not None and s.config.sensor.ft_noise_std_force:
                raw += rng.normal(0, s.config.sensor.ft_noise_std_force, 2)
            self.f[:2] += 0.022 * (raw - self.f[:2])
        return WrenchReading(np.zeros(3), np.zeros(3), self.f.copy(), np.zeros(3))


class GripSim(Z1PushSim):
    def make_feedback(self):
        self.tool = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, "t_tool")
        self.wrist = self.model.body("link06").id
        self.jaw = self.model.body("gripperMover").id
        return Residual(self)

    def initialize_tool(self):
        m, d = self.model, self.data
        d.qpos[6] = -0.117 if self.tool >= 0 else 0.0
        d.ctrl[6] = 0.0
        if self.tool >= 0:
            mj.mj_forward(m, d)
            adr = m.jnt_qposadr[m.joint("tool_free").id]
            d.qpos[adr : adr + 3] = d.site_xpos[self.ee_site_id]
            d.qpos[adr + 3 : adr + 7] = d.xquat[self.wrist]
        self.max_slip = self.max_angle = self.detach = self.gap = self.table_hits = 0
        self.truth = np.zeros(2)
        self.peak = self.raw_peak = self.err2 = self.count = 0
        self.time = -1.0
        self.any_contact = False
        self.bypass = 0
        self.lost = False
        self.fingers = 0

    def is_pusher_touching_block(self):
        m, d = self.model, self.data
        if self.time == d.time:
            return self.touch
        self.time = d.time
        touch = False
        force = np.zeros(2)
        fingers = set()
        self.bad_contact = False
        for i, c in enumerate(d.contact):
            g, h = c.geom
            a, b = m.geom_bodyid[g], m.geom_bodyid[h]
            if g == self.table_geom_id or h == self.table_geom_id:
                if self.block_body_id not in (a, b):
                    self.table_hits += 1
                continue
            if self.tool >= 0 and self.tool in (a, b):
                fingers.update({a, b} & {self.wrist, self.jaw})
            if self.block_body_id not in (a, b):
                continue
            other = b if a == self.block_body_id else a
            if other in (self.wrist, self.jaw, self.tool):
                touch = True
                w = np.empty(6)
                mj.mj_contactForce(m, d, i, w)
                force += (1 if a == self.block_body_id else -1) * (
                    c.frame.reshape(3, 3).T @ w[:3]
                )[:2]
                if self.tool >= 0 and other != self.tool:
                    self.bypass += 1
        self.touch = touch
        self.truth += 0.022 * (force - self.truth)
        if touch:
            self.peak = max(self.peak, np.linalg.norm(self.truth))
            self.raw_peak = max(self.raw_peak, np.linalg.norm(force))
            self.err2 += np.sum((self.truth - self.ft_sensor.f[:2]) ** 2)
            self.count += 1
        if self.tool >= 0:
            self.fingers = len(fingers)
            slip = np.linalg.norm(d.xpos[self.tool] - d.site_xpos[self.ee_site_id])
            R = d.xmat[self.tool] @ d.xmat[self.wrist]
            angle = np.arccos(np.clip((R - 1) / 2, -1, 1))
            self.max_slip = max(slip, self.max_slip)
            self.max_angle = max(angle, self.max_angle)
            self.gap = self.gap + 1 if len(fingers) < 2 else 0
            self.detach = max(self.detach, self.gap)
            self.lost |= bool(slip > 0.012 or angle > 0.35 or self.gap >= 100)
        return touch


class GripPlanner(PlanarPushPlanner):
    def __init__(self, t):
        super().__init__()
        self.t = t

    def reset(self, block, target, size, yaw):
        pose = super().reset(block, target, size, yaw)
        if self.t:
            self.z = pose[2] = max(self.z, 2 * size[2] - 0.025)
        return pose

    def behind(self, block, yaw):
        return super().behind(block, yaw) - (0 if self.t else 0.022) * self.u

    def step(self, state, dt, tol):
        # Stage changes use the estimate and planned normal gap, never a contact bit.
        from dataclasses import replace

        gap = (
            self.behind(state.block_pos, state.block_yaw) - state.ee_pos[:2]
        ) @ self.u
        return super().step(
            replace(
                state,
                in_contact=gap < 0.002
                and -state.wrench.force_world[:2] @ self.u > 0.45,
            ),
            dt,
            tol,
        )


class GripEnv(Z1CompliantPushEnv):
    def __init__(self, tool="t", **kwargs):
        assert tool in ("direct", "t")
        cfg = load_config()
        cfg.scene.timestep = 0.0005
        cfg.scene.control_substeps = 40
        cfg.scene.xml_path = f"assets/scenes/grip_{tool}.xml"
        super().__init__(config=cfg, sim_class=GripSim, **kwargs)
        self.planner = GripPlanner(tool == "t")

    def step(self, action):
        o, r, t, tr, k = super().step(action)
        s = self.sim
        if s.lost or s.table_hits:
            k.update(result="grip_loss" if s.lost else "table", is_success=False)
            t, tr, r = True, False, -15.0
        k.update(
            estimated_peak=k["peak_force"],
            peak_force=s.peak,
            raw_peak=s.raw_peak,
            slip_mm=s.max_slip * 1000,
            angle_deg=np.degrees(s.max_angle),
            gap_ms=s.detach * 0.5,
            force_rmse=(s.err2 / s.count) ** 0.5 if s.count else np.nan,
        )
        return o, r, t, tr, k
