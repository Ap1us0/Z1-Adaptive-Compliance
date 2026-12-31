"""Core MuJoCo simulation wrapper for Unitree Z1 planar pushing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from z1_compliance.sensors.ft_sensor import WrenchReading, WristFTSensor
from z1_compliance.utils.config import (
    BlockConfig,
    SimConfig,
    TargetConfig,
    load_config,
    quat_to_yaw,
    yaw_to_quat,
)


@dataclass
class SimState:
    time: float
    qpos: np.ndarray  # (6,) arm joint positions
    qvel: np.ndarray  # (6,) arm joint velocities
    ctrl: np.ndarray  # (6,) actuator commands
    actuator_force: np.ndarray  # (6,) joint actuator torques
    ee_pos: np.ndarray  # (3,) pusher tip world pos
    ee_mat: np.ndarray  # (3, 3) pusher tip world rotation
    ee_vel: np.ndarray  # (3,) pusher tip world linear vel
    wrench: WrenchReading  # 6D F/T sensor reading
    block_pos: np.ndarray  # (3,) block center world pos
    block_quat: np.ndarray  # (4,) block quaternion [w, x, y, z]
    block_yaw: float  # block yaw angle (rad)
    block_linvel: np.ndarray  # (3,) block linear velocity
    block_angvel: np.ndarray  # (3,) block angular velocity
    target_pos: np.ndarray  # (3,) target center world pos
    in_contact: bool  # whether pusher is in contact with block


class Z1PushSim:
    """Modular MuJoCo simulation for Unitree Z1 planar compliant pushing."""

    ARM_JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6")

    def __init__(self, config: SimConfig | str | Path | None = None) -> None:
        if config is None or isinstance(config, (str, Path)):
            self.config = load_config(config)
        else:
            self.config = config

        xml_path = self.config.scene.resolved_xml_path()
        if not xml_path.exists():
            raise FileNotFoundError(f"Scene XML not found: {xml_path}")

        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.model.opt.timestep = float(self.config.scene.timestep)
        self.data = mujoco.MjData(self.model)

        # Cache IDs
        self.arm_joint_ids = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
                for n in self.ARM_JOINT_NAMES
            ],
            dtype=np.int32,
        )
        self.arm_qpos_adr = np.array(
            [self.model.jnt_qposadr[jid] for jid in self.arm_joint_ids], dtype=np.int32
        )
        self.arm_dof_adr = np.array(
            [self.model.jnt_dofadr[jid] for jid in self.arm_joint_ids], dtype=np.int32
        )
        self.joint_limits = self.model.jnt_range[self.arm_joint_ids].copy()

        self.ee_site_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_tip"
        )
        self.block_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "push_block"
        )
        self.block_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "block_geom"
        )
        self.block_joint_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, "block_freejoint"
        )
        self.block_qpos_adr = int(self.model.jnt_qposadr[self.block_joint_id])
        self.block_dof_adr = int(self.model.jnt_dofadr[self.block_joint_id])

        self.target_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "target_zone"
        )
        self.table_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top"
        )
        self.pusher_tip_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_tip"
        )
        self.pusher_shaft_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "pusher_shaft"
        )

        # Sensors
        self.ft_sensor = self.make_feedback()

        # Active randomized / privileged parameters for current episode
        self.current_block_cfg = BlockConfig(
            mass=self.config.block.mass,
            size=list(self.config.block.size),
            friction=list(self.config.block.friction),
            init_pos=list(self.config.block.init_pos),
            init_yaw=float(self.config.block.init_yaw),
        )
        self.current_target_cfg = TargetConfig(
            pos=list(self.config.target.pos),
            tolerance=float(self.config.target.tolerance),
        )
        self.current_action_delay = 0
        self._rng = np.random.default_rng(0)

        self.reset()

    def make_feedback(self):
        return WristFTSensor(self.model,self.data,self.config.sensor)

    def initialize_tool(self):
        pass

    @property
    def dt(self) -> float:
        return float(self.model.opt.timestep)

    @property
    def control_dt(self) -> float:
        return float(self.model.opt.timestep * self.config.scene.control_substeps)

    def apply_block_config(self, block_cfg: BlockConfig) -> None:
        """Dynamically update block mass, inertia, size, and friction in MjModel."""
        mass = float(block_cfg.mass)
        hx, hy, hz = [float(v) for v in block_cfg.size]
        # Exact solid rectangular prism inertia: I_x = m/12 * ((2*hy)^2 + (2*hz)^2)
        lx, ly, lz = 2.0 * hx, 2.0 * hy, 2.0 * hz
        ix = mass * (ly * ly + lz * lz) / 12.0
        iy = mass * (lx * lx + lz * lz) / 12.0
        iz = mass * (lx * lx + ly * ly) / 12.0

        self.model.body_mass[self.block_body_id] = mass
        self.model.body_inertia[self.block_body_id] = np.array([ix, iy, iz])
        self.model.geom_size[self.block_geom_id] = np.array([hx, hy, hz])
        self.model.geom_aabb[self.block_geom_id, 3:] = [hx, hy, hz]
        self.model.geom_rbound[self.block_geom_id] = np.linalg.norm([hx, hy, hz])
        self.model.geom_friction[self.block_geom_id] = np.array(
            block_cfg.friction, dtype=np.float64
        )
        # Keep table friction aligned with block sliding friction so effective
        # contact friction (MuJoCo takes max of pair) is controlled cleanly
        self.model.geom_friction[self.table_geom_id, 0] = float(block_cfg.friction[0])
        # Recompute MuJoCo derived inertia/weight constants after mass/inertia edits!
        mujoco.mj_setConst(self.model, self.data)
        self.current_block_cfg = block_cfg

    def apply_target_config(self, target_cfg: TargetConfig) -> None:
        """Update visual target zone position on the tabletop."""
        pos = np.array(target_cfg.pos, dtype=np.float64)
        self.model.body_pos[self.target_body_id] = pos
        self.model.geom("target_ring").size[0] = target_cfg.tolerance
        self.current_target_cfg = target_cfg

    def sample_domain_randomization(
        self, rng: np.random.Generator | None = None
    ) -> dict[str, Any]:
        """Sample randomized physical & task parameters; returns privileged dict."""
        r = rng if rng is not None else self._rng
        dr = self.config.domain_randomization

        mass = float(r.uniform(*dr.mass_range))
        hx = float(r.uniform(*dr.size_xy_range))
        hy = float(r.uniform(*dr.size_xy_range))
        hz = float(r.uniform(*dr.size_z_range))
        mu = float(r.uniform(*dr.friction_range))

        init_x = float(r.uniform(*dr.init_x_range))
        init_y = float(r.uniform(*dr.init_y_range))
        init_yaw = float(r.uniform(*dr.init_yaw_range))

        # Sample arbitrary-direction target within safe reachable tabletop workspace
        for _ in range(30):
            dist = float(r.uniform(*dr.target_dist_range))
            angle = float(r.uniform(*dr.target_angle_range))
            tx = init_x + dist * np.cos(angle)
            ty = init_y + dist * np.sin(angle)
            if 0.24 <= tx <= 0.56 and -0.24 <= ty <= 0.24:
                break
        else:
            tx = float(np.clip(init_x + 0.12, 0.26, 0.54))
            ty = float(np.clip(init_y, -0.20, 0.20))

        ft_noise = float(r.uniform(*dr.ft_noise_force_range))
        delay_low, delay_high = dr.action_delay_steps_range
        action_delay = int(r.integers(delay_low, delay_high + 1))

        block_cfg = BlockConfig(
            mass=mass,
            size=[hx, hy, hz],
            friction=[mu, 0.005, 0.0001],
            init_pos=[init_x, init_y, hz],
            init_yaw=init_yaw,
        )
        target_cfg = TargetConfig(
            pos=[tx, ty, 0.001],
            tolerance=self.config.target.tolerance,
        )
        self.apply_block_config(block_cfg)
        self.apply_target_config(target_cfg)
        self.config.sensor.ft_noise_std_force = ft_noise
        self.current_action_delay = action_delay

        return self.get_privileged_params()

    def get_privileged_params(self) -> dict[str, Any]:
        """Return exact ground-truth physical parameters (for Asymmetric Critic)."""
        return {
            "mass": float(self.current_block_cfg.mass),
            "size": np.array(self.current_block_cfg.size, dtype=np.float64),
            "friction": float(self.current_block_cfg.friction[0]),
            "ft_noise_std": float(self.config.sensor.ft_noise_std_force),
            "action_delay": int(self.current_action_delay),
        }

    def reset(
        self,
        qpos: np.ndarray | None = None,
        block_cfg: BlockConfig | None = None,
        target_cfg: TargetConfig | None = None,
        randomize: bool | None = None,
        rng: np.random.Generator | None = None,
        settle_steps: int = 20,
    ) -> SimState:
        """Reset simulation state, applying config or domain randomization."""
        if rng is not None:
            self._rng = rng

        mujoco.mj_resetData(self.model, self.data)

        do_rand = (
            self.config.domain_randomization.enabled
            if randomize is None
            else bool(randomize)
        )
        if do_rand:
            self.sample_domain_randomization(self._rng)
        else:
            self.apply_block_config(block_cfg or self.config.block)
            self.apply_target_config(target_cfg or self.config.target)
            self.current_action_delay = 0

        # Set arm joints
        home_q = (
            np.asarray(qpos, dtype=np.float64)
            if qpos is not None
            else np.asarray(self.config.scene.arm_home_qpos, dtype=np.float64)
        )
        home_q = np.clip(home_q, self.joint_limits[:, 0], self.joint_limits[:, 1])
        self.data.qpos[self.arm_qpos_adr] = home_q
        self.data.qvel[self.arm_dof_adr] = 0.0
        self.data.ctrl[:6] = home_q

        # Set block pose resting cleanly on z = hz
        bx, by, bz = self.current_block_cfg.init_pos
        hz = self.current_block_cfg.size[2]
        bz = max(float(bz), float(hz))
        b_quat = yaw_to_quat(self.current_block_cfg.init_yaw)
        self.data.qpos[self.block_qpos_adr : self.block_qpos_adr + 3] = [bx, by, bz]
        self.data.qpos[self.block_qpos_adr + 3 : self.block_qpos_adr + 7] = b_quat
        self.data.qvel[self.block_dof_adr : self.block_dof_adr + 6] = 0.0

        self.initialize_tool()
        mujoco.mj_forward(self.model, self.data)
        self.ft_sensor.reset()

        # Brief settling so contacts and F/T filter stabilize
        for _ in range(settle_steps):
            mujoco.mj_step(self.model, self.data)
            self.ft_sensor.read(rng=None)

        return self.get_state()

    def set_joint_target(self, q_target: np.ndarray) -> np.ndarray:
        """Clip and apply 6-DoF joint position targets to Z1 actuators."""
        q_cmd = np.clip(
            np.asarray(q_target, dtype=np.float64),
            self.joint_limits[:, 0],
            self.joint_limits[:, 1],
        )
        self.data.ctrl[:6] = q_cmd
        return q_cmd

    def step(self, n_substeps: int | None = None, start_ctrl=None) -> SimState:
        """Advance physics by n_substeps (defaults to config.scene.control_substeps)."""
        steps = (
            self.config.scene.control_substeps
            if n_substeps is None
            else int(n_substeps)
        )
        self.step_peak = self.step_force = 0.0
        if getattr(self, "trace_commands", False):
            self.command_trace = []
        self.max_joint_speed = 0.0
        self.max_torque_ratio = 0.0
        goal = self.data.ctrl[:6].copy()
        if start_ctrl is not None:
            ramp = np.linspace(start_ctrl, goal, steps + 1)[1:]
        for j in range(steps):
            if start_ctrl is not None:
                self.data.ctrl[:6] = ramp[j]
            mujoco.mj_step(self.model, self.data)
            wrench = self.ft_sensor.read(rng=self._rng)
            if getattr(self, "trace_commands", False):
                # Affine position actuators. MuJoCo length/velocity are pre-integration.
                m, d = self.model, self.data
                raw = (
                    m.actuator_gainprm[:6, 0] * d.ctrl[:6]
                    + m.actuator_biasprm[:6, 0]
                    + m.actuator_biasprm[:6, 1] * d.actuator_length[:6]
                    + m.actuator_biasprm[:6, 2] * d.actuator_velocity[:6]
                )
                self.command_trace.append((d.time, raw, d.actuator_force[:6].copy()))
            self.max_joint_speed = max(
                self.max_joint_speed, max(abs(self.data.qvel[:6]))
            )
            self.max_torque_ratio = max(
                self.max_torque_ratio,
                max(
                    abs(self.data.actuator_force[:6])
                    / self.model.actuator_forcerange[:6, 1]
                ),
            )
            fx, fy = wrench.force_world[:2]
            force = (fx * fx + fy * fy) ** 0.5
            self.step_force = max(self.step_force, force)
            if self.is_pusher_touching_block():
                self.step_peak = max(self.step_peak, force)
        return self.get_state(wrench)

    def is_pusher_touching_block(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (
                g1 == self.block_geom_id
                and g2 in (self.pusher_tip_geom_id, self.pusher_shaft_geom_id)
            ) or (
                g2 == self.block_geom_id
                and g1 in (self.pusher_tip_geom_id, self.pusher_shaft_geom_id)
            ):
                return True
        return False

    def get_ee_jacobian(self) -> tuple[np.ndarray, np.ndarray]:
        """Compute 3x6 linear and 3x6 angular Jacobians for ee_tip in world frame."""
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.ee_site_id)
        return jacp[:, self.arm_dof_adr], jacr[:, self.arm_dof_adr]

    def get_state(self, wrench=None) -> SimState:
        qpos = self.data.qpos[self.arm_qpos_adr].copy()
        qvel = self.data.qvel[self.arm_dof_adr].copy()
        ctrl = self.data.ctrl[:6].copy()
        act_force = self.data.actuator_force[:6].copy()

        ee_pos = self.data.site_xpos[self.ee_site_id].copy()
        ee_mat = self.data.site_xmat[self.ee_site_id].reshape(3, 3).copy()
        jacp, _ = self.get_ee_jacobian()
        ee_vel = jacp @ qvel

        if wrench is None:
            wrench = self.ft_sensor.read(rng=self._rng)

        b_pos = self.data.qpos[self.block_qpos_adr : self.block_qpos_adr + 3].copy()
        b_quat = self.data.qpos[
            self.block_qpos_adr + 3 : self.block_qpos_adr + 7
        ].copy()
        b_yaw = quat_to_yaw(b_quat)
        b_linvel = self.data.qvel[self.block_dof_adr : self.block_dof_adr + 3].copy()
        b_angvel = self.data.qvel[
            self.block_dof_adr + 3 : self.block_dof_adr + 6
        ].copy()
        t_pos = self.model.body_pos[self.target_body_id].copy()

        return SimState(
            time=float(self.data.time),
            qpos=qpos,
            qvel=qvel,
            ctrl=ctrl,
            actuator_force=act_force,
            ee_pos=ee_pos,
            ee_mat=ee_mat,
            ee_vel=ee_vel,
            wrench=wrench,
            block_pos=b_pos,
            block_quat=b_quat,
            block_yaw=b_yaw,
            block_linvel=b_linvel,
            block_angvel=b_angvel,
            target_pos=t_pos,
            in_contact=self.is_pusher_touching_block(),
        )

    def inspect_model(self) -> dict[str, Any]:
        """Return structured audit report of Z1 joints, limits, masses, inertias, actuators."""
        joints = []
        for name, jid in zip(self.ARM_JOINT_NAMES, self.arm_joint_ids):
            joints.append(
                {
                    "name": name,
                    "axis": self.model.jnt_axis[jid].tolist(),
                    "range_rad": self.model.jnt_range[jid].tolist(),
                    "damping": float(
                        self.model.dof_damping[self.model.jnt_dofadr[jid]]
                    ),
                }
            )
        bodies = []
        for bid in range(1, self.model.nbody):
            bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, bid)
            bodies.append(
                {
                    "name": bname,
                    "mass": float(self.model.body_mass[bid]),
                    "inertia": self.model.body_inertia[bid].tolist(),
                }
            )
        actuators = []
        for aid in range(self.model.nu):
            aname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aid)
            actuators.append(
                {
                    "name": aname,
                    "ctrlrange": self.model.actuator_ctrlrange[aid].tolist(),
                    "forcerange": self.model.actuator_forcerange[aid].tolist(),
                }
            )
        return {
            "nq": int(self.model.nq),
            "nv": int(self.model.nv),
            "nu": int(self.model.nu),
            "nsensor": int(self.model.nsensor),
            "timestep": float(self.model.opt.timestep),
            "joints": joints,
            "bodies": bodies,
            "actuators": actuators,
        }
