"""6-Axis Force/Torque sensor abstraction (MuJoCo + Sim2Real-ready interface)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import mujoco
import numpy as np

from z1_compliance.utils.config import SensorConfig


@dataclass
class WrenchReading:
    """6D force/torque reading in both sensor-local and world frames."""

    force_local: np.ndarray   # (3,) N in ft_sensor_site frame
    torque_local: np.ndarray  # (3,) Nm in ft_sensor_site frame
    force_world: np.ndarray   # (3,) N in world frame (external force ON pusher)
    torque_world: np.ndarray  # (3,) Nm in world frame


class WristFTSensor:
    """Reads 6-axis wrench from MuJoCo wrist F/T site with optional gravity comp, LPF & noise.

    In MuJoCo, `<force>` and `<torque>` sensors on a site inside body `pusher_tool`
    measure the reaction force/torque exerted BY the parent (`link06`) ON the child (`pusher_tool`)
    expressed in the site's local frame. Thus:
      - In static equilibrium under gravity with no contact, F_sensor ≈ -m_tool * g (upward).
      - When an external contact force F_ext acts on the pusher, F_sensor = -m_tool * g - F_ext.
      - Therefore, external contact force acting ON the pusher is:
            F_ext_world = -(R_site @ F_sensor + m_tool * g_world)
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        config: SensorConfig,
        force_sensor_name: str = "ee_force",
        torque_sensor_name: str = "ee_torque",
        site_name: str = "ft_sensor_site",
        tool_body_name: str = "pusher_tool",
    ) -> None:
        self.model = model
        self.data = data
        self.config = config

        self.site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
        self.tool_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tool_body_name)
        self.force_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, force_sensor_name
        )
        self.torque_sensor_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_SENSOR, torque_sensor_name
        )

        self.force_adr = int(model.sensor_adr[self.force_sensor_id])
        self.torque_adr = int(model.sensor_adr[self.torque_sensor_id])
        self.tool_mass = float(model.body_mass[self.tool_body_id])

        self._filtered_force_world = np.zeros(3, dtype=np.float64)
        self._filtered_torque_world = np.zeros(3, dtype=np.float64)
        self._initialized = False

    def reset(self) -> None:
        self._filtered_force_world[:] = 0.0
        self._filtered_torque_world[:] = 0.0
        self._initialized = False

    def read(self, rng: Optional[np.random.Generator] = None) -> WrenchReading:
        f_local = self.data.sensordata[self.force_adr : self.force_adr + 3].copy()
        t_local = self.data.sensordata[self.torque_adr : self.torque_adr + 3].copy()

        # Rotate into world frame
        r_site = self.data.site_xmat[self.site_id].reshape(3, 3)
        f_world_raw = r_site @ f_local
        t_world_raw = r_site @ t_local

        if self.config.gravity_compensation:
            # External contact force acting ON pusher_tool:
            # In MuJoCo force sensor convention: f_sensor_world = -F_ext - m * g
            # So F_ext = -f_sensor_world - m * g
            g_world = self.model.opt.gravity
            f_ext_world = -f_world_raw - self.tool_mass * g_world
            # Subtract gravity torque around sensor origin
            com_offset_world = (
                self.data.xipos[self.tool_body_id] - self.data.site_xpos[self.site_id]
            )
            t_grav_world = np.cross(com_offset_world, self.tool_mass * g_world)
            t_ext_world = -t_world_raw - t_grav_world
        else:
            f_ext_world = -f_world_raw
            t_ext_world = -t_world_raw

        # Optional measurement noise (for Domain Randomization / Sim2Real robustness)
        if rng is not None:
            if self.config.ft_noise_std_force > 0.0:
                f_ext_world = f_ext_world + rng.normal(
                    0.0, self.config.ft_noise_std_force, size=3
                )
            if self.config.ft_noise_std_torque > 0.0:
                t_ext_world = t_ext_world + rng.normal(
                    0.0, self.config.ft_noise_std_torque, size=3
                )

        # Exponential low-pass filter
        alpha = float(np.clip(self.config.ft_lowpass_alpha, 0.01, 1.0))
        if not self._initialized:
            self._filtered_force_world = f_ext_world.copy()
            self._filtered_torque_world = t_ext_world.copy()
            self._initialized = True
        else:
            self._filtered_force_world = (
                alpha * f_ext_world + (1.0 - alpha) * self._filtered_force_world
            )
            self._filtered_torque_world = (
                alpha * t_ext_world + (1.0 - alpha) * self._filtered_torque_world
            )

        return WrenchReading(
            force_local=f_local,
            torque_local=t_local,
            force_world=self._filtered_force_world.copy(),
            torque_world=self._filtered_torque_world.copy(),
        )
