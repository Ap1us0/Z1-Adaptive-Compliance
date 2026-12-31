"""Configuration dataclasses and YAML loader for Z1-Adaptive-Compliance."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass
class SceneSettings:
    xml_path: str = "assets/scenes/z1_push_scene.xml"
    timestep: float = 0.002
    control_substeps: int = 10
    arm_home_qpos: list[float] = field(
        default_factory=lambda: [0.0, 1.45, -1.10, 1.2208, 0.0, 0.0]
    )

    def resolved_xml_path(self) -> Path:
        p = Path(self.xml_path)
        if p.is_absolute():
            return p
        return PROJECT_ROOT / p


@dataclass
class BlockConfig:
    mass: float = 0.8
    size: list[float] = field(default_factory=lambda: [0.045, 0.045, 0.035])
    friction: list[float] = field(default_factory=lambda: [0.40, 0.005, 0.0001])
    init_pos: list[float] = field(default_factory=lambda: [0.38, 0.0, 0.035])
    init_yaw: float = 0.0


@dataclass
class TargetConfig:
    pos: list[float] = field(default_factory=lambda: [0.50, 0.10, 0.001])
    tolerance: float = 0.03


@dataclass
class SensorConfig:
    ft_noise_std_force: float = 0.0
    ft_noise_std_torque: float = 0.0
    ft_lowpass_alpha: float = 0.25
    gravity_compensation: bool = True


@dataclass
class DomainRandomizationConfig:
    enabled: bool = False
    mass_range: list[float] = field(default_factory=lambda: [0.25, 2.50])
    size_xy_range: list[float] = field(default_factory=lambda: [0.035, 0.060])
    size_z_range: list[float] = field(default_factory=lambda: [0.028, 0.045])
    friction_range: list[float] = field(default_factory=lambda: [0.15, 0.85])
    init_x_range: list[float] = field(default_factory=lambda: [0.34, 0.42])
    init_y_range: list[float] = field(default_factory=lambda: [-0.08, 0.08])
    init_yaw_range: list[float] = field(default_factory=lambda: [-0.785, 0.785])
    target_dist_range: list[float] = field(default_factory=lambda: [0.10, 0.18])
    target_angle_range: list[float] = field(default_factory=lambda: [-3.14159, 3.14159])
    ft_noise_force_range: list[float] = field(default_factory=lambda: [0.0, 0.35])
    action_delay_steps_range: list[int] = field(default_factory=lambda: [0, 1])


@dataclass
class SimConfig:
    scene: SceneSettings = field(default_factory=SceneSettings)
    block: BlockConfig = field(default_factory=BlockConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    domain_randomization: DomainRandomizationConfig = field(
        default_factory=DomainRandomizationConfig
    )


def _merge_dataclass(cls: type, data: Optional[dict[str, Any]]) -> Any:
    if not data:
        return cls()
    valid_fields = {f for f in cls.__dataclass_fields__}
    filtered = {k: v for k, v in data.items() if k in valid_fields}
    return cls(**filtered)


def load_config(path: Optional[str | Path] = None) -> SimConfig:
    """Load SimConfig from a YAML file (defaults to configs/default_scene.yaml)."""
    if path is None:
        cfg_path = PROJECT_ROOT / "configs" / "default_scene.yaml"
    else:
        cfg_path = Path(path)
        if not cfg_path.is_absolute():
            cfg_path = PROJECT_ROOT / cfg_path

    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return SimConfig(
        scene=_merge_dataclass(SceneSettings, raw.get("scene")),
        block=_merge_dataclass(BlockConfig, raw.get("block")),
        target=_merge_dataclass(TargetConfig, raw.get("target")),
        sensor=_merge_dataclass(SensorConfig, raw.get("sensor")),
        domain_randomization=_merge_dataclass(
            DomainRandomizationConfig, raw.get("domain_randomization")
        ),
    )


def yaw_to_quat(yaw: float) -> np.ndarray:
    """Convert yaw angle (rad) about +Z into MuJoCo quaternion [w, x, y, z]."""
    half = 0.5 * yaw
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def quat_to_yaw(quat: np.ndarray) -> float:
    """Extract yaw angle (rad) about +Z from MuJoCo quaternion [w, x, y, z]."""
    w, x, y, z = quat
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(siny_cosp, cosy_cosp))
