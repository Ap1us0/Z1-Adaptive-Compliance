"""V4 8-Regime Adaptive Compliance Benchmark Suite.

Separate calibration set (for Fixed-Opt search & Frozen-RL mean gains) and
independent held-out evaluation set (never touched during tuning).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class V4Scenario:
    """Single deterministic evaluation/calibration scenario."""

    scenario_id: int
    regime: str
    mode: str = "push"  # "push" | "release" | "payload"
    mass: float = 0.85
    size: list[float] = field(default_factory=lambda: [0.045, 0.045, 0.035])
    friction: float = 0.40
    init_pos: list[float] = field(default_factory=lambda: [0.335, 0.0, 0.035])
    init_yaw: float = 0.0
    target_pos: list[float] = field(default_factory=lambda: [0.465, 0.0, 0.001])
    tolerance: float = 0.03
    com_offset: list[float] = field(default_factory=lambda: [0.0, 0.0])
    approach_speed: float = 0.09
    push_speed: float = 0.14
    # In-episode dynamic friction shift (for Friction-Shift stress test)
    friction_shift_to: float | None = None
    friction_shift_time: float = 1.0
    # External pulse disturbance (applied to block for push, or tool for release)
    disturbance_amp_N: float = 0.0
    disturbance_dir_mode: str = "none"  # "lateral" | "opposing" | "fixed"
    disturbance_angle_deg: float = 0.0
    disturbance_t_start: float = 0.7
    disturbance_duration: float = 0.5
    # Additional payload attached to gripper/tool (for Payload-Tracking)
    extra_payload_kg: float = 0.0
    # Sensor & delay Realism
    ft_noise_std: float = 0.0
    ft_bias_xy: list[float] = field(default_factory=lambda: [0.0, 0.0])
    action_delay_steps: int = 0
    max_steps: int = 260


def _clip_target(bx: float, by: float, dist: float, ang: float) -> tuple[float, float]:
    tx = float(np.clip(bx + dist * np.cos(ang), 0.23, 0.49))
    ty = float(np.clip(by + dist * np.sin(ang), -0.18, 0.18))
    return tx, ty


def build_v4_scenarios(split: str = "test", seed: int = 202604) -> list[V4Scenario]:
    """Build deterministic 8-regime benchmark suite.

    split == "calib": smaller set for Fixed-Opt grid search & Frozen-RL calibration.
    split == "test" : independent held-out set for final comparison.
    """
    assert split in ("calib", "test")
    rng = np.random.default_rng(seed if split == "test" else seed + 10000)
    scenarios: list[V4Scenario] = []
    sid = 0

    def add(sc: V4Scenario) -> None:
        nonlocal sid
        sc.scenario_id = sid
        sid += 1
        scenarios.append(sc)

    n_dir = 4 if split == "calib" else 8
    angles = np.linspace(-np.pi, np.pi, n_dir, endpoint=False) + (0.0 if split == "test" else 0.35)

    # 1. Light-Slippery (overshoot suppression)
    for ang in angles:
        bx, by = 0.335, float(rng.uniform(-0.02, 0.02))
        tx, ty = _clip_target(bx, by, 0.13, float(ang))
        add(
            V4Scenario(
                scenario_id=0,
                regime="Light-Slippery",
                mass=0.30,
                size=[0.038, 0.038, 0.030],
                friction=0.18,
                init_pos=[bx, by, 0.030],
                init_yaw=float(ang * 0.2),
                target_pos=[tx, ty, 0.001],
                approach_speed=0.10,
                push_speed=0.15,
            )
        )

    # 2. Heavy-Rough (sustained pushing against high friction)
    for ang in angles:
        bx, by = 0.335, float(rng.uniform(-0.02, 0.02))
        tx, ty = _clip_target(bx, by, 0.13, float(ang))
        add(
            V4Scenario(
                scenario_id=0,
                regime="Heavy-Rough",
                mass=2.20,
                size=[0.055, 0.050, 0.042],
                friction=0.78,
                init_pos=[bx, by, 0.042],
                init_yaw=float(ang * 0.2),
                target_pos=[tx, ty, 0.001],
                approach_speed=0.10,
                push_speed=0.15,
            )
        )

    # 3. High-Speed-Impact (fast approach 0.18-0.25 m/s into unknown mass/mu)
    n_imp = 4 if split == "calib" else 8
    for _ in range(n_imp):
        mass = float(rng.uniform(0.8, 2.5))
        mu = float(rng.uniform(0.30, 0.85))
        hx, hy, hz = 0.048, 0.048, 0.038
        bx, by = float(rng.uniform(0.32, 0.35)), float(rng.uniform(-0.03, 0.03))
        ang = float(rng.uniform(-np.pi, np.pi))
        tx, ty = _clip_target(bx, by, 0.13, ang)
        add(
            V4Scenario(
                scenario_id=0,
                regime="High-Speed-Impact",
                mass=mass,
                size=[hx, hy, hz],
                friction=mu,
                init_pos=[bx, by, hz],
                init_yaw=float(rng.uniform(-0.4, 0.4)),
                target_pos=[tx, ty, 0.001],
                approach_speed=float(rng.uniform(0.18, 0.25)),
                push_speed=float(rng.uniform(0.16, 0.22)),
            )
        )

    # 4. Friction-Shift (mid-push surface friction jump: 0.20 -> 0.82 or 0.82 -> 0.20)
    n_fs = 4 if split == "calib" else 8
    for k in range(n_fs):
        lo_to_hi = k % 2 == 0
        bx, by = 0.335, float(rng.uniform(-0.025, 0.025))
        ang = float(rng.uniform(-2.0, 2.0))
        tx, ty = _clip_target(bx, by, 0.14, ang)
        add(
            V4Scenario(
                scenario_id=0,
                regime="Friction-Shift",
                mass=float(rng.uniform(1.2, 2.0)),
                size=[0.048, 0.048, 0.038],
                friction=0.20 if lo_to_hi else 0.82,
                friction_shift_to=0.82 if lo_to_hi else 0.20,
                friction_shift_time=float(rng.uniform(0.75, 1.15)),
                init_pos=[bx, by, 0.038],
                init_yaw=float(rng.uniform(-0.35, 0.35)),
                target_pos=[tx, ty, 0.001],
                approach_speed=0.14,
                push_speed=0.16,
            )
        )

    # 5. Lateral-Disturbance (8-12 N lateral pulse during pushing)
    n_lat = 4 if split == "calib" else 8
    for k in range(n_lat):
        bx, by = 0.335, float(rng.uniform(-0.025, 0.025))
        ang = float(rng.uniform(-1.8, 1.8))
        tx, ty = _clip_target(bx, by, 0.13, ang)
        sign = 1.0 if k % 2 == 0 else -1.0
        add(
            V4Scenario(
                scenario_id=0,
                regime="Lateral-Disturbance",
                mass=float(rng.uniform(0.7, 1.6)),
                size=[0.045, 0.045, 0.036],
                friction=float(rng.uniform(0.30, 0.60)),
                init_pos=[bx, by, 0.036],
                init_yaw=float(rng.uniform(-0.3, 0.3)),
                target_pos=[tx, ty, 0.001],
                approach_speed=0.12,
                push_speed=0.15,
                disturbance_amp_N=sign * float(rng.uniform(8.0, 12.0)),
                disturbance_dir_mode="lateral",
                disturbance_t_start=float(rng.uniform(0.65, 0.95)),
                disturbance_duration=0.45,
            )
        )

    # 6. Opposing-Disturbance (10-16 N resisting pulse during pushing)
    n_opp = 4 if split == "calib" else 8
    for _ in range(n_opp):
        bx, by = 0.335, float(rng.uniform(-0.025, 0.025))
        ang = float(rng.uniform(-1.8, 1.8))
        tx, ty = _clip_target(bx, by, 0.13, ang)
        add(
            V4Scenario(
                scenario_id=0,
                regime="Opposing-Disturbance",
                mass=float(rng.uniform(0.8, 1.8)),
                size=[0.046, 0.046, 0.038],
                friction=float(rng.uniform(0.30, 0.65)),
                init_pos=[bx, by, 0.038],
                init_yaw=float(rng.uniform(-0.3, 0.3)),
                target_pos=[tx, ty, 0.001],
                approach_speed=0.12,
                push_speed=0.15,
                disturbance_amp_N=float(rng.uniform(10.0, 16.0)),
                disturbance_dir_mode="opposing",
                disturbance_t_start=float(rng.uniform(0.65, 0.95)),
                disturbance_duration=0.50,
            )
        )

    # 7. Force-Release (free-space hold + 4-direction 12 N pulse & release)
    rel_angles = [0.0, 90.0, 180.0, 270.0]
    for a_deg in rel_angles:
        add(
            V4Scenario(
                scenario_id=0,
                regime="Force-Release",
                mode="release",
                disturbance_amp_N=12.0,
                disturbance_dir_mode="fixed",
                disturbance_angle_deg=a_deg,
                disturbance_t_start=0.5,
                disturbance_duration=0.8,
                max_steps=160,  # 3.2 s
            )
        )

    # 8. Payload-Tracking (0 / 0.25 / 0.50 kg attached payload cosine tracking)
    for pay in [0.0, 0.25, 0.50]:
        add(
            V4Scenario(
                scenario_id=0,
                regime="Payload-Tracking",
                mode="payload",
                extra_payload_kg=pay,
                max_steps=150,  # 3.0 s
            )
        )

    return scenarios
