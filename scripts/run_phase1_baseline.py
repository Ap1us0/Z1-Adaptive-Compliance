"""Phase 1 Baseline: Fixed-parameter Admittance Control across diverse pushing tasks.

Demonstrates why fixed (M, B, K) admittance parameters struggle across varying
block masses, friction coefficients, and arbitrary push directions:
  - Soft admittance: low force peaks on heavy/high-friction blocks, but slow / under-pushes.
  - Stiff admittance: pushes heavy blocks effectively, but causes large contact force spikes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from z1_compliance.controllers import AdmittanceParams
from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.utils import BlockConfig, TargetConfig

PRESETS = {
    "Fixed-Soft": (AdmittanceParams(1.5, 65, 500, 1.5, 70, 650), 1.0),
    "Fixed-Medium": (AdmittanceParams(1.5, 85, 900, 1.5, 90, 1050), 1.0),
    "Fixed-Stiff": (AdmittanceParams(1.5, 110, 1400, 1.5, 115, 1550), 1.0),
}


def build_benchmark_scenarios(n_random: int = 30, seed: int = 100) -> list[dict]:
    """Build deterministic benchmark suite covering light, nominal, heavy, and arbitrary directions."""
    rng = np.random.default_rng(seed)
    scenarios: list[dict] = []

    # 1. Structured regime scenarios (Light/Slippery, Nominal, Heavy/High-Friction)
    regimes = [
        ("Light-Slippery", 0.30, 0.18, [0.038, 0.038, 0.030]),
        ("Nominal", 0.85, 0.40, [0.045, 0.045, 0.035]),
        ("Heavy-Rough", 2.20, 0.78, [0.055, 0.050, 0.042]),
    ]
    angles = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    for r_name, mass, mu, size in regimes:
        for angle in angles:
            bx, by = 0.39, 0.0
            dist = 0.13
            tx = float(np.clip(bx + dist * np.cos(angle), 0.25, 0.55))
            ty = float(np.clip(by + dist * np.sin(angle), -0.22, 0.22))
            scenarios.append(
                {
                    "regime": r_name,
                    "block_cfg": BlockConfig(
                        mass=mass,
                        size=size,
                        friction=[mu, 0.005, 0.0001],
                        init_pos=[bx, by, size[2]],
                        init_yaw=float(angle * 0.25),
                    ),
                    "target_cfg": TargetConfig(pos=[tx, ty, 0.001], tolerance=0.03),
                }
            )

    # 2. Additional randomized arbitrary-direction OOD-like scenarios
    for _ in range(n_random):
        mass = float(rng.uniform(0.25, 2.50))
        mu = float(rng.uniform(0.15, 0.85))
        hx = float(rng.uniform(0.035, 0.058))
        hy = float(rng.uniform(0.035, 0.058))
        hz = float(rng.uniform(0.028, 0.044))
        bx = float(rng.uniform(0.35, 0.42))
        by = float(rng.uniform(-0.07, 0.07))
        yaw = float(rng.uniform(-0.785, 0.785))
        for _ in range(25):
            dist = float(rng.uniform(0.10, 0.17))
            ang = float(rng.uniform(-np.pi, np.pi))
            tx = bx + dist * np.cos(ang)
            ty = by + dist * np.sin(ang)
            if 0.25 <= tx <= 0.55 and -0.22 <= ty <= 0.22:
                break
        scenarios.append(
            {
                "regime": "Randomized-DR",
                "block_cfg": BlockConfig(
                    mass=mass,
                    size=[hx, hy, hz],
                    friction=[mu, 0.005, 0.0001],
                    init_pos=[bx, by, hz],
                    init_yaw=yaw,
                ),
                "target_cfg": TargetConfig(pos=[tx, ty, 0.001], tolerance=0.03),
            }
        )
    return scenarios


def evaluate_fixed_baselines(out_dir: Path) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    scenarios = build_benchmark_scenarios(n_random=30, seed=100)
    rows = []

    for name, (params, speed_scale) in PRESETS.items():
        env = Z1CompliantPushEnv(
            domain_randomization=False,
            max_steps=250,
            fixed_admittance=params,
            fixed_speed_scale=speed_scale,
        )
        for idx, sc in enumerate(scenarios):
            obs, info = env.reset(
                seed=idx,
                options={"block_cfg": sc["block_cfg"], "target_cfg": sc["target_cfg"]},
            )
            ep_ret = 0.0
            for _ in range(250):
                obs, r, terminated, truncated, info = env.step(
                    np.zeros(4, dtype=np.float32)
                )
                ep_ret += r
                if terminated or truncated:
                    break
            rows.append(
                {
                    "method": name,
                    "scenario_id": idx,
                    "regime": sc["regime"],
                    "mass": sc["block_cfg"].mass,
                    "friction": sc["block_cfg"].friction[0],
                    "return": ep_ret,
                    "success": int(info["is_success"]),
                    "final_dist": info["dist_to_target"],
                    "peak_force": info["peak_force"],
                    "mean_force": info["mean_force"],
                    "jerk_rms": info["jerk_rms"],
                    "steps": info["steps"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "phase1_baseline_episodes.csv", index=False)

    summary = (
        df.groupby(["method", "regime"])
        .agg(
            success_rate=("success", "mean"),
            final_dist_cm=("final_dist", lambda s: 100.0 * s.mean()),
            peak_force_N=("peak_force", "mean"),
            mean_force_N=("mean_force", "mean"),
            jerk_rms_m_s3=("jerk_rms", "mean"),
            mean_return=("return", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "phase1_baseline_summary.csv", index=False)
    print("=== Phase 1 Fixed Admittance Baseline Summary ===")
    print(summary.to_string(index=False))
    return df


if __name__ == "__main__":
    evaluate_fixed_baselines(Path(__file__).resolve().parents[1]/"outputs/v2/phase1")
