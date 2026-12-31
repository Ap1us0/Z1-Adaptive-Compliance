"""Unified V4 9-method evaluator across all 8 adaptive regimes.

Methods supported:
  - Fixed-Soft, Fixed-Medium, Fixed-Stiff, Fixed-Opt (loaded from stage2 json)
  - Rule-Based (classical adaptive admittance baseline)
  - Frozen-RL (mean gains calibrated on calib split, then frozen on test split)
  - Standard SAC, Symmetric SAC+DR, Asymmetric SAC+DR (from trained checkpoints)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from z1_compliance.v4.admittance import V4_FIXED_PRESETS
from z1_compliance.v4.benchmarks import V4Scenario, build_v4_scenarios
from z1_compliance.v4.env import Z1V4PushEnv
from z1_compliance.v4.rule_based import RuleBasedAdaptivePolicy
from z1_compliance.v4.sac_v4 import SACV4Agent

ROOT = Path(__file__).resolve().parents[1]


def run_policy_on_scenarios(
    env: Z1V4PushEnv,
    scenarios: list[V4Scenario],
    method_name: str,
    policy_kind: str,  # "fixed" | "rule" | "sac"
    fixed_gains: np.ndarray | None = None,
    agent: SACV4Agent | None = None,
) -> pd.DataFrame:
    rule = RuleBasedAdaptivePolicy()
    rows = []
    for sc in scenarios:
        env.fixed_gains = None if policy_kind != "fixed" else np.asarray(fixed_gains, dtype=np.float64)
        obs, _ = env.reset(seed=540000 + sc.scenario_id, options={"scenario": sc})
        rule.reset()
        gains_trace = []
        ep_ret = 0.0
        for _ in range(sc.max_steps):
            if policy_kind == "fixed":
                act = np.zeros(4, dtype=np.float64)
            elif policy_kind == "rule":
                m = env._last_metrics
                df_xy = (m.est_force_xyz[:2] - env._prev_force_xy) / max(env.sim.policy_dt, 1e-6)
                act = rule.act(m.est_force_xyz[:2], df_xy, m.xe_xy, m.gains, env.sim.planner.u)
            else:
                act = agent.select_action(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            ep_ret += r
            gains_trace.append(info["gains"])
            if term or trunc:
                break

        G = np.asarray(gains_trace)
        rows.append(
            {
                "method": method_name,
                "scenario_id": sc.scenario_id,
                "regime": sc.regime,
                "mode": sc.mode,
                "mass": sc.mass,
                "mu": sc.friction,
                "approach_speed": sc.approach_speed,
                "success": int(info["is_success"]) if sc.mode == "push" else 1,
                "result": info["result"] if sc.mode == "push" else "probe_done",
                "return": ep_ret,
                "raw_peak_N": info["raw_peak_N"],
                "filt_peak_N": info["filt_peak_N"],
                "est_peak_N": info["est_peak_N"],
                "est_rmse_N": info["est_rmse_N"],
                "final_dist_cm": info["final_dist_cm"],
                "tracking_mm": info["tracking_mm"],
                "offset_mm": info["offset_mm"],
                "jerk_rms": info["jerk_rms"],
                "contact_count": info["contact_count"],
                "slip_mm": info["slip_mm"],
                "angle_deg": info["angle_deg"],
                "passivity_clips": info["passivity_clips"],
                "saturation_events": info["saturation_events"],
                "Bu_mean": float(G[:, 0].mean()),
                "Ku_mean": float(G[:, 1].mean()),
                "Ku_std": float(G[:, 1].std()),
                "Bv_mean": float(G[:, 2].mean()),
                "Kv_mean": float(G[:, 3].mean()),
                "steps": info["steps"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--estimator", default="gmo", choices=["oracle", "residual", "gmo"])
    p.add_argument("--inner-freq", type=float, default=500.0)
    p.add_argument("--out-dir", type=Path, default=ROOT / "outputs/v4/eval")
    p.add_argument("--fixed-opt-json", type=Path, default=ROOT / "outputs/v4/stage2/fixed_opt.json")
    p.add_argument("--standard-ckpt", type=Path)
    p.add_argument("--symmetric-ckpt", type=Path)
    p.add_argument("--asymmetric-ckpt", type=Path)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_scs = build_v4_scenarios("test", seed=202604)
    calib_scs = build_v4_scenarios("calib", seed=202604)
    env = Z1V4PushEnv(domain_randomization=False, estimator_type=args.estimator, inner_freq_hz=args.inner_freq)

    frames = []
    for name, gains in V4_FIXED_PRESETS.items():
        frames.append(run_policy_on_scenarios(env, test_scs, name, "fixed", fixed_gains=gains))
    if args.fixed_opt_json.exists():
        opt_gains = np.array(json.loads(args.fixed_opt_json.read_text())["best_gains"], dtype=np.float64)
        frames.append(run_policy_on_scenarios(env, test_scs, "Fixed-Opt", "fixed", fixed_gains=opt_gains))
    frames.append(run_policy_on_scenarios(env, test_scs, "Rule-Based", "rule"))

    for label, ckpt, is_asym in [
        ("Standard-SAC", args.standard_ckpt, False),
        ("Symmetric-SAC+DR", args.symmetric_ckpt, False),
        ("Asymmetric-SAC+DR", args.asymmetric_ckpt, True),
    ]:
        if ckpt and ckpt.exists():
            c_dim = env.critic_obs_dim if is_asym else env.actor_obs_dim
            ag = SACV4Agent(env.actor_obs_dim, c_dim, 4, device="cpu")
            ag.load(ckpt)
            df_rl = run_policy_on_scenarios(env, test_scs, label, "sac", agent=ag)
            frames.append(df_rl)
            if label == "Asymmetric-SAC+DR":
                df_cal = run_policy_on_scenarios(env, calib_scs, "cal", "sac", agent=ag)
                mean_g = df_cal[["Bu_mean", "Ku_mean", "Bv_mean", "Kv_mean"]].mean().to_numpy()
                frames.append(run_policy_on_scenarios(env, test_scs, "Frozen-RL", "fixed", fixed_gains=mean_g))

    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(args.out_dir / "episodes.csv", index=False)
    push_df = all_df[all_df["mode"] == "push"]
    summary = push_df.groupby("method")[
        ["success", "raw_peak_N", "filt_peak_N", "final_dist_cm", "tracking_mm", "jerk_rms", "contact_count", "est_rmse_N"]
    ].mean().round(3)
    summary.to_csv(args.out_dir / "summary_push.csv")
    print(summary.to_string())


if __name__ == "__main__":
    main()
