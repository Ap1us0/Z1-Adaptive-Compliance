"""V4 3-Seed (42 / 123 / 2026) x 120k-Step Unified Evaluation & Thesis Figures.

Evaluates all 9 trained checkpoints (3 algorithms x 3 seeds) plus 3 per-seed Frozen-RL
controls in parallel using ProcessPoolExecutor(max_workers=8), merges with the 5
Stage 2 non-RL baselines, and outputs separated tables:
  - summary_40normal.csv  (40 reachable non-lateral push cases, Mean ± SD across 3 seeds)
  - summary_8lateral.csv  (8 extreme 8-12 N lateral disturbance cases)
  - summary_48all.csv     (all 48 push cases combined)
  - paired_ci_3seed.csv   (paired bootstrap 95% CIs on seed-averaged per-scenario metrics)
  - v4_learning_curves_3seed.png
  - v4_regime_comparison_3seed.png
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "outputs/v4/runs"
OUT_DIR = ROOT / "outputs/v4/eval_3seed"


def _eval_ckpt_worker(args: tuple) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import torch
    torch.set_num_threads(1)

    from z1_compliance.v4.benchmarks import build_v4_scenarios
    from z1_compliance.v4.env import Z1V4PushEnv
    from z1_compliance.v4.sac_v4 import SACV4Agent

    algo, seed, ckpt_str, is_asym, do_frozen = args
    test_scs = build_v4_scenarios("test", seed=202604)
    calib_scs = build_v4_scenarios("calib", seed=202604)

    env = Z1V4PushEnv(domain_randomization=False, estimator_type="gmo", inner_freq_hz=500.0)
    c_dim = env.critic_obs_dim if is_asym else env.actor_obs_dim
    ag = SACV4Agent(env.actor_obs_dim, c_dim, 4, device="cpu")
    ag.load(ckpt_str)

    def _run(scs, method_label, fixed_gains=None):
        env.fixed_gains = None if fixed_gains is None else np.asarray(fixed_gains, dtype=np.float64)
        rows = []
        for sc in scs:
            obs, _ = env.reset(seed=540000 + sc.scenario_id, options={"scenario": sc})
            gains_log = []
            ep_ret = 0.0
            for _ in range(sc.max_steps):
                act = np.zeros(4, dtype=np.float64) if fixed_gains is not None else ag.select_action(obs, deterministic=True)
                obs, r, term, trunc, info = env.step(act)
                ep_ret += float(r)
                gains_log.append(info["gains"])
                if term or trunc:
                    break
            G = np.asarray(gains_log)
            rows.append(
                {
                    "method": method_label,
                    "seed": int(seed),
                    "scenario_id": sc.scenario_id,
                    "regime": sc.regime,
                    "mode": sc.mode,
                    "mass": sc.mass,
                    "mu": sc.friction,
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
                    "Bu_mean": float(G[:, 0].mean()),
                    "Ku_mean": float(G[:, 1].mean()),
                    "Ku_std": float(G[:, 1].std()),
                }
            )
        return rows

    results = _run(test_scs, algo, fixed_gains=None)
    if do_frozen:
        cal_rows = _run(calib_scs, "cal", fixed_gains=None)
        cdf = pd.DataFrame(cal_rows)
        mean_g = [
            float(cdf["Bu_mean"].mean()),
            float(cdf["Ku_mean"].mean()),
            90.0,
            750.0,
        ]
        # Compute exact Bv/Kv mean from calib run directly
        bvs, kvs = [], []
        env.fixed_gains = None
        for sc in calib_scs:
            obs, _ = env.reset(seed=540000 + sc.scenario_id, options={"scenario": sc})
            for _ in range(sc.max_steps):
                act = ag.select_action(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(act)
                bvs.append(float(info["gains"][2]))
                kvs.append(float(info["gains"][3]))
                if term or trunc:
                    break
        mean_g[2] = float(np.mean(bvs))
        mean_g[3] = float(np.mean(kvs))
        results.extend(_run(test_scs, "Frozen-RL", fixed_gains=mean_g))
    return results


def _agg_table(push_df: pd.DataFrame, out_csv: Path) -> pd.DataFrame:
    metrics = ["success", "return", "raw_peak_N", "filt_peak_N", "final_dist_cm", "tracking_mm", "jerk_rms", "contact_count", "Ku_mean", "Ku_std"]
    # First average per (method, seed), then summarize mean ± std across seeds
    per_seed = push_df.groupby(["method", "seed"])[metrics].mean().reset_index()
    rows = []
    order = [
        "Fixed-Soft", "Fixed-Medium", "Fixed-Stiff", "Fixed-Opt",
        "Rule-Based", "Frozen-RL", "Standard-SAC", "Symmetric-SAC+DR", "Asymmetric-SAC+DR",
    ]
    for m in order:
        sub = per_seed[per_seed["method"] == m]
        if sub.empty:
            continue
        row = {"method": m, "n_seeds": len(sub)}
        for col in metrics:
            row[f"{col}_mean"] = float(sub[col].mean())
            row[f"{col}_std"] = float(sub[col].std(ddof=1)) if len(sub) > 1 else 0.0
        rows.append(row)
    out_df = pd.DataFrame(rows).round(3)
    out_df.to_csv(out_csv, index=False)
    return out_df


def _plot_learning_curves(fig_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=240)
    groups = [
        ("Asymmetric SAC+DR (3 seeds)", ["asymmetric_s42", "asymmetric_s123", "asymmetric_s2026"], "#2ca02c"),
        ("Symmetric SAC+DR (3 seeds)", ["symmetric_s42", "symmetric_s123", "symmetric_s2026"], "#ff7f0e"),
        ("Standard SAC (3 seeds)", ["standard_s42", "standard_s123", "standard_s2026"], "#1f77b4"),
    ]
    for label, subdirs, color in groups:
        dfs = [pd.read_csv(RUNS_DIR / sd / "eval_history.csv") for sd in subdirs if (RUNS_DIR / sd / "eval_history.csv").exists()]
        if not dfs:
            continue
        steps = dfs[0]["step"].to_numpy() / 1000.0
        for ax, col, title, ylabel, scale in [
            (axes[0], "eval_return", "Eval Return (Mean ± SD)", "Mean Return", 1.0),
            (axes[1], "eval_success_rate", "Eval Success Rate (Mean ± SD)", "Success Rate (%)", 100.0),
            (axes[2], "eval_raw_peak_N", "Eval Raw Peak Force (Mean ± SD)", "Raw Peak Force (N)", 1.0),
        ]:
            mat = np.stack([d[col].to_numpy()[: len(steps)] * scale for d in dfs], axis=0)
            mu = mat.mean(axis=0)
            sd = mat.std(axis=0, ddof=1) if len(dfs) > 1 else np.zeros_like(mu)
            ax.plot(steps, mu, marker="o", lw=2.2, color=color, label=label)
            ax.fill_between(steps, mu - sd, mu + sd, color=color, alpha=0.18)
            ax.set_title(title)
            ax.set_xlabel("Environment Steps (k)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

    axes[1].set_ylim(50, 105)
    axes[0].legend(loc="best", fontsize=8.5)
    fig.suptitle("V4 Fair 3-Seed Learning Curves (120k Steps, 500 Hz Loop, 3D GMO)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def _plot_regime_bars(push_df: pd.DataFrame, fig_path: Path) -> None:
    regimes = [
        "Light-Slippery", "Heavy-Rough", "High-Speed-Impact",
        "Friction-Shift", "Opposing-Disturbance", "Lateral-Disturbance",
    ]
    order = [
        "Fixed-Soft", "Fixed-Medium", "Fixed-Opt",
        "Rule-Based", "Frozen-RL", "Standard-SAC", "Symmetric-SAC+DR", "Asymmetric-SAC+DR",
    ]
    x = np.arange(len(regimes))
    w = 0.85 / len(order)
    fig, axes = plt.subplots(2, 2, figsize=(16, 8.4), dpi=240)
    panels = [
        (axes[0, 0], "success", "Success Rate (%)", 100.0, (0, 108)),
        (axes[0, 1], "raw_peak_N", "Unfiltered Raw Peak Force (N)", 1.0, None),
        (axes[1, 0], "final_dist_cm", "Final Block Error (cm)", 1.0, None),
        (axes[1, 1], "jerk_rms", "End-Effector Jerk RMS (m/s³)", 1.0, None),
    ]
    per_seed_reg = push_df.groupby(["method", "seed", "regime"])[["success", "raw_peak_N", "final_dist_cm", "jerk_rms"]].mean().reset_index()
    for ax, col, ylabel, scale, ylim in panels:
        for i, m in enumerate(order):
            means, errs = [], []
            for r in regimes:
                sub = per_seed_reg[(per_seed_reg["method"] == m) & (per_seed_reg["regime"] == r)][col] * scale
                means.append(float(sub.mean()) if len(sub) else 0.0)
                errs.append(float(sub.std(ddof=1)) if len(sub) > 1 else 0.0)
            ax.bar(x + (i - len(order) / 2 + 0.5) * w, means, width=w, yerr=errs, capsize=1.5, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=16, ha="right", fontsize=8.5)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0, 0].legend(loc="lower left", fontsize=7.5, ncol=2)
    fig.suptitle("V4 3-Seed Cross-Regime Comparison (Mean ± SD across Seeds 42 / 123 / 2026)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base_df = pd.read_csv(ROOT / "outputs/v4/stage2/episodes.csv")
    base_df["seed"] = 0

    jobs = [
        ("Standard-SAC", 42, str(RUNS_DIR / "standard_s42/best_model.pt"), False, False),
        ("Standard-SAC", 123, str(RUNS_DIR / "standard_s123/best_model.pt"), False, False),
        ("Standard-SAC", 2026, str(RUNS_DIR / "standard_s2026/best_model.pt"), False, False),
        ("Symmetric-SAC+DR", 42, str(RUNS_DIR / "symmetric_s42/best_model.pt"), False, False),
        ("Symmetric-SAC+DR", 123, str(RUNS_DIR / "symmetric_s123/best_model.pt"), False, False),
        ("Symmetric-SAC+DR", 2026, str(RUNS_DIR / "symmetric_s2026/best_model.pt"), False, False),
        ("Asymmetric-SAC+DR", 42, str(RUNS_DIR / "asymmetric_s42/best_model.pt"), True, True),
        ("Asymmetric-SAC+DR", 123, str(RUNS_DIR / "asymmetric_s123/best_model.pt"), True, True),
        ("Asymmetric-SAC+DR", 2026, str(RUNS_DIR / "asymmetric_s2026/best_model.pt"), True, True),
    ]

    print(f"Evaluating 9 checkpoints (+3 Frozen-RL) in parallel on 8 workers...", flush=True)
    rl_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_eval_ckpt_worker, jobs):
            rl_rows.extend(res)
            print(f"  Done: {res[0]['method']} seed={res[0]['seed']} ({len(res)} rows)", flush=True)

    all_df = pd.concat([base_df, pd.DataFrame(rl_rows)], ignore_index=True)
    all_df.to_csv(OUT_DIR / "episodes_3seed.csv", index=False)

    push = all_df[all_df["mode"] == "push"]
    p40 = push[push["regime"] != "Lateral-Disturbance"]
    p8 = push[push["regime"] == "Lateral-Disturbance"]

    s40 = _agg_table(p40, OUT_DIR / "summary_40normal.csv")
    s8 = _agg_table(p8, OUT_DIR / "summary_8lateral.csv")
    s48 = _agg_table(push, OUT_DIR / "summary_48all.csv")

    print("\n=== 40 NORMAL/REACHABLE PUSH CASES (Mean ± SD across 3 seeds) ===")
    print(s40[["method", "n_seeds", "success_mean", "success_std", "raw_peak_N_mean", "raw_peak_N_std", "jerk_rms_mean", "final_dist_cm_mean"]].to_string(index=False))
    print("\n=== 8 EXTREME LATERAL DISTURBANCE CASES (8-12 N) ===")
    print(s8[["method", "n_seeds", "success_mean", "raw_peak_N_mean", "raw_peak_N_std", "jerk_rms_mean", "final_dist_cm_mean"]].to_string(index=False))
    print("\n=== ALL 48 PUSH CASES COMBINED ===")
    print(s48[["method", "n_seeds", "success_mean", "success_std", "raw_peak_N_mean", "raw_peak_N_std", "jerk_rms_mean", "Ku_mean_mean", "Ku_std_mean"]].to_string(index=False))

    # Paired bootstrap CI on seed-averaged per-scenario metrics
    rng = np.random.default_rng(202604)
    ci_rows = []
    scen_avg = push.groupby(["method", "scenario_id"])[["success", "raw_peak_N", "jerk_rms", "final_dist_cm"]].mean()
    a = scen_avg.loc["Asymmetric-SAC+DR"]
    for ref in ["Fixed-Medium", "Fixed-Opt", "Rule-Based", "Frozen-RL", "Standard-SAC", "Symmetric-SAC+DR"]:
        b = scen_avg.loc[ref]
        d = a - b
        idx = rng.integers(0, len(d), size=(10000, len(d)))
        boot = d.to_numpy()[idx].mean(axis=1)
        lo, hi = np.quantile(boot, [0.025, 0.975], axis=0)
        for i, col in enumerate(d.columns):
            ci_rows.append({"minus": ref, "metric": col, "n": len(d), "diff_mean": float(d[col].mean()), "ci_low": float(lo[i]), "ci_high": float(hi[i])})
    pd.DataFrame(ci_rows).round(4).to_csv(OUT_DIR / "paired_ci_3seed.csv", index=False)

    _plot_learning_curves(OUT_DIR / "v4_learning_curves_3seed.png")
    _plot_regime_bars(push, OUT_DIR / "v4_regime_comparison_3seed.png")
    print(f"\nSaved all 3-seed evaluation outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
