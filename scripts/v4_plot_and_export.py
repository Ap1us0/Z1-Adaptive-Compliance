"""V4 post-evaluation analysis:
  1. Paired Bootstrap 95% CIs (Asymmetric-SAC+DR vs Fixed-Opt / Rule-Based / Frozen-RL).
  2. Thesis-quality figures in outputs/v4/eval/figures/:
     - v4_learning_curves.png (multi-seed eval curves)
     - v4_regime_comparison.png (push regimes: success, raw peak, dist, jerk)
     - v4_phase_adaptation.png (light, heavy, friction-shift, opposing disturbance profiles)
  3. TorchScript export of pure-inference Actor to outputs/v4/actor_only/actor_v4.ts
     with numerical consistency check.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from z1_compliance.v4.benchmarks import build_v4_scenarios
from z1_compliance.v4.env import Z1V4PushEnv
from z1_compliance.v4.sac_v4 import SACV4Agent

ROOT = Path(__file__).resolve().parents[1]


def compute_paired_ci(episodes_csv: Path, out_csv: Path, n_boot: int = 10_000) -> None:
    df = pd.read_csv(episodes_csv)
    push = df[df["mode"] == "push"]
    metrics = ["success", "raw_peak_N", "filt_peak_N", "final_dist_cm", "tracking_mm", "jerk_rms", "contact_count"]
    rng = np.random.default_rng(202604)
    rows = []
    if "Asymmetric-SAC+DR" not in push["method"].unique():
        print("Asymmetric-SAC+DR not present in episodes.csv, skipping CI.")
        return
    a = push[push["method"] == "Asymmetric-SAC+DR"].set_index("scenario_id")
    for ref_name in ["Fixed-Medium", "Fixed-Stiff", "Fixed-Opt", "Rule-Based", "Frozen-RL", "Symmetric-SAC+DR", "Standard-SAC"]:
        if ref_name not in push["method"].unique():
            continue
        b = push[push["method"] == ref_name].set_index("scenario_id")
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        d = a.loc[common, metrics] - b.loc[common, metrics]
        idx = rng.integers(0, len(d), size=(n_boot, len(d)))
        boot_means = d.to_numpy()[idx].mean(axis=1)
        lo = np.quantile(boot_means, 0.025, axis=0)
        hi = np.quantile(boot_means, 0.975, axis=0)
        for i, m in enumerate(metrics):
            rows.append(
                {
                    "method": "Asymmetric-SAC+DR",
                    "minus": ref_name,
                    "metric": m,
                    "n": len(common),
                    "diff_mean": float(d[m].mean()),
                    "ci_low": float(lo[i]),
                    "ci_high": float(hi[i]),
                }
            )
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"Saved paired bootstrap CIs to {out_csv}")


def plot_learning_curves(runs_dir: Path, fig_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=240)
    groups = [
        ("Asymmetric SAC+DR", ["asymmetric_s42", "asymmetric_s123", "asymmetric_s2026"], "#2ca02c"),
        ("Symmetric SAC+DR", ["symmetric_s42"], "#ff7f0e"),
        ("Standard SAC", ["standard_s42"], "#1f77b4"),
    ]
    for label, subdirs, color in groups:
        dfs = []
        for sd in subdirs:
            p = runs_dir / sd / "eval_history.csv"
            if p.exists():
                dfs.append(pd.read_csv(p))
        if not dfs:
            continue
        steps = dfs[0]["step"].to_numpy() / 1000.0
        for ax, col, title, ylabel in [
            (axes[0], "eval_return", "Eval Return", "Mean Return"),
            (axes[1], "eval_success_rate", "Eval Success Rate", "Success Rate (%)"),
            (axes[2], "eval_raw_peak_N", "Eval Raw Peak Force", "Raw Peak Force (N)"),
        ]:
            scale = 100.0 if col == "eval_success_rate" else 1.0
            mat = np.stack([d[col].to_numpy()[: len(steps)] * scale for d in dfs], axis=0)
            mean = mat.mean(axis=0)
            ax.plot(steps, mean, marker="o", linewidth=2, label=label, color=color)
            if len(dfs) > 1:
                std = mat.std(axis=0)
                ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.18)
            ax.set_title(title)
            ax.set_xlabel("Env Steps (k)")
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)

    axes[1].set_ylim(-5, 105)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("V4 Training Progress (500 Hz Inner Loop + 3D GMO + Fixed Truncation Bootstrap)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def plot_regime_comparison(episodes_csv: Path, fig_path: Path) -> None:
    df = pd.read_csv(episodes_csv)
    push = df[df["mode"] == "push"]
    regimes = [
        "Light-Slippery",
        "Heavy-Rough",
        "High-Speed-Impact",
        "Friction-Shift",
        "Lateral-Disturbance",
        "Opposing-Disturbance",
    ]
    order = [m for m in ["Fixed-Soft", "Fixed-Medium", "Fixed-Stiff", "Fixed-Opt", "Rule-Based", "Frozen-RL", "Standard-SAC", "Symmetric-SAC+DR", "Asymmetric-SAC+DR"] if m in push["method"].unique()]
    x = np.arange(len(regimes))
    w = 0.85 / max(len(order), 1)

    fig, axes = plt.subplots(2, 2, figsize=(16, 8.2), dpi=240)
    panels = [
        (axes[0, 0], "success", "Success Rate (%)", 100.0, (0, 108)),
        (axes[0, 1], "raw_peak_N", "Unfiltered Raw Peak Force (N)", 1.0, None),
        (axes[1, 0], "final_dist_cm", "Final Block Error (cm)", 1.0, None),
        (axes[1, 1], "jerk_rms", "End-Effector Jerk RMS (m/s³)", 1.0, None),
    ]
    for ax, col, ylabel, scale, ylim in panels:
        for i, m in enumerate(order):
            sub = push[push["method"] == m].groupby("regime")[col].mean()
            vals = [float(sub.loc[r]) * scale if r in sub.index else 0.0 for r in regimes]
            ax.bar(x + (i - len(order) / 2 + 0.5) * w, vals, width=w, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0, 0].legend(loc="lower left", fontsize=7, ncol=2)
    fig.suptitle("V4 Cross-Regime Comparison on Independent Held-Out Test Suite", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def plot_phase_adaptation(ckpt_path: Path, fig_path: Path) -> None:
    test_scs = build_v4_scenarios("test", seed=202604)
    chosen = []
    for reg in ["Light-Slippery", "Heavy-Rough", "Friction-Shift", "Opposing-Disturbance"]:
        for sc in test_scs:
            if sc.regime == reg:
                chosen.append(sc)
                break

    env = Z1V4PushEnv(domain_randomization=False, estimator_type="gmo", inner_freq_hz=500.0)
    agent = SACV4Agent(env.actor_obs_dim, env.critic_obs_dim, 4, device="cpu")
    agent.load(ckpt_path)

    fig, axes = plt.subplots(len(chosen), 3, figsize=(15, 3.3 * len(chosen)), dpi=220)
    for row_i, sc in enumerate(chosen):
        obs, _ = env.reset(seed=540000 + sc.scenario_id, options={"scenario": sc})
        ts, f_true, f_gmo, ku, bu, xe = [], [], [], [], [], []
        for s in range(sc.max_steps):
            act = agent.select_action(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(act)
            m = env._last_metrics
            ts.append(m.time)
            f_true.append(float(np.linalg.norm(m.true_force_xyz[:2])))
            f_gmo.append(float(np.linalg.norm(m.est_force_xyz[:2])))
            ku.append(float(m.gains[1]))
            bu.append(float(m.gains[0]))
            xe.append(float(np.linalg.norm(m.xe_xy)) * 1000.0)
            if term or trunc:
                break
        axes[row_i, 0].plot(ts, f_true, label="Truth (20Hz)", color="#d62728", lw=1.8)
        axes[row_i, 0].plot(ts, f_gmo, label="GMO Est (3D)", color="#1f77b4", ls="--", lw=1.5)
        axes[row_i, 0].set_title(f"{sc.regime} (m={sc.mass:.2f}kg, μ={sc.friction:.2f})\nInteraction Force")
        axes[row_i, 0].set_ylabel("Force (N)")
        axes[row_i, 0].grid(True, alpha=0.3)
        if row_i == 0:
            axes[row_i, 0].legend(fontsize=8)

        ax_k = axes[row_i, 1]
        ax_k.plot(ts, ku, color="#2ca02c", lw=1.8, label="K_u (N/m)")
        ax_k.set_ylabel("K_u (N/m)", color="#2ca02c")
        ax_k.set_title("Online Admittance Gains")
        ax_k.grid(True, alpha=0.3)
        ax_b = ax_k.twinx()
        ax_b.plot(ts, bu, color="#9467bd", lw=1.6, ls="--", label="B_u (Ns/m)")
        ax_b.set_ylabel("B_u (Ns/m)", color="#9467bd")

        axes[row_i, 2].plot(ts, xe, color="#ff7f0e", lw=1.8)
        axes[row_i, 2].set_title("Compliant Displacement ||x_e||")
        axes[row_i, 2].set_ylabel("Offset (mm)")
        axes[row_i, 2].grid(True, alpha=0.3)
        if row_i == len(chosen) - 1:
            for c_i in range(3):
                axes[row_i, c_i].set_xlabel("Time (s)")

    fig.suptitle("V4 Asymmetric SAC+DR Online Adaptation Mechanism", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def export_actor_ts(ckpt_path: Path, out_dir: Path) -> None:
    class MeanActor(torch.nn.Module):
        def __init__(self, actor):
            super().__init__()
            self.net = actor.net

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            return torch.tanh(self.net(obs)[..., :4])

    out_dir.mkdir(parents=True, exist_ok=True)
    agent = SACV4Agent(55, 83, 4, device="cpu")
    agent.load(ckpt_path)
    ts_mod = torch.jit.script(MeanActor(agent.actor).eval())
    ts_path = out_dir / "actor_v4.ts"
    ts_mod.save(str(ts_path))

    # Numerical check
    reloaded = torch.jit.load(str(ts_path), map_location="cpu")
    x = torch.randn(8, 55)
    with torch.inference_mode():
        y1 = agent.actor.sample(x, deterministic=True)[0]
        y2 = reloaded(x)
        torch.testing.assert_close(y1, y2, rtol=1e-6, atol=1e-7)
    print(f"Exported and verified TorchScript Actor at {ts_path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", type=Path, default=ROOT / "outputs/v4/eval")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "outputs/v4/runs")
    p.add_argument("--best-ckpt", type=Path, required=True)
    args = p.parse_args()

    fig_dir = args.eval_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    compute_paired_ci(args.eval_dir / "episodes.csv", args.eval_dir / "paired_ci.csv")
    plot_learning_curves(args.runs_dir, fig_dir / "v4_learning_curves.png")
    plot_regime_comparison(args.eval_dir / "episodes.csv", fig_dir / "v4_regime_comparison.png")
    plot_phase_adaptation(args.best_ckpt, fig_dir / "v4_phase_adaptation.png")
    export_actor_ts(args.best_ckpt, ROOT / "outputs/v4/actor_only")


if __name__ == "__main__":
    main()
