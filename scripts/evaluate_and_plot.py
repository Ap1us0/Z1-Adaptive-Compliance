"""Unified Evaluation, Ablation Study & Thesis-Quality Figure Generator (Phase 1 - Phase 3)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_phase1_baseline import PRESETS, build_benchmark_scenarios
from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.rl import SACAgent, SACConfig
from z1_compliance.utils import BlockConfig, TargetConfig

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "v2" / "ablation"
FIG_DIR = OUT_DIR / "figures"


def load_rl_agent(
    ckpt_path: Path, actor_obs_dim: int, critic_obs_dim: int, act_dim: int
) -> SACAgent:
    agent = SACAgent(
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        act_dim=act_dim,
        config=SACConfig(hidden_dims=(128, 128)),
        device="cpu",
    )
    agent.load(ckpt_path)
    return agent


RUNS = {
    "SAC": "standard_sac",
    "Symmetric": "symmetric_sac_dr",
    "Asymmetric": "asymmetric_sac_dr",
}


def scenarios_v2():
    scenarios = build_benchmark_scenarios(n_random=36, seed=2026)

    # Also add an Out-of-Distribution (OOD) stress test regime:
    # heavier/rougher blocks + sensor noise + 1-step latency
    rng_ood = np.random.default_rng(777)
    for _ in range(16):
        mass = float(rng_ood.uniform(2.3, 3.2))
        mu = float(rng_ood.uniform(0.75, 0.95))
        hx, hy, hz = 0.055, 0.052, 0.042
        bx, by = 0.38, float(rng_ood.uniform(-0.05, 0.05))
        ang = float(rng_ood.uniform(-np.pi, np.pi))
        tx = float(np.clip(bx + 0.13 * np.cos(ang), 0.25, 0.55))
        ty = float(np.clip(by + 0.13 * np.sin(ang), -0.22, 0.22))
        scenarios.append(
            {
                "regime": "OOD-Stress",
                "block_cfg": BlockConfig(
                    mass=mass,
                    size=[hx, hy, hz],
                    friction=[mu, 0.005, 0.0001],
                    init_pos=[bx, by, hz],
                    init_yaw=float(rng_ood.uniform(-0.5, 0.5)),
                ),
                "target_cfg": TargetConfig(pos=[tx, ty, 0.001], tolerance=0.03),
                "ft_noise": 0.35,
                "delay": 1,
            }
        )

    return scenarios


def evaluate(name, holdout=False):
    torch.set_num_threads(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    e = Z1CompliantPushEnv(
        fixed_admittance=PRESETS[name][0] if name in PRESETS else None
    )
    agent = None
    if name in RUNS:
        ckpt = ROOT / "outputs" / "v2" / RUNS[name] / "best_model.pt"
        agent = load_rl_agent(
            ckpt,
            e.actor_obs_dim,
            e.critic_obs_dim if name == "Asymmetric" else e.actor_obs_dim,
            4,
        )
    rows = []
    cases = (
        [{"regime": "Unseen-DR", "randomize": True} for _ in range(64)]
        if holdout
        else scenarios_v2()
    )
    for idx, sc in enumerate(cases, start=830000 if holdout else 0):
        o, k = e.reset(seed=idx, options=sc)
        start = e._last_state.block_pos[:2].copy()
        u = e.planner.initial_u
        lateral = np.array([-u[1], u[0]])
        ret = max_side = max_joint_speed = 0.0
        for _ in range(e.max_steps):
            action = (
                agent.select_action(o, deterministic=True) if agent else np.zeros(4)
            )
            o, r, t, tr, k = e.step(action)
            max_joint_speed = max(max_joint_speed, e.sim.max_joint_speed)
            ret += r
            state = e._last_state
            max_side = max(max_side, abs((state.block_pos[:2] - start) @ lateral))
            if t or tr:
                break
        error = state.block_pos[:2] - state.target_pos[:2]
        rows.append(
            dict(
                method=name,
                scenario_id=idx,
                regime=sc["regime"],
                mass=e.sim.current_block_cfg.mass,
                size_x=e.sim.current_block_cfg.size[0],
                size_y=e.sim.current_block_cfg.size[1],
                size_z=e.sim.current_block_cfg.size[2],
                init_x=e.sim.current_block_cfg.init_pos[0],
                init_y=e.sim.current_block_cfg.init_pos[1],
                yaw=e.sim.current_block_cfg.init_yaw,
                goal_x=state.target_pos[0],
                goal_y=state.target_pos[1],
                com_x=e.com[0],
                com_y=e.com[1],
                noise=e.cfg.sensor.ft_noise_std_force,
                delay=e.sim.current_action_delay,
                friction=e.sim.current_block_cfg.friction[0],
                angle_deg=np.degrees(np.arctan2(u[1], u[0])),
                success=int(k["is_success"]),
                result=k["result"],
                steps=k["steps"],
                final_dist_cm=100 * k["dist_to_target"],
                side_cm=100 * error @ lateral,
                along_cm=100 * error @ u,
                max_side_cm=100 * max_side,
                peak_force_N=k["peak_force"],
                tracking_mm=1000 * k["tracking_rmse"],
                offset_mm=1000 * k["offset_rms"],
                jerk_m_s3=k["jerk_rms"],
                mean_force_N=k["mean_force"],
                speed_clips=k["speed_clips"],
                max_joint_speed=max_joint_speed,
                workspace_clips=k["workspace_clips"],
                torque_clips=k["torque_clips"],
                replans=k["replans"],
                episode_return=ret,
            )
        )
    frame = pd.DataFrame(rows)
    dest = OUT_DIR.parent / "holdout" if holdout else OUT_DIR
    dest.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest / (name + ".csv"), index=False)
    print(
        name,
        frame.groupby("regime")[["success", "final_dist_cm", "peak_force_N"]].mean(),
        flush=True,
    )


def summarize():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.concat(
        [pd.read_csv(OUT_DIR / (n + ".csv")) for n in [*PRESETS, *RUNS]],
        ignore_index=True,
    )
    assert df.groupby("method").scenario_id.nunique().eq(76).all() and len(df) == 456
    df.to_csv(OUT_DIR / "all_methods_episodes.csv", index=False)
    measures = [
        "final_dist_cm",
        "peak_force_N",
        "tracking_mm",
        "offset_mm",
        "jerk_m_s3",
        "max_side_cm",
        "episode_return",
    ]
    for keys, filename in [
        (["method"], "overall_summary"),
        (["method", "regime"], "regime_summary"),
    ]:
        group = df.groupby(keys, sort=False)
        table = group.agg(
            n=("success", "size"),
            passed=("success", "sum"),
            success_rate=("success", lambda x: 100 * x.mean()),
        )
        for col in measures:
            table[col] = group[col].mean()
            table[col + "_std"] = group[col].std()
        table.reset_index().to_csv(OUT_DIR / (filename + ".csv"), index=False)
        print(table[["passed", "n", "success_rate", "final_dist_cm", "peak_force_N"]])
    plot_learning_curves()
    plot_regime_comparison(table.reset_index())
    plot_adaptive_profile(Z1CompliantPushEnv())


def plot_learning_curves() -> None:
    runs = [
        ("SAC (No DR)", ROOT / "outputs/v2/standard_sac/eval_history.csv", "#1f77b4"),
        (
            "Symmetric SAC + DR",
            ROOT / "outputs/v2/symmetric_sac_dr/eval_history.csv",
            "#ff7f0e",
        ),
        (
            "Asymmetric SAC + DR (Ours)",
            ROOT / "outputs/v2/asymmetric_sac_dr/eval_history.csv",
            "#2ca02c",
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=300)
    for label, path, color in runs:
        if not path.exists():
            continue
        df = pd.read_csv(path)
        steps_k = df["step"] / 1000.0
        axes[0].plot(
            steps_k,
            df["eval_return"],
            marker="o",
            linewidth=2,
            label=label,
            color=color,
        )
        axes[1].plot(
            steps_k,
            df["eval_success_rate"] * 100.0,
            marker="o",
            linewidth=2,
            label=label,
            color=color,
        )
        axes[2].plot(
            steps_k,
            df["eval_peak_force_N"],
            marker="o",
            linewidth=2,
            label=label,
            color=color,
        )

    axes[0].set_title("Eval Return on DR Benchmark")
    axes[0].set_xlabel("Environment Steps (k)")
    axes[0].set_ylabel("Mean Return")
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Eval Success Rate (%)")
    axes[1].set_xlabel("Environment Steps (k)")
    axes[1].set_ylabel("Success Rate (%)")
    axes[1].set_ylim(-5, 105)
    axes[1].grid(True, alpha=0.3)

    axes[2].set_title("Eval Peak Contact Force (N)")
    axes[2].set_xlabel("Environment Steps (k)")
    axes[2].set_ylabel("Peak Force (N)")
    axes[2].axhline(
        18.0, linestyle="--", color="red", alpha=0.6, label="Penalty threshold (18 N)"
    )
    axes[2].grid(True, alpha=0.3)

    axes[2].legend(loc="best", fontsize=8)
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle(
        "Training Progress: Standard SAC vs Symmetric SAC+DR vs Asymmetric SAC+DR",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "learning_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_regime_comparison(by_regime: pd.DataFrame) -> None:
    regimes = [
        "Light-Slippery",
        "Nominal",
        "Heavy-Rough",
        "Randomized-DR",
        "OOD-Stress",
    ]
    methods = list(by_regime["method"].unique())
    x = np.arange(len(regimes))
    width = 0.8 / max(len(methods), 1)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=300)
    metrics = [
        ("success_rate", "Success Rate (%)", (0, 108)),
        ("final_dist_cm", "Final Position Error (cm)", None),
        ("peak_force_N", "Peak Contact Force (N)", None),
    ]
    for ax, (col, ylabel, ylim) in zip(axes, metrics):
        for i, m in enumerate(methods):
            sub = by_regime[by_regime["method"] == m].set_index("regime")
            vals = [float(sub.loc[r, col]) if r in sub.index else 0.0 for r in regimes]
            ax.bar(x + (i - len(methods) / 2 + 0.5) * width, vals, width=width, label=m)
        ax.set_xticks(x)
        ax.set_xticklabels(regimes, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if col == "peak_force_N":
            ax.axhline(18.0, linestyle="--", color="red", alpha=0.6)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0].legend(loc="lower left", fontsize=7.5, ncol=2)
    fig.suptitle(
        "Cross-Regime Generalization & Ablation Comparison",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "regime_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_adaptive_profile(base_env: Z1CompliantPushEnv) -> None:
    ckpt = ROOT / "outputs/v2/asymmetric_sac_dr/best_model.pt"
    if not ckpt.exists():
        return
    agent = load_rl_agent(
        ckpt,
        base_env.actor_obs_dim,
        base_env.critic_obs_dim,
        base_env.action_space.shape[0],
    )
    env = Z1CompliantPushEnv(domain_randomization=False, max_steps=250)

    cases = [
        (
            "Light & Slippery (0.30 kg, mu=0.18)",
            BlockConfig(
                mass=0.30,
                size=[0.04, 0.04, 0.032],
                friction=[0.18, 0.005, 0.0001],
                init_pos=[0.38, -0.02, 0.032],
            ),
        ),
        (
            "Heavy & Rough (2.20 kg, mu=0.78)",
            BlockConfig(
                mass=2.20,
                size=[0.052, 0.052, 0.040],
                friction=[0.78, 0.005, 0.0001],
                init_pos=[0.38, -0.02, 0.040],
            ),
        ),
    ]
    target = TargetConfig(pos=[0.50, 0.06, 0.001], tolerance=0.03)

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), dpi=300)
    for row_idx, (title, b_cfg) in enumerate(cases):
        obs, info = env.reset(
            seed=7, options={"block_cfg": b_cfg, "target_cfg": target}
        )
        ts, dists, forces, k_pars, b_pars, speeds = [], [], [], [], [], []
        for s in range(env.max_steps):
            act = agent.select_action(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(act)
            ts.append((s + 1) * env.sim.control_dt)
            dists.append(100.0 * info["dist_to_target"])
            forces.append(info["force_norm"])
            k_pars.append(info["admittance_params"].k_par)
            b_pars.append(info["admittance_params"].b_par)
            speeds.append(np.linalg.norm(env._last_state.ee_vel))
            if terminated or truncated:
                break

        axes[row_idx, 0].plot(ts, dists, color="#1f77b4", linewidth=2)
        axes[row_idx, 0].axhline(
            3.0, linestyle="--", color="green", alpha=0.6, label="Target tol (3 cm)"
        )
        axes[row_idx, 0].set_title(f"{title}\nDistance to Target")
        axes[row_idx, 0].set_ylabel("Distance (cm)")
        axes[row_idx, 0].set_xlabel("Time (s)")
        axes[row_idx, 0].grid(True, alpha=0.3)
        axes[row_idx, 0].legend(fontsize=8)

        axes[row_idx, 1].plot(ts, forces, color="#d62728", linewidth=2)
        axes[row_idx, 1].axhline(
            18.0,
            linestyle="--",
            color="black",
            alpha=0.6,
            label="Penalty threshold (18 N)",
        )
        axes[row_idx, 1].set_title("Wrist Contact Force ||F_xy||")
        axes[row_idx, 1].set_ylabel("Force (N)")
        axes[row_idx, 1].set_xlabel("Time (s)")
        axes[row_idx, 1].grid(True, alpha=0.3)
        axes[row_idx, 1].legend(fontsize=8)

        ax_k = axes[row_idx, 2]
        ax_k.plot(ts, k_pars, color="#2ca02c", linewidth=2, label="K_par (N/m)")
        ax_k.set_ylabel("Stiffness K_par (N/m)", color="#2ca02c")
        ax_k.set_xlabel("Time (s)")
        ax_k.set_title("Online Adapted Admittance Parameters")
        ax_k.grid(True, alpha=0.3)
        ax_b = ax_k.twinx()
        ax_b.plot(
            ts,
            b_pars,
            color="#9467bd",
            linewidth=2,
            linestyle="--",
            label="B_par (Ns/m)",
        )
        ax_b.set_ylabel("Damping B_par (Ns/m)", color="#9467bd")

    fig.suptitle(
        "Online Admittance Parameter Adaptation (Asymmetric SAC + DR)",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "adaptive_profile.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=[*PRESETS, *RUNS, "summary"])
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    method = args.method
    if args.holdout:
        for name in (
            [method] if method in [*PRESETS, *RUNS] else ["Fixed-Medium", "Asymmetric"]
        ):
            evaluate(name, True)
        sys.exit(0)
    if not method:
        for name in [*PRESETS, *RUNS]:
            evaluate(name)
    elif method != "summary":
        evaluate(method)
    if not method or method == "summary":
        summarize()
