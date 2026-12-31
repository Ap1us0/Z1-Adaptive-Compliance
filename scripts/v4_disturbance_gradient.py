"""V4 Lateral Disturbance Gradient Experiment (0, 2, 4, 6, 8, 10, 12 N).

Evaluates 8 methods in parallel using ProcessPoolExecutor (Windows spawn-safe):
  Fixed-Soft, Fixed-Medium, Fixed-Opt, Rule-Based, Frozen-RL,
  Symmetric-SAC+DR, Asymmetric-SAC+DR (s42), Asymmetric-SAC+DR (s123).

Outputs to outputs/v4/gradient/:
  - gradient_episodes.csv
  - gradient_summary.csv
  - v4_disturbance_gradient.png (2x2 thesis figure)
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/v4/gradient"


def build_gradient_scenarios() -> list[dict]:
    amps = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    configs = [
        # (cfg_id, mass, mu, angle_deg, sign)
        (0, 0.90, 0.42, 0.0, +1.0),
        (1, 1.35, 0.50, 25.0, -1.0),
        (2, 1.60, 0.58, -30.0, +1.0),
        (3, 1.10, 0.35, 15.0, -1.0),
    ]
    rows = []
    sid = 0
    for amp in amps:
        for cid, mass, mu, ang_deg, sign in configs:
            rad = np.deg2rad(ang_deg)
            bx, by = 0.335, 0.0
            tx = float(np.clip(bx + 0.13 * np.cos(rad), 0.23, 0.49))
            ty = float(np.clip(by + 0.13 * np.sin(rad), -0.18, 0.18))
            rows.append(
                {
                    "scenario_id": sid,
                    "amp_N": amp,
                    "cfg_id": cid,
                    "mass": mass,
                    "mu": mu,
                    "angle_deg": ang_deg,
                    "init_pos": [bx, by, 0.036],
                    "target_pos": [tx, ty, 0.001],
                    "init_yaw": float(0.15 * sign),
                    "dist_amp": float(amp * sign),
                    "t_start": 0.70,
                    "duration": 0.45,
                }
            )
            sid += 1
    return rows


def _eval_method_worker(args: tuple) -> list[dict]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import torch
    torch.set_num_threads(1)

    from z1_compliance.v4.benchmarks import V4Scenario
    from z1_compliance.v4.env import Z1V4PushEnv
    from z1_compliance.v4.rule_based import RuleBasedAdaptivePolicy
    from z1_compliance.v4.sac_v4 import SACV4Agent

    method_name, kind, gains_list, ckpt_str, is_asym, sc_dicts = args
    fixed_g = None if gains_list is None else np.array(gains_list, dtype=np.float64)
    env = Z1V4PushEnv(
        domain_randomization=False,
        estimator_type="gmo",
        inner_freq_hz=500.0,
        fixed_gains=fixed_g,
    )
    agent = None
    if kind == "sac":
        c_dim = env.critic_obs_dim if is_asym else env.actor_obs_dim
        agent = SACV4Agent(env.actor_obs_dim, c_dim, 4, device="cpu")
        agent.load(ckpt_str)
    rule = RuleBasedAdaptivePolicy()

    out_rows = []
    for sd in sc_dicts:
        sc = V4Scenario(
            scenario_id=sd["scenario_id"],
            regime=f"Lat-{int(sd['amp_N'])}N",
            mode="push",
            mass=sd["mass"],
            size=[0.045, 0.045, 0.036],
            friction=sd["mu"],
            init_pos=sd["init_pos"],
            init_yaw=sd["init_yaw"],
            target_pos=sd["target_pos"],
            approach_speed=0.12,
            push_speed=0.15,
            disturbance_amp_N=sd["dist_amp"],
            disturbance_dir_mode="lateral" if sd["amp_N"] > 0 else "none",
            disturbance_t_start=sd["t_start"],
            disturbance_duration=sd["duration"],
            max_steps=260,
        )
        obs, _ = env.reset(seed=640000 + sd["scenario_id"], options={"scenario": sc})
        rule.reset()

        start_xy = env._last_metrics.block_pos[:2].copy()
        u0 = env.sim.planner.initial_u.copy()
        v0 = np.array([-u0[1], u0[0]], dtype=np.float64)
        t_end = sd["t_start"] + sd["duration"]

        max_side_cm = 0.0
        recovery_s = np.nan
        stable_after = 0.0
        gains_log = []
        ep_ret = 0.0

        for _ in range(sc.max_steps):
            if kind == "fixed":
                act = np.zeros(4, dtype=np.float64)
            elif kind == "rule":
                m = env._last_metrics
                df_xy = (m.est_force_xyz[:2] - env._prev_force_xy) / max(env.sim.policy_dt, 1e-6)
                act = rule.act(m.est_force_xyz[:2], df_xy, m.xe_xy, m.gains, env.sim.planner.u)
            else:
                act = agent.select_action(obs, deterministic=True)

            obs, r, term, trunc, info = env.step(act)
            ep_ret += float(r)
            m = env._last_metrics
            gains_log.append(m.gains.copy())

            side = float(abs((m.block_pos[:2] - start_xy) @ v0)) * 100.0
            max_side_cm = max(max_side_cm, side)

            # Recovery time after disturbance ends: lateral speed < 0.015 m/s sustained for 0.16 s
            if sd["amp_N"] > 0 and m.time >= t_end and np.isnan(recovery_s):
                v_lat = float(abs(m.block_linvel[:2] @ v0))
                if v_lat < 0.015:
                    stable_after += env.sim.policy_dt
                    if stable_after >= 0.16:
                        recovery_s = float(m.time - t_end)
                else:
                    stable_after = 0.0

            if term or trunc:
                break

        G = np.asarray(gains_log)
        out_rows.append(
            {
                "method": method_name,
                "amp_N": sd["amp_N"],
                "cfg_id": sd["cfg_id"],
                "scenario_id": sd["scenario_id"],
                "mass": sd["mass"],
                "mu": sd["mu"],
                "success": int(info["is_success"]),
                "result": info["result"],
                "return": ep_ret,
                "raw_peak_N": info["raw_peak_N"],
                "filt_peak_N": info["filt_peak_N"],
                "max_side_cm": max_side_cm,
                "recovery_s": recovery_s if not np.isnan(recovery_s) else (0.0 if sd["amp_N"] == 0 else sc.max_steps * 0.02 - t_end),
                "recovered": int(not np.isnan(recovery_s)) if sd["amp_N"] > 0 else 1,
                "final_dist_cm": info["final_dist_cm"],
                "jerk_rms": info["jerk_rms"],
                "slip_mm": info["slip_mm"],
                "Bu_mean": float(G[:, 0].mean()),
                "Ku_mean": float(G[:, 1].mean()),
                "Ku_std": float(G[:, 1].std()),
            }
        )
    return out_rows


def plot_gradient(df: pd.DataFrame, fig_path: Path) -> None:
    styles = {
        "Fixed-Soft": ("#1f77b4", "--", "s"),
        "Fixed-Medium": ("#7f7f7f", "--", "^"),
        "Fixed-Opt": ("#d62728", "-", "D"),
        "Rule-Based": ("#9467bd", "-.", "v"),
        "Frozen-RL": ("#8c564b", ":", "P"),
        "Symmetric-SAC+DR": ("#ff7f0e", "-", "o"),
        "Asymmetric-SAC+DR (s42)": ("#2ca02c", "-", "o"),
        "Asymmetric-SAC+DR (s123)": ("#17becf", "-", "X"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=240)
    panels = [
        (axes[0, 0], "success", "Success Rate (%)", 100.0, (-5, 108)),
        (axes[0, 1], "max_side_cm", "Max Lateral Deviation (cm)", 1.0, None),
        (axes[1, 0], "recovery_s", "Post-Disturbance Recovery Time (s)", 1.0, None),
        (axes[1, 1], "raw_peak_N", "Unfiltered Raw Peak Force (N)", 1.0, None),
    ]
    for ax, col, ylabel, scale, ylim in panels:
        for name, (color, ls, mk) in styles.items():
            sub = df[df["method"] == name]
            if sub.empty:
                continue
            g = sub.groupby("amp_N")[col].mean() * scale
            lw = 2.4 if "Asymmetric" in name or name == "Fixed-Opt" else 1.7
            ax.plot(g.index, g.values, label=name, color=color, linestyle=ls, marker=mk, linewidth=lw, markersize=6)
        ax.set_xlabel("Lateral Disturbance Pulse Amplitude (N)")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel)
        ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)

    axes[0, 0].legend(loc="lower left", fontsize=7.5, ncol=2)
    fig.suptitle("V4 Lateral Disturbance Gradient (0 → 12 N): Recovery vs Extreme Impact Buffering", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sc_dicts = build_gradient_scenarios()
    opt_gains = json.loads((ROOT / "outputs/v4/stage2/fixed_opt.json").read_text())["best_gains"]

    from z1_compliance.v4.admittance import V4_FIXED_PRESETS
    jobs = [
        ("Fixed-Soft", "fixed", V4_FIXED_PRESETS["Fixed-Soft"].tolist(), "", False, sc_dicts),
        ("Fixed-Medium", "fixed", V4_FIXED_PRESETS["Fixed-Medium"].tolist(), "", False, sc_dicts),
        ("Fixed-Opt", "fixed", opt_gains, "", False, sc_dicts),
        ("Rule-Based", "rule", None, "", False, sc_dicts),
        ("Frozen-RL", "fixed", [77.48, 490.96, 116.05, 551.07], "", False, sc_dicts),
        ("Symmetric-SAC+DR", "sac", None, str(ROOT / "outputs/v4/runs/symmetric_s42/best_model.pt"), False, sc_dicts),
        ("Asymmetric-SAC+DR (s42)", "sac", None, str(ROOT / "outputs/v4/runs/asymmetric_s42/best_model.pt"), True, sc_dicts),
        ("Asymmetric-SAC+DR (s123)", "sac", None, str(ROOT / "outputs/v4/runs/asymmetric_s123/best_model.pt"), True, sc_dicts),
    ]

    print(f"Running {len(jobs)} methods x {len(sc_dicts)} scenarios = {len(jobs)*len(sc_dicts)} episodes on 8 workers...", flush=True)
    all_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_eval_method_worker, jobs):
            all_rows.extend(res)
            print(f"  Finished method: {res[0]['method']} ({len(res)} eps)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_csv(OUT / "gradient_episodes.csv", index=False)

    summary = df.groupby(["amp_N", "method"])[
        ["success", "raw_peak_N", "filt_peak_N", "max_side_cm", "recovery_s", "final_dist_cm", "jerk_rms", "Ku_mean"]
    ].mean().round(3)
    summary.to_csv(OUT / "gradient_summary.csv")

    print("\n=== SUCCESS RATE BY AMPLITUDE ===")
    print(df.pivot_table(index="amp_N", columns="method", values="success", aggfunc="mean").round(2).to_string())
    print("\n=== UNFILTERED RAW PEAK FORCE (N) BY AMPLITUDE ===")
    print(df.pivot_table(index="amp_N", columns="method", values="raw_peak_N", aggfunc="mean").round(2).to_string())
    print("\n=== MAX LATERAL DEVIATION (cm) BY AMPLITUDE ===")
    print(df.pivot_table(index="amp_N", columns="method", values="max_side_cm", aggfunc="mean").round(2).to_string())

    plot_gradient(df, OUT / "v4_disturbance_gradient.png")
    print(f"\nSaved gradient outputs to {OUT}")


if __name__ == "__main__":
    main()
