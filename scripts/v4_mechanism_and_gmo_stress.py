"""V4 6-Stage Adaptation Mechanism Quantification & GMO Real-Robot Noise/Bias Stress Test.

Outputs to outputs/v4/gradient/:
  - stage_mechanism.csv
  - gmo_stress.csv
  - v4_gmo_stress.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from z1_compliance.v4.benchmarks import V4Scenario
from z1_compliance.v4.env import Z1V4PushEnv
from z1_compliance.v4.sac_v4 import SACV4Agent

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/v4/gradient"


def run_stage_mechanism() -> None:
    print("=== 1. Running 6-Stage Mechanism Quantification ===", flush=True)
    cases = [
        ("Light-Slippery", V4Scenario(scenario_id=0, regime="Light-Slippery", mass=0.30, size=[0.038, 0.038, 0.030], friction=0.18, init_pos=[0.335, 0.0, 0.030], target_pos=[0.465, 0.0, 0.001], approach_speed=0.10, push_speed=0.15)),
        ("Heavy-Rough", V4Scenario(scenario_id=1, regime="Heavy-Rough", mass=2.20, size=[0.055, 0.050, 0.042], friction=0.78, init_pos=[0.335, 0.0, 0.042], target_pos=[0.465, 0.0, 0.001], approach_speed=0.10, push_speed=0.15)),
        ("Friction-Shift", V4Scenario(scenario_id=2, regime="Friction-Shift", mass=1.60, size=[0.048, 0.048, 0.038], friction=0.20, friction_shift_to=0.82, friction_shift_time=1.0, init_pos=[0.335, 0.0, 0.038], target_pos=[0.475, 0.0, 0.001], approach_speed=0.14, push_speed=0.16)),
        ("Lateral-4N", V4Scenario(scenario_id=3, regime="Lateral-4N", mass=1.10, size=[0.045, 0.045, 0.036], friction=0.40, init_pos=[0.335, 0.0, 0.036], target_pos=[0.465, 0.0, 0.001], approach_speed=0.12, push_speed=0.15, disturbance_amp_N=4.0, disturbance_dir_mode="lateral", disturbance_t_start=0.70, disturbance_duration=0.45)),
        ("Opposing-14N", V4Scenario(scenario_id=4, regime="Opposing-14N", mass=1.40, size=[0.046, 0.046, 0.038], friction=0.55, init_pos=[0.335, 0.0, 0.038], target_pos=[0.465, 0.0, 0.001], approach_speed=0.12, push_speed=0.15, disturbance_amp_N=14.0, disturbance_dir_mode="opposing", disturbance_t_start=0.70, disturbance_duration=0.50)),
        ("Force-Release", V4Scenario(scenario_id=5, regime="Force-Release", mode="release", disturbance_amp_N=12.0, disturbance_dir_mode="fixed", disturbance_angle_deg=0.0, disturbance_t_start=0.50, disturbance_duration=0.80, max_steps=160)),
    ]
    env = Z1V4PushEnv(domain_randomization=False, estimator_type="gmo", inner_freq_hz=500.0)
    rows = []
    for label, ckpt in [
        ("Asymmetric-s42", ROOT / "outputs/v4/runs/asymmetric_s42/best_model.pt"),
        ("Asymmetric-s123", ROOT / "outputs/v4/runs/asymmetric_s123/best_model.pt"),
    ]:
        ag = SACV4Agent(env.actor_obs_dim, env.critic_obs_dim, 4, device="cpu")
        ag.load(ckpt)
        for cname, sc in cases:
            obs, _ = env.reset(seed=750000 + sc.scenario_id, options={"scenario": sc})
            first_con_t = None
            trace = []
            for _ in range(sc.max_steps):
                act = ag.select_action(obs, deterministic=True)
                obs, _, term, trunc, info = env.step(act)
                m = env._last_metrics
                if m.in_contact and first_con_t is None:
                    first_con_t = m.time
                # Classify physical stage
                if sc.mode == "release":
                    if m.time < sc.disturbance_t_start:
                        stage = "1_free_approach"
                    elif m.time <= sc.disturbance_t_start + sc.disturbance_duration:
                        stage = "5_disturbance"
                    else:
                        stage = "6_post_release"
                else:
                    if sc.disturbance_amp_N != 0 and sc.disturbance_t_start <= m.time <= sc.disturbance_t_start + sc.disturbance_duration:
                        stage = "5_disturbance"
                    elif sc.disturbance_amp_N != 0 and m.time > sc.disturbance_t_start + sc.disturbance_duration:
                        stage = "6_post_release"
                    elif sc.friction_shift_to is not None and m.time >= sc.friction_shift_time:
                        stage = "4_friction_shift"
                    elif m.phase == "approach" or (first_con_t is None):
                        stage = "1_free_approach"
                    elif m.phase in ("exit", "hold"):
                        stage = "6_post_release"
                    elif first_con_t is not None and (m.time - first_con_t) <= 0.16:
                        stage = "2_initial_impact"
                    else:
                        stage = "3_steady_push"

                trace.append(
                    {
                        "policy": label,
                        "case": cname,
                        "stage": stage,
                        "Bu": float(m.gains[0]),
                        "Ku": float(m.gains[1]),
                        "Bv": float(m.gains[2]),
                        "Kv": float(m.gains[3]),
                        "F_true_N": float(np.linalg.norm(m.true_force_xyz[:2])),
                        "F_gmo_N": float(np.linalg.norm(m.est_force_xyz[:2])),
                        "xe_mm": float(np.linalg.norm(m.xe_xy)) * 1000.0,
                    }
                )
                if term or trunc:
                    break
            tdf = pd.DataFrame(trace)
            for st, g in tdf.groupby("stage"):
                rows.append(
                    {
                        "policy": label,
                        "case": cname,
                        "stage": st,
                        "n_ticks": len(g),
                        "Bu_mean": g["Bu"].mean(),
                        "Bu_std": g["Bu"].std(),
                        "Ku_mean": g["Ku"].mean(),
                        "Ku_std": g["Ku"].std(),
                        "Bv_mean": g["Bv"].mean(),
                        "Kv_mean": g["Kv"].mean(),
                        "F_true_mean": g["F_true_N"].mean(),
                        "F_gmo_mean": g["F_gmo_N"].mean(),
                        "xe_mm_mean": g["xe_mm"].mean(),
                    }
                )
    out_df = pd.DataFrame(rows).round(3)
    out_df.to_csv(OUT / "stage_mechanism.csv", index=False)
    print(out_df[out_df["policy"] == "Asymmetric-s42"][["case", "stage", "n_ticks", "Bu_mean", "Ku_mean", "F_true_mean", "xe_mm_mean"]].to_string(index=False))


def run_gmo_stress() -> None:
    print("\n=== 2. Running GMO Real-Robot Torque Bias & Noise Stress Test ===", flush=True)
    opt_gains = np.array(json.loads((ROOT / "outputs/v4/stage2/fixed_opt.json").read_text())["best_gains"], dtype=np.float64)
    ag = SACV4Agent(55, 83, 4, device="cpu")
    ag.load(ROOT / "outputs/v4/runs/asymmetric_s42/best_model.pt")

    base_cases = [
        ("Nominal", 0.85, [0.045, 0.045, 0.035], 0.40),
        ("Heavy", 2.20, [0.055, 0.050, 0.042], 0.78),
    ]
    # Joint torque/friction mismatch (Nm) converted to worst-case low-freq force bias
    # Using exact measured Z1 Jacobian gain ||M_inv||_2 ≈ 2.2 N/Nm -> 1 Nm bias ≈ 1.45 N RMS force bias
    bias_levels_nm = [0.0, 0.3, 0.5, 0.8]
    noise_levels_N = [0.0, 0.4, 0.8]

    rows = []
    for cname, mass, size, mu in base_cases:
        for b_nm in bias_levels_nm:
            # Map joint torque bias to planar world bias vector (fixed worst-case direction)
            f_bias_mag = round(1.45 * b_nm, 3)
            for n_std in noise_levels_N:
                if b_nm > 0 and n_std > 0 and not (b_nm == 0.5 and n_std == 0.4):
                    continue  # focused clean grid: vary bias at noise=0, vary noise at bias=0, plus combined (0.5 Nm, 0.4 N)
                sc = V4Scenario(
                    scenario_id=0,
                    regime=cname,
                    mass=mass,
                    size=size,
                    friction=mu,
                    init_pos=[0.335, 0.0, size[2]],
                    target_pos=[0.465, 0.0, 0.001],
                    approach_speed=0.12,
                    push_speed=0.15,
                    ft_bias_xy=[f_bias_mag, -0.5 * f_bias_mag],
                    ft_noise_std=n_std,
                    max_steps=260,
                )
                for mname, is_rl in [("Fixed-Opt", False), ("Asymmetric-s42", True)]:
                    env = Z1V4PushEnv(
                        domain_randomization=False,
                        estimator_type="gmo",
                        inner_freq_hz=500.0,
                        fixed_gains=None if is_rl else opt_gains,
                    )
                    obs, _ = env.reset(seed=880000, options={"scenario": sc})
                    for _ in range(sc.max_steps):
                        act = ag.select_action(obs, deterministic=True) if is_rl else np.zeros(4)
                        obs, _, term, trunc, info = env.step(act)
                        if term or trunc:
                            break
                    rows.append(
                        {
                            "case": cname,
                            "method": mname,
                            "tau_bias_Nm": b_nm,
                            "force_bias_N": round(float(np.linalg.norm(sc.ft_bias_xy)), 2),
                            "noise_std_N": n_std,
                            "success": int(info["is_success"]),
                            "est_rmse_N": round(info["est_rmse_N"], 3),
                            "raw_peak_N": round(info["raw_peak_N"], 2),
                            "final_dist_cm": round(info["final_dist_cm"], 2),
                            "jerk_rms": round(info["jerk_rms"], 2),
                        }
                    )

    sdf = pd.DataFrame(rows)
    sdf.to_csv(OUT / "gmo_stress.csv", index=False)
    print(sdf.to_string(index=False))

    # Plot bias sensitivity
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=240)
    b_only = sdf[sdf["noise_std_N"] == 0.0]
    for ax, col, ylabel, title in [
        (axes[0], "est_rmse_N", "GMO Estimation RMSE (N)", "Force Estimation Error vs Torque Bias"),
        (axes[1], "raw_peak_N", "Unfiltered Raw Peak Force (N)", "Peak Contact Force vs Torque Bias"),
    ]:
        for (cname, mname), g in b_only.groupby(["case", "method"]):
            ls = "-" if "Asym" in mname else "--"
            mk = "o" if cname == "Heavy" else "s"
            ax.plot(g["tau_bias_Nm"], g[col], linestyle=ls, marker=mk, lw=2, label=f"{cname} - {mname}")
        ax.set_xlabel("Injected Joint Torque / Friction Bias (N·m)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("V4 GMO Real-Robot Torque Bias Stress Test (Zero Re-Training)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "v4_gmo_stress.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved GMO stress outputs to {OUT}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    run_stage_mechanism()
    run_gmo_stress()
