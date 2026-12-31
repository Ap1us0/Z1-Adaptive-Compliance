"""V4 Stage 1 Verification:
  1. Gravity feedforward static & dynamic tracking error check.
  2. Control frequency ablation: 50 Hz vs 500 Hz inner admittance on Heavy-Rough / High-Speed.
  3. 3-way force estimator comparison: Oracle vs DynamicsResidual (2D & 3D) vs GMO (3D).
  4. Timestep sensitivity check: dt = 0.00025 / 0.0005 / 0.001 s.

Writes structured CSVs + summary Markdown to outputs/v4/stage1/.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from z1_compliance.v4.admittance import V4_FIXED_PRESETS
from z1_compliance.v4.benchmarks import V4Scenario
from z1_compliance.v4.sim import Z1V4Sim

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/v4/stage1"


def run_one(sim: Z1V4Sim, sc: V4Scenario, gains: np.ndarray, seed: int = 100) -> dict:
    sim.reset(sc, seed=seed, initial_gains=gains)
    for _ in range(sc.max_steps):
        sim.step_policy(np.zeros(4), apply_action=False)
        if sim.scenario.mode == "push" and sim.stable_time_s >= 0.30:
            break
        if sim.protect_triggered or sim.grip_lost or sim.table_hits > 0:
            break
    s = sim.episode_summary()
    s["success"] = int(sim.stable_time_s >= 0.30 and not (sim.protect_triggered or sim.grip_lost or sim.table_hits > 0))
    return s


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# V4 第一阶段底层控制与力估计验证报告\n"]

    # --- 1. Gravity FF check ---
    print("=== 1. Gravity Feedforward Static Hold Check ===")
    lines.append("## 1. 重力前馈静差与空载跟踪检查\n")
    ff_rows = []
    for g_ff in (False, True):
        sim = Z1V4Sim(estimator_type="oracle", gravity_ff=g_ff, inner_freq_hz=500.0)
        sc = V4Scenario(scenario_id=0, regime="Hold", mode="release", disturbance_amp_N=0.0, max_steps=60)
        res = run_one(sim, sc, V4_FIXED_PRESETS["Fixed-Medium"])
        err_xyz = (sim.data.site_xpos[sim.ee_site_id] - sim.nominal_pos) * 1000.0
        row = {"gravity_ff": g_ff, "err_x_mm": err_xyz[0], "err_y_mm": err_xyz[1], "err_z_mm": err_xyz[2], "tracking_rmse_mm": res["tracking_mm"]}
        ff_rows.append(row)
        print(f"  gravity_ff={str(g_ff):5s}: err_xyz=[{err_xyz[0]:+.2f}, {err_xyz[1]:+.2f}, {err_xyz[2]:+.2f}] mm | tracking_rmse={res['tracking_mm']:.2f} mm")
    pd.DataFrame(ff_rows).to_csv(OUT / "gravity_ff.csv", index=False)

    # --- 2. Inner-loop frequency ablation: 50 Hz vs 500 Hz ---
    print("\n=== 2. Inner-Loop Frequency Ablation (50 Hz vs 500 Hz, Oracle Force) ===")
    lines.append("\n## 2. 导纳内环频率消融（50 Hz vs 500 Hz）\n")
    heavy_cases = [
        ("Heavy-2.85kg-mu0.83", V4Scenario(scenario_id=60, regime="Heavy-Stress", mass=2.85, size=[0.055, 0.052, 0.042], friction=0.83, init_pos=[0.335, 0.0, 0.042], target_pos=[0.465, 0.0, 0.001], approach_speed=0.14, push_speed=0.15)),
        ("Heavy-2.20kg-mu0.78", V4Scenario(scenario_id=20, regime="Heavy-Rough", mass=2.20, size=[0.055, 0.050, 0.042], friction=0.78, init_pos=[0.335, 0.0, 0.042], target_pos=[0.465, 0.0, 0.001], approach_speed=0.12, push_speed=0.15)),
        ("HighSpeed-2.20kg-v0.22", V4Scenario(scenario_id=99, regime="Fast-Impact", mass=2.20, size=[0.050, 0.050, 0.040], friction=0.70, init_pos=[0.335, 0.0, 0.040], target_pos=[0.465, 0.0, 0.001], approach_speed=0.22, push_speed=0.18)),
    ]
    freq_rows = []
    for cname, sc in heavy_cases:
        for freq in (50.0, 500.0):
            for preset in ("Fixed-Soft", "Fixed-Medium", "Fixed-Stiff"):
                sim = Z1V4Sim(estimator_type="oracle", inner_freq_hz=freq, gravity_ff=True)
                r = run_one(sim, sc, V4_FIXED_PRESETS[preset])
                row = {"case": cname, "inner_hz": int(freq), "preset": preset, **{k: r[k] for k in ["success", "raw_peak_N", "filt_peak_N", "jerk_rms", "contact_count", "tracking_mm", "slip_mm", "grip_lost"]}}
                freq_rows.append(row)
                print(f"  {cname:22s} | {int(freq):3d}Hz | {preset:12s} | succ={r['success']} rawPk={r['raw_peak_N']:5.2f}N filtPk={r['filt_peak_N']:5.2f}N jerk={r['jerk_rms']:6.1f} con={r['contact_count']:2d} trk={r['tracking_mm']:.2f}mm slip={r['slip_mm']:.2f}mm")
    df_freq = pd.DataFrame(freq_rows)
    df_freq.to_csv(OUT / "freq_ablation.csv", index=False)

    # --- 3. 3-way Force Estimator Comparison ---
    print("\n=== 3. Force Estimator Comparison (Oracle vs Residual-2D vs Residual-3D vs GMO-3D) ===")
    lines.append("\n## 3. 交互力估计器对比\n")
    est_cases = [
        ("Nominal-0.85kg-mu0.40", V4Scenario(scenario_id=12, regime="Nominal", mass=0.85, size=[0.045, 0.045, 0.035], friction=0.40, init_pos=[0.335, 0.0, 0.035], target_pos=[0.465, 0.0, 0.001], approach_speed=0.10, push_speed=0.14)),
        ("Heavy-2.20kg-mu0.78", V4Scenario(scenario_id=20, regime="Heavy-Rough", mass=2.20, size=[0.055, 0.050, 0.042], friction=0.78, init_pos=[0.335, 0.0, 0.042], target_pos=[0.465, 0.0, 0.001], approach_speed=0.12, push_speed=0.15)),
        ("Side-2.20kg-mu0.78", V4Scenario(scenario_id=18, regime="Heavy-Side", mass=2.20, size=[0.055, 0.050, 0.042], friction=0.78, init_pos=[0.335, 0.0, 0.042], init_yaw=0.25, target_pos=[0.335, 0.13, 0.001], approach_speed=0.10, push_speed=0.14)),
    ]
    est_rows = []
    for cname, sc in est_cases:
        for est in ("oracle", "residual", "residual_3d", "gmo"):
            sim = Z1V4Sim(estimator_type=est, inner_freq_hz=500.0, gravity_ff=True)
            r = run_one(sim, sc, V4_FIXED_PRESETS["Fixed-Medium"])
            row = {"case": cname, "estimator": est, **{k: r[k] for k in ["success", "raw_peak_N", "filt_peak_N", "est_peak_N", "est_rmse_N", "final_dist_cm", "slip_mm"]}}
            est_rows.append(row)
            print(f"  {cname:22s} | {est:11s} | succ={r['success']} rawPk={r['raw_peak_N']:5.2f}N filtPk={r['filt_peak_N']:5.2f}N estPk={r['est_peak_N']:5.2f}N rmse={r['est_rmse_N']:.3f}N")
    pd.DataFrame(est_rows).to_csv(OUT / "estimator_comparison.csv", index=False)

    # --- 4. Timestep sensitivity check ---
    print("\n=== 4. Timestep Sensitivity Check (dt = 0.25 / 0.5 / 1.0 ms, GMO) ===")
    lines.append("\n## 4. 物理步长敏感性复核\n")
    dt_rows = []
    sc_heavy = heavy_cases[1][1]
    for dt in (0.00025, 0.0005, 0.001):
        sim = Z1V4Sim(timestep=dt, estimator_type="gmo", inner_freq_hz=500.0, gravity_ff=True)
        r = run_one(sim, sc_heavy, V4_FIXED_PRESETS["Fixed-Medium"])
        row = {"dt_ms": dt * 1000.0, **{k: r[k] for k in ["success", "raw_peak_N", "filt_peak_N", "est_peak_N", "est_rmse_N", "slip_mm", "angle_deg", "max_gap_ms", "grip_lost"]}}
        dt_rows.append(row)
        print(f"  dt={dt*1000:5.2f}ms | succ={r['success']} rawPk={r['raw_peak_N']:5.2f}N filtPk={r['filt_peak_N']:5.2f}N estPk={r['est_peak_N']:5.2f}N rmse={r['est_rmse_N']:.3f}N slip={r['slip_mm']:.2f}mm gap={r['max_gap_ms']:.1f}ms")
    pd.DataFrame(dt_rows).to_csv(OUT / "dt_sensitivity.csv", index=False)
    print(f"\nSaved all Stage 1 CSVs to {OUT}")


if __name__ == "__main__":
    main()
