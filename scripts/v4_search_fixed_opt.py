"""V4 Stage 2: Fixed-Opt grid search (on calib split) & 8-regime baseline evaluation (on test split).

Evaluates: Fixed-Soft, Fixed-Medium, Fixed-Stiff, Fixed-Opt, Rule-Based
across all 8 adaptive regimes to verify genuine stiffness/compliance tradeoffs
BEFORE launching GPU RL training.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from z1_compliance.v4.admittance import V4_FIXED_PRESETS
from z1_compliance.v4.benchmarks import build_v4_scenarios
from z1_compliance.v4.env import Z1V4PushEnv
from scripts.v4_evaluate import run_policy_on_scenarios

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/v4/stage2"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    calib_all = build_v4_scenarios("calib", seed=202604)
    calib_push = [s for s in calib_all if s.mode == "push"]
    test_all = build_v4_scenarios("test", seed=202604)

    env = Z1V4PushEnv(domain_randomization=False, estimator_type="gmo", inner_freq_hz=500.0)

    # 1. Grid search Fixed-Opt on calib split ONLY
    print(f"=== 1. Searching Fixed-Opt on {len(calib_push)} calib push scenarios ===")
    candidates = []
    for k_par in (250.0, 450.0, 650.0, 900.0, 1200.0):
        for zeta in (0.75, 1.05):
            b_par = round(2.0 * zeta * np.sqrt(1.5 * k_par), 1)
            k_perp = min(1450.0, k_par * 1.15)
            b_perp = round(2.0 * zeta * np.sqrt(1.5 * k_perp), 1)
            candidates.append(np.array([b_par, k_par, b_perp, k_perp], dtype=np.float64))

    search_rows = []
    best_score = -1e9
    best_gains = None
    for idx, g in enumerate(candidates):
        df = run_policy_on_scenarios(env, calib_push, f"cand_{idx}", "fixed", fixed_gains=g)
        succ = float(df["success"].mean())
        ret = float(df["return"].mean())
        raw_pk = float(df["raw_peak_N"].mean())
        score = ret + 10.0 * succ
        search_rows.append(
            {
                "Bu": g[0], "Ku": g[1], "Bv": g[2], "Kv": g[3],
                "success_rate": succ, "mean_return": ret,
                "mean_raw_peak_N": raw_pk, "mean_dist_cm": float(df["final_dist_cm"].mean()),
                "mean_jerk": float(df["jerk_rms"].mean()), "score": score,
            }
        )
        print(f"  cand {idx+1:2d}/{len(candidates)}: Bu={g[0]:5.1f} Ku={g[1]:6.1f} | succ={succ*100:5.1f}% ret={ret:6.2f} rawPk={raw_pk:5.2f}N", flush=True)
        if score > best_score:
            best_score = score
            best_gains = g.copy()

    pd.DataFrame(search_rows).to_csv(OUT / "fixed_opt_search.csv", index=False)
    (OUT / "fixed_opt.json").write_text(
        json.dumps({"best_gains": best_gains.tolist(), "best_score": best_score}, indent=2),
        encoding="utf-8",
    )
    print(f"  -> Best Fixed-Opt: {np.round(best_gains, 1)} (score={best_score:.2f})")

    # 2. Evaluate all 5 non-RL methods on independent held-out 8-regime test split
    print(f"\n=== 2. Evaluating 5 Baselines on {len(test_all)} held-out test scenarios ===")
    frames = []
    for name, g in V4_FIXED_PRESETS.items():
        frames.append(run_policy_on_scenarios(env, test_all, name, "fixed", fixed_gains=g))
    frames.append(run_policy_on_scenarios(env, test_all, "Fixed-Opt", "fixed", fixed_gains=best_gains))
    frames.append(run_policy_on_scenarios(env, test_all, "Rule-Based", "rule"))

    df_all = pd.concat(frames, ignore_index=True)
    df_all.to_csv(OUT / "stage2_episodes.csv", index=False)

    push_df = df_all[df_all["mode"] == "push"]
    overall = push_df.groupby("method")[
        ["success", "return", "raw_peak_N", "filt_peak_N", "final_dist_cm", "tracking_mm", "offset_mm", "jerk_rms", "contact_count", "est_rmse_N"]
    ].mean().round(3)
    overall.to_csv(OUT / "stage2_push_overall.csv")
    print("\n=== Stage 2 Push Overall (48 held-out push cases) ===")
    print(overall.to_string())

    by_reg = push_df.groupby(["regime", "method"])[
        ["success", "raw_peak_N", "final_dist_cm", "jerk_rms"]
    ].mean().round(2)
    by_reg.to_csv(OUT / "stage2_push_by_regime.csv")
    print("\n=== Stage 2 By Regime (mean raw_peak_N / success) ===")
    piv_pk = push_df.pivot_table(index="regime", columns="method", values="raw_peak_N", aggfunc="mean").round(2)
    piv_su = push_df.pivot_table(index="regime", columns="method", values="success", aggfunc="mean").round(2)
    print("Peak raw force (N):\n", piv_pk.to_string())
    print("\nSuccess rate:\n", piv_su.to_string())
    print(f"\nSaved all Stage 2 results to {OUT}")


if __name__ == "__main__":
    main()
