"""Validate paired cases and summarize frozen checkpoints. Never tune on holdout."""

from pathlib import Path
import pandas as pd
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs/v2"
KEYS = "mass size_x size_y size_z init_x init_y yaw goal_x goal_y com_x com_y noise delay friction angle_deg".split()
METRICS = (
    "final_dist_cm peak_force_N tracking_mm offset_mm jerk_m_s3 max_side_cm".split()
)


def check_pairs(df, n, methods):
    assert len(df) == n * methods and df.method.nunique() == methods
    assert not df.duplicated(["method", "scenario_id"]).any()
    assert df.groupby("scenario_id")[KEYS].nunique().eq(1).all().all()
    assert df.groupby("scenario_id").size().eq(methods).all()
    assert np.isfinite(df[METRICS].values).all()
    assert ((df.success == 1) == (df.result == "success")).all()
    assert (df.loc[df.success == 1, "final_dist_cm"] <= 3).all()


def main():
    main = pd.read_csv(OUT / "ablation/all_methods_episodes.csv")
    check_pairs(main, 76, 6)
    side = main[(main.scenario_id < 24) & np.isclose(abs(main.angle_deg), 90)]
    assert len(side) == 36
    side.to_csv(OUT / "ablation/horizontal.csv", index=False)
    print("Horizontal", side.groupby("method").success.sum())
    print("Standard", main[main.scenario_id < 24].groupby("method").success.sum())
    print(
        "Limits",
        main.groupby("method")[
            ["max_joint_speed", "speed_clips", "torque_clips", "workspace_clips"]
        ].max(),
    )
    hold = pd.concat(
        [
            pd.read_csv(OUT / "holdout" / f"{m}.csv")
            for m in ("Fixed-Medium", "Asymmetric")
        ]
    )
    check_pairs(hold, 64, 2)
    hold.groupby("method")[["success", *METRICS]].agg(["mean", "std"]).to_csv(
        OUT / "holdout/summary.csv"
    )
    cols = ["success", *METRICS]
    a, b = [
        hold[hold.method == method].set_index("scenario_id")[cols]
        for method in ("Asymmetric", "Fixed-Medium")
    ]
    diff = a - b
    diff.to_csv(OUT / "holdout/paired_differences.csv")
    rng = np.random.default_rng(314159)
    means = diff.to_numpy()[rng.integers(0, len(diff), (10000, len(diff)))].mean(axis=1)
    intervals = pd.DataFrame(
        {
            "mean_diff": diff.mean(),
            "lower": np.quantile(means, 0.025, axis=0),
            "upper": np.quantile(means, 0.975, axis=0),
        }
    )
    intervals.to_csv(OUT / "holdout/paired_bootstrap.csv")
    print("Holdout, paired difference (Asymmetric minus Fixed-Medium)", intervals)
    print("Common successes", int(((a.success == 1) & (b.success == 1)).sum()))
    print(hold.groupby("method")[cols].mean().to_string())
    for name in ("asymmetric_sac_dr", "standard_sac", "symmetric_sac_dr"):
        history = pd.read_csv(OUT / name / "eval_history.csv")
        assert list(history.step) == list(range(10000, 50001, 10000))
        print(
            name,
            history.loc[
                (history.eval_return + 10 * history.eval_success_rate).idxmax()
            ].to_dict(),
        )
    probes = pd.read_csv(OUT / "probes/summary.csv")
    assert len(probes) == 14 and probes.complete.all()
    tau = pd.read_csv(OUT / "probes/torques.csv.gz")
    limits = np.array([30, 60, 30, 30, 30, 30])
    np.testing.assert_allclose(
        np.clip(tau.filter(regex="^tau_raw").values, -limits, limits),
        tau.filter(regex="^tau_limited").values,
        atol=1e-6,
    )
    print("Pairing, completion, limit and metric checks passed.")


if __name__ == "__main__":
    main()
