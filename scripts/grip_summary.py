"""Paired summaries. Use contact reference only after simulation for the audit."""

from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1] / "outputs/v3"
data = pd.concat(
    [
        pd.read_csv(base / f"{tool}_{mode}.csv")
        for tool in ["direct", "t"]
        for mode in ["Medium", "Stiff", "SAC", "Frozen"]
    ],
    ignore_index=True,
)
assert len(data) == 336 and not data.duplicated(["tool", "mode", "case"]).any()
assert data.groupby("case")[["mass", "mu", "yaw"]].nunique().max().max() == 1
assert data.contact_samples.min() > 0
data["over_55N"] = (data.peak_N > 55).astype(int)
data["reached_under_55N"] = data.success * (1 - data.over_55N)
data.to_csv(base / "episodes.csv", index=False)
cols = [
    "success",
    "reached_under_55N",
    "over_55N",
    "peak_N",
    "error_cm",
    "max_side_cm",
    "jerk",
    "tracking_mm",
    "estimate_rmse_N",
    "slip_mm",
    "rotation_deg",
]
for name, v in [
    ("main", data[data["mode"] != "Frozen"]),
    ("ablation", data[data.case >= 24]),
]:
    g = v.groupby(["tool", "mode"])[cols]
    g.agg(["mean", "std", "max"]).to_csv(base / (name + ".csv"))
    print(name, g.mean().round(3).to_string())
rows = []
for tool, control, idx in [
    ("t", "direct", "structure"),
    ("direct", "Frozen", "adaptive"),
    ("t", "Frozen", "adaptive"),
]:
    x = data.query("tool==@tool and mode=='SAC'").set_index("case")
    if idx == "structure":
        y = data.query("tool==@control and mode=='SAC'").set_index("case")
    else:
        y = data.query("tool==@tool and mode=='Frozen'").set_index("case")
    d = x.loc[y.index, cols] - y[cols]
    limits = np.quantile(
        d.values[np.random.default_rng(7).integers(0, len(d), (10000, len(d)))].mean(
            axis=1
        ),
        [0.025, 0.975],
        axis=0,
    )
    for i, key in enumerate(cols):
        rows.append([tool, control, key, len(d), d[key].mean(), *limits[:, i]])
pd.DataFrame(
    rows, columns=["tool", "minus", "metric", "n", "difference", "lower", "upper"]
).to_csv(base / "paired_ci.csv", index=False)
