"""Ablation on 24 random cases, freezing per-tool gains at calibration means."""

import sys
import pandas as pd
from compare_grip import BASE, PRESETS, run
from z1_compliance.controllers import AdmittanceParams

name = sys.argv[1]
ref = pd.read_csv(BASE / f"{name}_SAC.csv").query("case < 24")
assert len(ref) == 24
bu, ku, bv, kv = ref[["Bu", "Ku", "Bv", "Kv"]].mean().values
PRESETS["Fixed-Frozen"] = (AdmittanceParams(1.5, bu, ku, 1.5, bv, kv), 1.0)
run(name, "Frozen", start=24)
