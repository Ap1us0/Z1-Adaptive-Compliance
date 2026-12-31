"""Inspect Unitree Z1 MuJoCo model parameters and print audit table."""

from __future__ import annotations

import json

from z1_compliance.sim import Z1PushSim


def main() -> None:
    sim = Z1PushSim()
    report = sim.inspect_model()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
