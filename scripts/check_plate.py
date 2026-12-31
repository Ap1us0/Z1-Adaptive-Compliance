"""Check the frozen controller across all 24 structured scenarios."""

import numpy as np
from run_phase1_baseline import PRESETS, build_benchmark_scenarios
from z1_compliance.envs import Z1CompliantPushEnv


def main():
    env = Z1CompliantPushEnv(fixed_admittance=PRESETS["Fixed-Medium"][0])
    passed = 0
    for idx, case in enumerate(build_benchmark_scenarios(0, 2026)):
        env.reset(seed=idx, options=case)
        peak = 0.0
        for _ in range(env.max_steps):
            _, _, term, trunc, info = env.step(np.zeros(4))
            peak = max(peak, env.sim.max_joint_speed)
            if term or trunc:
                break
        print(
            idx,
            info["result"],
            info["steps"],
            info["phase"],
            round(info["dist_to_target"] * 100, 2),
            round(info["peak_force"], 2),
            info["replans"],
            round(peak, 2),
            flush=True,
        )
        passed += int(info["is_success"])
    print(f"Passed {passed}/24")
    if passed != 24:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
