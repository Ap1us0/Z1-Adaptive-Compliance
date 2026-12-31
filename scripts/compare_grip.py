"""Paired v3 experiment. Same 24 directions/loads and 24 new randomized conditions."""

from pathlib import Path
import argparse, csv
import numpy as np
import torch
from run_phase1_baseline import build_benchmark_scenarios, PRESETS
from render_replay import actor_from, act, OUT
from z1_compliance.grip import GripEnv

BASE = OUT.parent / "v3"


def cases():
    rng = np.random.default_rng(731106)
    for i, c in enumerate(build_benchmark_scenarios(24, 731106)):
        b, t = c["block_cfg"], c["target_cfg"]
        old = np.array(b.init_pos[:2])
        d = t.pos[:2] - old
        delta = (
            np.array([0.335, 0])
            if i < 24
            else rng.uniform([0.313, -0.035], [0.349, 0.035])
        )
        b.init_pos[:2] = list(delta)
        t.pos[:2] = list(delta + d)
        if i >= 24:
            c.update(
                com=rng.uniform(-0.004, 0.004, 2),
                delay=int(rng.integers(2)),
                ft_noise=rng.uniform(0, 0.3),
            )
        yield c


def run(tool, mode, n=48, start=0, checkpoint=None):
    torch.set_num_threads(1)
    dest = (
        BASE / (tool + "_" + mode + ".csv")
        if not checkpoint
        else BASE / (tool + "_retrained.csv")
    )
    net = (
        actor_from(checkpoint or OUT / "asymmetric_sac_dr/best_model.pt")
        if mode == "SAC"
        else None
    )
    env = GripEnv(tool, fixed_admittance=None if net else PRESETS["Fixed-" + mode][0])
    BASE.mkdir(exist_ok=True)
    with open(dest, "w", newline="") as f:
        for i, c in enumerate(cases()):
            if i < start:
                continue
            if i >= n:
                break
            o, k = env.reset(seed=531000 + i, options=c)
            b = c["block_cfg"]
            init_err = np.linalg.norm(env.nominal - env._last_state.ee_pos)
            v = np.array([-env.planner.u[1], env.planner.u[0]])
            start_xy = env._last_state.block_pos[:2]
            maxside = 0
            gains = []
            for j in range(env.max_steps):
                o, r, t, tr, k = env.step(act(net, o))
                gains.append(env.gains.copy())
                maxside = max(
                    maxside, abs((env._last_state.block_pos[:2] - start_xy) @ v)
                )
                if t or tr:
                    break
            s = env.sim
            row = dict(
                tool=tool,
                mode=mode,
                case=i,
                regime=c["regime"],
                mass=b.mass,
                mu=b.friction[0],
                yaw=b.init_yaw,
                init_mm=1000 * init_err,
                result=k["result"],
                success=int(k["is_success"]),
                steps=j + 1,
                error_cm=100 * k["dist_to_target"],
                max_side_cm=100 * maxside,
                peak_N=k["peak_force"],
                estimated_peak_N=k["estimated_peak"],
                raw_peak_N=k["raw_peak"],
                estimate_rmse_N=k["force_rmse"],
                jerk=k["jerk_rms"],
                tracking_mm=k["tracking_rmse"] * 1000,
                offset_mm=k["offset_rms"] * 1000,
                slip_mm=k["slip_mm"],
                rotation_deg=k["angle_deg"],
                gap_ms=k["gap_ms"],
                finger_block_steps=s.bypass,
                table_hits=s.table_hits,
                replans=k["replans"],
                contact_samples=s.count,
            )
            for l, key in enumerate(["Bu", "Ku", "Bv", "Kv"]):
                row[key] = np.mean(np.array(gains)[:, l])
            if i == start:
                w = csv.DictWriter(f, fieldnames=row)
                w.writeheader()
            w.writerow(row)
            f.flush()
            if i % 8 == 7:
                print(tool, mode, i + 1, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tool", choices=["direct", "t"])
    p.add_argument("mode", choices=["Medium", "Stiff", "Soft", "SAC"])
    p.add_argument("--n", type=int, default=48)
    p.add_argument("--checkpoint", type=Path)
    a = p.parse_args()
    run(a.tool, a.mode, a.n, checkpoint=a.checkpoint)
