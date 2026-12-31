"""Separate free-space payload tracking and applied-wrench/release experiments."""

import argparse

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from render_replay import OUT, act, actor_from

from z1_compliance.controllers import PlanarPushPlanner
from z1_compliance.envs import Z1CompliantPushEnv


class FreeSpace(PlanarPushPlanner):
    def __init__(self, tracking):
        super().__init__()
        self.tracking = tracking

    def reset(self, *args):
        self.angle = 0.0
        self.u = np.array([1.0, 0.0])
        self.replans = 0
        self.phase = "free"
        self.time = 0.0
        self.anchor = np.array([0.37, 0.0, 0.19])
        return self.anchor.copy()

    def step(self, state, dt, tol):
        self.time += dt
        ref = self.anchor.copy()
        if self.tracking:
            ref[1] = 0.05 * (1 - np.cos(2 * np.pi * self.time / 3.0))
        return ref


def run_case(e, net, method, load, angle):
    sim = e.sim
    tracking = angle is None
    e.planner = FreeSpace(tracking)
    b = sim.ft_sensor.tool_body_id
    # Additional compact load at original tool COM, solid sphere radius 20 mm.
    sim.model.body_mass[b] = 0.16 + load
    sim.model.body_inertia[b] = (
        np.array([0.00019, 0.00016, 0.00032]) + 0.4 * load * 0.02**2
    )
    sim.ft_sensor.tool_mass = 0.16 + load
    sim.trace_commands = True
    obs, _ = e.reset(seed=402)
    direction = np.array(
        [np.cos(np.deg2rad(angle or 0)), np.sin(np.deg2rad(angle or 0))]
    )
    name = f"load_{load:.2f}" if tracking else f"force_{angle}"
    rows = []
    traces = []
    for j in range(175):
        t = j * e.dt
        amp = (
            0.0
            if tracking or not 0.6 < t < 1.6
            else 10 * np.sin(np.pi * (t - 0.6)) ** 2
        )
        sim.data.xfrc_applied[b, :2] = direction * amp
        obs, _, term, tr, k = e.step(act(net, obs))
        s = e._last_state
        if s.in_contact:
            raise RuntimeError("unexpected block contact")
        for ts, raw, applied in sim.command_trace:
            traces.append([method, name, ts - 0.04, *raw, *applied])
        rows.append(
            [
                method,
                name,
                t + e.dt,
                amp,
                *s.wrench.force_world[:2],
                *s.ee_pos,
                *s.ee_vel,
                *e.nominal,
                *e.command,
                *e.gains,
                *e.requested_velocity,
                *e.applied_velocity,
            ]
        )
        if term or tr:
            break
    df = pd.DataFrame(
        rows,
        columns=[
            "method",
            "case",
            "time",
            "applied_N",
            "fx",
            "fy",
            "x",
            "y",
            "z",
            "vx",
            "vy",
            "vz",
            "ref_x",
            "ref_y",
            "ref_z",
            "cmd_x",
            "cmd_y",
            "cmd_z",
            "Bu",
            "Ku",
            "Bv",
            "Kv",
            *[f"dq_raw{i}" for i in range(6)],
            *[f"dq_limited{i}" for i in range(6)],
        ],
    )
    tau = pd.DataFrame(
        traces,
        columns=[
            "method",
            "case",
            "time",
            *[f"tau_raw{i}" for i in range(6)],
            *[f"tau_limited{i}" for i in range(6)],
        ],
    )
    base = df.loc[(df.time >= 0.4) & (df.time <= 0.6), ["x", "y"]].mean().values
    df["deflection_mm"] = (df[["x", "y"]].values - base) @ direction * 1000
    late = df[df.time >= 3.0].deflection_mm
    summary = dict(
        method=method,
        case=name,
        complete=len(df) == 175 and not term,
        tracking_mm=k["tracking_rmse"] * 1000,
        jerk_m_s3=k["jerk_rms"],
        max_yield_mm=df.deflection_mm.max() if not tracking else np.nan,
        residual_mm=late.abs().mean() if not tracking else np.nan,
        residual_p2p_mm=late.max() - late.min() if not tracking else np.nan,
        torque_clips=k["torque_clips"],
        speed_clips=k["speed_clips"],
        workspace_clips=k["workspace_clips"],
    )
    return df, tau, summary


def probe(fixed_only=False):
    torch.set_num_threads(1)
    dest = OUT / "probes"
    dest.mkdir(exist_ok=True, parents=True)
    e = Z1CompliantPushEnv()
    runs = [("Fixed-Medium", None)]
    if not fixed_only:
        runs.append(("Asymmetric", actor_from(OUT / "asymmetric_sac_dr/best_model.pt")))
    results = []
    for name, net in runs:
        for load in [0.0, 0.25, 0.5]:
            results.append(run_case(e, net, name, load, None))
        for angle in [0, 90, 180, 270]:
            results.append(run_case(e, net, name, 0, angle))
    df = pd.concat([r[0] for r in results])
    df.to_csv(dest / "trajectory.csv", index=False)
    pd.concat([r[1] for r in results]).to_csv(dest / "torques.csv.gz", index=False)
    summary = pd.DataFrame([r[2] for r in results])
    summary.to_csv(dest / "summary.csv", index=False)
    print(summary.to_string(index=False))
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True)
    for method, color in [("Fixed-Medium", "#ad5620"), ("Asymmetric", "#007979")]:
        part = df[(df.method == method) & (df.case == "force_90")]
        if part.empty:
            continue
        for ax, (key, title) in zip(
            axes.flat,
            [
                ("fy", "Measured force (N)"),
                ("deflection_mm", "Yield (mm)"),
                ("vy", "Velocity (m/s)"),
                ("Bv", "Damping (Ns/m)"),
                ("Kv", "Stiffness (N/m)"),
                ("applied_N", "Applied force (N)"),
            ],
        ):
            ax.plot(part.time, part[key], label=method, color=color)
            ax.axvline(1.6, ls=":", color="gray")
            ax.set_title(title)
            ax.grid(alpha=0.18)
    axes[0, 0].legend()
    fig.supxlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(dest / "release.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fixed-only", action="store_true")
    probe(p.parse_args().fixed_only)
