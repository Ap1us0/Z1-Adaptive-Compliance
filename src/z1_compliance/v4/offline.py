"""Replay synchronized, preprocessed Z1 logs. No transport or command channel."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from .admittance import GAIN_HIGH, GAIN_LOW

FIELDS = (
    ["time_s"] + [f"q{i}_rad" for i in range(1, 7)]
    + [f"dq{i}_rad_s" for i in range(1, 7)]
    + [f"{name}_{axis}_m" for name in ("ee", "nominal") for axis in "xyz"]
    + ["offset_x_m", "offset_y_m", "offset_vx_m_s", "offset_vy_m_s",
       "force_x_N", "force_y_N", "Bu", "Ku", "Bv", "Kv", "u_x", "u_y", "tank_norm"]
)
ACTIONS = ["dBu_norm", "dKu_norm", "dBv_norm", "dKv_norm"]


def log_row(metrics, direction):
    """Convert a V4 observation snapshot to the same layout used by recorded logs."""
    m = metrics
    return np.r_[m.time, m.qpos, m.qvel, m.ee_pos, m.nominal_pos, m.xe_xy,
                 m.dxe_xy, m.est_force_xyz[:2], m.gains, direction, m.tank_norm]


class ObservationHistory:
    """One episode on the original policy clock. Validation precedes state changes."""
    def __init__(self, horizon=260):
        if not isinstance(horizon, int) or horizon <= 0:
            raise ValueError("horizon must be a positive number of policy steps")
        self.horizon = horizon
        self.reset()

    def reset(self):
        self.step = 0
        self.last_time = None
        self.last_force = None
        self.history = []

    def encode(self, row):
        z = np.asarray(row, dtype=np.float64)
        if z.shape != (len(FIELDS),) or not np.isfinite(z).all():
            raise ValueError("expected one finite numeric sample matching FIELDS")
        if self.step > self.horizon:
            raise ValueError("episode too long, reset history")
        if self.last_time is not None and abs(z[0] - self.last_time - 0.02) > 1e-5:
            raise ValueError("expected consecutive 50 Hz samples")
        gains, direction, tank = z[25:29], z[29:31], z[31]
        if np.any(gains < GAIN_LOW) or np.any(gains > GAIN_HIGH):
            raise ValueError("recorded gains outside training range")
        if abs(np.linalg.norm(direction) - 1) > 1e-4 or not 0 <= tank <= 1:
            raise ValueError("invalid push direction or normalized tank")
        force = z[23:25]
        prev = force if self.last_force is None else self.last_force
        rate = np.clip((force - prev) / .02 / 120., -3., 3.)
        error = (z[13:16] - z[16:19]) / .05
        cur = np.r_[z[1:7]/3., z[7:13]/2.5, error, z[19:21]/.05, z[21:23]/.25,
                    force/20., rate, (gains-GAIN_LOW)/(GAIN_HIGH-GAIN_LOW)*2-1,
                    direction, tank, self.step/self.horizon].astype(np.float32)
        compact = cur[[19, 20, 21, 22, 15, 16, 12, 13]]
        history = self.history or [compact] * 3
        obs = np.concatenate([cur, *history])
        if not np.isfinite(obs).all():
            raise ValueError("observation overflow")
        self.history = [*history[1:], compact]
        self.last_time, self.last_force = z[0], force.copy()
        self.step += 1
        return obs


class OfflineActor:
    """TorchScript evaluation only. Output is not a position or torque command."""
    def __init__(self, path):
        self.model = torch.jit.load(str(path), map_location="cpu").eval()

    @torch.inference_mode()
    def __call__(self, obs):
        x = torch.as_tensor(obs, dtype=torch.float32)
        if x.shape != (55,) or not torch.isfinite(x).all():
            raise ValueError("expected 55 finite inputs")
        out = self.model(x[None, :])
        if out.shape != (1, 4) or not torch.isfinite(out).all() or (out.abs() > 1).any():
            raise ValueError("invalid actor output")
        return out[0].numpy().copy()


def replay(path, actor, horizon=260):
    """Validate entire file before returning. Each CSV is exactly one episode."""
    encoder = ObservationHistory(horizon)
    predictions = []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != FIELDS:
            raise ValueError("column order or units do not match FIELDS")
        for line, row in enumerate(reader, 2):
            try:
                obs = encoder.encode(row)
                predictions.append(np.r_[float(row[0]), actor(obs)])
            except ValueError as exc:
                raise ValueError(f"line {line}: {exc}") from exc
    if not predictions:
        raise ValueError("empty episode")
    return np.stack(predictions)
