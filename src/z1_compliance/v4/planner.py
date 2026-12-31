"""V4 Push Planner & Free-Space Probe Planner.

- Never reads MuJoCo contact boolean (`in_contact`) — relies solely on
  estimated normal force & geometric gap (real-robot compatible).
- Supports configurable approach_speed and push_speed to test high-speed impacts.
- Supports optional simulated visual pose noise (e.g., ArUco +/-3 mm, +/-2 deg)
  and measurement delay.
"""

from __future__ import annotations

from collections import deque
import numpy as np


class V4PushPlanner:
    """Straight-segment planar push planner with backoff/realign and clean exit."""

    def __init__(
        self,
        approach_speed: float = 0.09,
        push_speed: float = 0.14,
        exit_speed: float = 0.16,
    ) -> None:
        self.approach_speed = float(approach_speed)
        self.push_speed = float(push_speed)
        self.exit_speed = float(exit_speed)

        self.u = np.array([1.0, 0.0], dtype=np.float64)
        self.initial_u = self.u.copy()
        self.angle = 0.0
        self.target = np.zeros(2, dtype=np.float64)
        self.size = np.array([0.045, 0.045, 0.035], dtype=np.float64)
        self.xy = np.zeros(2, dtype=np.float64)
        self.z = 0.045
        self.phase = "approach"
        self.frozen = False
        self.replans = 0
        self.speed_now = 0.0
        self.roll_offset = 0.0
        self.exit_xy = np.zeros(2, dtype=np.float64)
        self._pose_queue: deque[tuple[np.ndarray, float]] = deque()
        self._pose_delay_steps = 0

    def reset(
        self,
        block_pos: np.ndarray,
        target_pos: np.ndarray,
        size: np.ndarray | list[float],
        yaw: float,
        approach_speed: float | None = None,
        push_speed: float | None = None,
        pose_delay_steps: int = 0,
    ) -> np.ndarray:
        if approach_speed is not None:
            self.approach_speed = float(approach_speed)
        if push_speed is not None:
            self.push_speed = float(push_speed)

        block_xy = np.asarray(block_pos[:2], dtype=np.float64)
        self.target = np.asarray(target_pos[:2], dtype=np.float64).copy()
        self.size = np.asarray(size, dtype=np.float64).copy()
        self.u = self._direction(block_xy)
        self.initial_u = self.u.copy()
        self.angle = float(np.arctan2(self.u[1], self.u[0]))
        # Keep T-paddle blade center safely above table and aligned with block
        self.z = float(max(0.032, 2.0 * self.size[2] - 0.025))
        self.xy = self.behind(block_xy, yaw) - 0.020 * self.u
        self.phase = "approach"
        self.frozen = False
        self.replans = 0
        self.speed_now = 0.0
        self.roll_offset = 0.0
        self.exit_xy = self.xy.copy()
        self._pose_delay_steps = int(max(0, pose_delay_steps))
        self._pose_queue = deque(
            [(block_xy.copy(), float(yaw)) for _ in range(self._pose_delay_steps + 1)]
        )
        return np.array([self.xy[0], self.xy[1], self.z], dtype=np.float64)

    def _direction(self, block_xy: np.ndarray) -> np.ndarray:
        d = self.target - block_xy
        return d / max(float(np.linalg.norm(d)), 1e-9)

    def behind(self, block_xy: np.ndarray, yaw: float) -> np.ndarray:
        a = yaw - self.angle
        h = float(self.size[:2] @ np.abs([np.cos(a), np.sin(a)]))
        # Blade half thickness is 0.008 m
        return block_xy - self.u * (h + 0.008)

    def align(self, q: np.ndarray, initial: bool = False) -> np.ndarray:
        roll = q[0] - self.angle
        if initial:
            self.roll_offset = -np.pi * round(roll / np.pi)
        q[5] = roll + self.roll_offset
        return q

    def step(
        self,
        block_pos: np.ndarray,
        block_yaw: float,
        ee_pos: np.ndarray,
        est_force_xy: np.ndarray,
        dt: float,
        tol: float,
    ) -> np.ndarray:
        # Optional simulated visual delay
        self._pose_queue.append((np.asarray(block_pos[:2], dtype=np.float64).copy(), float(block_yaw)))
        while len(self._pose_queue) > self._pose_delay_steps + 1:
            self._pose_queue.popleft()
        obs_xy, obs_yaw = self._pose_queue[0]

        delta = self.target - obs_xy
        dist = float(np.linalg.norm(delta))
        if dist <= tol:
            self.frozen = True

        # Contact inference purely from planned gap + estimated force (NO sim contact bit)
        gap = float((self.behind(obs_xy, obs_yaw) - ee_pos[:2]) @ self.u)
        normal_force = float(-est_force_xy @ self.u)
        est_contact = gap < 0.004 and normal_force > 0.45

        if self.phase in ("approach", "push"):
            if est_contact:
                self.phase = "push"
            if dist < min(0.009, tol * 0.5) or float(delta @ self.u) <= 0.004:
                self.phase = "exit"
                self.exit_xy = self.xy.copy()
                self.speed_now = 0.0
            elif not self.frozen and self.phase == "push":
                lateral = float(delta @ np.array([-self.u[1], self.u[0]]))
                if abs(lateral) > 0.013 and self.replans < 2:
                    self.phase = "backoff"
                    self.exit_xy = self.xy.copy()
                    self.replans += 1
                    self.speed_now = 0.0

        if self.phase in ("exit", "backoff"):
            self.speed_now = min(self.exit_speed, self.speed_now + dt * 1.5)
            self.xy -= self.speed_now * dt * self.u
            if float(np.linalg.norm(self.xy - self.exit_xy)) >= 0.052:
                self.phase = "hold" if self.phase == "exit" else "realign"
                self.speed_now = 0.0
        elif self.phase == "realign":
            new_u = self._direction(obs_xy)
            da = float(
                np.arctan2(new_u @ np.array([-self.u[1], self.u[0]]), new_u @ self.u)
            )
            self.angle += float(np.clip(da, -dt * 2.0, dt * 2.0))
            self.u = np.array([np.cos(self.angle), np.sin(self.angle)], dtype=np.float64)
            error = self.behind(obs_xy, obs_yaw) - 0.018 * self.u - self.xy
            en = float(np.linalg.norm(error))
            self.xy += error * min(1.0, dt * 0.14 / max(en, 1e-9))
            if abs(da) < 0.01 and en < 0.002:
                self.phase = "approach"
        elif self.phase != "hold":
            if self.phase == "approach":
                target_speed = self.approach_speed
            else:
                target_speed = min(self.push_speed, 0.04 + 0.95 * dist)
            self.speed_now += float(np.clip(target_speed - self.speed_now, -dt * 0.85, dt * 0.85))
            self.xy += self.u * self.speed_now * dt

        return np.array([self.xy[0], self.xy[1], self.z], dtype=np.float64)


class FreeSpaceProbePlanner:
    """Planner for free-space payload tracking and external force-release probes."""

    def __init__(self, tracking: bool = False, anchor: np.ndarray | None = None) -> None:
        self.tracking = bool(tracking)
        self.anchor = (
            np.array([0.36, 0.0, 0.10], dtype=np.float64)
            if anchor is None
            else np.asarray(anchor, dtype=np.float64).copy()
        )
        self.u = np.array([1.0, 0.0], dtype=np.float64)
        self.initial_u = self.u.copy()
        self.angle = 0.0
        self.phase = "free"
        self.replans = 0
        self.time = 0.0
        self.roll_offset = 0.0

    def reset(self, *args, **kwargs) -> np.ndarray:
        self.time = 0.0
        self.u = np.array([1.0, 0.0], dtype=np.float64)
        self.initial_u = self.u.copy()
        self.angle = 0.0
        self.phase = "free"
        self.replans = 0
        self.roll_offset = 0.0
        return self.anchor.copy()

    def align(self, q: np.ndarray, initial: bool = False) -> np.ndarray:
        q[5] = q[0]
        return q

    def step(self, *args, dt: float = 0.002, **kwargs) -> np.ndarray:
        self.time += dt
        ref = self.anchor.copy()
        if self.tracking:
            ref[1] += 0.06 * (1.0 - np.cos(2.0 * np.pi * self.time / 3.0))
        return ref
