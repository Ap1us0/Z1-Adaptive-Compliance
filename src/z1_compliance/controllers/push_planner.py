"""Plan a straight segment, reorient on lateral deviation, brake and withdraw."""

import numpy as np


class PlanarPushPlanner:
    def __init__(self, push_speed=0.115):
        self.speed = push_speed

    def reset(self, block, target, size, yaw):
        self.origin = block[:2].copy()
        self.target = target[:2].copy()
        self.size = np.array(size)
        self.u = self.direction(block)
        self.initial_u = self.u.copy()
        self.angle = np.arctan2(self.u[1], self.u[0])
        self.z = max(0.029, size[2] * 0.95)
        self.xy = self.behind(block, yaw) - 0.018 * self.u
        self.phase = "approach"
        self.frozen = False
        self.replans = 0
        self.travel = 0.0
        self.speed_now = 0.0
        self.roll_offset = 0.0
        return np.r_[self.xy, self.z]

    def direction(self, block):
        d = self.target - block[:2]
        return d / max(np.linalg.norm(d), 1e-9)

    def behind(self, block, yaw):
        # Support function of the oriented footprint plus paddle half thickness.
        a = yaw - self.angle
        h = self.size[:2] @ np.abs([np.cos(a), np.sin(a)])
        return block[:2] - self.u * (h + 0.008)

    def align(self, q, initial=False):
        # For vertical Z1 local X, world yaw of local Y = pi/2 + q1 - q6.
        roll = q[0] - self.angle
        if initial:
            self.roll_offset = -np.pi * round(roll / np.pi)
        q[5] = roll + self.roll_offset
        return q

    def step(self, state, dt, tol):
        delta = self.target - state.block_pos[:2]
        dist = np.linalg.norm(delta)
        if dist <= tol:
            self.frozen = True
        if self.phase in ("approach", "push"):
            if state.in_contact:
                self.phase = "push"
            if dist < min(0.009, tol * 0.5) or delta @ self.u <= 0.004:
                self.phase = "exit"
                self.exit_xy = self.xy.copy()
                self.speed_now = 0.0
            elif not self.frozen and self.phase == "push":
                lateral = delta @ [-self.u[1], self.u[0]]
                if abs(lateral) > 0.012 and self.replans < 2:
                    self.phase = "backoff"
                    self.exit_xy = self.xy.copy()
                    self.replans += 1
                    self.speed_now = 0.0
        if self.phase in ("exit", "backoff"):
            self.speed_now = min(0.16, self.speed_now + dt * 1.5)
            self.xy -= self.speed_now * dt * self.u
            if np.linalg.norm(self.xy - self.exit_xy) >= 0.052:
                self.phase = "hold" if self.phase == "exit" else "realign"
                self.speed_now = 0.0
        elif self.phase == "realign":
            new = self.direction(state.block_pos)
            da = np.arctan2(new @ [-self.u[1], self.u[0]], new @ self.u)
            self.angle += np.clip(da, -dt * 2, dt * 2)
            self.u = np.array([np.cos(self.angle), np.sin(self.angle)])
            error = (
                self.behind(state.block_pos, state.block_yaw) - 0.016 * self.u - self.xy
            )
            self.xy += error * min(1.0, dt * 0.13 / max(np.linalg.norm(error), 1e-9))
            if abs(da) < 0.01 and np.linalg.norm(error) < 0.002:
                self.phase = "approach"
        elif self.phase != "hold":
            speed = (
                0.075
                if self.phase == "approach"
                else min(self.speed, 0.035 + 0.95 * dist)
            )
            self.speed_now += np.clip(speed - self.speed_now, -dt * 0.65, dt * 0.65)
            self.xy += self.u * self.speed_now * dt
        return np.r_[self.xy, self.z]
