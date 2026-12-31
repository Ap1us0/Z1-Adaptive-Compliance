"""Windows-compatible multiprocessing vectorized environment for V4 Z1 RL training.

Each worker runs in its own Python process (spawn safe) with single-threaded BLAS/OpenMP
so 12 workers cleanly utilize 12 CPU cores without contention.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from typing import Any

import numpy as np


def _worker(
    conn,
    env_kwargs: dict[str, Any],
    worker_seed: int,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    from z1_compliance.v4.env import Z1V4PushEnv

    env = Z1V4PushEnv(**env_kwargs)
    ep_idx = 0
    obs = None
    c_obs = None
    ep_ret = 0.0

    try:
        while True:
            cmd, data = conn.recv()
            if cmd == "reset":
                ep_idx += 1
                obs, info = env.reset(seed=worker_seed * 100000 + ep_idx)
                c_obs = info["critic_obs"]
                ep_ret = 0.0
                conn.send((obs, c_obs))
            elif cmd == "step":
                next_obs, reward, terminated, truncated, info = env.step(data)
                ep_ret += float(reward)
                next_c_obs = info["critic_obs"]
                final_info = None
                if terminated or truncated:
                    final_info = {
                        "return": ep_ret,
                        "is_success": bool(info["is_success"]),
                        "result": str(info["result"]),
                        "raw_peak_N": float(info["raw_peak_N"]),
                        "filt_peak_N": float(info["filt_peak_N"]),
                        "final_dist_cm": float(info["final_dist_cm"]),
                        "steps": int(info["steps"]),
                    }
                    ep_idx += 1
                    reset_obs, reset_info = env.reset(seed=worker_seed * 100000 + ep_idx)
                    reset_c_obs = reset_info["critic_obs"]
                    ep_ret = 0.0
                    # Send transition next_obs/next_c_obs for Bellman backup + auto-reset obs
                    conn.send(
                        (
                            next_obs,
                            next_c_obs,
                            float(reward),
                            bool(terminated),
                            bool(truncated),
                            reset_obs,
                            reset_c_obs,
                            final_info,
                        )
                    )
                else:
                    conn.send(
                        (
                            next_obs,
                            next_c_obs,
                            float(reward),
                            False,
                            False,
                            next_obs,
                            next_c_obs,
                            None,
                        )
                    )
            elif cmd == "close":
                conn.close()
                break
    except EOFError:
        pass


class SubprocV4VecEnv:
    """Vectorized V4 pushing environment using spawned subprocess workers."""

    def __init__(
        self,
        num_envs: int,
        env_kwargs: dict[str, Any],
        base_seed: int = 42,
    ) -> None:
        self.num_envs = int(num_envs)
        self.env_kwargs = dict(env_kwargs)
        ctx = mp.get_context("spawn")
        self._conns = []
        self._procs = []
        for i in range(self.num_envs):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(
                target=_worker,
                args=(child_conn, self.env_kwargs, int(base_seed) * 100 + i),
                daemon=True,
            )
            p.start()
            child_conn.close()
            self._conns.append(parent_conn)
            self._procs.append(p)

        self.actor_obs_dim = 55
        self.critic_obs_dim = 83
        self.act_dim = 4

    def reset(self) -> tuple[np.ndarray, np.ndarray]:
        for c in self._conns:
            c.send(("reset", None))
        results = [c.recv() for c in self._conns]
        actor_obs = np.stack([r[0] for r in results], axis=0).astype(np.float32)
        critic_obs = np.stack([r[1] for r in results], axis=0).astype(np.float32)
        return actor_obs, critic_obs

    def step(
        self, actions: np.ndarray
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        list[dict[str, Any] | None],
    ]:
        for c, a in zip(self._conns, actions):
            c.send(("step", np.asarray(a, dtype=np.float64)))
        results = [c.recv() for c in self._conns]
        next_actor = np.stack([r[0] for r in results], axis=0).astype(np.float32)
        next_critic = np.stack([r[1] for r in results], axis=0).astype(np.float32)
        rewards = np.array([r[2] for r in results], dtype=np.float32)
        terminateds = np.array([r[3] for r in results], dtype=bool)
        truncateds = np.array([r[4] for r in results], dtype=bool)
        reset_actor = np.stack([r[5] for r in results], axis=0).astype(np.float32)
        reset_critic = np.stack([r[6] for r in results], axis=0).astype(np.float32)
        final_infos = [r[7] for r in results]
        return (
            next_actor,
            next_critic,
            rewards,
            terminateds,
            truncateds,
            reset_actor,
            reset_critic,
            final_infos,
        )

    def close(self) -> None:
        for c in self._conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=2.0)
            if p.is_alive():
                p.terminate()
