"""Unified training script for Phase 2 (SAC) and Phase 3 (Symmetric/Asymmetric SAC + DR).

Modes:
  - standard_sac       : Phase 2 — Standard SAC on nominal block with arbitrary push directions (no DR)
  - symmetric_sac_dr   : Ablation — Symmetric SAC (no privileged critic) + full Domain Randomization
  - asymmetric_sac_dr  : Phase 3 — Asymmetric Actor-Critic SAC (privileged critic) + full Domain Randomization
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.rl import AsymmetricReplayBuffer, SACAgent, SACConfig
from z1_compliance.utils import BlockConfig, TargetConfig


def make_nominal_arbitrary_dir_options(rng: np.random.Generator) -> dict:
    """Nominal block (0.8 kg, mu=0.4) with arbitrary push direction (for Phase 2 No-DR)."""
    bx = float(rng.uniform(0.36, 0.41))
    by = float(rng.uniform(-0.05, 0.05))
    yaw = float(rng.uniform(-0.4, 0.4))
    for _ in range(25):
        dist = float(rng.uniform(0.11, 0.16))
        ang = float(rng.uniform(-np.pi, np.pi))
        tx = bx + dist * np.cos(ang)
        ty = by + dist * np.sin(ang)
        if 0.25 <= tx <= 0.55 and -0.22 <= ty <= 0.22:
            break
    else:
        tx, ty = bx + 0.12, by
    return {
        "block_cfg": BlockConfig(
            mass=0.8,
            size=[0.045, 0.045, 0.035],
            friction=[0.40, 0.005, 0.0001],
            init_pos=[bx, by, 0.035],
            init_yaw=yaw,
        ),
        "target_cfg": TargetConfig(pos=[tx, ty, 0.001], tolerance=0.03),
    }


def evaluate_policy(
    agent: SACAgent,
    eval_env: Z1CompliantPushEnv,
    n_episodes: int = 20,
    seed: int = 999,
) -> dict[str, float]:
    returns, successes, dists, peaks, forces = [], [], [], [], []
    for ep in range(n_episodes):
        obs, info = eval_env.reset(seed=seed + ep, options={"randomize": True})
        ep_ret = 0.0
        for _ in range(eval_env.max_steps):
            action = agent.select_action(obs, deterministic=True)
            obs, r, terminated, truncated, info = eval_env.step(action)
            ep_ret += r
            if terminated or truncated:
                break
        returns.append(ep_ret)
        successes.append(float(info["is_success"]))
        dists.append(float(info["dist_to_target"]))
        peaks.append(float(info["peak_force"]))
        forces.append(float(info["mean_force"]))
    return {
        "eval_return": float(np.mean(returns)),
        "eval_success_rate": float(np.mean(successes)),
        "eval_final_dist_cm": float(100.0 * np.mean(dists)),
        "eval_peak_force_N": float(np.mean(peaks)),
        "eval_mean_force_N": float(np.mean(forces)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SAC / Asymmetric SAC for Z1 Pushing"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["standard_sac", "symmetric_sac_dr", "asymmetric_sac_dr"],
    )
    parser.add_argument("--total-steps", type=int, default=60_000)
    parser.add_argument("--warmup-steps", type=int, default=2_500)
    parser.add_argument("--eval-interval", type=int, default=5_000)
    parser.add_argument("--updates-per-step", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--tool", choices=["direct", "t", "v2"], default="v2")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    use_dr = args.mode in ("symmetric_sac_dr", "asymmetric_sac_dr")
    use_asymmetric = args.mode == "asymmetric_sac_dr"

    env_type = Z1CompliantPushEnv
    if args.tool != "v2":
        from functools import partial
        from z1_compliance.grip import GripEnv

        env_type = partial(GripEnv, tool=args.tool)
    env = env_type(domain_randomization=use_dr, max_steps=250)
    eval_env = env_type(domain_randomization=True, max_steps=250)

    env.action_space.seed(args.seed)
    actor_obs_dim = env.actor_obs_dim
    critic_obs_dim = env.critic_obs_dim if use_asymmetric else env.actor_obs_dim
    act_dim = env.action_space.shape[0]

    sac_cfg = SACConfig(
        hidden_dims=(128, 128),
        actor_lr=3e-4,
        critic_lr=3e-4,
        alpha_lr=3e-4,
        gamma=0.99,
        tau=0.005,
        batch_size=128,
        buffer_size=150_000,
    )
    agent = SACAgent(
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        act_dim=act_dim,
        config=sac_cfg,
        device=args.device,
    )
    buffer = AsymmetricReplayBuffer(
        capacity=sac_cfg.buffer_size,
        actor_obs_dim=actor_obs_dim,
        critic_obs_dim=critic_obs_dim,
        act_dim=act_dim,
    )

    with open(out_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "tool": args.tool,
                "use_dr": use_dr,
                "use_asymmetric": use_asymmetric,
                "total_steps": args.total_steps,
                "seed": args.seed,
                "device": str(agent.device),
                "actor_obs_dim": actor_obs_dim,
                "act_dim": act_dim,
                "hidden_dims": sac_cfg.hidden_dims,
                "update_every": 3,
                "warmup": args.warmup_steps,
                "critic_obs_dim": critic_obs_dim,
            },
            f,
            indent=2,
        )

    ep_csv = open(out_dir / "train_episodes.csv", "w", newline="", encoding="utf-8")
    ep_writer = csv.writer(ep_csv)
    ep_writer.writerow(
        [
            "step",
            "episode",
            "return",
            "success",
            "final_dist_cm",
            "peak_force_N",
            "alpha",
            "elapsed_s",
        ]
    )

    eval_csv = open(out_dir / "eval_history.csv", "w", newline="", encoding="utf-8")
    eval_writer = csv.writer(eval_csv)
    eval_writer.writerow(
        [
            "step",
            "eval_return",
            "eval_success_rate",
            "eval_final_dist_cm",
            "eval_peak_force_N",
            "eval_mean_force_N",
            "elapsed_s",
        ]
    )

    def _reset_train_env(ep_idx: int):
        if use_dr:
            return env.reset(
                seed=args.seed * 10000 + ep_idx, options={"randomize": True}
            )
        return env.reset(
            seed=args.seed * 10000 + ep_idx,
            options=make_nominal_arbitrary_dir_options(rng),
        )

    t_start = time.perf_counter()
    episode = 0
    obs, info = _reset_train_env(episode)
    c_obs = info["critic_obs"] if use_asymmetric else obs
    ep_return = 0.0
    best_eval_score = -1e9

    print(
        f"[{args.mode}] Starting training on {agent.device} | "
        f"DR={use_dr} | Asymmetric={use_asymmetric} | Steps={args.total_steps}"
    )

    for step in range(1, args.total_steps + 1):
        if step <= args.warmup_steps:
            action = env.action_space.sample()
        else:
            action = agent.select_action(obs, deterministic=False)

        next_obs, reward, terminated, truncated, next_info = env.step(action)
        next_c_obs = next_info["critic_obs"] if use_asymmetric else next_obs
        done_for_bootstrap = bool(terminated or truncated)

        buffer.add(obs, c_obs, action, reward, next_obs, next_c_obs, done_for_bootstrap)
        obs = next_obs
        c_obs = next_c_obs
        ep_return += reward

        if (
            step % 3 == 0
            and step > args.warmup_steps
            and buffer.size >= sac_cfg.batch_size
        ):
            for _ in range(args.updates_per_step):
                agent.update(buffer)

        if terminated or truncated:
            episode += 1
            elapsed = time.perf_counter() - t_start
            ep_writer.writerow(
                [
                    step,
                    episode,
                    round(ep_return, 3),
                    int(next_info["is_success"]),
                    round(100.0 * next_info["dist_to_target"], 3),
                    round(next_info["peak_force"], 3),
                    round(agent.alpha, 4),
                    round(elapsed, 1),
                ]
            )
            ep_csv.flush()
            obs, info = _reset_train_env(episode)
            c_obs = info["critic_obs"] if use_asymmetric else obs
            ep_return = 0.0

        if step % args.eval_interval == 0 or step == args.total_steps:
            metrics = evaluate_policy(agent, eval_env, n_episodes=12, seed=9000)
            elapsed = time.perf_counter() - t_start
            eval_writer.writerow(
                [
                    step,
                    round(metrics["eval_return"], 3),
                    round(metrics["eval_success_rate"], 4),
                    round(metrics["eval_final_dist_cm"], 3),
                    round(metrics["eval_peak_force_N"], 3),
                    round(metrics["eval_mean_force_N"], 3),
                    round(elapsed, 1),
                ]
            )
            eval_csv.flush()
            print(
                f"[{args.mode}] step={step:6d} | "
                f"ret={metrics['eval_return']:6.2f} | "
                f"succ={metrics['eval_success_rate'] * 100:5.1f}% | "
                f"dist={metrics['eval_final_dist_cm']:4.2f}cm | "
                f"Fpeak={metrics['eval_peak_force_N']:5.2f}N | "
                f"t={elapsed:5.1f}s",
                flush=True,
            )
            score = metrics["eval_return"] + 10.0 * metrics["eval_success_rate"]
            if score > best_eval_score:
                best_eval_score = score
                agent.save(out_dir / "best_model.pt")

    agent.save(out_dir / "final_model.pt")
    ep_csv.close()
    eval_csv.close()
    print(f"[{args.mode}] Finished! Saved checkpoints to {out_dir}")


if __name__ == "__main__":
    main()
