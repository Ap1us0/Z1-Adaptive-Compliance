"""V4 GPU-ready Vectorized SAC training script for Unitree Z1 + T-paddle + GMO.

Upgrades:
  - Uses SubprocV4VecEnv (--num-envs 6 per GPU) so dual RTX 2080 Ti run at high throughput.
  - Uses `done_for_bootstrap = bool(terminated)` (preserves Bellman bootstrap on timeout!).
  - Configurable --utd (gradient updates per env transition collected).
  - Entropy floor `alpha_min=0.01`, networks (256, 256) with LayerNorm on CUDA.
  - Supports multi-seed runs and `standard_sac`, `symmetric_sac_dr`, `asymmetric_sac_dr`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import torch

from z1_compliance.rl.sac import AsymmetricReplayBuffer
from z1_compliance.v4.benchmarks import build_v4_scenarios
from z1_compliance.v4.env import Z1V4PushEnv
from z1_compliance.v4.sac_v4 import SACV4Agent, SACV4Config
from z1_compliance.v4.vec_env import SubprocV4VecEnv


def evaluate_v4(agent: SACV4Agent, env: Z1V4PushEnv, n_episodes: int = 16) -> dict[str, float]:
    calib = [s for s in build_v4_scenarios("calib", seed=202604) if s.mode == "push"]
    subset = calib[: min(n_episodes, len(calib))]
    rets, succs, rpeaks, fpeaks, dists, jerks = [], [], [], [], [], []
    for i, sc in enumerate(subset):
        obs, info = env.reset(seed=910000 + i, options={"scenario": sc})
        ep_ret = 0.0
        for _ in range(sc.max_steps):
            act = agent.select_action(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(act)
            ep_ret += r
            if term or trunc:
                break
        rets.append(ep_ret)
        succs.append(float(info["is_success"]))
        rpeaks.append(float(info["raw_peak_N"]))
        fpeaks.append(float(info["filt_peak_N"]))
        dists.append(float(info["final_dist_cm"]))
        jerks.append(float(info["jerk_rms"]))
    return {
        "eval_return": float(np.mean(rets)),
        "eval_success_rate": float(np.mean(succs)),
        "eval_raw_peak_N": float(np.mean(rpeaks)),
        "eval_filt_peak_N": float(np.mean(fpeaks)),
        "eval_dist_cm": float(np.mean(dists)),
        "eval_jerk_rms": float(np.mean(jerks)),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Train V4 SAC (vectorized multi-env + dual GPU)")
    p.add_argument(
        "--mode",
        required=True,
        choices=["standard_sac", "symmetric_sac_dr", "asymmetric_sac_dr"],
    )
    p.add_argument("--estimator", default="gmo", choices=["oracle", "residual", "gmo"])
    p.add_argument("--inner-freq", type=float, default=500.0)
    p.add_argument("--total-steps", type=int, default=200_000)
    p.add_argument("--warmup-steps", type=int, default=5_000)
    p.add_argument("--eval-interval", type=int, default=20_000)
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--num-envs", type=int, default=6)
    p.add_argument("--utd", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--out-dir", type=str, required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    use_dr = args.mode in ("symmetric_sac_dr", "asymmetric_sac_dr")
    use_asym = args.mode == "asymmetric_sac_dr"
    num_envs = max(1, int(args.num_envs))

    env_kwargs = {
        "domain_randomization": use_dr,
        "estimator_type": args.estimator,
        "inner_freq_hz": args.inner_freq,
        "dynamic_events": use_dr,
    }
    vec_env = SubprocV4VecEnv(num_envs=num_envs, env_kwargs=env_kwargs, base_seed=args.seed)
    eval_env = Z1V4PushEnv(
        domain_randomization=True,
        estimator_type=args.estimator,
        inner_freq_hz=args.inner_freq,
        dynamic_events=True,
    )

    actor_dim = vec_env.actor_obs_dim
    critic_dim = vec_env.critic_obs_dim if use_asym else vec_env.actor_obs_dim
    act_dim = vec_env.act_dim

    cfg = SACV4Config()
    agent = SACV4Agent(actor_dim, critic_dim, act_dim, config=cfg, device=args.device)
    buf = AsymmetricReplayBuffer(cfg.buffer_size, actor_dim, critic_dim, act_dim)

    with open(out_dir / "train_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "estimator": args.estimator,
                "inner_freq_hz": args.inner_freq,
                "use_dr": use_dr,
                "use_asymmetric": use_asym,
                "total_steps": args.total_steps,
                "warmup_steps": args.warmup_steps,
                "num_envs": num_envs,
                "utd": args.utd,
                "seed": args.seed,
                "device": str(agent.device),
                "actor_obs_dim": actor_dim,
                "critic_obs_dim": critic_dim,
                "hidden_dims": cfg.hidden_dims,
                "alpha_min": cfg.alpha_min,
                "done_for_bootstrap": "terminated_only",
            },
            f,
            indent=2,
        )

    ep_f = open(out_dir / "train_episodes.csv", "w", newline="", encoding="utf-8")
    ep_w = csv.writer(ep_f)
    ep_w.writerow(
        ["step", "episode", "return", "success", "result", "raw_peak_N", "filt_peak_N", "dist_cm", "alpha", "elapsed_s"]
    )
    ev_f = open(out_dir / "eval_history.csv", "w", newline="", encoding="utf-8")
    ev_w = csv.writer(ev_f)
    ev_w.writerow(
        ["step", "eval_return", "eval_success_rate", "eval_raw_peak_N", "eval_filt_peak_N", "eval_dist_cm", "eval_jerk_rms", "elapsed_s"]
    )

    t0 = time.perf_counter()
    episode = 0
    total_env_steps = 0
    next_eval_step = args.eval_interval
    best_score = -1e9
    rng = np.random.default_rng(args.seed)

    obs, c_obs_full = vec_env.reset()
    c_obs = c_obs_full if use_asym else obs

    updates_per_tick = max(1, int(round(num_envs * args.utd)))
    print(
        f"[V4 {args.mode}] device={agent.device} | envs={num_envs} | utd={args.utd} "
        f"({updates_per_tick} upd/tick) | DR={use_dr} | Asym={use_asym} | "
        f"est={args.estimator} | seed={args.seed} | steps={args.total_steps}",
        flush=True,
    )

    try:
        while total_env_steps < args.total_steps:
            if total_env_steps < args.warmup_steps:
                actions = rng.uniform(-1.0, 1.0, size=(num_envs, act_dim)).astype(np.float32)
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=agent.device)
                    act_t, _ = agent.actor.sample(obs_t, deterministic=False)
                    actions = act_t.cpu().numpy()

            (
                next_obs,
                next_c_full,
                rewards,
                terminateds,
                truncateds,
                reset_obs,
                reset_c_full,
                final_infos,
            ) = vec_env.step(actions)
            next_c = next_c_full if use_asym else next_obs

            for i in range(num_envs):
                # FIX P0-4: preserve Bellman bootstrap on time truncation!
                done_for_bootstrap = bool(terminateds[i])
                buf.add(
                    obs[i],
                    c_obs[i],
                    actions[i],
                    float(rewards[i]),
                    next_obs[i],
                    next_c[i],
                    done_for_bootstrap,
                )
                if final_infos[i] is not None:
                    episode += 1
                    fi = final_infos[i]
                    ep_w.writerow(
                        [
                            total_env_steps + i + 1,
                            episode,
                            round(fi["return"], 3),
                            int(fi["is_success"]),
                            fi["result"],
                            round(fi["raw_peak_N"], 3),
                            round(fi["filt_peak_N"], 3),
                            round(fi["final_dist_cm"], 3),
                            round(agent.alpha, 4),
                            round(time.perf_counter() - t0, 1),
                        ]
                    )
                    ep_f.flush()

            obs = reset_obs
            c_obs = reset_c_full if use_asym else reset_obs
            total_env_steps += num_envs

            if total_env_steps > args.warmup_steps and buf.size >= cfg.batch_size:
                for _ in range(updates_per_tick):
                    agent.update(buf)

            if total_env_steps >= next_eval_step or total_env_steps >= args.total_steps:
                met = evaluate_v4(agent, eval_env, n_episodes=args.eval_episodes)
                elapsed = time.perf_counter() - t0
                sps = total_env_steps / max(elapsed, 1e-6)
                ev_w.writerow(
                    [
                        total_env_steps,
                        round(met["eval_return"], 3),
                        round(met["eval_success_rate"], 4),
                        round(met["eval_raw_peak_N"], 3),
                        round(met["eval_filt_peak_N"], 3),
                        round(met["eval_dist_cm"], 3),
                        round(met["eval_jerk_rms"], 3),
                        round(elapsed, 1),
                    ]
                )
                ev_f.flush()
                print(
                    f"[V4 {args.mode} s{args.seed}] step={total_env_steps:6d} ({sps:5.1f} sps) | "
                    f"ret={met['eval_return']:6.2f} | succ={met['eval_success_rate']*100:5.1f}% | "
                    f"rawPk={met['eval_raw_peak_N']:5.2f}N | dist={met['eval_dist_cm']:4.2f}cm | "
                    f"alpha={agent.alpha:.3f} | t={elapsed:6.1f}s",
                    flush=True,
                )
                score = met["eval_return"] + 10.0 * met["eval_success_rate"]
                if score > best_score:
                    best_score = score
                    agent.save(out_dir / "best_model.pt")
                next_eval_step += args.eval_interval

        agent.save(out_dir / "final_model.pt")
    finally:
        vec_env.close()
        ep_f.close()
        ev_f.close()

    print(f"[V4 {args.mode} s{args.seed}] Done. Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
