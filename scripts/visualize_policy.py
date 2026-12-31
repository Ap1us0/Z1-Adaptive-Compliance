"""Interactive MuJoCo viewer demo for any trained SAC / Asymmetric SAC policy."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import mujoco.viewer
import torch

from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.rl import SACAgent, SACConfig


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize trained Z1 adaptive compliance policy"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(
            Path(__file__).resolve().parents[1]
            / "outputs/v2/asymmetric_sac_dr/best_model.pt"
        ),
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--randomize", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--case", type=int, choices=range(24), help="Standard scenario, e.g. 10 or 14"
    )
    parser.add_argument("--tool", choices=["direct", "t", "v2"], default="t")
    args = parser.parse_args()
    torch.set_num_threads(1)
    options = {"randomize": args.randomize}
    if args.case is not None:
        from run_phase1_baseline import build_benchmark_scenarios

        options = build_benchmark_scenarios(0)[args.case]

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.tool == "v2":
        env = Z1CompliantPushEnv(domain_randomization=args.randomize, max_steps=250)
    else:
        from compare_grip import GripEnv, cases

        env = GripEnv(args.tool)
        scenarios = list(cases())
        if args.case is not None:
            options = scenarios[args.case]
    agent = SACAgent(
        actor_obs_dim=ckpt["actor_obs_dim"],
        critic_obs_dim=ckpt["critic_obs_dim"],
        act_dim=ckpt["act_dim"],
        config=SACConfig(hidden_dims=tuple(ckpt["hidden_dims"])),
        device="cpu",
    )
    agent.load(args.checkpoint)

    with mujoco.viewer.launch_passive(env.sim.model, env.sim.data) as viewer:
        for ep in range(args.episodes):
            if not viewer.is_running():
                break
            seed = args.seed + ep
            if args.tool != "v2":
                idx = (
                    args.case
                    if args.case is not None
                    else (24 + seed % 24 if args.randomize else 10)
                )
                options = scenarios[idx]
                seed = 531000 + idx
            obs, info = env.reset(seed=seed, options=options)
            priv = info["privileged"]
            print(
                f"[Episode {ep + 1}] mass={priv['mass']:.2f} kg, mu={priv['friction']:.2f}, "
                f"init_dist={info['dist_to_target'] * 100:.1f} cm"
            )
            for _ in range(env.max_steps):
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                act = agent.select_action(obs, deterministic=True)
                obs, r, terminated, truncated, info = env.step(act)
                viewer.sync()
                dt_rem = env.sim.control_dt - (time.perf_counter() - t0)
                if dt_rem > 0:
                    time.sleep(dt_rem)
                if terminated or truncated:
                    break
            print(
                f"  -> success={info['is_success']}, final_dist={info['dist_to_target'] * 100:.2f} cm, "
                f"peak_force={info['peak_force']:.2f} N"
            )
            if args.tool != "v2":
                print(
                    f"estimated peak={info['estimated_peak']:.2f} N, relative displacement={info['slip_mm']:.2f} mm, reference over 55 N={info['peak_force'] > 55}"
                )
            time.sleep(0.5)


if __name__ == "__main__":
    main()
