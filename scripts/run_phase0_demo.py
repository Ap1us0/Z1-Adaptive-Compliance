"""Phase 0 demo: run Z1 planar pushing scene in headless or interactive viewer mode."""

from __future__ import annotations

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

from z1_compliance.controllers import JointHoldController
from z1_compliance.sim import Z1PushSim
from z1_compliance.utils import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Unitree Z1 Phase 0 Simulation Demo")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--headless", action="store_true", help="Run without GUI viewer")
    parser.add_argument("--steps", type=int, default=200, help="Control steps to run")
    parser.add_argument("--randomize", action="store_true", help="Enable domain randomization")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sim = Z1PushSim(cfg)
    state = sim.reset(randomize=args.randomize)
    controller = JointHoldController(np.asarray(cfg.scene.arm_home_qpos))

    print(f"[Phase 0] Loaded scene: {cfg.scene.resolved_xml_path()}")
    print(f"  Initial qpos: {np.round(state.qpos, 4)}")
    print(f"  Initial EE pos: {np.round(state.ee_pos, 4)}")
    print(f"  Block pos: {np.round(state.block_pos, 4)}, mass={sim.current_block_cfg.mass:.3f} kg")
    print(f"  Target pos: {np.round(state.target_pos, 4)}")

    if args.headless:
        max_q_err = 0.0
        for step in range(args.steps):
            q_cmd = controller.compute(state.qpos)
            sim.set_joint_target(q_cmd)
            state = sim.step()
            err = float(np.max(np.abs(state.qpos - controller.target_qpos)))
            max_q_err = max(max_q_err, err)
        print(
            f"[Headless] Completed {args.steps} steps ({state.time:.2f}s). "
            f"Max posture error: {max_q_err:.5f} rad, "
            f"F_ext_world: {np.round(state.wrench.force_world, 3)} N"
        )
    else:
        with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
            for step in range(args.steps):
                if not viewer.is_running():
                    break
                t0 = time.perf_counter()
                q_cmd = controller.compute(state.qpos)
                sim.set_joint_target(q_cmd)
                state = sim.step()
                viewer.sync()
                elapsed = time.perf_counter() - t0
                if elapsed < sim.control_dt:
                    time.sleep(sim.control_dt - elapsed)


if __name__ == "__main__":
    main()
