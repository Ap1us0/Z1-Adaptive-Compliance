"""Phase 0 automated verification tests for Unitree Z1 simulation environment."""

from __future__ import annotations

import numpy as np

from z1_compliance.controllers import DifferentialIKController, JointHoldController
from z1_compliance.sim import Z1PushSim
from z1_compliance.utils import BlockConfig, TargetConfig, load_config


def test_model_audit_and_structure() -> None:
    sim = Z1PushSim()
    report = sim.inspect_model()

    assert len(report["joints"]) == 6
    assert report["nu"] == 6
    assert report["nsensor"] >= 2
    for b in report["bodies"]:
        if b["name"] in ("link00", "link01", "link02", "link03", "link04", "link05", "link06", "pusher_tool", "push_block"):
            assert b["mass"] > 0.0
            assert all(val > 0.0 for val in b["inertia"])


def test_stable_posture_hold_headless() -> None:
    cfg = load_config()
    sim = Z1PushSim(cfg)
    state = sim.reset(randomize=False)
    home_q = np.asarray(cfg.scene.arm_home_qpos, dtype=np.float64)
    ctrl = JointHoldController(home_q)

    for _ in range(150):  # 3.0 seconds
        q_cmd = ctrl.compute(state.qpos)
        sim.set_joint_target(q_cmd)
        state = sim.step()

    pos_err = float(np.max(np.abs(state.qpos - home_q)))
    assert pos_err < 0.03, f"Arm posture drifted too much: {pos_err:.4f} rad"
    assert not np.any(np.isnan(state.qpos))
    # Free-air gravity-compensated force should be near zero
    assert float(np.linalg.norm(state.wrench.force_world)) < 0.5


def test_block_and_target_config_override() -> None:
    sim = Z1PushSim()
    custom_block = BlockConfig(
        mass=2.2,
        size=[0.055, 0.040, 0.042],
        friction=[0.75, 0.005, 0.0001],
        init_pos=[0.41, -0.06, 0.042],
        init_yaw=0.5,
    )
    custom_target = TargetConfig(pos=[0.52, 0.14, 0.001], tolerance=0.03)
    state = sim.reset(block_cfg=custom_block, target_cfg=custom_target, randomize=False)

    assert np.isclose(sim.model.body_mass[sim.block_body_id], 2.2)
    assert np.allclose(sim.model.geom_size[sim.block_geom_id], [0.055, 0.040, 0.042])
    assert np.isclose(sim.model.geom_friction[sim.block_geom_id, 0], 0.75)
    assert np.allclose(state.block_pos[:2], [0.41, -0.06], atol=0.005)
    assert np.allclose(state.target_pos[:2], [0.52, 0.14], atol=1e-5)


def test_domain_randomization_sampling() -> None:
    sim = Z1PushSim()
    rng = np.random.default_rng(42)
    masses = []
    frictions = []
    for _ in range(5):
        sim.reset(randomize=True, rng=rng)
        priv = sim.get_privileged_params()
        masses.append(priv["mass"])
        frictions.append(priv["friction"])
    assert len(set(np.round(masses, 4))) >= 4
    assert len(set(np.round(frictions, 4))) >= 4


def test_differential_ik_reaches_planar_target() -> None:
    sim = Z1PushSim()
    state = sim.reset(randomize=False)
    ik = DifferentialIKController(sim)
    target_ee = np.array([0.36, 0.08, 0.10], dtype=np.float64)

    for _ in range(80):
        q_cmd = ik.solve_step(target_ee)
        sim.set_joint_target(q_cmd)
        state = sim.step()

    err = float(np.linalg.norm(state.ee_pos - target_ee))
    assert err < 0.015, f"IK tracking error too large: {err:.4f} m"
