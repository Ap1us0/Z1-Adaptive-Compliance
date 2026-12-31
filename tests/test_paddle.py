"""Proposal-specific regression tests, all in the simulator."""

from dataclasses import replace

import numpy as np
import pytest

from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.utils import BlockConfig, TargetConfig


def test_action_increments_delay_and_bounds():
    env = Z1CompliantPushEnv()
    env.reset(seed=1, options={"delay": 1})
    assert env.action_space.shape == (4,)
    env.step(np.ones(4))
    np.testing.assert_equal(env.gains, env.INITIAL)
    env.step(np.zeros(4))
    np.testing.assert_equal(env.gains, env.INITIAL + env.RATE)
    for _ in range(25):
        previous = env.gains.copy()
        _, _, _, _, info = env.step(np.full(4, 2.0))
        assert np.all(abs(env.gains - previous) <= env.RATE)
        assert (
            info["admittance_params"].m_par == info["admittance_params"].m_perp == 1.5
        )
    np.testing.assert_equal(env.gains, env.HIGH)
    env.reset(seed=2)
    np.testing.assert_equal(env.gains, env.INITIAL)
    with pytest.raises(ValueError):
        env.step(np.zeros(6))


def test_privilege_stays_in_critic():
    env = Z1CompliantPushEnv(domain_randomization=True)
    env.reset(seed=33)
    s = env._last_state
    history = env.history.copy()
    x, c = env._observe(s)
    env.history = history
    y, d = env._observe(
        replace(
            s,
            block_pos=s.block_pos + 0.1,
            block_linvel=s.block_linvel + 0.1,
            target_pos=s.target_pos - 0.03,
            block_quat=-s.block_quat,
        )
    )
    np.testing.assert_equal(x, y)
    assert not np.array_equal(c, d)
    b = env.sim.block_body_id
    assert np.linalg.norm(env.sim.data.xipos[b] - env.sim.data.xpos[b]) > 1e-5
    np.testing.assert_allclose(env.sim.model.body_ipos[b, :2], env.com)
    assert env.sim.current_action_delay == 1


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize(
    "mass,mu,size",
    [
        (0.3, 0.18, [0.038, 0.038, 0.03]),
        (0.85, 0.40, [0.045, 0.045, 0.035]),
        (2.2, 0.78, [0.055, 0.05, 0.042]),
    ],
)
def test_sideways_requires_exit_and_stability(sign, mass, mu, size):
    e = Z1CompliantPushEnv()
    b = BlockConfig(
        mass=mass,
        friction=[mu, 0.005, 0.0001],
        size=size,
        init_pos=[0.39, 0, size[2]],
        init_yaw=sign * np.pi / 8,
    )
    # Match the standard benchmark including floating point cos(pi/2).
    t = TargetConfig(pos=[0.39 + 0.13 * np.cos(np.pi / 2), sign * 0.13, 0.001])
    e.reset(seed=1, options=dict(block_cfg=b, target_cfg=t))
    phases = set()
    for _ in range(e.max_steps):
        _, _, done, tr, k = e.step(np.zeros(4))
        phases.add(k["phase"])
        if done or tr:
            break
    assert {"approach", "push", "exit", "hold"} <= phases
    assert k["is_success"] and not e._last_state.in_contact
    assert e.stable * e.dt >= 0.3 and k["dist_to_target"] <= 0.03
    assert k["peak_force"] > 0 and k["jerk_rms"] > 0 and k["tracking_rmse"] > 0


def test_workspace_speed_limits_and_timeout():
    env = Z1CompliantPushEnv(max_steps=1)
    env.reset(seed=5)
    env.planner.step = lambda *_: np.array([1.0, 0.55, 0.5])
    _, _, term, tr, info = env.step(np.zeros(4))
    assert tr and not term
    assert not info["is_success"] and info["result"] == "timeout"
    assert info["workspace_clips"] == 1 and info["speed_clips"] == 1
    np.testing.assert_allclose(env.command, [0.625, 0.36, 0.3])
    assert np.max(np.abs(env.applied_velocity)) <= 2.5 + 1e-9


def test_actuator_saturation_in_isolated_mujoco_state():
    import mujoco

    env = Z1CompliantPushEnv()
    env.reset(seed=2)
    m = env.sim.model
    d = mujoco.MjData(m)
    d.qpos[:] = env.sim.data.qpos
    d.ctrl[:6] = np.where(
        d.qpos[:6] < (m.actuator_ctrlrange[:6].mean(axis=1)),
        m.actuator_ctrlrange[:6, 1],
        m.actuator_ctrlrange[:6, 0],
    )
    # Only evaluate forces at a static pose, never integrate a saturated command.
    mujoco.mj_forward(m, d)
    np.testing.assert_allclose(abs(d.actuator_force[:6]), m.actuator_forcerange[:6, 1])


def test_reorientation_and_contact_without_wrist_chatter():
    from scripts.run_phase1_baseline import build_benchmark_scenarios

    env = Z1CompliantPushEnv()
    env.reset(seed=24, options=build_benchmark_scenarios(1, 2026)[24])
    max_speed = 0
    for _ in range(env.max_steps):
        _, _, term, tr, info = env.step(np.zeros(4))
        max_speed = max(max_speed, env.sim.max_joint_speed)
        if term or tr:
            break
    assert info["replans"] >= 1 and info["is_success"]
    assert max_speed < 4
