"""Comprehensive unit tests for V4 stack (does not touch V2/V3)."""

from __future__ import annotations

import mujoco as mj
import numpy as np
import pytest

from z1_compliance.v4.admittance import (
    GAIN_HIGH,
    GAIN_LOW,
    PassivePlanarAdmittance,
    V4_FIXED_PRESETS,
    compute_kb_max_kdot,
)
from z1_compliance.v4.benchmarks import V4Scenario, build_v4_scenarios
from z1_compliance.v4.env import Z1V4PushEnv
from z1_compliance.v4.force_estimators import GeneralizedMomentumObserver, lpf_alpha
from z1_compliance.v4.rule_based import RuleBasedAdaptivePolicy
from z1_compliance.v4.sim import DEFAULT_V4_XML, Z1V4Sim


def test_v4_scene_mass_and_zero_welds() -> None:
    m = mj.MjModel.from_xml_path(str(DEFAULT_V4_XML))
    assert m.neq == 0
    assert m.nu == 7
    stator_id = m.body("gripperStator").id
    assert np.isclose(m.body_mass[stator_id], 0.52603655, atol=1e-6)
    j_grip = m.joint("jointGripper").id
    assert m.dof_frictionloss[m.jnt_dofadr[j_grip]] < 0.2


def test_passivity_tank_and_anti_windup() -> None:
    adm = PassivePlanarAdmittance(use_passivity=True, max_offset=0.05, tank_init=0.05, tank_min=0.02)
    # Push strongly against wall to hit offset limit
    for _ in range(200):
        adm.step(np.array([0.3, 0.0]), np.array([-40.0, 0.0]), np.array([1.0, 0.0]), dt=0.002)
    assert abs(adm.x_e[0]) <= 0.05 + 1e-9
    # At boundary, outward velocity must be zeroed (anti-windup)
    assert adm.dx_e[0] >= -1e-9

    # Low tank energy should clip aggressive stiffness increase
    adm.tank_energy = 0.021
    adm.x_e[:] = np.array([-0.04, 0.0])
    old_k = adm.gains[1]
    new_g = adm.apply_gain_update(np.array([1.0, 1.0, 0.0, 0.0]), dt_policy=0.02)
    assert new_g[1] <= GAIN_HIGH[1]
    assert adm.passivity_clips >= 1
    assert adm.tank_energy >= adm.tank_min - 1e-12
    assert (new_g[1] - old_k) < 60.0  # scaled down by energy tank
    assert compute_kb_max_kdot(1.5, 45.0, 220.0) > 0.0


def test_gmo_static_and_known_external_forces() -> None:
    sim = Z1V4Sim(estimator_type="gmo", gravity_ff=True)
    sc = V4Scenario(scenario_id=0, regime="Probe", mode="release", disturbance_amp_N=0.0, max_steps=60)
    sim.reset(sc, seed=1)

    # 1. Static hold under zero external force: GMO bias should be small
    for _ in range(25):
        sim.step_policy(np.zeros(4), apply_action=False)
    free_err = float(np.linalg.norm(sim.last_est.filtered_xyz[:2]))
    assert free_err < 0.8, f"GMO free-space bias too large: {free_err:.3f} N"

    # 2. Apply known +10 N in +X via constant external force hook
    sim._apply_disturbance = lambda t: sim.data.xfrc_applied.__setitem__(
        (sim.tool_body_id, slice(0, 3)), [10.0, 0.0, 0.0]
    )
    for _ in range(25):
        sim.step_policy(np.zeros(4), apply_action=False)
    fx_est = sim.last_est.filtered_xyz
    assert abs(fx_est[0] - 10.0) < 2.0, f"GMO +10N X estimate off: {fx_est}"
    assert abs(fx_est[1]) < 1.5, f"GMO lateral cross-talk too high: {fx_est}"

    # 3. Apply known +10 N in +Z (vertical wedge force): verify minimal leak to F_xy!
    sim._apply_disturbance = lambda t: sim.data.xfrc_applied.__setitem__(
        (sim.tool_body_id, slice(0, 3)), [0.0, 0.0, 10.0]
    )
    for _ in range(25):
        sim.step_policy(np.zeros(4), apply_action=False)
    fz_leak = float(np.linalg.norm(sim.last_est.filtered_xyz[:2]))
    assert fz_leak < 1.5, f"GMO F_z -> F_xy cross-talk too high: {fz_leak:.3f} N (est={sim.last_est.filtered_xyz})"


def test_lpf_alpha_dt_invariance() -> None:
    # Step response at t=0.02 s should match closely across dt=0.0005 vs dt=0.001 vs dt=0.002
    fc = 20.0
    vals = []
    for dt in (0.0005, 0.001, 0.002):
        a = lpf_alpha(dt, fc)
        y = 0.0
        for _ in range(int(round(0.02 / dt))):
            y += a * (1.0 - y)
        vals.append(y)
    assert max(vals) - min(vals) < 0.04, f"LPF step response varies with dt: {vals}"


def test_v4_env_asymmetry_and_rule_based() -> None:
    env = Z1V4PushEnv(domain_randomization=True, estimator_type="gmo", max_steps=10)
    obs, info = env.reset(seed=123)
    assert obs.shape == (env.actor_obs_dim,)
    assert info["critic_obs"].shape == (env.critic_obs_dim,)

    # Perturb block ground-truth position -> Actor obs MUST remain identical, Critic MUST change
    m = env._last_metrics
    saved_hist = list(env._force_hist)
    saved_prev_f = env._prev_force_xy.copy()
    a1, c1 = env._encode_obs(m)

    env._force_hist.clear()
    env._force_hist.extend([x.copy() for x in saved_hist])
    env._prev_force_xy[:] = saved_prev_f
    from dataclasses import replace
    m2 = replace(m, block_pos=m.block_pos + np.array([0.05, -0.04, 0.0]))
    a2, c2 = env._encode_obs(m2)
    np.testing.assert_array_equal(a1, a2)
    assert not np.array_equal(c1, c2)

    # Rule-based controller runs cleanly
    rule = RuleBasedAdaptivePolicy()
    for _ in range(5):
        act = rule.act(
            env._last_metrics.est_force_xyz[:2],
            np.zeros(2),
            env._last_metrics.xe_xy,
            env._last_metrics.gains,
            env.sim.planner.u,
        )
        obs, r, term, trunc, info = env.step(act)
        assert np.isfinite(r)
        if term or trunc:
            break


def test_benchmarks_cover_8_regimes() -> None:
    scs = build_v4_scenarios("test")
    regimes = {s.regime for s in scs}
    expected = {
        "Light-Slippery",
        "Heavy-Rough",
        "High-Speed-Impact",
        "Friction-Shift",
        "Lateral-Disturbance",
        "Opposing-Disturbance",
        "Force-Release",
        "Payload-Tracking",
    }
    assert regimes == expected
