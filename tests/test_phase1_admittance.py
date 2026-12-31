"""Phase 1 tests: Admittance controller dynamics and arbitrary-direction planar pushing."""

from __future__ import annotations

import numpy as np

from z1_compliance.controllers import AdmittanceParams, PlanarAdmittanceController
from z1_compliance.envs import Z1CompliantPushEnv
from z1_compliance.utils import BlockConfig, TargetConfig


def test_admittance_compliance_response() -> None:
    ctrl = PlanarAdmittanceController(
        AdmittanceParams(m_par=1.0, b_par=20.0, k_par=100.0, m_perp=1.0, b_perp=20.0, k_perp=100.0)
    )
    x_des = np.array([0.4, 0.0])
    push_dir = np.array([1.0, 0.0])
    # External opposing force (-5 N along x) should yield x_cmd < x_des by ~5/100 = 0.05 m
    for _ in range(100):
        x_cmd = ctrl.step(x_des, np.array([-5.0, 0.0]), push_dir, dt=0.02)
    assert np.isclose(x_cmd[0], 0.35, atol=0.005)
    assert np.isclose(x_cmd[1], 0.0, atol=1e-4)


def test_fixed_admittance_pushes_in_multiple_directions() -> None:
    params = AdmittanceParams(
        m_par=1.5, b_par=22.0, k_par=180.0, m_perp=1.5, b_perp=28.0, k_perp=220.0
    )
    env = Z1CompliantPushEnv(
        domain_randomization=False,
        max_steps=140,
        fixed_admittance=params,
        fixed_speed_scale=1.1,
    )

    directions = [
        ([0.36, 0.0, 0.035], [0.48, 0.0, 0.001]),    # +X forward
        ([0.40, -0.05, 0.035], [0.46, 0.07, 0.001]), # diagonal +X/+Y
        ([0.44, 0.06, 0.035], [0.36, -0.04, 0.001]), # diagonal -X/-Y
    ]
    for init_pos, target_pos in directions:
        b_cfg = BlockConfig(mass=0.8, size=[0.045, 0.045, 0.035], friction=[0.35, 0.005, 0.0001], init_pos=init_pos)
        t_cfg = TargetConfig(pos=target_pos, tolerance=0.03)
        obs, info = env.reset(seed=0, options={"block_cfg": b_cfg, "target_cfg": t_cfg})
        init_dist = info["dist_to_target"]
        for _ in range(140):
            obs, reward, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
            if terminated or truncated:
                break
        final_dist = info["dist_to_target"]
        assert final_dist < init_dist * 0.5, (
            f"Block did not move significantly toward target: {init_dist:.3f} -> {final_dist:.3f}"
        )
