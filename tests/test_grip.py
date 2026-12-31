import numpy as np
import pytest
from z1_compliance.grip import GripEnv
from scripts.run_phase1_baseline import build_benchmark_scenarios


@pytest.mark.parametrize("tool", ["direct", "t"])
def test_gripper_no_wrist_sensor(tool):
    e = GripEnv(tool)
    sc = build_benchmark_scenarios(0)[10]
    sc["block_cfg"].init_pos[0] = sc["target_cfg"].pos[0] = 0.335
    obs, _ = e.reset(seed=1, options=sc)
    assert obs.shape == (54,) and e.sim.model.nsensor == 0 and e.sim.model.nu == 7
    if tool == "t":
        assert e.sim.model.neq == 0 and e.sim.model.joint("tool_free").type[0] == 0
    for _ in range(250):
        _, _, t, tr, k = e.step(np.zeros(4))
        if t or tr:
            break
    assert k["is_success"] and k["peak_force"] > 0 and k["force_rmse"] > 0
    assert e.sim.table_hits == 0
    if tool == "t":
        assert 0 < k["slip_mm"] < 12 and e.sim.bypass == 0


def test_estimate_independent_of_truth():
    e = GripEnv("direct")
    e.reset(seed=4)
    e.sim.truth[:] = 9999
    e.sim.data.qfrc_constraint[:] = 9999
    e.sim.ft_sensor.t = -1.0
    f = e.sim.ft_sensor.read().force_world
    assert np.linalg.norm(f) < 10
