import csv

import numpy as np
import pytest

from z1_compliance.v4.admittance import GAIN_INITIAL
from z1_compliance.v4.offline import FIELDS, ObservationHistory, OfflineActor, replay
from pathlib import Path


def frame(i=0):
    return np.r_[i*.02, np.zeros(22), 2*i, -2*i, GAIN_INITIAL, 1, 0, .5]


def test_frame_history_and_reset():
    enc=ObservationHistory()
    samples=[enc.encode(frame(i)) for i in range(6)]
    assert samples[0].dtype==np.float32
    assert samples[0].shape==(55,)
    np.testing.assert_allclose(samples[0][21:23],0.)
    np.testing.assert_allclose(samples[1][21:23],[100/120,-100/120])
    np.testing.assert_allclose(samples[5][[31,39,47]],[.2,.3,.4])
    assert samples[5][30]==pytest.approx(5/260)
    enc.reset()
    np.testing.assert_array_equal(enc.encode(frame()),samples[0])


@pytest.mark.parametrize("index,value", [(0,0.),(0,.04),(8,np.nan),(15,np.inf),(25,-1),(29,0),(31,1.1)])
def test_bad_rows_do_not_change_history(index,value):
    enc=ObservationHistory()
    enc.encode(frame())
    bad=frame(1)
    bad[index]=value
    with pytest.raises(ValueError):
        enc.encode(bad)
    assert enc.step==1
    assert enc.encode(frame(1))[19]==pytest.approx(.1)


def test_csv_contract(tmp_path):
    path=tmp_path/'input.csv'
    with path.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(FIELDS)
        writer.writerows([frame(),frame(1)])
    actor=OfflineActor(Path(__file__).resolve().parents[1]/'outputs/v4/actor_only/actor_v4.ts')
    y=replay(path,actor)
    assert y.shape==(2,5) and np.all(abs(y[:,1:])<=1)
    path.write_text(path.read_text().replace('force_x_N','force_x_kg'))
    with pytest.raises(ValueError,match='column'):
        replay(path,actor)
    with pytest.raises(ValueError):
        actor(np.zeros(54))


def test_match_native_encoder():
    from z1_compliance.v4.benchmarks import build_v4_scenarios
    from z1_compliance.v4.env import Z1V4PushEnv
    from z1_compliance.v4.offline import log_row
    env=Z1V4PushEnv(domain_randomization=False)
    sc=build_v4_scenarios("test",seed=202604)[0]
    obs,_=env.reset(seed=540000+sc.scenario_id,options={"scenario":sc})
    enc=ObservationHistory(env.max_steps)
    for _ in range(7):
        new=enc.encode(log_row(env._last_metrics,env.sim.planner.u))
        np.testing.assert_array_equal(new,obs)
        obs,*_=env.step(np.array([.25,-.1,.15,.2]))
    env.close()
