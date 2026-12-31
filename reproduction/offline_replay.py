"""Validate policy inputs and deterministic actions against a native V4 rollout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from z1_compliance.v4.benchmarks import build_v4_scenarios
from z1_compliance.v4.env import Z1V4PushEnv
from z1_compliance.v4.offline import FIELDS, ACTIONS, OfflineActor, ObservationHistory, log_row, replay
from z1_compliance.v4.sac_v4 import SACV4Agent

ROOT = Path(__file__).resolve().parents[1]
V4 = ROOT / 'outputs/v4'


def compare(sc, env, agent, actor, path):
    obs, _ = env.reset(seed=540000 + sc.scenario_id, options={"scenario": sc})
    enc = ObservationHistory(env.max_steps)
    expected, rows, obs_errors = [], [], []
    for _ in range(sc.max_steps):
        row = log_row(env._last_metrics, env.sim.planner.u)
        offline = enc.encode(row)
        obs_errors.append(float(np.max(np.abs(obs - offline))))
        np.testing.assert_allclose(offline, obs, rtol=0, atol=1e-6)
        action = agent.select_action(obs, deterministic=True)
        rows.append(row)
        expected.append(action.copy())
        obs, _, term, trunc, _ = env.step(action)
        if term or trunc:
            break
    np.savetxt(path, rows, delimiter=',', header=','.join(FIELDS), comments='', fmt='%.17g')
    actions = replay(path, actor, env.max_steps)[:, 1:]
    np.testing.assert_allclose(actions, expected, rtol=0, atol=1e-6)
    return dict(regime=sc.regime, scenario=int(sc.scenario_id), frames=len(expected),
                max_abs_obs=max(obs_errors), max_abs_action=float(np.max(np.abs(actions-expected))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, help="Replay one recorded 50 Hz episode instead of running parity checks")
    parser.add_argument('--out', type=Path, default=ROOT/'scratch/offline')
    args=parser.parse_args()
    torch.set_num_threads(1)
    actor=OfflineActor(V4/'actor_only/actor_v4.ts')
    args.out.mkdir(parents=True,exist_ok=True)
    if args.csv:
        output=args.out/'predictions.csv'
        if output.resolve()==args.csv.resolve():
            parser.error("output would replace the input log")
        values=replay(args.csv, actor)
        np.savetxt(output,values,delimiter=',',header=','.join(['time_s']+ACTIONS),comments='',fmt='%.10g')
        print(f"{len(values)} rows -> {output}")
        return
    env=Z1V4PushEnv(domain_randomization=False, estimator_type='gmo', inner_freq_hz=500.)
    agent=SACV4Agent(55,83,4,device='cpu')
    agent.load(str(V4/'runs/asymmetric_s42/best_model.pt'))
    report=[]
    seen=set()
    for sc in build_v4_scenarios("test",seed=202604):
        if sc.regime in seen:
            continue
        seen.add(sc.regime)
        result=compare(sc,env,agent,actor,args.out/(sc.regime+'.csv'))
        print(result,flush=True)
        report.append(result)
    if len(report)!=8:
        raise RuntimeError("expected six push regimes plus release and payload")
    (args.out/'parity.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(sum(x['frames'] for x in report),'frames matched. No hardware I/O.')


if __name__=='__main__':
    main()
