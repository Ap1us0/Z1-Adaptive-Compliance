"""Capture paired MuJoCo trajectories for the silent 1080p demonstration."""
import csv
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from PIL import Image
import torch

from z1_compliance.v4.benchmarks import build_v4_scenarios
from z1_compliance.v4.env import Z1V4PushEnv
from z1_compliance.v4.sac_v4 import SACV4Agent

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'scratch/movie'
V4=ROOT/'outputs/v4'


def capture(env,agent,sc,fixed):
    tag=f"{sc.scenario_id}-{'fixed' if fixed else 'sac'}"
    folder=OUT/tag
    folder.mkdir(parents=True,exist_ok=True)
    env.fixed_gains=np.array(json.loads((V4/'stage2/fixed_opt.json').read_text())['best_gains']) if fixed else None
    obs,_=env.reset(seed=540000+sc.scenario_id,options={'scenario':sc})
    sim=env.sim
    cam=mj.MjvCamera()
    frames=[]
    def shoot(renderer, az, dist, look, elev, dest):
        cam.azimuth=az
        cam.elevation=elev
        cam.lookat[:]=look
        cam.distance=dist
        renderer.update_scene(sim.data,camera=cam)
        Image.fromarray(renderer.render()).save(dest,quality=96,subsampling=0)
    if sc.scenario_id==8 and not fixed:
        with mj.Renderer(sim.model,height=720,width=784) as renderer:
            for k in range(80):
                shoot(renderer,48+56*(.5-.5*np.cos(k*np.pi/79)),.94,[.212,0,.21],-21,OUT/f'hero{k:03}.jpg')
    with mj.Renderer(sim.model,height=440,width=902) as renderer:
        for i in range(sc.max_steps+1):
            m=env._last_metrics
            shoot(renderer,73,.45,[.304,0,.083],-31,folder/f'{i:03}.jpg')
            frames.append([m.time,m.gains[1],m.gains[0],float(np.linalg.norm(m.est_force_xyz[:2])),
                           float(np.linalg.norm(m.target_pos[:2]-m.block_pos[:2])*1000),m.phase])
            if i and (term or trunc):break
            if i==sc.max_steps:break
            action=np.zeros(4) if fixed else agent.select_action(obs,deterministic=True)
            obs,_,term,trunc,info=env.step(action)
    method='Fixed-Opt' if fixed else 'Asymmetric-SAC+DR'
    with (V4/'eval_3seed/episodes_3seed.csv').open() as stream:
        ref=next(r for r in csv.DictReader(stream) if r['method']==method and r['mode']=='push'
                 and int(r['scenario_id'])==sc.scenario_id and int(r['seed'])==(0 if fixed else 42))
    np.testing.assert_allclose([info['jerk_rms'],info['final_dist_cm'],info['raw_peak_N']],
                               [float(ref[x]) for x in ['jerk_rms','final_dist_cm','raw_peak_N']],rtol=1e-4)
    result=dict(frames=frames,success=bool(info['is_success']),jerk=float(info['jerk_rms']),peak=float(info['raw_peak_N']))
    (folder/'data.json').write_text(json.dumps(result),encoding='utf8')
    print(tag,len(frames),result['success'],result['jerk'],max(row[3] for row in frames),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1)
    env=Z1V4PushEnv(domain_randomization=False, estimator_type='gmo',inner_freq_hz=500.)
    agent=SACV4Agent(55,83,4,device='cpu')
    agent.load(str(V4/'runs/asymmetric_s42/best_model.pt'))
    cases=build_v4_scenarios('test',seed=202604)
    for i in [0,8]:
        for fixed in [True,False]:
            capture(env,agent,cases[i],fixed)
    env.close()
