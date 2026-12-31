"""Offline, no hardware. Check all V4 weights and replay one benchmark per seed."""
from pathlib import Path
import sys, os
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)
import numpy as np
import torch
import pandas as pd
from z1_compliance.v4.benchmarks import build_v4_scenarios
from z1_compliance.v4.env import Z1V4PushEnv
from z1_compliance.v4.sac_v4 import SACV4Agent

torch.set_num_threads(1)
torch.manual_seed(42)
v = ROOT / "outputs/v4"
x = torch.randn(8, 55)
actor = torch.jit.load(str(v / "actor_only/actor_v4.ts"),map_location="cpu").eval()
ref = actor(x).detach()
assert ref.shape==(8,4) and torch.isfinite(ref).all()
matches=[]
data=pd.read_csv(v/'eval_3seed/episodes_3seed.csv')
env=Z1V4PushEnv(domain_randomization=False,estimator_type="gmo",inner_freq_hz=500.0)
sc=build_v4_scenarios("test",seed=202604)[0]
for name,method in [('standard','Standard-SAC'),('symmetric','Symmetric-SAC+DR'),('asymmetric','Asymmetric-SAC+DR')]:
    for seed in [42,123,2026]:
        a=SACV4Agent(55,83 if name=='asymmetric' else 55,4,device="cpu")
        for kind in ['final','best']:
            path=v/f'runs/{name}_s{seed}/{kind}_model.pt'
            a.load(str(path))
            y=a.actor.sample(x,deterministic=True)[0].detach()
            assert torch.isfinite(y).all()
            if torch.allclose(y,ref,atol=1e-7,rtol=1e-6): matches.append(path.relative_to(v).as_posix())
        obs,_=env.reset(seed=540000+sc.scenario_id,options={'scenario':sc})
        for _ in range(sc.max_steps):
            obs,_,term,trunc,info=env.step(a.select_action(obs,deterministic=True))
            if term or trunc:break
        row=data[(data.method==method)&(data.seed==seed)&(data.scenario_id==sc.scenario_id)&(data['mode']=='push')].iloc[0]
        print(name,seed,int(info["is_success"]),info["jerk_rms"],"saved",row.jerk_rms)
        assert int(info["is_success"])==row.success
        np.testing.assert_allclose(info['jerk_rms'],row.jerk_rms,rtol=.01,atol=.01)
print('TorchScript matches:',matches)
print('Checked 18 checkpoints and 9 CPU rollouts. No robot connection.')

