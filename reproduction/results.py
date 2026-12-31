"""Recompute the figures in the midterm from archived push episodes only."""
from pathlib import Path
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
p=pd.read_csv(root/'outputs/v4/eval_3seed/episodes_3seed.csv').query("mode=='push'")
b=p[p.method=='Fixed-Opt'].set_index('scenario_id')
a=p[p.method=='Asymmetric-SAC+DR']
f=p[p.method=='Frozen-RL']
assert len(b)==48 and len(a)==len(f)==144
for q in (a,f):
    assert sorted(q.seed.unique())==[42,123,2026]
    for _,g in q.groupby('seed'): assert sorted(g.scenario_id)==sorted(b.index)
def drop(x,y): return 100*(1-x.jerk_rms.mean()/y.jerk_rms.mean())
sid=a.groupby('scenario_id').success.min()*b.success
ids=sid[sid==1].index
d=a.groupby(['regime','seed']).jerk_rms.mean().unstack()
fixed=b.groupby('regime').jerk_rms.mean()
r=100*(1-d.mean(axis=1)/fixed)
print(pd.DataFrame({'reduction_pct':r,'improved_seeds':d.lt(fixed,axis=0).sum(axis=1)}).round(3))
assert len(ids)==39 and (r>0).sum()==5 and d.lt(fixed,axis=0).all(axis=1).sum()==4
v=[drop(a,b),drop(a[a.scenario_id.isin(ids)],b.loc[ids]),drop(a,f),100*(a.success.mean()-f.success.mean())]
np.testing.assert_allclose(v,[9.97,2.82,3.81,2.78],atol=.005)
print("Reduction vs fixed (all / 39 matched), vs frozen, success gain vs frozen (pp):",np.round(v,3))
print("Lateral trials failed for both groups. No claim of real-robot performance.")

