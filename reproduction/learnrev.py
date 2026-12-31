from pathlib import Path
import pandas as pd,numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
r=Path('outputs/v4')
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':12})
fig,axs=plt.subplots(1,2,figsize=(8.7,3.34))
fig.subplots_adjust(left=.084,right=.984,bottom=.205,top=.797,wspace=.29)
for i,(m,name,col) in enumerate([('standard','Standard SAC','#687785'),('symmetric','Symmetric SAC + DR','#B56223'),('asymmetric','Asymmetric SAC + DR','#09699E')]):
 frames=[pd.read_csv(r/f'runs/{m}_s{sd}/eval_history.csv') for sd in [42,123,2026]]
 for j,(ax,metric) in enumerate(zip(axs,['eval_return','eval_success_rate'])):
  vals=np.array([df[metric] for df in frames])*(100 if j else 1)
  x=frames[0].step/1000
  ax.plot(x,vals.mean(0),lw=2,marker=['o','s','^'][i],ms=5,label=name,c=col)
  ax.set(xticks=x,xlabel='Training steps (× 1,000)',ylabel='Success rate (%)' if j else 'Mean return')
  ax.grid(color='#d8dde2',lw=.6)
  if j:ax.set_ylim(75,101)
fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False,fontsize=13,columnspacing=1.7)
fig.savefig('reproduction/learnrev.png',dpi=340)
d=pd.read_csv(r/'eval_3seed/episodes_3seed.csv').query("mode=='push'")
print(d.groupby(['method','seed'])[['success','jerk_rms','raw_peak_N']].mean().groupby(level=0).agg(['mean','std']).to_string())

