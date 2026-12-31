import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
df=pd.read_csv('academic/figures/smooth.csv')
mpl.rcParams['font.family']='DejaVu Sans'
fig=plt.figure(figsize=(8.7,3.94))
a=fig.add_axes([0,0,1,1]);a.set(xlim=(0,100),ylim=(-.6,6.65));a.axis('off')
def label(x,y,t,c='#142e44',b=False,ha='center',sz=12):
 a.text(x,y,t,color=c,fontsize=sz,ha=ha,va='center',weight='bold' if b else 'normal')
for x,t in [(1,'Test condition'),(34,'Fixed-Opt'),(52,'Asymmetric SAC'),(81,'Jerk RMS reduction')]:label(x,6,t,b=True,ha='left' if x==1 else 'center',sz=11.7)
a.hlines([6.6,5.44,-.52],.3,99.7,color='#284658',lw=[1.4,.85,1.4])
a.vlines(68,-.44,5.4,color='#526878',lw=1)
for j,(_,r) in enumerate(df.iterrows()):
 y=4.95-j
 if j:a.hlines(y+.5,.3,99.7,color='#dae1e5',lw=.6,zorder=-1)
 label(1,y,['Lateral disturbance','Heavy load, high friction','Light load, low friction','Opposing disturbance','High-speed impact','Abrupt friction change'][j],ha='left',sz=11)
 label(34,y,f"{r['0']:.2f}")
 label(52,y,f'{r.mu:.2f} ± {r.sd:.2f}')
 c='#11647a' if j<5 else '#a3491d'
 a.barh(y,r.delta*.87,height=.48,left=68,color=c)
 label(98.8,y,f'{r.delta:.2f}%'.replace('-','−'),c,True,'right')
fig.savefig('reproduction/smoothEN.png',dpi=360)
