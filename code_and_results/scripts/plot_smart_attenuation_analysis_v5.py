#!/usr/bin/env python3

from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
R=Path(__file__).resolve().parents[1]
O=R/'artifacts/smart_attenuation_analysis/v5'
D=O/'figures';D.mkdir(exist_ok=True)
bands=pd.read_csv(O/'tables/contrast_bands.csv')
pairs=[('PURE_ADAPT','GLOBAL','Purified shrinkage − unchanged'),('RAW_ADAPT','GLOBAL','Raw shrinkage − unchanged'),('PURE_ADAPT','RAW_ADAPT','Purified − raw shrinkage'),('PURE_ADAPT','HGB4_F','Purified shrinkage − HGB4')]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140})
fig,axs=plt.subplots(1,2,figsize=(12,4.3),sharey=True)
for ax,family,title in zip(axs,['full','half'],['Full training subsets','Half training subsets']):
 for i,(a,b,label) in enumerate(pairs):
  x=bands[(bands.family==family)&(bands.candidate==a)&(bands.comparator==b)&(bands.view=='calibrated')&(bands.metric=='bce')].iloc[0]
  ax.hlines(i,x.band_lower,x.band_upper,color='#265c80',lw=2);ax.scatter(x.point,i,color='#265c80',s=28,zorder=3)
 ax.axvline(0,c='#777777',lw=1,ls='--');ax.set_title(title);ax.set_xlabel('BCE difference (lower favors first method)');ax.grid(axis='x',alpha=.18)
axs[0].set_yticks(range(len(pairs)),[p[2] for p in pairs]);axs[0].invert_yaxis()
fig.suptitle('Interaction shrinkage: matched comparisons',fontsize=14)
fig.text(.5,.01,'Points: equal fold/repeat means. Lines: pointwise group-reweighting ranges; not population confidence intervals.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.04,1,.94));fig.savefig(D/'bce_contrasts.png',bbox_inches='tight');fig.savefig(D/'bce_contrasts.pdf',bbox_inches='tight');plt.close(fig)
points=pd.read_csv(O/'tables/point_metrics.csv');arms=pd.read_csv(O/'tables/arm_bands.csv')
fig,axs=plt.subplots(1,2,figsize=(10,4))
for ax,family,title in zip(axs,['full','half'],['Full training subsets','Half training subsets']):
 for basis,color in [('RAW','#00796b'),('PURE','#824c9d')]:
  ys=[]
  for suffix in ['0p0','0p25','0p5','0p75','1p0']:
   key='PROFILE::'+('COMMON' if suffix=='1p0' else basis)+'/alpha_'+suffix
   q=points[(points.family==family)&(points.arm==key)&(points.view=='calibrated')&(points.metric=='bce')]
   ys.append(q.groupby('repeat').value.mean().mean())
  ax.plot([0,.25,.5,.75,1],ys,'o-',label=basis,color=color)
 h=arms[(arms.family==family)&(arms.arm=='HGB4_F')&(arms.view=='calibrated')&(arms.metric=='bce')].point.iloc[0]
 ax.axhline(h,c='#777',ls='--',label='HGB4');ax.set_title(title);ax.set_xlabel('Interaction weight α');ax.set_ylabel('Calibrated BCE (lower is better)');ax.set_xticks([0,.25,.5,.75,1]);ax.legend(frameon=False);ax.grid(alpha=.15)
fig.suptitle('Fixed-weight curves are descriptive, not a new selection rule',fontsize=12);fig.tight_layout()
fig.savefig(D/'fixed_alpha_curves.png',bbox_inches='tight');fig.savefig(D/'fixed_alpha_curves.pdf',bbox_inches='tight');plt.close(fig)
print(D)
