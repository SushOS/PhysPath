"""Plots from recorded flight trials, including every trial."""
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .benchmark import METHODS
LABELS=['PD + feedforward','Nominal MPC','Residual MPC','History MPC','Adaptive nominal','Adaptive learned']
COLORS=['#87929e','#d07845','#8f7cb6','#5075ad','#b39446','#14857b']

def plots(output):
    out=Path(output); s=json.loads((out/'summary.json').read_text()); rows=list(csv.DictReader((out/'trials.csv').open())); tr=np.load(out/'traces.npz')
    fig,ax=plt.subplots(1,2,figsize=(11,4.8),layout='constrained'); x=np.arange(len(METHODS)); v=[s['models'][m]['rms_tracking_m']['mean']*100 for m in METHODS]
    ax[0].bar(x,v,color=COLORS); ax[0].set_ylabel('Mean time-aligned RMS error (cm)'); ax[0].set_xticks(x,LABELS,rotation=30,ha='right'); ax[0].bar_label(ax[0].containers[0],fmt='%.1f',padding=2); ax[0].set_ylim(0,max(v)*1.16)
    y=[s['models'][m]['success']['mean']*100 for m in METHODS]; ax[1].bar(x,y,color=COLORS); ax[1].set_ylabel('Goal success (%)'); ax[1].set_xticks(x,LABELS,rotation=30,ha='right'); ax[1].set_ylim(0,105); ax[1].bar_label(ax[1].containers[0],fmt='%.1f',padding=2)
    for a in ax: a.grid(axis='y',alpha=.2); a.set_axisbelow(True)
    fig.suptitle('Quadrotor benchmark | all recorded trials'); fig.savefig(out/'metrics.png',dpi=160); plt.close(fig)
    paths=s['config']['paths']; domain='combined' if 'combined' in s['config']['domains'] else s['config']['domains'][0]
    fig=plt.figure(figsize=(4.5*len(paths),5),layout='constrained')
    for i,p in enumerate(paths):
        a=fig.add_subplot(1,len(paths),i+1,projection='3d'); ref=tr[p+'__reference']; a.plot(*ref.T,'k--',lw=2,label='Reference')
        for m,c,l in zip(METHODS,COLORS,LABELS):
            z=tr[f'{p}__{domain}__0__{m}'][:,:3]; a.plot(*z.T,color=c,lw=1.4,label=l)
        a.set_title(p.replace('_',' ').title()); a.set_xlabel('x (m)'); a.set_ylabel('y (m)'); a.set_zlabel('z (m)'); a.view_init(25,-62)
    fig.suptitle(f'Recorded flight trajectories | {domain}, seed 0'); a.legend(fontsize=7,loc='upper left'); fig.savefig(out/'trajectories.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4.8),layout='constrained'); domains=s['config']['domains']; x=np.arange(len(domains)); width=.12
    for i,(m,l,c) in enumerate(zip(METHODS,LABELS,COLORS)):
        vals=[np.mean([float(r['rms_tracking_m'])*100 for r in rows if r['domain']==d and r['method']==m]) for d in domains]; ax.bar(x+(i-2.5)*width,vals,width,label=l,color=c)
    ax.set_xticks(x,[d.title() for d in domains]); ax.set_ylabel('Mean RMS tracking error (cm)'); ax.set_title('Performance by held-out motion condition'); ax.legend(ncol=3,fontsize=8); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True); fig.savefig(out/'conditions.png',dpi=160); plt.close(fig)
