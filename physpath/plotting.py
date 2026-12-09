"""Plot recorded traces and aggregate metrics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import make_path
from .benchmark import METHODS

LABELS=['Curvature pursuit','Nominal MPC','Residual MPC (no history)','Residual MPC (history)']
COLORS=['#798394','#d07845','#6a75bf','#0c887f']


def plot_results(output):
    out=Path(output); summary=json.loads((out/'summary.json').read_text()); traces=np.load(out/'traces.npz')
    paths=summary['config']['paths']; domain=summary['config']['domains'][-1]
    fig,axes=plt.subplots(1,len(paths),figsize=(4*len(paths),4),squeeze=False)
    for ax,name in zip(axes[0],paths):
        path=make_path(name); ax.plot(*path.points.T,'k--',lw=1.5,label='Reference')
        for method,label,color in zip(METHODS,LABELS,COLORS):
            trace=traces[f'{name}__{domain}__0__{method}']; ax.plot(*trace[:,:2].T,color=color,lw=1.6,label=label)
        ax.scatter(*path.points[-1],c='black',s=22,marker='x'); ax.set_aspect('equal',adjustable='box'); ax.set_title(name.replace('_',' ').title()); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)'); ax.grid(alpha=.2)
    handles,labels=axes[0,0].get_legend_handles_labels(); fig.legend(handles,labels,loc='lower center',ncol=min(3,len(labels)),fontsize=8)
    fig.suptitle(f'PhysPath | {domain.replace("_"," ")} | seed 0'); fig.tight_layout(rect=[0,.14,1,.92]); fig.savefig(out/'trajectories.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(11,4.1),layout='constrained')
    for ax,metric,title in zip(axes,['rms_cte_m','final_error_m','success'],['RMS tracking error (cm)','Final goal error (cm)','Success rate (%)']):
        means=[summary['models'][m][metric]['mean']*100 for m in METHODS]; std=[summary['models'][m][metric]['std']*100 for m in METHODS]
        ax.bar(range(4),means,color=COLORS,yerr=std if metric!='success' else None,capsize=3); ax.set_xticks(range(4),['Pursuit','Nominal','No history','History'],rotation=25,ha='right'); ax.set_title(title); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
        if metric=='success': ax.set_ylim(0,110)
    fig.suptitle('Recorded benchmark | Error bars: trial standard deviation'); fig.savefig(out/'metrics.png',dpi=160); plt.close(fig)
