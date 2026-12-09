import argparse
from .benchmark import evaluate
from .plotting import plot_results


def main():
    p=argparse.ArgumentParser(description='PhysPath reproducible path-following study')
    p.add_argument('--output',default='results')
    p.add_argument('--quick',action='store_true')
    p.add_argument('--seeds',type=int,default=3)
    p.add_argument('--samples',type=int,default=96)
    p.add_argument('--horizon',type=int,default=12)
    a=p.parse_args()
    if a.seeds<1 or a.samples<4 or a.horizon<2: p.error('Require seeds>=1, samples>=4, horizon>=2')
    kwargs=dict(seeds=a.seeds,samples=a.samples,horizon=a.horizon)
    if a.quick: kwargs.update(seeds=1,samples=48,horizon=10,paths=('straight','s_curve'),domains=('delayed',))
    report=evaluate(a.output,**kwargs); plot_results(a.output)
    for m,v in report['models'].items(): print(m, 'RMS CTE (cm):',round(v['rms_cte_m']['mean']*100,2),'success:',v['success']['mean'])

if __name__=='__main__': main()
