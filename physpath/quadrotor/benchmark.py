"""Paired fixed-duration flight benchmark; no episodes removed."""
import argparse,csv,json,time,platform
from pathlib import Path
import numpy as np
from .plant import Plant,DOMAINS,DT
from .model import Dynamics,collect,fit
from .control import PATHS,DURATION,reference,pd,ShootingMPC
METHODS=('pd','nominal_mpc','residual_no_history','residual_history','nominal_adaptive','residual_adaptive')

def evaluate(output,seeds=3,samples=80,horizon=15,paths=PATHS,domains=tuple(DOMAINS),quick=False):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    data=collect(episodes=12 if quick else 64,steps=100 if quick else 240)
    holdout=collect(seed=93,episodes=8 if quick else 20,steps=100 if quick else 200)
    models={'pd':None,'nominal_mpc':Dynamics(),'residual_no_history':fit(data,False),'residual_history':fit(data,True)}
    models['nominal_adaptive']=models['nominal_mpc']; models['residual_adaptive']=models['residual_history']
    np.savez(output/'weights.npz',history=models['residual_history'].weights,no_history=models['residual_no_history'].weights)
    diagnostics={}; v,a,u,prev,target=np.split(holdout,5,axis=-1)
    for m in METHODS[1:4]:
        err=models[m].predict(v,a,u,prev)-target
        diagnostics[m]={'acceleration_rmse_mps2':float(np.sqrt(np.mean(err**2))),'axis_rmse_mps2':np.sqrt(np.mean(err**2,axis=0)).tolist()}
    rows=[]; traces={}; times=np.arange(round((DURATION+3)/DT)+1)*DT
    for path in paths:
        cases=[(d,s) for d in domains for s in range(seeds)]; n=len(cases)
        rp,rv,ra=reference(path,times); traces[path+'__reference']=rp; traces[path+'__time']=times
        for method in METHODS:
            p=Plant([DOMAINS[d] for d,s in cases],[s+100 for d,s in cases],rp[0]); ctrl=None if method=='pd' else ShootingMPC(models[method],n,[s for d,s in cases],samples,horizon,adaptive=method.endswith("_adaptive"))
            states=[np.c_[p.p,p.v,p.q,p.w]]; cmds=[]; errors=[]; tilts=[p.tilt()]; durations=[]
            for t in times[:-1]:
                r=reference(path,t+np.arange(horizon+1)*DT); refs=[np.broadcast_to(x,(n,horizon+1,3)) for x in r]
                begin=time.perf_counter()
                u=pd(p.p,p.v,refs[0][:,0],refs[1][:,0],refs[2][:,0]) if ctrl is None else ctrl.command(p.p,p.v,p.a,p.prev,*refs)
                durations.append((time.perf_counter()-begin)*1000)
                p.step(u); states.append(np.c_[p.p,p.v,p.q,p.w]); cmds.append(u); errors.append(np.linalg.norm(p.p-reference(path,t+DT)[0],axis=-1)); tilts.append(p.tilt())
            states=np.array(states); cmds=np.array(cmds); errors=np.array(errors); tilts=np.array(tilts)
            for i,(domain,seed) in enumerate(cases):
                pos=states[:,i,:3]; speed=np.linalg.norm(states[:,i,3:6],axis=-1); final=float(np.linalg.norm(pos[-1]-rp[-1])); violation=bool(np.min(pos[:,2])<.2 or np.max(tilts[:,i])>np.deg2rad(45)); success=bool(final<=.25 and speed[-1]<=.25 and not violation)
                row=dict(path=path,domain=domain,seed=seed,method=method,success=int(success),rms_tracking_m=float(np.sqrt(np.mean(errors[:,i]**2))),max_tracking_m=float(errors[:,i].max()),final_error_m=final,final_speed_mps=float(speed[-1]),max_tilt_deg=float(np.rad2deg(tilts[:,i].max())),envelope_violation=int(violation),thrust_effort=float(p.energy[i]),motor_saturation_fraction=float(p.saturated[i]/p.substeps),mean_batch_controller_ms=float(np.mean(durations)))
                rows.append(row); key=f'{path}__{domain}__{seed}__{method}'; traces[key]=states[:,i]; traces[key+'__commands']=cmds[:,i]; traces[key+'__error']=errors[:,i]
            print(f'{path} / {method}: {n} trials, RMS {np.sqrt(np.mean(errors**2)):.3f} m',flush=True)
    with (output/'trials.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    np.savez_compressed(output/'traces.npz',**traces)
    summary={}
    for method in METHODS:
        rs=[r for r in rows if r['method']==method]; summary[method]={'n':len(rs)}
        for k in list(rs[0])[4:]:
            x=np.array([r[k] for r in rs]); summary[method][k]={'mean':float(x.mean()),'std':float(x.std(ddof=1)) if len(x)>1 else 0.}
    paired={(r['path'],r['domain'],r['seed'],r['method']):r['rms_tracking_m'] for r in rows}; delta=np.array([v-paired[(*k[:3],'nominal_mpc')] for k,v in paired.items() if k[-1]=='residual_history'])
    report={'config':{'seeds':seeds,'samples':samples,'horizon':horizon,'dt':DT,'paths':list(paths),'domains':list(domains),'training_seed':17,'training_samples':len(data),'holdout_seed':93,'holdout_samples':len(holdout),'duration_s':float(times[-1]),'python':platform.python_version(),'numpy':np.__version__},'models':summary,'one_step_holdout':diagnostics,'paired_history_minus_nominal_rms_m':{'mean':float(delta.mean()),'wins':int((delta<0).sum()),'n':len(delta)}}
    adaptive_delta=np.array([v-paired[(*k[:3],'nominal_adaptive')] for k,v in paired.items() if k[-1]=='residual_adaptive'])
    report['paired_adaptive_learned_minus_adaptive_nominal_rms_m']={'mean':float(adaptive_delta.mean()),'wins':int((adaptive_delta<0).sum()),'n':len(adaptive_delta)}
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n'); return report

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',default='results/quadrotor'); p.add_argument('--quick',action='store_true'); p.add_argument('--seeds',type=int,default=3); p.add_argument('--samples',type=int,default=80); p.add_argument('--horizon',type=int,default=15); a=p.parse_args()
    if a.seeds<1 or a.samples<4 or a.horizon<2: p.error('seeds>=1, samples>=4, horizon>=2')
    if a.quick: evaluate(a.output,1,24,8,('helix',),('crosswind',),True)
    else: evaluate(a.output,a.seeds,a.samples,a.horizon)
    from .report import plots
    plots(a.output)
if __name__=='__main__': main()
