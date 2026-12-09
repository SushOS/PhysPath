"""Paired evaluation; all results and trajectories are saved without filtering."""
import csv,json,time
from pathlib import Path as FSPath
import numpy as np
from .core import DT,DOMAINS,Plant,Dynamics,collect,fit,make_path
from .control import ShootingMPC,pursuit

METHODS=('pursuit','nominal_mpc','residual_no_history','residual_history')
PATHS=('straight','s_curve','arc','slalom')


def episode(path_name,domain_name,seed,method,model,samples=96,horizon=12):
    path=make_path(path_name); p=Plant(DOMAINS[domain_name],seed,path.sample(0.))
    controller=None if method=='pursuit' else ShootingMPC(model,seed+10000,samples,horizon)
    progress=0.; states=[p.pose.copy()]; commands=[]; errors=[]; durations=[]; progress_log=[0.]
    goal=path.points[-1]; success=False; dwell=0
    max_steps=int((path.length/.22+5)/DT)
    for _ in range(max_steps):
        begin=time.perf_counter()
        u=pursuit(path,p.pose,progress) if controller is None else controller.command(path,p.pose,p.twist,p.prev,progress)
        durations.append(time.perf_counter()-begin)
        p.step(u); s,cte=path.project(p.pose[:2],progress); progress=max(progress,s)
        states.append(p.pose.copy()); commands.append(u); errors.append(cte); progress_log.append(progress)
        # Require sustained low planar and angular speed inside goal tolerance.
        if progress>path.length-.14 and np.linalg.norm(p.pose[:2]-goal)<=.12 and np.linalg.norm(p.twist[:2])<.10 and abs(p.twist[2])<.15: dwell+=1
        else: dwell=0
        if dwell>=5: success=True; break
    states,commands,errors=map(np.asarray,(states,commands,errors))
    overshoot=np.maximum(0,(states[:,:2]-goal)@((path.points[-1]-path.points[-2])/path.lengths[-1]))
    terminal=np.array(progress_log)>path.length-.5
    row=dict(path=path_name,domain=domain_name,seed=seed,method=method,success=int(success),
             rms_cte_m=float(np.sqrt(np.mean(errors**2))),max_cte_m=float(np.max(errors)),
             final_error_m=float(np.linalg.norm(states[-1,:2]-goal)),
             terminal_overshoot_m=float(np.max(overshoot[terminal])) if terminal.any() else 0.,
             duration_s=len(commands)*DT,progress_fraction=progress/path.length,
             mean_controller_ms=float(np.mean(durations)*1000))
    return row,states,commands,errors


def evaluate(output,seeds=3,samples=96,horizon=12,paths=PATHS,domains=tuple(DOMAINS)):
    output=FSPath(output); output.mkdir(parents=True,exist_ok=True)
    data=collect(); models={'pursuit':None,'nominal_mpc':Dynamics(),'residual_no_history':fit(data,False),'residual_history':fit(data,True)}
    np.savez(output/'weights.npz',history=models['residual_history'].weights,no_history=models['residual_no_history'].weights)
    holdout=collect(seed=91,episodes=30); diagnostics={}
    for method in METHODS[1:]:
        pred=models[method].predict(holdout[:,:3],holdout[:,3:5],holdout[:,5:7])
        diagnostics[method]=dict(zip(('vx_rmse_mps','vy_rmse_mps','yaw_rate_rmse_radps'),np.sqrt(np.mean((pred-holdout[:,7:10])**2,axis=0)).tolist()))
    rows=[]; traces={}
    for name in paths:
        for domain in domains:
            for seed in range(seeds):
                for method in METHODS:
                    row,states,commands,errors=episode(name,domain,seed,method,models[method],samples,horizon)
                    rows.append(row); key=f'{name}__{domain}__{seed}__{method}'
                    traces[key]=states; traces[key+'__commands']=commands; traces[key+'__cte']=errors
            print(f'Completed {name} / {domain}',flush=True)
    with (output/'trials.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    np.savez_compressed(output/'traces.npz',**traces)
    summary={}
    for method in METHODS:
        rs=[r for r in rows if r['method']==method]; summary[method]={'n':len(rs)}
        for metric in ['success','rms_cte_m','max_cte_m','final_error_m','terminal_overshoot_m','duration_s','progress_fraction','mean_controller_ms']:
            v=np.array([r[metric] for r in rs]); summary[method][metric]={'mean':float(v.mean()),'std':float(v.std(ddof=1)) if len(v)>1 else 0.}
    base=np.array([r['rms_cte_m'] for r in rows if r['method']=='nominal_mpc']); learned=np.array([r['rms_cte_m'] for r in rows if r['method']=='residual_history']); diff=learned-base
    report=dict(config=dict(seeds=seeds,samples=samples,horizon=horizon,dt=DT,paths=list(paths),domains=list(domains),training_seed=7,training_samples=len(data),holdout_seed=91),models=summary,one_step_holdout=diagnostics,paired_history_minus_nominal_cte_m=dict(mean=float(diff.mean()),wins=int(np.sum(diff<0)),n=len(diff)))
    (output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
