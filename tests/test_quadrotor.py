import numpy as np
from physpath.quadrotor.plant import Plant,Domain,bound,DT,MIX,INV_MIX,rotate
from physpath.quadrotor.model import Dynamics,collect,fit
from physpath.quadrotor.control import reference,ShootingMPC
from physpath.quadrotor.benchmark import evaluate

def test_hover_and_mixer():
    p=Plant([Domain()]); start=p.p.copy()
    for _ in range(20): p.step([[0,0,0]])
    assert np.allclose(p.p,start,atol=1e-8)
    assert np.allclose(MIX@INV_MIX,np.eye(4))
    assert np.allclose(np.linalg.norm(p.q,axis=1),1)

def test_rotation_and_command_limits():
    assert np.allclose(rotate(np.array([[np.sqrt(.5),0,0,np.sqrt(.5)]]),np.array([[1.,0,0]])),[[0,1,0]])
    u=bound([[8,8,9],[-8,0,-8]])
    assert np.all(np.linalg.norm(u[:,:2],axis=1)<=3+1e-12)
    assert np.allclose(u[:,2],[5,-3.5])

def test_quadrotor_moves_in_three_dimensions():
    p=Plant([Domain()]); start=p.p.copy()
    for _ in range(20): p.step([[1,0,1]])
    assert p.p[0,0]>start[0,0]+.1 and p.p[0,2]>start[0,2]+.1
    assert np.allclose(np.linalg.norm(p.q,axis=1),1)
    assert np.all((p.rotors>=0)&(p.rotors<=6))

def test_analytic_reference():
    for path in ('circle','helix','figure_eight'):
        p,v,a=reference(path,np.array([0,12,15])); assert np.allclose(v,0) and np.allclose(a,0)
        assert np.allclose(p[1],p[2]); t=4.1; eps=1e-4
        pp,vv,aa=reference(path,t); assert np.allclose((reference(path,t+eps)[0]-reference(path,t-eps)[0])/(2*eps),vv,atol=1e-6)
        assert np.allclose((reference(path,t+eps)[1]-reference(path,t-eps)[1])/(2*eps),aa,atol=1e-6)

def test_fit_and_controller():
    data=collect(episodes=8,steps=80); assert data.shape==(640,15)
    m=fit(data,True); v,a,u,prev,y=np.split(data,5,axis=-1)
    assert np.mean((m.predict(v,a,u,prev)-y)**2)<np.mean((Dynamics().predict(v,a,u,prev)-y)**2)
    r=[x[None] for x in reference('helix',np.arange(9)*DT)]; ctrl=ShootingMPC(m,1,[0],12,8,adaptive=True)
    cmd=ctrl.command(r[0][:,0],np.zeros((1,3)),np.zeros((1,3)),np.zeros((1,3)),*r)
    assert cmd.shape==(1,3) and np.isfinite(cmd).all()
    pred=ctrl.last_prediction.copy(); ctrl.command(r[0][:,0],np.zeros((1,3)),pred+np.array([[.5,0,0]]),cmd,*r)
    assert np.allclose(ctrl.bias,[[.11,0,0]])

def test_quick_benchmark(tmp_path):
    s=evaluate(tmp_path,seeds=1,samples=8,horizon=5,paths=('helix',),domains=('calm',),quick=True)
    assert len(s['models'])==6 and all(v['n']==1 for v in s['models'].values())
    assert (tmp_path/'traces.npz').exists()
    assert s['paired_adaptive_learned_minus_adaptive_nominal_rms_m']['n']==1
