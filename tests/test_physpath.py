import numpy as np
import pytest
from physpath.core import DT, LOW, HIGH, Domain, Plant, Dynamics, Path, collect, fit, integrate, make_path, wrap
from physpath.control import ShootingMPC, pursuit
from physpath.benchmark import episode


def test_midpoint_integration():
    np.testing.assert_allclose(integrate(np.array([0.,0.,np.pi/2]),np.array([1.,0.,0.])),[0.,DT,np.pi/2],atol=1e-12)
    assert -np.pi <= wrap(4*np.pi) < np.pi


def test_arc_projection_and_interpolation():
    path=Path([[0,0],[2,0],[2,2]])
    np.testing.assert_allclose(path.sample(3)[:2],[2,1])
    s,e=path.project(np.array([1.,.2]),progress=1.)
    assert s==pytest.approx(1.) and e==pytest.approx(.2)
    assert path.sample(99.)[1]==pytest.approx(2.)


def test_invalid_path():
    with pytest.raises(ValueError): Path([[0,0],[0,0]])


def test_plant_reproducible_and_bounded():
    a,b=Plant(Domain(),seed=2),Plant(Domain(),seed=2)
    for _ in range(20):
        np.testing.assert_array_equal(a.step([2.,3.]),b.step(HIGH))
    assert np.all(np.isfinite(a.pose))


def test_residual_generalizes_on_independent_rollouts():
    train=collect(seed=7,episodes=20,steps=80)
    val=collect(seed=91,episodes=8,steps=80)
    base=Dynamics(); learned=fit(train,True)
    args=val[:,:3],val[:,3:5],val[:,5:7]
    y=val[:,7:10]
    for model in (base,learned): assert model.predict(*args).shape==y.shape
    assert np.mean((learned.predict(*args)-y)**2)<np.mean((base.predict(*args)-y)**2)


def test_control_limits_and_determinism():
    path=make_path('s_curve'); pose=path.sample(0); z=np.zeros(3); prev=np.zeros(2)
    a,b=ShootingMPC(Dynamics(),5,samples=16,horizon=5),ShootingMPC(Dynamics(),5,samples=16,horizon=5)
    for u in (pursuit(path,pose,0),a.command(path,pose,z,prev,0)):
        assert np.all(u>=LOW) and np.all(u<=HIGH)
    np.testing.assert_array_equal(a.plan[0],b.command(path,pose,z,prev,0))


def test_end_to_end_straight():
    row,poses,commands,errors=episode('straight','delayed',0,'pursuit',None)
    assert row['success']==1 and row['final_error_m']<=.12
    assert len(poses)==len(commands)+1==len(errors)+1
    assert np.all(np.isfinite(poses))
