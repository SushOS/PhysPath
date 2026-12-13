"""Reduced-order acceleration dynamics above the inner attitude controller."""
import numpy as np
from .plant import Plant,Domain,DT,bound

# The nominal model intentionally represents approximate low-level response.
def nominal(v,a,u,prev):
    return .65*a+.35*u

def features(v,a,u,prev,history):
    return np.concatenate([v,a,u]+([prev] if history else [])+[np.ones_like(u[...,:1])],axis=-1)

class Dynamics:
    def __init__(self,weights=None,history=True): self.weights,self.history=weights,history
    def predict(self,v,a,u,prev):
        out=nominal(v,a,u,prev)
        if self.weights is not None: out=out+features(v,a,u,prev,self.history)@self.weights
        return out
    def step(self,p,v,a,u,prev,bias=0.):
        nxt=self.predict(v,a,u,prev)+bias
        return p+DT*v+.5*DT**2*nxt,v+DT*nxt,nxt

def collect(seed=17,episodes=64,steps=240):
    rng=np.random.default_rng(seed)
    domains=[Domain(rng.uniform(.86,1.18),rng.uniform(.035,.078),rng.uniform(.12,.27),rng.uniform(.94,1.06),tuple(rng.uniform(-.7,.7,3)*[1,1,.3]),rng.uniform(0,.35)) for _ in range(episodes)]
    p=Plant(domains,seed+1); u=np.zeros((episodes,3)); data=[]
    for t in range(steps):
        if t%7==0: u=bound(rng.uniform(-2.7,2.7,(episodes,3))-.55*p.v+np.array([0.,0.,.65]))
        v,a,prev=p.v.copy(),p.a.copy(),p.prev.copy()
        p.step(u); data.append(np.concatenate([v,a,u,prev,p.a],axis=-1))
    return np.concatenate(data,axis=0)

def fit(data,history=True,ridge=.1):
    v,a,u,prev,target=np.split(data,5,axis=-1); x=features(v,a,u,prev,history)
    w=np.linalg.solve(x.T@x+ridge*np.eye(x.shape[1]),x.T@(target-nominal(v,a,u,prev)))
    return Dynamics(w,history)
