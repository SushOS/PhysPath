"""Identical bounded random-shooting optimizers for nominal and learned models."""
import numpy as np
from .plant import DT,bound

PATHS=('circle','helix','figure_eight')
DURATION=12.

def reference(name,t):
    """Analytic smooth-time 3D reference with zero endpoint velocity/acceleration."""
    t=np.asarray(t); s=np.clip(t/DURATION,0,1); f=10*s**3-15*s**4+6*s**5
    fd=(30*s**2-60*s**3+30*s**4)/DURATION
    fdd=(60*s-180*s**2+120*s**3)/DURATION**2
    th=2*np.pi*f; td=2*np.pi*fd; tdd=2*np.pi*fdd
    if name in ('circle','helix'):
        r=1.6; z=1.25 if name=='helix' else 0.
        pos=np.stack([r*np.cos(th),r*np.sin(th),1.5+z*f],-1)
        vel=np.stack([-r*np.sin(th)*td,r*np.cos(th)*td,z*fd],-1)
        acc=np.stack([-r*(np.cos(th)*td**2+np.sin(th)*tdd),r*(-np.sin(th)*td**2+np.cos(th)*tdd),z*fdd],-1)
    elif name=='figure_eight':
        r=1.9; z=.35
        pos=np.stack([r*np.sin(th),.55*r*np.sin(2*th),1.8+z*np.sin(th)],-1)
        vel=np.stack([r*np.cos(th)*td,1.1*r*np.cos(2*th)*td,z*np.cos(th)*td],-1)
        acc=np.stack([r*(-np.sin(th)*td**2+np.cos(th)*tdd),1.1*r*(-2*np.sin(2*th)*td**2+np.cos(2*th)*tdd),z*(-np.sin(th)*td**2+np.cos(th)*tdd)],-1)
    else: raise ValueError(name)
    return pos,vel,acc

def pd(p,v,rp,rv,ra):
    return bound(ra+2.2*(rp-p)+2.7*(rv-v))

class ShootingMPC:
    def __init__(self,model,n,seeds,samples=80,horizon=15,adaptive=False):
        if samples<4 or horizon<2: raise ValueError('samples>=4, horizon>=2 required')
        self.model=model; self.n=n; self.samples=samples; self.h=horizon
        self.rngs=[np.random.default_rng(8100+s) for s in seeds]
        self.warm=None
        self.adaptive=adaptive; self.bias=np.zeros((n,3)); self.last_prediction=None
    def command(self,p,v,a,prev,rp,rv,ra):
        n,H,S=self.n,self.h,self.samples
        if self.adaptive and self.last_prediction is not None:
            self.bias=np.clip(.78*self.bias+.22*(a-self.last_prediction),-2.2,2.2)
        # Feedback-generated candidate using this model, then smooth perturbations.
        b=[]; pp,vv,aa,uu=p,v,a,prev
        for k in range(H):
            u=pd(pp,vv,rp[:,k],rv[:,k],ra[:,k]); b.append(u)
            pp,vv,aa=self.model.step(pp,vv,aa,u,uu,self.bias); uu=u
        base=np.stack(b,axis=1)
        noise=np.stack([r.normal(size=(S-2,4,3)) for r in self.rngs])
        # Piecewise constant low-frequency perturbations with modest amplitude.
        noise=noise[:,:,np.minimum(3,np.arange(H)*4//H),:]*np.array([.85,.85,.65])
        warm=base if self.warm is None else np.concatenate([self.warm[:,1:],base[:,-1:]],axis=1)
        center=np.where((np.arange(S-2)%2)[None,:,None,None]==0,base[:,None],warm[:,None])
        seq=bound(np.concatenate([base[:,None],warm[:,None],center+noise],axis=1))
        pp=np.broadcast_to(p[:,None],(n,S,3)); vv=np.broadcast_to(v[:,None],(n,S,3)); aa=np.broadcast_to(a[:,None],(n,S,3)); uu=np.broadcast_to(prev[:,None],(n,S,3)); cost=np.zeros((n,S))
        for k in range(H):
            u=seq[:,:,k]; pp,vv,aa=self.model.step(pp,vv,aa,u,uu,self.bias[:,None])
            ep=pp-rp[:,None,k+1]; ev=vv-rv[:,None,k+1]
            cost+=9*np.sum(ep**2,axis=-1)+1.8*np.sum(ev**2,axis=-1)+.055*np.sum(u**2,axis=-1)+.16*np.sum((u-uu)**2,axis=-1)
            cost+=35*np.maximum(0,.35-pp[...,2])**2; uu=u
        cost+=18*np.sum((pp-rp[:,None,-1])**2,axis=-1)+3*np.sum((vv-rv[:,None,-1])**2,axis=-1)
        self.warm=seq[np.arange(n),np.argmin(cost,axis=1)]
        u=self.warm[:,0].copy()
        self.last_prediction=self.model.predict(v,a,u,prev)
        return u
