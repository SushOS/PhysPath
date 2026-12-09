"""Curvature-regulated pursuit and matched random-shooting MPC."""
import numpy as np
from .core import DT,LOW,HIGH,wrap,integrate


def pursuit(path,pose,progress,lookahead=.52):
    remaining=path.length-progress
    delta=path.sample(progress+lookahead)[:2]-pose[:2]
    dist=np.linalg.norm(delta)
    alpha=wrap(np.arctan2(delta[1],delta[0])-pose[2])
    curvature=2*np.sin(alpha)/max(dist,.12)
    speed=min(.50,.50/(1+.35*abs(curvature)),max(0.,1.1*remaining))
    if abs(alpha)>1.1: speed*=.2
    w=np.clip(speed*curvature,LOW[1],HIGH[1])
    if remaining<.05 and dist>.08: speed,w=min(.18,dist),np.clip(2*alpha,LOW[1],HIGH[1])
    if remaining<.05 and dist<=.08: speed,w=0.,0.
    return np.array([speed,w])


class ShootingMPC:
    """Random-shooting MPC (not MPPI). Same optimizer for each dynamics model."""
    def __init__(self,model,seed,samples=96,horizon=12):
        self.model,self.samples,self.horizon=model,samples,horizon
        self.rng=np.random.default_rng(seed); self.plan=None

    def command(self,path,pose,twist,prev,progress):
        H,N=self.horizon,self.samples
        vref=min(.46,max(0.,(path.length-progress)*.9))
        ref_s=np.minimum(path.length,progress+DT*vref*np.arange(1,H+1)); ref=path.sample(ref_s)
        pp=pursuit(path,pose,progress)
        if self.plan is None: self.plan=np.tile(pp,(H,1))
        warm=np.vstack((self.plan[1:],self.plan[-1:]))
        eps=self.rng.normal(size=(N,H,2))*np.array([.24,.85])
        for k in range(1,H): eps[:,k]=.72*eps[:,k-1]+.69*eps[:,k]
        candidates=np.clip(warm[None]+eps,LOW,HIGH)
        candidates[0]=warm; candidates[1]=pp; candidates[2]=0.
        feed=np.tile([vref,0.],(H,1)); feed[:,1]=np.clip(2*wrap(ref[:,2]-pose[2]),LOW[1],HIGH[1]); candidates[3]=feed
        p=np.broadcast_to(pose,(N,3)).copy(); z=np.broadcast_to(twist,(N,3)).copy(); last=np.broadcast_to(prev,(N,2)).copy(); cost=np.zeros(N)
        for k in range(H):
            u=candidates[:,k]; z=self.model.predict(z,u,last); p=integrate(p,z)
            e=p[:,:2]-ref[k,:2]; heading=wrap(p[:,2]-ref[k,2])
            hweight=.18*min(1.,max(0.,(path.length-ref_s[k])/.30))
            cost+=7*np.sum(e*e,axis=1)+hweight*heading**2+.045*np.sum((u-last)**2,axis=1)+.015*u[:,1]**2
            if ref_s[k]>path.length-.14: cost+=.5*np.sum(z*z,axis=1)
            last=u
        cost+=10*np.sum((p[:,:2]-ref[-1,:2])**2,axis=1)
        self.plan=candidates[np.argmin(cost)]
        return self.plan[0].copy()
