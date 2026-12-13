"""Vectorized rigid-body quadrotor with four lagged rotors and attitude feedback.
No external flight engine, contact model, or aerodynamic ground effect.
Quaternion is scalar-first, body-to-world; world z points up.
"""
from dataclasses import dataclass
import numpy as np
DT=.1
SUBSTEPS=10
G=9.81
MASS=1.0
J=np.array([.015,.015,.027])
A=.17/np.sqrt(2)
MIX=np.array([[1,1,1,1],[A,A,-A,-A],[-A,A,A,-A],[.025,-.025,.025,-.025]])
INV_MIX=np.linalg.inv(MIX)

@dataclass(frozen=True)
class Domain:
    mass: float=1.
    lag: float=.045
    drag: float=.16
    thrust: float=1.
    wind: tuple=(0.,0.,0.)
    gust: float=.0

DOMAINS={'calm':Domain(), 'crosswind':Domain(1.,.055,.22,1.,(.85,-.6,.12),.35),
         'payload':Domain(1.23,.075,.22,.94,(0.,0.,0.),.1),
         'combined':Domain(1.22,.085,.30,.93,(1.05,-.75,.2),.40)}

def cross(a,b):
    return np.stack((a[...,1]*b[...,2]-a[...,2]*b[...,1],a[...,2]*b[...,0]-a[...,0]*b[...,2],a[...,0]*b[...,1]-a[...,1]*b[...,0]),-1)

def rotate(q,v):
    t=2*cross(q[...,1:],v)
    return v+q[...,:1]*t+cross(q[...,1:],t)

def inverse_rotate(q,v):
    return rotate(q*np.array([1,-1,-1,-1]),v)

def bound(u):
    u=np.array(u,dtype=float,copy=True)
    n=np.linalg.norm(u[...,:2],axis=-1,keepdims=True)
    u[...,:2]*=np.minimum(1,3./np.maximum(n,1e-9))
    u[...,2]=np.clip(u[...,2],-3.5,5.0)
    return u

class Plant:
    def __init__(self,domains,seed=0,position=None):
        self.n=len(domains); n=self.n
        self.mass=np.array([d.mass for d in domains])[:,None]
        self.lag=np.array([d.lag for d in domains])[:,None]
        self.drag=np.array([d.drag for d in domains])[:,None]
        self.scale=np.array([d.thrust for d in domains])[:,None]
        self.wind=np.array([d.wind for d in domains]); self.gust=np.array([d.gust for d in domains])[:,None]
        self.phase=np.random.default_rng(seed).uniform(0,2*np.pi,(n,3)) if np.isscalar(seed) else np.stack([np.random.default_rng(s).uniform(0,2*np.pi,3) for s in seed])
        self.p=np.zeros((n,3)); self.p[:,2]=1.5
        if position is not None: self.p[:]=position
        self.v=np.zeros((n,3)); self.a=np.zeros((n,3)); self.q=np.zeros((n,4)); self.q[:,0]=1
        self.w=np.zeros((n,3)); self.rotors=np.broadcast_to(self.mass*G/(4*self.scale),(n,4)).copy()
        self.prev=np.zeros((n,3)); self.t=0.
        self.energy=np.zeros(n); self.saturated=np.zeros(n); self.substeps=0

    def step(self,command):
        u=bound(command); old_v=self.v.copy(); h=DT/SUBSTEPS
        desired=u+np.array([0.,0.,G]); mag=np.linalg.norm(desired,axis=-1,keepdims=True)
        direction=desired/mag
        for _ in range(SUBSTEPS):
            # Desired thrust axis in body frame. A yaw feedback term holds yaw near zero.
            b=inverse_rotate(self.q,direction)
            qw,qx,qy,qz=self.q.T
            yaw=np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz))
            err=np.stack((-b[:,1],b[:,0],-.5*yaw),-1)
            torque=err*np.array([1.5,1.5,.55])-self.w*np.array([.25,.25,.17])
            motor_cmd=np.c_[MASS*mag,torque]@INV_MIX.T
            self.saturated+=np.any((motor_cmd<0)|(motor_cmd>6.),axis=1)
            motor_cmd=np.clip(motor_cmd,0,6.)
            self.rotors+=(1-np.exp(-h/self.lag))*(motor_cmd-self.rotors)
            wrench=(self.rotors*self.scale)@MIX.T
            acc=rotate(self.q,np.c_[np.zeros((self.n,2)),wrench[:,0]])/self.mass-np.array([0.,0.,G])
            wind=self.wind+self.gust*np.sin(self.phase+self.t*np.array([1.1,.83,.57]))
            acc+=(wind-self.drag*self.v)/self.mass
            self.p+=h*self.v+.5*h*h*acc; self.v+=h*acc
            inertia=J*self.mass
            self.w+=h*(wrench[:,1:]-cross(self.w,inertia*self.w))/inertia
            qw=self.q[:,:1]; qv=self.q[:,1:]
            self.q+=.5*h*np.c_[-np.sum(qv*self.w,axis=1),qw*self.w+cross(qv,self.w)]
            self.q/=np.linalg.norm(self.q,axis=1,keepdims=True)
            self.energy+=h*np.sum((self.rotors*self.scale)**1.5,axis=1)
            self.t+=h; self.substeps+=1
        self.a=(self.v-old_v)/DT; self.prev=u.copy()
        return self.p.copy()

    def tilt(self):
        return np.arccos(np.clip(1-2*(self.q[:,1]**2+self.q[:,2]**2),-1,1))
