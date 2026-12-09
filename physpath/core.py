"""Synthetic robot plant, arc-length geometry, and residual dynamics."""
from dataclasses import dataclass
import numpy as np

DT = .1
LOW = np.array([0., -1.6])
HIGH = np.array([.75, 1.6])


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def integrate(pose, twist):
    yaw = pose[..., 2] + .5 * DT * twist[..., 2]
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack((pose[...,0]+DT*(c*twist[...,0]-s*twist[...,1]),
                     pose[...,1]+DT*(s*twist[...,0]+c*twist[...,1]),
                     wrap(pose[...,2]+DT*twist[...,2])), axis=-1)


@dataclass(frozen=True)
class Domain:
    gain: float = .78
    yaw_gain: float = .78
    lag: float = .32
    slip: float = .13
    delay: float = .72
    noise: float = .006


DOMAINS = {'nominal_like': Domain(.93,.92,.28,.05,.35),
           'delayed': Domain(.75,.75,.39,.15,.90),
           'low_traction': Domain(.65,.68,.46,.24,.75)}


class Plant:
    """Planar command-response surrogate, NOT rigid-body humanoid physics.
    State is fully observed. Hidden domain parameters are never fed to controllers.
    """
    def __init__(self, domain, seed=0, pose=None):
        self.domain = domain
        self.rng = np.random.default_rng(seed)
        self.pose = np.array([0.,0.,0.] if pose is None else pose,dtype=float)
        self.twist = np.zeros(3)
        self.prev = np.zeros(2)

    def step(self, command):
        u = np.clip(command,LOW,HIGH)
        d = self.domain
        v,w = (1-d.delay)*u+d.delay*self.prev
        target = np.array([d.gain*v*(1-.16*abs(w)), -d.slip*v*w, d.yaw_gain*w])
        self.twist += (1-np.exp(-DT/d.lag))*(target-self.twist)
        self.twist += self.rng.normal(0,d.noise,3)
        self.pose = integrate(self.pose,self.twist)
        self.prev = u.copy()
        return self.pose.copy()


def nominal(twist,u):
    target = np.stack((u[...,0],np.zeros_like(u[...,0]),u[...,1]),axis=-1)
    return twist+(1-np.exp(-DT/.25))*(target-twist)


def features(twist,u,prev,history):
    a = [twist,u]
    if history: a.append(prev)
    for cmd in ([u,prev] if history else [u]):
        v,w = cmd[...,0],cmd[...,1]
        a.append(np.stack((v*w,v*np.abs(w),w*np.abs(w)),axis=-1))
    a.append(np.ones_like(u[...,:1]))
    return np.concatenate(a,axis=-1)


class Dynamics:
    def __init__(self,weights=None,history=True):
        self.weights,self.history = weights,history

    def predict(self,twist,u,prev):
        nxt = nominal(twist,u)
        if self.weights is not None:
            nxt = nxt+features(twist,u,prev,self.history)@self.weights
        return nxt


def collect(seed=7,episodes=100,steps=150):
    """Random command trajectories, independent of test paths and noise seeds."""
    rng=np.random.default_rng(seed); data=[]
    for i in range(episodes):
        d=Domain(rng.uniform(.66,.95),rng.uniform(.69,.96),rng.uniform(.26,.43),
                 rng.uniform(.04,.19),rng.uniform(.35,.88),.005)
        p=Plant(d,seed=seed*1000+i); u=np.zeros(2)
        for t in range(steps):
            if t%5==0: u=rng.uniform(LOW,HIGH)
            old,prev=p.twist.copy(),p.prev.copy()
            p.step(u); data.append(np.r_[old,u,prev,p.twist])
    return np.asarray(data)


def fit(data,history=True,ridge=.05):
    twist,u,prev,nxt=data[:,:3],data[:,3:5],data[:,5:7],data[:,7:10]
    x=features(twist,u,prev,history); y=nxt-nominal(twist,u)
    penalty=np.eye(x.shape[1])*ridge; penalty[-1,-1]=0
    return Dynamics(np.linalg.solve(x.T@x+penalty,x.T@y),history)


class Path:
    def __init__(self,points):
        self.points=np.asarray(points,dtype=float)
        self.segments=np.diff(self.points,axis=0)
        self.lengths=np.linalg.norm(self.segments,axis=1)
        if len(self.lengths)==0 or np.any(self.lengths<1e-9): raise ValueError('Invalid path')
        self.arc=np.r_[0.,np.cumsum(self.lengths)]; self.length=self.arc[-1]

    def sample(self,s):
        s=np.clip(s,0,self.length)
        idx=np.minimum(np.searchsorted(self.arc,s,side='right')-1,len(self.segments)-1)
        f=(s-self.arc[idx])/self.lengths[idx]
        xy=self.points[idx]+np.asarray(f)[...,None]*self.segments[idx]
        yaw=np.arctan2(self.segments[idx,1],self.segments[idx,0])
        return np.concatenate((xy,np.asarray(yaw)[...,None]),axis=-1)

    def project(self,xy,progress=0.,ahead=1.,back=.35):
        ids=np.flatnonzero((self.arc[:-1]<=progress+ahead)&(self.arc[1:]>=progress-back))
        seg,start=self.segments[ids],self.points[ids]
        f=np.clip(np.sum((xy-start)*seg,axis=1)/self.lengths[ids]**2,0,1)
        s=np.clip(self.arc[ids]+f*self.lengths[ids],max(0.,progress-back),min(self.length,progress+ahead))
        dist=np.linalg.norm(self.sample(s)[...,:2]-xy,axis=1); i=np.argmin(dist)
        return float(s[i]),float(dist[i])


def make_path(name):
    t=np.linspace(0,1,161)
    if name=='straight': xy=np.c_[4*t,0*t]
    elif name=='s_curve': xy=np.c_[4*t,.55*np.sin(2*np.pi*t)]
    elif name=='arc':
        theta=np.pi*t*.8; xy=np.c_[1.6*np.sin(theta),1.6*(1-np.cos(theta))]
    elif name=='slalom': xy=np.c_[5*t,.40*np.sin(4*np.pi*t)]
    else: raise ValueError(name)
    return Path(xy)
