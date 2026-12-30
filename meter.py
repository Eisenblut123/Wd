"""Offline toy meter windows and a two-hidden-layer binary MLP. Only NumPy."""
from dataclasses import dataclass
import numpy as np

NAMES = ("normal","spike","drift","stuck")
PI = np.array([.80, .12, .03, .05])
BAL = np.array([.5, 1/6, 1/6, 1/6])
SIZES = dict(train=2400, diag=1200, gate=1800, test=4800, shift=4800)
FEATURES = ["r_abs_mean","r_abs_max","r_std","r_abs_bias","r_slope_abs",
            "r_step_max","level_step_max","level_step_min","level_step_mean",
            "near_constant","level_std","sum_step_max"]


def rng(seed, *keys):
    return np.random.default_rng(np.random.SeedSequence([seed, *keys]))


def windows(seed, split, *, noise=None, amplitude=None):
    """One window per independent draw. No real meters or network interfaces."""
    g = rng(seed, list(SIZES).index(split)+1)
    n = SIZES[split]
    ood = split == 'shift'
    if noise is None: noise = .024 if ood else .016
    if amplitude is None: amplitude = .8 if ood else 1.
    counts = [int(n*r) for r in PI] if split=='train' else [n*4//5]+[n//15]*3
    group = np.repeat(np.arange(4),counts)
    g.shuffle(group)
    t = np.arange(24)
    hour = 2*np.pi*t/24
    base = g.uniform(.6, 2.2, (n,3,1))
    phase = g.normal(0,.32,(n,3,1))
    load = base*(1 + .24*np.cos(hour-4.7+phase)+.14*np.cos(2*hour-3.4+phase)
                 + g.normal(0,.08,(n,3,24)))
    total = np.maximum(load,.05).sum(axis=1)
    scale = total.mean(axis=1,keepdims=True)
    sub = total + scale*g.normal(0,.011,(n,24))
    main = total*(1+g.normal(.02,.008,(n,1))) + scale*g.normal(0,noise,(n,24))
    # Benign measurement faults. Only one event per positive window.
    sign = g.choice([-1.,1.],(n,1))
    size = g.uniform(.045,.16,(n,1)) * amplitude
    start = g.integers(4,16,(n,1))
    speed = np.clip((t-start+1)/8,0,1)
    main += scale * sign * size * ((group[:,None]==1)*(t==start)
                                   + (group[:,None]==2)*speed)
    length = g.integers(2,6,(n,1))
    anchor = np.take_along_axis(main,start-1,axis=1)
    flat = (group[:,None]==3)&(t>=start)&(t<start+length)
    main = np.where(flat,anchor+g.normal(0,.003,(n,24))*scale,main)
    norm = sub.mean(axis=1,keepdims=True)
    r = (main-1.02*sub)/norm
    d = np.abs(np.diff(main,axis=1))/norm
    x = np.column_stack([abs(r).mean(1),abs(r).max(1),r.std(1),abs(r.mean(1)),
                         abs(r[:,-8:].mean(1)-r[:,:8].mean(1)),
                         abs(np.diff(r,axis=1)).max(1),d.max(1),d.min(1),d.mean(1),
                         (d<.01).mean(1),main.std(1)/norm[:,0],
                         (abs(np.diff(sub,axis=1))/norm).max(1)])
    return x, group


@dataclass
class Set:
    x: np.ndarray
    group: np.ndarray

    @property
    def y(self):
        return (self.group>0).astype(float)


def prepare(seed):
    x, g = windows(seed,'train')
    mu,sd = x.mean(0), x.std(0).clip(1e-9)
    return Set((x-mu)/sd,g), (mu,sd)


def other(seed,split,stats):
    x,g = windows(seed,split)
    return Set((x-stats[0])/stats[1], g)


def init(seed):
    rand = rng(seed,10)
    a,b,c = len(FEATURES),24,12
    def weight(i,j):
        return rand.normal(0,np.sqrt(2/(i+j)),(i,j))
    return [weight(a,b),np.zeros(b),weight(b,c),np.zeros(c),weight(c,1),np.zeros(1)]


def forward(w,x):
    a = np.tanh(x@w[0]+w[1])
    b = np.tanh(a@w[2]+w[3])
    z = (b@w[4]+w[5]).ravel()
    p = 1/(1+np.exp(-z.clip(-60,60)))
    return a,b,p


def gradients(w,x,y):
    """Mean binary cross-entropy, backpropagate through sigmoid and tanh."""
    a,b,p = forward(w,x)
    dz = (p-y)[:,None]/len(y)
    db = (dz@w[4].T)*(1-b*b)
    da = (db@w[2].T)*(1-a*a)
    return [x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]


class Trainer:
    def __init__(self,data):
        self.data = data
        self.y = data.y
        self.rows = [np.flatnonzero(data.group==i) for i in range(4)]

    def fit(self,w,q,seed,step,slot,steps,lr=.09):
        # Each branch gets a copy. Group draw and within-group draw are independent.
        w = [v.copy() for v in w]
        g = rng(seed,20,step,slot)
        u = g.random((steps,128))
        groups = np.searchsorted(np.cumsum(q),u)
        ids = np.empty_like(groups)
        for k,rows in enumerate(self.rows):
            pick = groups==k
            ids[pick] = g.choice(rows,size=pick.sum())
        for idx in ids:
            grad = gradients(w,self.data.x[idx],self.y[idx])
            for v,dv in zip(w,grad):
                v -= lr*dv
        return w


def score(w,data,threshold=.5):
    flag = forward(w,data.x)[2]>=threshold
    hits = np.bincount(data.group[flag],minlength=4)
    n = np.bincount(data.group,minlength=4)
    rates = hits/n
    fp,tp = int(hits[0]),int(hits[1:].sum())
    fn,tn = int(n[1:].sum())-tp,int(n[0])-fp
    macro = float(rates[1:].mean())
    return dict(J=macro-2*float(rates[0]), R=macro, FPR=float(rates[0]),
                F1=2*tp/max(1,2*tp+fp+fn), precision=tp/max(1,tp+fp),
                spike=float(rates[1]),drift=float(rates[2]),stuck=float(rates[3]),
                TP=tp,FP=fp,TN=tn,FN=fn)
