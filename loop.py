"""Bounded recursive training controller. No final evaluation sets here."""
from dataclasses import dataclass
import numpy as np
from meter import PI,BAL,Trainer,init,rng,score

ROUNDS, BRANCHES, STEPS, WARM = 8,4,12,100
CAP, EPS = .06,.002
MODES = ('full','reset','fixed_step','scramble','empirical','balanced')
LABELS = ('stay','expand','contract','explore')


@dataclass(frozen=True)
class Rule:
    b: tuple = (0.,0.,0.,0.)
    eta: float = .65

    def distribution(self):
        p = PI*np.exp(self.b)
        return p/p.sum()

    def edit(self,errors,noise,mode):
        """The parent's own eta controls mutation of the next training rule."""
        centered = errors-errors.mean()
        direction = centered/max(.1,abs(centered).max())
        out = [self]
        for factor,axis in [(1.5,direction),(.65,direction),(1.,noise)]:
            eta = float(np.clip(self.eta*factor,.15,1.6))
            b = np.clip(self.b + eta*axis,-2.,2.)
            out.append(Rule(tuple(b), self.eta if mode=='fixed_step' else eta))
        return out

    def record(self):
        return dict(b=list(self.b),eta=self.eta,q=self.distribution().tolist())


def diagnostic(m):
    return np.array([min(1.,m['FPR']/CAP),1-m['spike'],1-m['drift'],1-m['stuck']])


def proposals(rule,errors,seed,t,mode):
    assert mode in MODES
    if mode in ('empirical','balanced'):
        r = Rule() if mode=='empirical' else Rule(tuple(np.log(BAL/PI)))
        return [r]*BRANCHES,errors
    if mode=='scramble':
        errors = np.roll(errors,1)
    parent = Rule() if mode=='reset' else rule
    noise = rng(seed,30,t).standard_normal(4)
    noise -= noise.mean()
    noise /= max(.1,max(abs(noise)))
    return parent.edit(errors,noise,mode),errors


def select(old,values):
    """Never relax the false-alarm ceiling to meet the improvement criterion."""
    valid = [i for i,m in enumerate(values)
             if m['FPR']<=CAP and m['J']>old['J']+EPS]
    return max(valid,key=lambda i:values[i]['J'],default=None)


def initial(train,seed):
    return Trainer(train).fit(init(seed),PI,seed,0,0,WARM)


def evolve(seed,train,diag,gate,start,mode,rounds=ROUNDS):
    teacher = Trainer(train)
    w,h = start,Rule()
    best = score(w,gate)
    log = []
    checkpoints = [(w,h)]
    for t in range(1,rounds+1):
        diag_score = score(w,diag)
        options,signal = proposals(h,diagnostic(diag_score),seed,t,mode)
        copies = [teacher.fit(w,r.distribution(),seed,t,i,STEPS)
                  for i,r in enumerate(options)]
        values = [score(c,gate) for c in copies]
        picked = select(best,values)
        item = dict(round=t,before=h.record(),parent=best,diagnosis=diag_score,
                    signal=signal.tolist(),chosen=picked,branches=[])
        for i,(r,m) in enumerate(zip(options,values)):
            reason = ('fpr' if m['FPR']>CAP else 'gain' if m['J']<=best['J']+EPS
                      else 'selected' if i==picked else 'lower_rank')
            item['branches'].append(dict(slot=i,rule=r.record(),metrics=m,reason=reason))
        if picked is not None:
            w,best = copies[picked],values[picked]
            if mode!='reset':
                h = options[picked]
        item.update(after=h.record(),gate=best)
        log.append(item)
        checkpoints.append((w,h))
    return checkpoints,log
