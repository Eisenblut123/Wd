"""Audit saved decisions and states, optionally compare a rerun to reference/."""
import argparse
from pathlib import Path
import csv
import json
from run import summarize
import numpy as np
from meter import prepare,other,score,PI
from loop import Rule,MODES,ROUNDS,BRANCHES,EPS,CAP,diagnostic,proposals,initial,Trainer,STEPS


def same(a,b,at='root'):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),at
        for k in a:
            same(a[k],b[k],at+'.'+k)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),at
        for i,(x,y) in enumerate(zip(a,b)):
            same(x,y,at+f'[{i}]')
    elif isinstance(a,(float,int)):
        assert isinstance(b,(float,int)) and abs(a-b)<1e-9,(at,a,b)
    else:
        assert a==b,(at,a,b)


def load(file):
    return json.loads(file.read_text(encoding='utf8'))


def rows(path,name):
    def cast(x):
        try: return float(x)
        except ValueError: return x
    with (path/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return [{k:cast(v) for k,v in row.items()} for row in csv.DictReader(f)]


def audit(path,against=None,replay=False):
    if not __debug__:
        raise RuntimeError('Do not use python -O for this audit.')
    cfg=load(path/'config.json')
    seeds=cfg['seeds']
    assert cfg['rounds']==ROUNDS and cfg['cap']==CAP and cfg['eps']==EPS
    metrics,curve,trans=[rows(path,k) for k in ('metrics','trajectory','transfer')]
    assert len(metrics)==len(seeds)*2*(1+len(MODES))
    assert len(curve)==len(seeds)*(ROUNDS+1)
    assert len(trans)==len(seeds)*cfg['transfer_repeats']*4
    same(load(path/'summary.json'),summarize(metrics,trans,seeds))
    if against:
        for name,r in zip(['metrics','trajectory','transfer'],[metrics,curve,trans]):
            wanted=[v for v in rows(against,name) if v['seed'] in seeds]
            same(r,wanted,name)
    accepted=0
    for s in seeds:
        trace=load(path/f'trace_{s}.json')
        assert set(trace)==set(MODES)
        if against:
            same(trace,load(against/f'trace_{s}.json'),str(s))
        for mode,log in trace.items():
            assert len(log)==ROUNDS
            last=Rule().record()
            for t,r in enumerate(log,1):
                assert t==r['round'] and len(r['branches'])==BRANCHES
                same(last,r['before'])
                if t>1: same(r['parent'],log[t-2]['gate'])
                src=Rule(tuple(last['b']),last['eta'])
                options,e=proposals(src,diagnostic(r['diagnosis']),s,t,mode)
                same(r['signal'],e.tolist())
                valid=[]
                for i,b in enumerate(r['branches']):
                    same(b['rule'],options[i].record())
                    m=b['metrics']
                    if m['FPR']<=CAP and m['J']>r['parent']['J']+EPS:
                        valid.append(i)
                j=max(valid,key=lambda i:r['branches'][i]['metrics']['J'],default=None)
                assert j==r['chosen']
                same(r['gate'],r['parent'] if j is None else r['branches'][j]['metrics'])
                if j is not None and mode!='reset':
                    last=r['branches'][j]['rule']
                same(r['after'],last)
                accepted+=int(j is not None and mode=='full')
        train,stats=prepare(s)
        diag,gate,test=[other(s,k,stats) for k in ('diag','gate','test')]
        fit=Trainer(train).fit
        with np.load(path/f'weights_{s}.npz',allow_pickle=False) as f:
            if against:
                with np.load(against/f'weights_{s}.npz',allow_pickle=False) as ref:
                    for field in f.files:
                        np.testing.assert_allclose(f[field],ref[field],rtol=1e-8,atol=1e-9)
            np.testing.assert_allclose(f['mu'],stats[0])
            np.testing.assert_allclose(f['sd'],stats[1])
            previous=initial(train,s)
            for t in range(ROUNDS+1):
                w=[f[f'w{i}'][t] for i in range(6)]
                cr=next(r for r in curve if r['seed']==s and r['round']==t)
                for k,v in score(w,test).items(): same(v,cr[k])
                same(score(w,gate)['J'],cr['gate_J'])
                expected=previous
                if t:
                    r=trace['full'][t-1]
                    same(score(previous,diag),r['diagnosis'])
                    same(score(w,gate),r['gate'])
                    if replay:
                        for i,b in enumerate(r['branches']):
                            child=fit(previous,b['rule']['q'],s,t,i,STEPS)
                            same(score(child,gate),b['metrics'])
                            if r['chosen']==i: expected=child
                    elif r['chosen'] is not None:
                        expected=w
                for a,b in zip(expected,w):
                    np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
                previous=w
    print(f'PASS: {len(seeds)} seeds, {len(seeds)*len(MODES)*ROUNDS*BRANCHES} candidate records, '
          f'{accepted} full accepts, {len(curve)} snapshots. replay={replay}, compared={bool(against)}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('path',type=Path,nargs='?',default=Path('reference'))
    p.add_argument('--against',type=Path)
    p.add_argument('--replay',action='store_true',help='Retrain all full-loop branches, including rejected ones.')
    a=p.parse_args()
    audit(a.path,a.against,a.replay)
