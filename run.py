"""End-to-end reproduction. Run from this directory. No training-time access to test data."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS']:
    os.environ[name]='1'
import argparse
import csv
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
from meter import prepare,other,score,PI,SIZES,FEATURES
from loop import (Rule,initial,evolve,ROUNDS,MODES,CAP,EPS,BRANCHES,WARM,STEPS,
                  diagnostic,proposals,Trainer,select)

SEEDS=list(range(110,130))
METRICS=('J','R','FPR','F1','precision','spike','drift','stuck')
REPEATS=3


def write_json(file,data):
    file.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def write_csv(file,rows):
    with file.open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def trial(seed,path):
    train, stats = prepare(seed)
    diag,gate = (other(seed,s,stats) for s in ('diag','gate'))
    w0 = initial(train,seed)
    runs = {}
    for mode in MODES:
        runs[mode] = evolve(seed,train,diag,gate,w0,mode)
    write_json(path/f'trace_{seed}.json',{k:v[1] for k,v in runs.items()})
    cp = runs['full'][0]
    # Save each committed MLP, including unchanged parents, so a rollback is inspectable.
    snapshots = {f'w{i}':np.stack([w[i] for w,h in cp]) for i in range(len(w0))}
    np.savez_compressed(path/f'weights_{seed}.npz',mu=stats[0],sd=stats[1],**snapshots)
    rows,curve = [],[]
    # First and only use of held-out sets for this frozen set of trajectories.
    for split in ('test','shift'):
        ds = other(seed,split,stats)
        rows.append(dict(seed=seed,split=split,mode='start',accepted=0,
                         **score(w0,ds)))
        for mode,(history,events) in runs.items():
            count = sum(r['chosen'] is not None for r in events)
            rows.append(dict(seed=seed,split=split,mode=mode,accepted=count,
                             **score(history[-1][0],ds)))
        if split=='test':
            for t,(w,h) in enumerate(cp):
                m = score(w,ds)
                v = score(w,gate)
                curve.append(dict(seed=seed,round=t,gate_J=v['J'],gate_FPR=v['FPR'],
                                  eta=h.eta, **{f'q{i}':x for i,x in enumerate(h.distribution())},**m))
    return rows,curve,cp[-1][1]


def transfer(seed,learned,k):
    """Transplant the rule only. No inherited weights, scalers, evaluation or data."""
    target = 10000+10*seed+k
    train,stats = prepare(target)
    diag,gate = (other(target,s,stats) for s in ('diag','gate'))
    w = initial(train,target)
    old = score(w,gate)
    signal = diagnostic(score(w,diag))
    fit = Trainer(train).fit
    frozen = []
    for label,h,mode in [('initial',Rule(),'full'),('learned',learned,'full'),
                         ('eta_reset',Rule(learned.b),'full'),('balanced',Rule(),'balanced')]:
        rules,_ = proposals(h,signal,target,1,mode)
        nets = [fit(w,r.distribution(),target,1,i,STEPS) for i,r in enumerate(rules)]
        scores = [score(v,gate) for v in nets]
        j = select(old,scores)
        frozen.append((label,j,w if j is None else nets[j],scores))
    held = other(target,'test',stats)
    before = score(w,held)['J']
    return [dict(seed=seed,target=target,rule=label,choice=-1 if j is None else j,
                 before=before,delta=score(net,held)['J']-before,
                 mean_candidate_J=float(np.mean([v['J'] for v in scores])),
                 **score(net,held)) for label,j,net,scores in frozen]


def paired(x,y):
    """Bootstrap over independent source seeds. Repeated transfers are averaged first."""
    d = np.asarray(x)-np.asarray(y)
    gen = np.random.default_rng(741)
    boots = gen.choice(d,size=(10000,len(d))).mean(1)
    lo,hi = np.percentile(boots,[2.5,97.5])
    return dict(diff=float(d.mean()),lo=float(lo),hi=float(hi),
                wins=int((d>1e-12).sum()),ties=int((abs(d)<=1e-12).sum()),losses=int((d< -1e-12).sum()))


def summarize(rows,probes,seeds):
    summary = {}
    for split in ['test','shift','transfer']:
        is_probe = split=='transfer'
        key = 'rule' if is_probe else 'mode'
        records = probes if is_probe else [r for r in rows if r['split']==split]
        modes = ['initial','learned','eta_reset','balanced'] if is_probe else ['start',*MODES]
        ref = 'learned' if is_probe else 'full'
        result = {}
        all_j = {}
        for mode in modes:
            rr = [r for r in records if r[key]==mode]
            names = [*METRICS,'delta','mean_candidate_J'] if is_probe else [*METRICS,'accepted']
            data = {f:[float(np.mean([r[f] for r in rr if r['seed']==s])) for s in seeds]
                    for f in names}
            all_j[mode] = data['J']
            result[mode] = {f:float(np.mean(a)) for f,a in data.items()}
            result[mode]['sd_J'] = float(np.std(data['J'],ddof=1)) if len(seeds)>1 else None
            result[mode]['over_cap'] = sum(r['FPR']>CAP for r in rr)
        summary[split] = dict(means=result,
                             paired_J={m:paired(all_j[ref],v) for m,v in all_j.items() if m!=ref})
    return summary


def main(path,seeds):
    if path.exists() and any(path.iterdir()):
        raise FileExistsError('Choose a new or empty output directory. Existing runs are preserved.')
    path.mkdir(parents=True,exist_ok=True)
    t0 = time.perf_counter()
    rows,curve,probes = [],[],[]
    for seed in seeds:
        r,c,h = trial(seed,path)
        rows.extend(r)
        curve.extend(c)
        for k in range(REPEATS):
            probes.extend(transfer(seed,h,k))
        print(f"{seed}  full J: {c[0]['J']:.4f} -> {c[-1]['J']:.4f}",flush=True)
    write_csv(path/'metrics.csv',rows)
    write_csv(path/'trajectory.csv',curve)
    write_csv(path/'transfer.csv',probes)
    result = summarize(rows,probes,seeds)
    write_json(path/'summary.json',result)
    write_json(path/'config.json',dict(seeds=seeds,rounds=ROUNDS,warm=WARM,steps=STEPS,
               branches=BRANCHES,batch=128,lr=.09,cap=CAP,eps=EPS,pi=PI.tolist(),sizes=SIZES,
               features=FEATURES,transfer_repeats=REPEATS,python=sys.version.split()[0],
               numpy=np.__version__,platform=platform.system(),machine=platform.machine(),
               elapsed_seconds=round(time.perf_counter()-t0,2)))
    for split,table in result.items():
        print(split,' '.join(f"{m}={v['J']:.5f}" for m,v in table['means'].items()))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('runs'))
    p.add_argument('--quick',action='store_true',help='First seed only, no statistical inference.')
    p.add_argument('--seeds',nargs='+',type=int,help='Custom distinct nonnegative seeds')
    args = p.parse_args()
    seeds = args.seeds or (SEEDS[:1] if args.quick else SEEDS)
    if len(set(seeds))!=len(seeds) or min(seeds)<0 or (args.quick and args.seeds):
        p.error('Use --quick or a list of distinct nonnegative seeds.')
    targets = {10000+10*s+k for s in seeds for k in range(REPEATS)}
    if targets.intersection(seeds):
        p.error('Source and transfer streams must be disjoint.')
    main(args.out,seeds)
