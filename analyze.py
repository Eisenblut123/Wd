"""Post hoc diagnostic checks only. No writes to the trained checkpoints or logs."""
import csv
import json
import sys
from pathlib import Path
from run import paired,write_csv,write_json
import numpy as np
from meter import Set,windows,score,forward,other


def matched(w,final,gate):
    """Use gate negatives only. Same number of alarms on normal gate records."""
    x = gate.x[gate.group==0]
    k = int((forward(final,x)[2]>=.5).sum())
    a = np.sort(forward(w,x)[2])[::-1]
    cut = 1. if k==0 else 0. if k==len(a) else (a[k-1]+a[k])/2
    if int((a>=cut).sum())!=k: raise ValueError('Tied gate probabilities.')
    return float(cut)


def auc(w,data):
    p = forward(w,data.x)[2]
    neg = np.sort(p[data.group==0])
    pos = p[data.group!=0]
    return float(((neg.searchsorted(pos,'left') + neg.searchsorted(pos,'right'))/2).mean()/len(neg))


def analyze(path,out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a fresh directory.')
    out.mkdir(parents=True,exist_ok=True)
    seeds = json.loads((path/'config.json').read_text())['seeds']
    rows = []
    for seed in seeds:
        with np.load(path/f'weights_{seed}.npz',allow_pickle=False) as f:
            stats = f['mu'],f['sd']
            w0,w8 = [[f[f'w{i}'][t] for i in range(6)] for t in [0,-1]]
        gate = other(seed,'gate',stats)
        threshold = matched(w0,w8,gate)
        test = other(seed,'test',stats)
        for label,w,cut in [('start',w0,.5),('matched',w0,threshold),('full',w8,.5)]:
            rows.append(dict(seed=seed,split='test',model=label,cut=cut,
                             auc=auc(w,test),**score(w,test,cut)))
        # Same draws and random noise directions across the four cells.
        for label,sd,amp in [('clean',.016,1.),('weak',.016,.8),('noisy',.024,1.),('both',.024,.8)]:
            x,group = windows(seed,'shift',noise=sd,amplitude=amp)
            ds = Set((x-stats[0])/stats[1],group)
            for name,w in [('start',w0),('full',w8)]:
                rows.append(dict(seed=seed,split=label,model=name,cut=.5,
                                 auc=auc(w,ds),**score(w,ds)))
    def values(split,model,key):
        return np.array([v[key] for v in rows if v['split']==split and v['model']==model])
    summary = {}
    for split in ['test','clean','weak','noisy','both']:
        models = ['start','full']+(['matched'] if split=='test' else [])
        summary[split] = {m:{k:float(values(split,m,k).mean()) for k in ('J','R','FPR','F1','auc','cut')}
                          for m in models}
    summary['delta']={k:paired(values('test','full',k),values('test','matched',k))
                      for k in ('J','R','FPR','auc')}
    write_csv(out/'diagnostics.csv',rows)
    write_json(out/'diagnostics.json',summary)
    for key,r in summary.items():
        for name,v in r.items():
            print(key,name,' '.join(f'{k}={x:.5f}' for k,x in v.items()))


if __name__=='__main__':
    if len(sys.argv)!=3: raise SystemExit('Usage: python analyze.py <run_dir> <new_output_dir>')
    analyze(Path(sys.argv[1]),Path(sys.argv[2]))
