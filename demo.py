"""Print the trajectory and one generation of candidates without retraining."""
import sys
import csv
import json
from pathlib import Path
path = Path(sys.argv[1]) if len(sys.argv)>1 else Path('reference')
seed = int(sys.argv[2]) if len(sys.argv)>2 else 110
t = int(sys.argv[3]) if len(sys.argv)>3 else 1
log = json.loads((path/f'trace_{seed}.json').read_text())['full']
if t not in range(1,len(log)+1): raise SystemExit('Round outside saved trace.')
with (path/'trajectory.csv').open(encoding='utf8',newline='') as f:
    curve=[v for v in csv.DictReader(f) if int(v['seed'])==seed]
print('round choice    eta    q(normal, spike, drift, stuck)         gate J   test J*')
def vec(x): return ' '.join(f'{a:7.4f}' for a in x)
for i,r in enumerate(curve):
    j=log[i-1]['chosen'] if i else 'warm'
    label='keep' if j is None else str(j)
    print(f"{i:4} {label:>7} {float(r['eta']):7.4f}  {vec([float(r[f'q{k}']) for k in range(4)])}   "
          f"{float(r['gate_J']):8.5f} {float(r['J']):8.5f}")
r=log[t-1]
print(f"\nRound {t}   error signal: {vec(r['signal'])}")
for b in r['branches']:
    print(f"slot {b['slot']}   q: {vec(b['rule']['q'])}  J={b['metrics']['J']:.5f} "
          f"FPR={b['metrics']['FPR']:.5f}  {b['reason']}")
print('* Test data are scored only after freezing the entire trajectory.')
