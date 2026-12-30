"""Additional post-run checks. No changes to the original experiment."""
from run import write_csv, write_json
from pathlib import Path
from collections import Counter
import json
import numpy as np
from meter import prepare, other, score
from loop import Rule, Trainer, diagnostic, proposals, STEPS, CAP, EPS, ROUNDS

out = Path('mechanism')
out.mkdir(exist_ok=False)
runs = Path('runs')
config = json.loads((runs/'config.json').read_text())
seeds = config['seeds']

def read_trace(s):
    return json.loads((runs/f'trace_{s}.json').read_text())['full']

def norm_diff(a,b):
    return float(np.sqrt(sum(np.sum((v-u)**2) for v,u in zip(a,b))))

def load_weights(data,t):
    return [data[f'w{i}'][t] for i in range(6)]

rows, decisions = [], Counter()
for s in seeds:
    with np.load(runs/f'weights_{s}.npz', allow_pickle=False) as data:
        for row in read_trace(s):
            t = row['round']
            dw = norm_diff(load_weights(data,t),load_weights(data,t-1))
            db = float(np.linalg.norm(np.array(row['after']['b'])-row['before']['b']))
            de = abs(row['after']['eta']-row['before']['eta'])
            dq = float(np.linalg.norm(np.array(row['after']['q'])-row['before']['q']))
            accepted = row['chosen'] is not None
            if accepted:
                assert dw > 0
                assert row['gate']['FPR'] <= CAP
                assert row['gate']['J'] > row['parent']['J'] + EPS
            else:
                assert dw==db==de==dq==0
                assert row['gate']==row['parent']
            rows.append(dict(seed=s,round=t,choice=row['chosen'] if accepted else 'keep',
                             delta_theta_L2=dw,delta_b_L2=db,delta_eta=de,delta_q_L2=dq,
                             gate_before=row['parent']['J'],gate_after=row['gate']['J'],
                             spike_sampling=row['after']['q'][1],eta=row['after']['eta']))
            decisions.update(c['reason'] for c in row['branches'])
accepted = [r for r in rows if r['choice']!='keep']
rule_changes = [r for r in accepted if r['delta_b_L2'] or r['delta_eta']]
print('All seeds:')
print('rounds =',len(rows),'accepted =',len(accepted),'rejected =',len(rows)-len(accepted))
print('exactly unchanged after rejection =',sum(r['choice']=='keep' and r['delta_theta_L2']==r['delta_q_L2']==r['delta_eta']==0 for r in rows))
print('accepted with changed weights =',sum(r['delta_theta_L2']>0 for r in accepted))
print('accepted with changed controller =',len(rule_changes))
print('accepted with changed eta =',sum(r['delta_eta']>0 for r in accepted))
print('candidate decisions =',dict(decisions))
print('\nActual weight changes (seed 110):')
for r in rows:
    if r['seed']==110:
        print(f"round={r['round']} choice={r['choice']} ||delta_theta||={r['delta_theta_L2']:.8f} ||delta_q||={r['delta_q_L2']:.8f} delta_eta={r['delta_eta']:.8f} gate J={r['gate_after']:.5f}")
write_csv(out/'weight_transitions.csv', rows)

# Counterfactual on round 2: keep parent network, diagnostic set, candidate slot,
# training budget and RNG fixed. Alter the feedback or the inherited controller.
s,t,slot = 110,2,2
record = read_trace(s)[t-1]
train,stats = prepare(s)
diag,gate = (other(s,name,stats) for name in ('diag','gate'))
with np.load(runs/f'weights_{s}.npz',allow_pickle=False) as data:
    parent = load_weights(data,t-1)
    w2 = load_weights(data,t)
h=Rule(tuple(record['before']['b']),record['before']['eta'])
e=diagnostic(score(parent,diag))
fit=Trainer(train).fit
interventions=[]
print('\nRound 2 counterfactuals (same parent, RNG, slot 2, and 12 steps):')
for name,controller,mode in [
    ('actual',h,'full'),('reset_h',Rule(),'full'),
    ('reset_eta',Rule(h.b),'full'),('scramble_e',h,'scramble')
]:
    rules,signal=proposals(controller,e,s,t,mode)
    q=rules[slot].distribution()
    child=fit(parent,q,s,t,slot,STEPS)
    if name=='actual':
        assert record['chosen']==slot
        np.testing.assert_allclose(q,record['branches'][slot]['rule']['q'],rtol=1e-10,atol=1e-10)
        for a,b in zip(child,w2):
            np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-9)
    delta=norm_diff(child,w2)
    if name!='actual':
        assert delta>0
    j=score(child,gate)
    interventions.append(dict(case=name,signal=signal.tolist(),rule=rules[slot].record(),
                              L2_vs_committed=delta,metrics=j))
    print(f"{name:12s} eta={rules[slot].eta:.5f} q={np.round(q,5).tolist()} ||theta_trial-theta_actual||={delta:.8f} gate J={j['J']:.5f}")
write_json(out/'counterfactual.json',interventions)
print('PASS: exact rollback and feedback/controller intervention checks.')
