"""Import matched planner evaluations while preserving the calibration diagnostics."""
import sys
from prepare_robocasa import DATA, MODES, STAGES, read, write, paired_stats, Path, np, sha256, comb

def panels(root):
    if (root / 'combined.json').is_file():
        yield read(root / 'combined.json')
    else:
        for name in ('panel.json', 'juyu-panel.json'):
            yield read(root / name)


def build(root):
    report = read(DATA / 'robocasa_evaluation.json')
    plan = root / 'evaluation-plans.json'
    config = read(plan)
    audit = read(root / 'summary.json')
    rows = {}
    for doc in panels(root):
        assert doc['plans'] == config
        for r in doc['rows']:
            key = (r['task'], r['episode'], r['mode'])
            assert key not in rows and r['commands'] == 16
            rows[key] = r
    tasks = list(audit['modes']['full']['by_task'])
    report['tasks'] = tasks
    report.pop('margin_audit', None)
    keys = [(t,i) for t in tasks for i in range(50)]
    n = len(keys)
    assert len(rows) == n*8 and audit['paired_states'] == n
    assert len(set(rows[t,i,'full']['fingerprint'] for t,i in keys)) == n
    idx = (np.random.default_rng(195).integers(0,50,(20000,len(tasks),50))
           + np.arange(len(tasks))[None,:,None]*50).reshape(-1,n)
    outcomes = {}
    for m in MODES:
        rs = [rows[t,i,m] for t,i in keys]
        a = audit['modes'][m]
        times = {s:[] for s in STAGES}
        calls = [4*sum(mask.bit_count() for mask in config[m][s]) for s in STAGES]
        assert calls == a['stage_calls']
        for r in rs:
            b = rows[r['task'],r['episode'],'full']
            assert all(r[k]==b[k] for k in ('fingerprint','seed','reset_attempt'))
            assert len(r['timing']) == len(r['latency']) > 0
            for workers in r['timing']:
                assert len(workers)==4
                for s,c in zip(STAGES,calls):
                    assert all(w[s]['network_calls']*4==c for w in workers)
                    times[s].append(max(w[s]['seconds'] for w in workers))
        gaps = np.array([r['gap_mm'] for r in rs])
        outcomes[m] = np.array([int(r['success']) for r in rs])
        delta = outcomes[m]-outcomes['full']
        g,l = int(sum(delta==1)),int(sum(delta==-1))
        assert (g,l,int(sum(outcomes[m])))==(a['gain'],a['loss'],a['successes'])
        assert sum(r['first_winner']==rows[r['task'],r['episode'],'full']['first_winner'] for r in rs)==a['same_first_winner']
        lat = [x for r in rs for x in r['latency']]
        np.testing.assert_allclose([np.mean(gaps),*np.percentile(lat,[50,95])],
                                   [a['mean_gap_mm'],a['p50_seconds'],a['p95_seconds']])
        for task in tasks:
            assert sum(r['success'] for r in rs if r['task']==task)==a['by_task'][task]['successes']
        d = {k:a[k] for k in ('p50_seconds','p95_seconds','same_first_winner','successes','gain','loss','mean_gap_mm','by_task','speedup')}
        d.update(stages=calls,calls=sum(calls),stage_medians={s:float(np.median(times[s])) for s in STAGES},
                 decisions=len(lat),gaps_mm=gaps.tolist(),p90_gap_mm=float(np.percentile(gaps,90)),
                 median_gap_mm=float(np.median(gaps)),success_delta=paired_stats(delta,idx),
                 exact_paired_p=min(1.,2*sum(comb(g+l,k) for k in range(min(g,l)+1))/2**(g+l)),
                 same_path_on_loss=int(sum((delta==-1)&(gaps==0))),same_path_on_gain=int(sum((delta==1)&(gaps==0))),
                 provisional=False)
        report['modes'][m]=d
        print(m, sum(gaps<=1),d['success_delta'],d['stage_medians'])
    diff=outcomes['action+future+value']-outcomes['future+value']
    close = np.logical_and.reduce([np.array(report['modes'][m]['gaps_mm']) <= 1.
                                   for m in ('action+future+value', 'future+value')])
    report['afv_minus_fv'] = dict(gain=int(sum(diff==1)), loss=int(sum(diff==-1)),
                                  both_within_mm=int(close.sum()),
                                  discordant_within_mm=int(np.count_nonzero(diff[close])),
                                  success_delta=paired_stats(diff,idx))
    report.update(mixed_source='joint-search',selection_sha256=sha256(plan.read_bytes()).hexdigest(),trials=n)
    report['value_minus_future_mm'] = paired_stats(
        np.array(report['modes']['value']['gaps_mm']) - report['modes']['future']['gaps_mm'], idx)
    write(DATA/'robocasa_evaluation.json',report)
    gaps=read(DATA/'gap_distributions.json')
    gaps['robocasa']={m:report['modes'][m]['gaps_mm'] for m in MODES[1:]}
    write(DATA/'gap_distributions.json',gaps)

if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
