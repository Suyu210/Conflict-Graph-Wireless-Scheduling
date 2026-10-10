"""Measure a guarded WDR/marginal portfolio on frozen original-model inputs."""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_boundary_scheduler_study import load_snapshot, validate_selection
from rrmbg.algorithms import greedy_wdr
from rrmbg.boundary_scheduler import marginal_greedy
from rrmbg.guarded_marginal import guarded_marginal

SNAPSHOTS = ROOT / 'reports/boundary_scheduling/snapshots.json'
METHODS = ('greedy_wdr', 'marginal_greedy', 'guarded_marginal')
SOURCES = ('rrmbg/algorithms.py','rrmbg/graph.py','rrmbg/metrics.py','rrmbg/synthetic.py',
           'rrmbg/config.py','rrmbg/boundary_scheduler.py','rrmbg/guarded_marginal.py',
           'experiments/run_boundary_scheduler_study.py','experiments/run_guarded_marginal_study.py')
REPEATS = 3
CONDITIONS = ('hard_binary','soft_interference','higher_order')

def digest(p):
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()

def csv_text(rows):
    s=io.StringIO(newline='')
    w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return s.getvalue()

def run(method,candidates,model,config):
    start=perf_counter()
    if method=='greedy_wdr': answer=greedy_wdr(candidates,model)
    elif method=='marginal_greedy': answer=marginal_greedy(candidates,model,config)
    else: answer=guarded_marginal(candidates,model,config)
    # Same complete evaluator and independent validity check charged to each call.
    metrics=validate_selection(candidates,model,config,answer.selected)
    elapsed=(perf_counter()-start)*1000
    return list(answer.selected),metrics,elapsed

def summaries(rows):
    result=[]
    for preset in ('toy','default-a','default-c','stretch'):
        for condition in CONDITIONS:
            for method in METHODS:
                group=[r for r in rows if (r['preset'],r['condition'],r['method'])==(preset,condition,method)]
                per_trial=[np.mean([float(r['paired_gain']) for r in group if int(r['trial'])==trial]) for trial in range(12)]
                result.append(dict(preset=preset,condition=condition,method=method,independent_snapshots=12,replays=REPEATS,
                    mean_objective=float(np.mean([float(r['objective']) for r in group])),
                    mean_paired_gain_pct=float(np.mean([float(r['paired_gain_pct']) for r in group])),
                    wins=sum(x>1e-8 for x in per_trial),ties=sum(abs(x)<=1e-8 for x in per_trial),losses=sum(x < -1e-8 for x in per_trial),
                    median_total_ms=float(np.median([float(r['runtime_ms']) for r in group])),
                    p90_total_ms=float(np.quantile([float(r['runtime_ms']) for r in group],.9)),
                    mean_throughput=float(np.mean([float(r['throughput']) for r in group])),
                    mean_fairness=float(np.mean([float(r['jain_fairness']) for r in group])),
                    median_shared_graph_ms=float(np.median([float(r['graph_ms']) for r in group]))))
    return result

def generate(out):
    out.mkdir(parents=True,exist_ok=True)
    hashes={name:digest(ROOT/name) for name in SOURCES}
    snapshots=[s for s in json.loads(SNAPSHOTS.read_text(encoding='utf-8')) if s['role']=='main']
    c,m,f=load_snapshot(snapshots[0],'higher_order')
    for method in METHODS: run(method,c,m,f)
    rng=np.random.default_rng(20261012)
    rows=[]
    for snapshot in snapshots:
        for condition in CONDITIONS:
            start=perf_counter();candidates,model,config=load_snapshot(snapshot,condition)
            graph_ms=(perf_counter()-start)*1000
            # Includes snapshot reconstruction as well as model building; shared and separate.
            for repeat in range(REPEATS):
                for method in rng.permutation(METHODS):
                    selected,metrics,elapsed=run(method,candidates,model,config)
                    rows.append(dict(snapshot_id=snapshot['snapshot_id'],preset=snapshot['preset'],trial=snapshot['trial'],
                        condition=condition,repeat=repeat,method=str(method),selected_indices=json.dumps(selected,separators=(',',':')),
                        selected_ids=json.dumps([candidates[i].id for i in selected],separators=(',',':')),
                        runtime_ms=elapsed,graph_ms=graph_ms,**metrics))
    reference={(r['snapshot_id'],r['condition'],r['repeat']):r['objective'] for r in rows if r['method']=='greedy_wdr'}
    for r in rows:
        baseline=reference[(r['snapshot_id'],r['condition'],r['repeat'])]
        r['paired_wdr_objective']=baseline;r['paired_gain']=r['objective']-baseline
        r['paired_gain_pct']=100*r['paired_gain']/baseline
    (out/'raw.csv').write_text(csv_text(rows),encoding='utf-8')
    (out/'summary.csv').write_text(csv_text(summaries(rows)),encoding='utf-8')
    assert hashes=={name:digest(ROOT/name) for name in SOURCES},'Source changed during measurement'
    manifest=dict(executed_utc=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),numpy=np.__version__,
        snapshots_file=SNAPSHOTS.relative_to(ROOT).as_posix(),snapshots_sha256_lf=digest(SNAPSHOTS),source_sha256_lf=hashes,
        counts=dict(independent_snapshots=len(snapshots),paired_conditions=3,timing_replays=REPEATS,methods=len(METHODS),rows=len(rows)),
        protocol='Follow-up designed after the boundary-scheduling comparison, reusing its frozen main inputs. Warm-up all three methods once; shuffled method order per case/replay. Serial CPU execution. Complete-call timing includes each method, complete objective evaluation and independent feasibility validation. Snapshot reconstruction and graph building timed together separately. No CPU affinity pinning or OS isolation. No GPU or network execution. No hard deadline or speedup claim.',
        guarantee='Guarded method returns max of unchanged WDR and true-objective marginal on the same original objective. This guarantee concerns objective only, not throughput or fairness.',
        artifact_sha256_lf={name:digest(out/name) for name in ('raw.csv','summary.csv')})
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(manifest['counts']),flush=True)

def verify(out):
    manifest=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    assert digest(SNAPSHOTS)==manifest['snapshots_sha256_lf']
    for name,value in manifest['source_sha256_lf'].items():assert digest(ROOT/name)==value,name
    for name,value in manifest['artifact_sha256_lf'].items():assert digest(out/name)==value,name
    snapshots={s['snapshot_id']:s for s in json.loads(SNAPSHOTS.read_text(encoding='utf-8')) if s['role']=='main'}
    rows=list(csv.DictReader((out/'raw.csv').open(encoding='utf-8',newline='')))
    cache={};seen=set();by_case={}
    for r in rows:
        key=(r['snapshot_id'],r['condition']);fullkey=(*key,int(r['repeat']),r['method'])
        assert fullkey not in seen;seen.add(fullkey)
        if key not in cache:cache[key]=load_snapshot(snapshots[key[0]],key[1])
        candidates,model,config=cache[key]
        selected=json.loads(r['selected_indices'])
        metrics=validate_selection(candidates,model,config,selected)
        assert json.loads(r['selected_ids'])==[candidates[i].id for i in selected]
        for name,value in metrics.items():assert abs(float(r[name])-value)<1e-8,(key,name)
        assert np.isfinite(float(r['runtime_ms'])) and float(r['runtime_ms'])>=0
        assert np.isfinite(float(r['graph_ms'])) and float(r['graph_ms'])>=0
        assert abs(float(r['paired_gain'])-(float(r['objective'])-float(r['paired_wdr_objective'])))<1e-8
        assert abs(float(r['paired_gain_pct'])-100*float(r['paired_gain'])/float(r['paired_wdr_objective']))<1e-8
        by_case.setdefault((*key,int(r['repeat'])),{})[r['method']]=r
    expected={(s,c,rep,m) for s in snapshots for c in CONDITIONS for rep in range(REPEATS) for m in METHODS}
    assert seen==expected
    for key,case in by_case.items():
        w=float(case['greedy_wdr']['objective']);mg=float(case['marginal_greedy']['objective']);guard=float(case['guarded_marginal']['objective'])
        assert abs(guard-max(w,mg))<1e-8,key
        for r in case.values():assert abs(float(r['paired_wdr_objective'])-w)<1e-8
    # Replay every deterministic method once per actual candidate problem.
    for key,(candidates,model,config) in cache.items():
        for method in METHODS:
            selected,metrics,_=run(method,candidates,model,config)
            for rep in range(REPEATS):
                stored=by_case[(*key,rep)][method]
                assert selected==json.loads(stored['selected_indices']),(key,method)
                assert abs(metrics['objective']-float(stored['objective']))<1e-8
    assert (out/'summary.csv').read_text(encoding='utf-8')==csv_text(summaries(rows))
    print(f'PASS: {len(rows)} paired schedules, original metrics, exact max identity, deterministic replays, summaries and source/data hashes.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir',default='outputs/guarded_marginal')
    p.add_argument('--verify',action='store_true')
    a=p.parse_args();out=Path(a.out_dir);out=out if out.is_absolute() else ROOT/out
    verify(out) if a.verify else generate(out)
if __name__=='__main__':main()
