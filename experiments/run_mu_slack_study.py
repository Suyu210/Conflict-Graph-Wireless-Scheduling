"""Allocate saved MU refresh time between completion margin and useful search.

Four policies share frozen inputs, physical trajectories and quality references.
Every reported call includes independent caller validation; saved leases are also
checked through the exact measured completion plus the one-millisecond use window.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import ExitStack,contextmanager
from itertools import chain
from datetime import datetime,timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_boundary_scheduler_study import CONDITIONS,PRESET_NAMES,canonical,csv_text,load_snapshot,plain,text_hash,validate_selection,write_csv,write_json
from experiments.run_batch_scheduler_study import independent_objective
from experiments.run_completion_mu_study import SOURCES as PREVIOUS_SOURCES,channel_trajectory,mu_reference_key,su_reference,restrict_model,mu_row as previous_mu_row,verify_mu_inner
from rrmbg.algorithms import greedy_wdr
from rrmbg.completion_budget_scheduler import completion_budget_boundary_schedule
from rrmbg.mu_lease_scheduler import MULeaseCache,mu_lease_schedule

SEED=20261010
METHODS=("old_refresh","old_lease","margin_only","margin_value_gate")
FIXED_METHODS=("completion_original","slack_gate_disabled")
LABELS={"old_refresh":"Refresh every call","old_lease":"Original lease","margin_only":"Retained margin","margin_value_gate":"Margin + value gate"}
COLORS={"old_refresh":"tab:gray","old_lease":"tab:orange","margin_only":"tab:blue","margin_value_gate":"tab:green"}
SOURCES=PREVIOUS_SOURCES+("rrmbg/slack_aware_scheduler.py","rrmbg/mu_slack_scheduler.py","experiments/run_mu_slack_study.py")
SLACK_FIELDS=("saved_refresh_rtt_estimate_ms","saved_certification_estimate_ms","saved_refresh_estimate_ms",
    "retained_savings_ms","predicted_outer_tail_ms","caller_validation_reserve_ms","total_external_reserve_ms",
    "actual_outer_tail_ms","slack_packaging_ms","inner_budget_ms","effective_search_budget_ms")
GATE_FIELDS=("value_gate_checks","history_gate_stops","local_bound_gate_stops","value_gate_ms")
DIAGNOSTIC_FIELDS=("complete_slack_ms","inner_reserved_limit_ms","inner_overrun_ms","outer_tail_prediction_error_ms",
    "caller_validation_overrun_ms","retained_margin_shortfall_ms")


@contextmanager
def raw_lines(out,names):
    with ExitStack() as stack:
        streams=[stack.enter_context(gzip.open(out/name,"rt",encoding="utf-8")) for name in names]
        yield chain.from_iterable(streams)


def source_hashes():
    return {name:text_hash(ROOT/name) for name in SOURCES}


def environment():
    return dict(python=sys.version,numpy=np.__version__,platform=platform.platform(),
        processor=os.environ.get("PROCESSOR_IDENTIFIER",platform.processor()),logical_cpu_count=os.cpu_count(),
        backend="serial NumPy",actual_network_bytes=0,gpu_execution=False)


def common_kwargs(seed):
    return dict(max_rounds=4,max_regions_per_round=8,max_region_size=14,num_proposals=8,
        pilot_proposals=2,proposal_budget_per_round=40,seed=seed,packing="exchange",packing_pair_limit=4096,
        response_compaction=True,detailed=True)


def check_manifest(out):
    manifest=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if manifest["status"]!="complete" or manifest["source_hashes"]!=source_hashes():
        raise AssertionError("Incomplete study or changed execution source")
    for name,digest in manifest["artifacts"].items():
        if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:
            raise AssertionError(f"Changed study artifact: {name}")
    return manifest


def fixed_row(record,wdr):
    result=record["result"]
    row={k:record[k] for k in ("snapshot_id","preset","condition","trial","replay","method","objective","call_wall_ms","external_validation_ms","complete_wall_ms")}
    row["gain_over_wdr_pct"]=100*(record["objective"]-wdr)/max(abs(wdr),1e-12)
    for field in ("proposals","scored_candidates","generated_proposals","transmitted_proposals","worker_exchange_waves","communication_bytes","rounds","regions_attempted"):
        row[field]=result[field]
    return row


def summarize_fixed(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[(row["preset"],row["condition"],row["method"])].append(row)
    output=[]
    for key,group in sorted(groups.items()):
        row=dict(zip(("preset","condition","method"),key))
        row.update(calls=len(group),snapshots=len({r["snapshot_id"] for r in group}),
            mean_gain_over_wdr_pct=float(np.mean([r["gain_over_wdr_pct"] for r in group])),
            median_complete_ms=float(np.median([r["complete_wall_ms"] for r in group])),
            p95_complete_ms=float(np.percentile([r["complete_wall_ms"] for r in group],95)))
        for field in ("proposals","scored_candidates","communication_bytes"):
            row["mean_"+field]=float(np.mean([r[field] for r in group]))
        output.append(row)
    return output


def run_fixed(out,trials=12,replays=3,structured_trials=4,larger_trials=2):
    from rrmbg.slack_aware_scheduler import slack_aware_boundary_schedule
    out.mkdir(parents=True,exist_ok=True)
    source=ROOT/"reports/completion_mu/snapshots.json"
    original=json.loads(source.read_text(encoding="utf-8"))
    snapshots=[s for s in original if (s["preset"] in PRESET_NAMES and s["trial"]<trials) or (s["preset"]=="blocks-8" and s["trial"]<structured_trials) or (s["preset"]=="blocks-16" and s["trial"]<larger_trials)]
    write_json(out/"snapshots.json",snapshots)
    hashes=source_hashes()
    manifest=dict(status="running",created_utc=datetime.now(timezone.utc).isoformat(),source_hashes=hashes,
        source_snapshots_sha256=text_hash(source),execution=environment(),seed=SEED,replays=replays,
        methods=FIXED_METHODS,settings=dict(max_rounds=4,max_regions_per_round=8,max_region_size=14,proposal_budget_per_round=40,value_gate=False,time_budget_ms=None))
    write_json(out/"manifest.json",manifest)
    rows=[]
    with gzip.open(out/"runs.jsonl.gz","wt",encoding="utf-8",newline="\n") as stream:
        for index,snapshot in enumerate(snapshots):
            for condition in CONDITIONS:
                candidates,model,config=load_snapshot(snapshot,condition)
                wdr=independent_objective(candidates,greedy_wdr(candidates,model).selected,model,config)
                seed=SEED+snapshot["trial"]*17+CONDITIONS.index(condition)*101
                for replay in range(replays):
                    order=list(FIXED_METHODS)
                    np.random.default_rng(seed+replay*1009).shuffle(order)
                    for method in order:
                        start=time.perf_counter()
                        if method=="completion_original":
                            result=completion_budget_boundary_schedule(candidates,model,config,**common_kwargs(seed))
                        else:
                            result=slack_aware_boundary_schedule(candidates,model,config,**common_kwargs(seed),value_gate=False)
                        call_ms=(time.perf_counter()-start)*1000.
                        check=time.perf_counter()
                        selected=list(result.selected)
                        validate_selection(candidates,model,config,selected)
                        objective=independent_objective(candidates,selected,model,config)
                        if abs(objective-result.objective)>1e-8:
                            raise AssertionError("Fixed returned objective mismatch")
                        validation_ms=(time.perf_counter()-check)*1000.
                        complete_ms=(time.perf_counter()-start)*1000.
                        record=dict(snapshot_id=snapshot["snapshot_id"],preset=snapshot["preset"],condition=condition,trial=snapshot["trial"],
                            replay=replay,method=method,seed=seed,selected=selected,objective=objective,
                            call_wall_ms=call_ms,external_validation_ms=validation_ms,complete_wall_ms=complete_ms,result=plain(result))
                        stream.write(canonical(record)+"\n")
                        rows.append(fixed_row(record,wdr))
                stream.flush()
            print(f"Fixed completed {index+1}/{len(snapshots)} snapshots ({len(rows)} calls)",flush=True)
    if source_hashes()!=hashes:
        raise RuntimeError("Execution source changed during fixed timing")
    write_csv(out/"runs.csv",rows)
    write_csv(out/"summary.csv",summarize_fixed(rows))
    names=("snapshots.json","runs.jsonl.gz","runs.csv","summary.csv")
    manifest.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),calls=len(rows),snapshots=len(snapshots),
        artifacts={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names})
    write_json(out/"manifest.json",manifest)
    verify_fixed(out)


def verify_fixed(out):
    manifest=check_manifest(out)
    original={s["snapshot_id"]:s for s in json.loads((ROOT/"reports/completion_mu/snapshots.json").read_text(encoding="utf-8"))}
    snapshots={s["snapshot_id"]:s for s in json.loads((out/"snapshots.json").read_text(encoding="utf-8"))}
    if any(original[k]!=v for k,v in snapshots.items()):
        raise AssertionError("Fixed snapshot changed")
    rows=[]
    models,pairs,deterministic={},{},{}
    counts=[0,0,0]
    with gzip.open(out/"runs.jsonl.gz","rt",encoding="utf-8") as stream:
        for record in map(json.loads,stream):
            key=record["snapshot_id"],record["condition"]
            if key not in models:
                candidates,model,config=load_snapshot(snapshots[key[0]],key[1])
                wdr=independent_objective(candidates,greedy_wdr(candidates,model).selected,model,config)
                models[key]=candidates,model,config,wdr
            candidates,model,config,wdr=models[key]
            result=record["result"]
            value=independent_objective(candidates,record["selected"],model,config)
            if abs(value-record["objective"])>1e-8 or record["selected"]!=result["selected"] or value<wdr-1e-8:
                raise AssertionError("Fixed objective or WDR safeguard mismatch")
            checked=verify_mu_inner(result,candidates,model,config,record["call_wall_ms"])
            verify_gate_trace(result,candidates,model,config)
            counts=[a+b for a,b in zip(counts,checked)]
            equivalence=dict(selected=sorted(record["selected"]),objective=record["objective"])
            for field in ("proposals","scored_candidates","generated_proposals","transmitted_proposals","worker_exchange_waves","communication_bytes","request_bytes","response_bytes","commit_bytes"):
                equivalence[field]=result[field]
            pair_key=(*key,record["replay"])
            if pair_key in pairs and pairs[pair_key]!=equivalence:
                raise AssertionError("Disabled gate changed fixed selection, work, or wire protocol")
            pairs[pair_key]=equivalence
            det_key=(*key,record["method"])
            if det_key in deterministic and deterministic[det_key]!=equivalence:
                raise AssertionError("Fixed replay changed deterministic execution")
            deterministic[det_key]=equivalence
            rows.append(fixed_row(record,wdr))
    if len(rows)!=manifest["calls"] or csv_text(rows)!=(out/"runs.csv").read_text(encoding="utf-8") or csv_text(summarize_fixed(rows))!=(out/"summary.csv").read_text(encoding="utf-8"):
        raise AssertionError("Fixed tables do not reconstruct")
    result=dict(calls=len(rows),case_conditions=len(models),matched_equivalence_pairs=len(pairs),events_checked=counts[0],rounds_reconstructed=counts[1],wire_records_reconstructed=counts[2],deterministic_configurations=len(deterministic),frozen_inputs_and_sources_match=True)
    print(json.dumps(result,indent=2),flush=True)
    return result


def measured_mu(snapshot,candidates,model,config,provider,cache,reference,cohort,drift,
                frame,method,replay,budget,rtt,seed,original_wdr):
    from rrmbg.mu_slack_scheduler import mu_slack_schedule
    policy="refresh" if method=="old_refresh" else "lease"
    physical_start=150.*frame
    kwargs=dict(cache=cache,snapshot_key=snapshot["snapshot_id"]+"|"+config.condition,
        channels_at=provider,start_time_ms=physical_start,time_budget_ms=budget,
        drift_per_ms=drift,policy=policy,refresh_rtt_ms=rtt,hold_ms=1.,
        scheduler_kwargs=dict(**common_kwargs(seed),rtt_bound_ms=rtt))
    start=time.perf_counter()
    if method in ("old_refresh","old_lease"):
        answer=mu_lease_schedule(candidates,model,config,**kwargs)
    else:
        answer=mu_slack_schedule(candidates,model,config,**kwargs,
            retained_fraction=.5,reserve_outer_tail=True,outer_tail_floor_ms=1.,
            caller_validation_reserve_ms=1.,value_gate=method=="margin_value_gate")
    call_ms=(time.perf_counter()-start)*1000.
    check_begin=time.perf_counter()
    selected=list(answer.selected)
    metrics=validate_selection(candidates,model,config,selected)
    objective=independent_objective(candidates,selected,model,config)
    if abs(objective-answer.objective)>1e-8 or abs(objective-metrics["objective"])>1e-8:
        raise AssertionError("MU objective does not independently reconstruct")
    selected_groups=sorted({tuple(sorted(candidates[i].users)) for i in selected if candidates[i].is_mu2})
    channel_check_ms=physical_start+(time.perf_counter()-start)*1000.
    channels=provider(channel_check_ms)
    external_grams=[]
    for group in selected_groups:
        vectors=channels[list(group)]
        gram=vectors.conj()@vectors.T
        off=np.abs(gram);np.fill_diagonal(off,0.)
        receiver=np.linalg.solve(gram,vectors.conj())
        external_grams.append(dict(users=list(group),coupling=float(off.sum(axis=1).max()),
            eigenvalue_min=float(np.linalg.eigvalsh(gram)[0]),
            cancellation_residual=float(np.linalg.norm(receiver@vectors.T-np.eye(len(group)),"fro"))))
    leases={tuple(r.users):r for r in answer.final_validity_records}
    checked_window_end=physical_start+(time.perf_counter()-start)*1000.+2.
    receiver_valid=all(r["coupling"]<=.5+1e-9 and r["eigenvalue_min"]>=.5-1e-9 and r["cancellation_residual"]<=1e-8 for r in external_grams)
    guard_valid=all(leases[g].initially_admissible and
        leases[g].coupling+leases[g].coupling_drift_per_ms*(checked_window_end-leases[g].sampled_at_ms)<=.5+1e-9 for g in selected_groups)
    validation_ms=(time.perf_counter()-check_begin)*1000.
    complete_ms=(time.perf_counter()-start)*1000.
    # Audit metadata uses the exact stopped-clock endpoint, after live validation.
    # Serialization and this algebraic reconstruction are outside call timing.
    use_end=physical_start+complete_ms+1.
    margins=[.5-leases[g].coupling-leases[g].coupling_drift_per_ms*(use_end-leases[g].sampled_at_ms) for g in selected_groups]
    complete_valid=all(leases[g].initially_admissible and use_end>=leases[g].sampled_at_ms for g in selected_groups) and all(m>=-1e-9 for m in margins)
    return dict(cohort=cohort,snapshot_id=snapshot["snapshot_id"],condition=config.condition,
        trial=snapshot["trial"],replay=replay,frame=frame,method=method,policy=policy,seed=seed,
        budget_ms=budget,injected_rtt_ms=rtt,drift_per_ms=drift,start_time_ms=physical_start,
        result=plain(answer),reference=reference,objective=objective,selected=selected,
        original_wdr_objective=original_wdr,call_wall_ms=call_ms,external_validation_ms=validation_ms,
        complete_wall_ms=complete_ms,external_mu_valid=bool(receiver_valid and complete_valid),
        external_guard_valid=bool(guard_valid),external_guard_window_end_ms=checked_window_end,
        external_complete_lease_valid=bool(complete_valid),minimum_complete_coupling_margin=min(margins) if margins else None,
        external_channel_time_ms=channel_check_ms,external_use_end_ms=use_end,external_receiver_records=external_grams,
        selected_mu_actions=sum(candidates[i].is_mu2 for i in selected),
        allowed_mu_actions=sum(candidates[i].is_mu2 for i in answer.allowed_indices),
        total_mu_actions=sum(c.is_mu2 for c in candidates))


def mu_row(record):
    row=previous_mu_row(record)
    row["method"]=record["method"]
    for field in SLACK_FIELDS:
        row[field]=record["result"].get(field)
    inner=record["result"]["solver_result"] or {}
    for field in GATE_FIELDS:
        row[field]=inner.get(field,0)
    row["complete_slack_ms"]=record["budget_ms"]-record["complete_wall_ms"]
    is_new=record["method"] in ("margin_only","margin_value_gate")
    if is_new:
        reserve=record["result"]["total_external_reserve_ms"]
        limit=max(0.,inner["time_budget_ms"]-reserve)
        row["inner_reserved_limit_ms"]=limit
        row["inner_overrun_ms"]=max(0.,record["result"]["solver_ms"]-limit)
        row["inner_reserve_respected"]=record["result"]["solver_ms"]<=limit
        row["outer_tail_prediction_error_ms"]=record["result"]["actual_outer_tail_ms"]-record["result"]["predicted_outer_tail_ms"]
        row["outer_prediction_respected"]=row["outer_tail_prediction_error_ms"]<=0.
        row["caller_validation_overrun_ms"]=max(0.,record["external_validation_ms"]-record["result"]["caller_validation_reserve_ms"])
        row["caller_reserve_respected"]=row["caller_validation_overrun_ms"]==0.
        row["retained_margin_shortfall_ms"]=max(0.,record["result"]["retained_savings_ms"]-row["complete_slack_ms"])
    else:
        for field in (*DIAGNOSTIC_FIELDS[1:],"inner_reserve_respected","outer_prediction_respected","caller_reserve_respected"):
            row[field]=None
    row.update(external_complete_lease_valid=record["external_complete_lease_valid"],
        external_guard_valid=record["external_guard_valid"],minimum_complete_coupling_margin=record["minimum_complete_coupling_margin"],
        total_transport_phases=row["total_exchange_waves"]+row["commit_notices"])
    return row


def mu_summary(rows):
    from experiments.run_completion_mu_study import mu_summary as previous_summary
    aliased=[dict(row,policy=row["method"]) for row in rows]
    summaries=previous_summary(aliased)
    for item in summaries:
        item["method"]=item.pop("policy")
        group=[r for r in rows if all(r[k]==item[k] for k in ("cohort","method","budget_ms","injected_rtt_ms","drift_per_ms"))
            and (item["phase"]=="whole_stream" or (r["frame"]==0)==(item["phase"]=="cold"))]
        for field in (*SLACK_FIELDS,*GATE_FIELDS,*DIAGNOSTIC_FIELDS,"total_transport_phases"):
            values=[r[field] for r in group if r[field] is not None]
            item["mean_"+field]=float(np.mean(values)) if values else None
        for field in ("inner_reserve_respected","outer_prediction_respected","caller_reserve_respected"):
            values=[r[field] for r in group if r[field] is not None]
            item[field+"_fraction"]=float(np.mean(values)) if values else None
        margins=[r["minimum_complete_coupling_margin"] for r in group if r["minimum_complete_coupling_margin"] is not None]
        item["minimum_complete_coupling_margin"]=min(margins) if margins else None
        item["complete_lease_valid_fraction"]=float(np.mean([r["external_complete_lease_valid"] for r in group]))
        item["guard_valid_fraction"]=float(np.mean([r["external_guard_valid"] for r in group]))
    return summaries


def tolerance_summary(summaries):
    output=[]
    for method in METHODS:
        for budget in sorted({r["budget_ms"] for r in summaries if r["cohort"]=="slow"}):
            group=[r for r in summaries if r["cohort"]=="slow" and r["phase"]=="whole_stream" and r["method"]==method and r["budget_ms"]==budget]
            good=[r["injected_rtt_ms"] for r in group if r["joint_success_95_fraction"]>=.9]
            output.append(dict(method=method,budget_ms=budget,required_quality_fraction=.95,required_joint_success_fraction=.9,
                tested_rtts_ms=sorted(r["injected_rtt_ms"] for r in group),qualifying_rtts_ms=sorted(good),
                largest_tested_qualifying_rtt_ms=max(good) if good else None,monotonicity_assumed=False))
    return output


def run_mu(out,replays=3,timed_trials=3,frames=6,budgets=(25.,50.,100.),rtts=(0.,2.,5.,10.)):
    from rrmbg.mu_slack_scheduler import MUSlackCache
    out.mkdir(parents=True,exist_ok=True)
    hashes=source_hashes()
    source=ROOT/"reports/completion_mu/mu/snapshots.json"
    source_refs=ROOT/"reports/completion_mu/mu/references.jsonl.gz"
    snapshots=json.loads(source.read_text(encoding="utf-8"))
    (out/"snapshots.json").write_bytes(source.read_bytes())
    (out/"references.jsonl.gz").write_bytes(source_refs.read_bytes())
    with gzip.open(source_refs,"rt",encoding="utf-8") as stream:
        references={v["key"]:v["reference"] for v in map(json.loads,stream)}
    cases=[(s,c) for s in snapshots if s["preset"] in ("default-c","stretch") and s["trial"]<timed_trials for c in ("hard_binary","higher_order")]
    raw_files=[f"runs_{i+1:03d}.jsonl.gz" for i in range((len(cases)+3)//4)]
    settings=[("slow",.0002,d,r) for d in budgets for r in rtts]
    settings += [(name,nu,50.,r) for name,nu in (("static",0.),("fast",.002)) for r in (0.,10.)]
    manifest=dict(status="running",created_utc=datetime.now(timezone.utc).isoformat(),seed=SEED,
        source_hashes=hashes,source_snapshots_sha256=text_hash(source),source_references_sha256=hashlib.sha256(source_refs.read_bytes()).hexdigest(),
        replays=replays,frames_per_stream=frames,frame_interval_ms=150.,hold_ms=1.,timed_trials=timed_trials,methods=METHODS,raw_trace_files=raw_files,case_conditions_per_shard=4,
        settings=[dict(cohort=n,drift_per_ms=v,budget_ms=d,injected_rtt_ms=r) for n,v,d,r in settings],execution=environment(),
        controls=dict(max_rounds=4,max_regions_per_round=8,max_region_size=14,proposal_budget_per_round=40,
            retained_fraction=.5,outer_tail_floor_ms=1.,caller_validation_reserve_ms=1.,
            protected_completed_worker_waves=2,min_relative_gain_per_ms=.0001,history_decay=.5,
            historical_prediction="max(last completed wave gain, .5 * previous completed wave gain), including zero gain",
            zero_rtt_gate=False,gate_interpretation="Cost-value heuristic for the next wave; prepared-region sum bounds only those regions, never a global optimality gap"),
        accounting=dict(cold_and_warm="Every six-frame stream includes first certification; independent cache per method/setting/replay",
            inputs="Exact previous54 snapshots and360 fresh-at-frame references; objective and candidate rewards unchanged",
            physical_age="Prescribed frame start plus the elapsed duration of this call, independent of runner execution order",
            transport="Real blocking refresh and worker RTT waits and half-RTT commit waits; actual network bytes zero",
            complete="Synchronous return plus objective, fresh-receiver and guarded certificate checks; exact complete+hold certificate coverage independently reconstructed",
            exchanges="Refresh and worker request/reply waves; single-way commit notices are separate and included in bytes/messages/time",
            prediction="Only configured floors and costs already observed by the same cache stream/call; quality references are never supplied to the algorithm",
            joint95="Every call: complete within D, actual-complete MU validity, at least95% fresh-reference gain over SU-only WDR"))
    write_json(out/"manifest.json",manifest)
    rows=[]
    with ExitStack() as stack:
        streams=[stack.enter_context(gzip.open(out/name,"wt",encoding="utf-8",newline="\n")) for name in raw_files]
        for index,(snapshot,condition) in enumerate(cases):
            stream=streams[index//4]
            candidates,model,config=load_snapshot(snapshot,condition)
            original_wdr=independent_objective(candidates,greedy_wdr(candidates,model).selected,model,config)
            seed=SEED+snapshot["trial"]*17+CONDITIONS.index(condition)*101
            providers={nu:channel_trajectory(snapshot,nu) for _,nu,_,_ in settings}
            ordered=list(settings)
            np.random.default_rng(seed+index*101).shuffle(ordered)
            for cohort,drift,budget,rtt in ordered:
                provider=providers[drift]
                for replay in range(replays):
                    caches={m:(MULeaseCache() if m.startswith("old_") else MUSlackCache()) for m in METHODS}
                    for frame in range(frames):
                        order=list(METHODS)
                        np.random.default_rng(seed+replay*1009+frame*7919+int(rtt)).shuffle(order)
                        reference=references[mu_reference_key(snapshot["snapshot_id"],condition,drift,budget,frame)]
                        for method in order:
                            record=measured_mu(snapshot,candidates,model,config,provider,caches[method],reference,
                                cohort,drift,frame,method,replay,budget,rtt,seed,original_wdr)
                            stream.write(canonical(record)+"\n")
                            rows.append(mu_row(record))
                    stream.flush()
            print(f"MU completed {index+1}/{len(cases)} case conditions ({len(rows)} calls)",flush=True)
    if source_hashes()!=hashes:
        raise RuntimeError("Source changed during MU timing")
    summaries=mu_summary(rows)
    write_csv(out/"runs.csv",rows)
    write_csv(out/"summary.csv",summaries)
    write_csv(out/"tolerance_summary.csv",tolerance_summary(summaries))
    plot_mu(out)
    names=("snapshots.json","references.jsonl.gz","runs.csv","summary.csv","tolerance_summary.csv",
        "joint_service.png","completion_tails.png","communication.png","drift_controls.png")+tuple(raw_files)
    manifest.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),calls=len(rows),case_conditions=len(cases),references=len(references),
        artifacts={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names})
    write_json(out/"manifest.json",manifest)
    verify_mu(out)


def verify_mu(out):
    manifest=check_manifest(out)
    original=ROOT/"reports/completion_mu/mu"
    if hashlib.sha256((out/"snapshots.json").read_bytes()).hexdigest()!=hashlib.sha256((original/"snapshots.json").read_bytes()).hexdigest():
        raise AssertionError("Frozen MU snapshots changed")
    if hashlib.sha256((out/"references.jsonl.gz").read_bytes()).hexdigest()!=manifest["source_references_sha256"] or hashlib.sha256((original/"references.jsonl.gz").read_bytes()).hexdigest()!=manifest["source_references_sha256"]:
        raise AssertionError("Frozen quality references changed")
    snapshots={s["snapshot_id"]:s for s in json.loads((out/"snapshots.json").read_text(encoding="utf-8"))}
    with gzip.open(out/"references.jsonl.gz","rt",encoding="utf-8") as stream:
        references={v["key"]:v["reference"] for v in map(json.loads,stream)}
    models,providers,ledgers,last_frame,slack_history={},{},{},{},{}
    rows=[]
    event_count=round_count=wire_count=refresh_count=receiver_count=0
    def problem(sid,condition):
        key=(sid,condition)
        if key not in models:
            candidates,model,config=load_snapshot(snapshots[sid],condition)
            selected,lower=su_reference(candidates,model,config)
            wdr=independent_objective(candidates,greedy_wdr(candidates,model).selected,model,config)
            models[key]=(candidates,model,config,selected,lower,wdr)
        return models[key]
    def trajectory(sid,nu):
        key=(sid,nu)
        if key not in providers:
            providers[key]=channel_trajectory(snapshots[sid],nu)
        return providers[key]
    def certificate(provider,group,sample,nu):
        vectors=provider(sample)[list(group)]
        gram=np.abs(vectors.conj()@vectors.T)
        np.fill_diagonal(gram,0.)
        coupling=float(gram.sum(axis=1).max())
        kappa=2*(len(group)-1)*nu
        admitted=coupling<=.5
        expiry=sample+max(0.,(.5-coupling)/kappa) if kappa else (None if admitted else sample)
        return dict(sampled_at_ms=sample,expires_at_ms=expiry,coupling=coupling,coupling_drift_per_ms=kappa,initially_admissible=admitted)
    def covered(cert,use_end):
        return bool(cert and cert["initially_admissible"] and use_end>=cert["sampled_at_ms"] and cert["coupling"]+cert["coupling_drift_per_ms"]*(use_end-cert["sampled_at_ms"])<=.5)
    def close(a,b):
        return (a is None and b is None) or (a is not None and b is not None and abs(a-b)<=1e-8)
    for ref in references.values():
        candidates,model,config,su,lower,_=problem(ref["snapshot_id"],ref["condition"])
        provider=trajectory(ref["snapshot_id"],ref["drift_per_ms"])
        end=ref["start_time_ms"]+ref["budget_ms"]+1.
        eligible=[i for i,c in enumerate(candidates) if not c.is_mu2 or covered(certificate(provider,tuple(sorted(c.users)),ref["start_time_ms"],ref["drift_per_ms"]),end)]
        if ref["allowed_indices"]!=eligible or ref["su_selected"]!=su or abs(ref["su_objective"]-lower)>1e-8 or any(i not in eligible for i in ref["selected"]):
            raise AssertionError("Fresh-at-frame reference eligibility mismatch")
        if abs(independent_objective(candidates,ref["selected"],model,config)-ref["objective"])>1e-8 or ref["objective"]<lower-1e-8:
            raise AssertionError("Fresh-at-frame reference objective mismatch")
    with raw_lines(out,manifest["raw_trace_files"]) as stream:
        for line in stream:
            record=json.loads(line)
            result=record["result"]
            sid,condition=record["snapshot_id"],record["condition"]
            candidates,model,config,su,lower,wdr=problem(sid,condition)
            provider=trajectory(sid,record["drift_per_ms"])
            reference=references[mu_reference_key(sid,condition,record["drift_per_ms"],record["budget_ms"],record["frame"])]
            if reference!=record["reference"] or abs(wdr-record["original_wdr_objective"])>1e-8:
                raise AssertionError("MU quality reference mismatch")
            key=tuple(record[k] for k in ("cohort","snapshot_id","condition","budget_ms","injected_rtt_ms","replay","method"))
            if record["frame"]!=last_frame.get(key,-1)+1:
                raise AssertionError("MU cache stream is not in frame order")
            last_frame[key]=record["frame"]
            ledger=ledgers.setdefault(key,{})
            expected_groups={tuple(sorted(c.users)) for c in candidates if c.is_mu2}
            due={g for g in expected_groups if record["policy"]=="refresh" or not covered(ledger.get(g),result["planned_use_end_ms"])}
            refreshed=set()
            for refresh in result["refresh_records"]:
                groups={tuple(g) for g in refresh["groups"]}
                if groups!=due or refresh["request_bytes"]!=16+8*len(groups) or refresh["response_bytes"]!=16+25*len(groups):
                    raise AssertionError("MU refresh group set or codec length mismatch")
                if not record["start_time_ms"]<=refresh["sampled_at_ms"]<=refresh["completed_at_ms"]<=record["start_time_ms"]+record["call_wall_ms"]+1e-6 or refresh["planned_rtt_ms"]!=record["injected_rtt_ms"]:
                    raise AssertionError("MU refresh timestamp or injected RTT mismatch")
                for group in groups:
                    ledger[group]=certificate(provider,group,refresh["sampled_at_ms"],record["drift_per_ms"])
                refreshed.update(groups)
                refresh_count+=1
            avail=result["availability_records"]
            if {tuple(a["users"]) for a in avail}!=expected_groups:
                raise AssertionError("MU group availability coverage mismatch")
            eligible_groups=set()
            for item in avail:
                group=tuple(item["users"])
                cert=ledger.get(group)
                expected_eligible=covered(cert,result["availability_use_end_ms"]) and (record["policy"]=="lease" or group in refreshed)
                if item["eligible"]!=expected_eligible or item["refreshed"]!=(group in refreshed):
                    raise AssertionError("MU eligibility or renewal provenance mismatch")
                for field in ("sampled_at_ms","expires_at_ms","coupling","coupling_drift_per_ms"):
                    if not close(item[field],cert[field] if cert else None):
                        raise AssertionError("MU cached certificate differs from independently derived trajectory")
                if item["initially_admissible"]!=(cert["initially_admissible"] if cert else False):
                    raise AssertionError("MU certificate admission mismatch")
                if expected_eligible:
                    eligible_groups.add(group)
            allowed=[i for i,c in enumerate(candidates) if not c.is_mu2 or tuple(sorted(c.users)) in eligible_groups]
            if allowed!=result["allowed_indices"] or result["refreshed_groups"]!=len(refreshed) or result["reused_groups"]!=len(eligible_groups-refreshed) or result["denied_groups"]!=len(expected_groups-eligible_groups):
                raise AssertionError("MU allowlist or group totals mismatch")
            if sorted(result["su_selected"])!=sorted(su) or abs(result["su_objective"]-lower)>1e-8:
                raise AssertionError("MU common SU baseline mismatch")
            selected=result["selected"]
            validate_selection(candidates,model,config,selected)
            value=independent_objective(candidates,selected,model,config)
            if selected!=record["selected"] or abs(value-record["objective"])>1e-8 or abs(value-result["objective"])>1e-8 or value<lower-1e-8:
                raise AssertionError("MU final objective or SU safeguard mismatch")
            subc,submodel=restrict_model(candidates,model,allowed)
            inner=result["solver_result"]
            if inner is not None:
                counts=verify_mu_inner(inner,subc,submodel,config,record["call_wall_ms"])
                verify_gate_trace(inner,subc,submodel,config)
                verify_slack_trace(record,slack_history.setdefault(key,{}),len(candidates),len(expected_groups),config,len(due))
                event_count+=counts[0];round_count+=counts[1];wire_count+=counts[2]
                mapped=[allowed[i] for i in inner["selected"]]
                if abs(independent_objective(candidates,mapped,model,config)-result["solver_objective"])>1e-8:
                    raise AssertionError("MU nested local-to-global mapping mismatch")
            for count,field in (("refresh_request_bytes","request_bytes"),("refresh_response_bytes","response_bytes")):
                if result[count]!=sum(r[field] for r in result["refresh_records"]):
                    raise AssertionError("MU refresh byte totals mismatch")
            if result["refresh_request_messages"]!=len(result["refresh_records"]) or result["refresh_response_messages"]!=len(result["refresh_records"]):
                raise AssertionError("MU refresh message totals mismatch")
            if abs(result["refresh_wait_ms"]-sum(r["measured_wait_ms"] for r in result["refresh_records"]))>1e-7 or result["communication_bytes"]!=result["refresh_request_bytes"]+result["refresh_response_bytes"]+(inner["communication_bytes"] if inner else 0) or result["actual_network_bytes"]!=0:
                raise AssertionError("MU total wait or communication mismatch")
            if result["runtime_ms"]>record["call_wall_ms"]+1e-6 or record["call_wall_ms"]>record["complete_wall_ms"] or result["actual_use_end_ms"]!=result["actual_use_time_ms"]+1.:
                raise AssertionError("MU synchronous completion timestamp mismatch")
            selected_groups={tuple(sorted(candidates[i].users)) for i in selected if candidates[i].is_mu2}
            if {tuple(r["users"]) for r in record["external_receiver_records"]}!=selected_groups:
                raise AssertionError("External receiver checks do not cover every selected MU group")
            if {tuple(r["users"]) for r in result["final_validity_records"]}!=selected_groups or any(not covered(ledger[g],result["final_certificate_check_end_ms"]) for g in selected_groups) or (selected_groups and result["actual_use_end_ms"]>result["final_certificate_check_end_ms"]):
                raise AssertionError("MU final certificate does not cover returned selection")
            for audit in result["receiver_records"]:
                group=tuple(audit["users"])
                vectors=provider(audit["sampled_at_ms"])[list(group)]
                gram=vectors.conj()@vectors.T
                off=np.abs(gram);np.fill_diagonal(off,0.)
                receiver=np.linalg.solve(gram,vectors.conj())
                expected=dict(coupling=float(off.sum(axis=1).max()),eigenvalue_min=float(np.linalg.eigvalsh(gram)[0]),
                    cancellation_residual=float(np.linalg.norm(receiver@vectors.T-np.eye(len(group)),"fro")),noise_amplification=float(np.linalg.norm(receiver,"fro")**2))
                if any(not close(audit[field],v) for field,v in expected.items()) or not covered(ledger[group],audit["sampled_at_ms"]+1.) or not audit["certificate_valid"]:
                    raise AssertionError("Fresh receiver audit mismatch")
                receiver_count+=1
            expected_end=record["start_time_ms"]+record["complete_wall_ms"]+1.
            if record["external_use_end_ms"]!=expected_end:
                raise AssertionError("External MU audit does not cover exact complete return plus hold")
            external=all(covered(ledger[g],expected_end) for g in selected_groups)
            if external!=record["external_complete_lease_valid"]:
                raise AssertionError("Actual-completion lease validity mismatch")
            margins=[.5-ledger[g]["coupling"]-ledger[g]["coupling_drift_per_ms"]*(expected_end-ledger[g]["sampled_at_ms"]) for g in selected_groups]
            if not close(record["minimum_complete_coupling_margin"],min(margins) if margins else None):
                raise AssertionError("Actual-completion coupling margin mismatch")
            guarded=all(covered(ledger[g],record["external_guard_window_end_ms"]) for g in selected_groups)
            if guarded!=record["external_guard_valid"]:
                raise AssertionError("Live conservative caller check mismatch")
            for audit in record["external_receiver_records"]:
                vectors=provider(record["external_channel_time_ms"])[audit["users"]]
                gram=vectors.conj()@vectors.T
                off=np.abs(gram);np.fill_diagonal(off,0.)
                receiver=np.linalg.solve(gram,vectors.conj())
                expected=dict(coupling=float(off.sum(axis=1).max()),eigenvalue_min=float(np.linalg.eigvalsh(gram)[0]),cancellation_residual=float(np.linalg.norm(receiver@vectors.T-np.eye(len(vectors)),"fro")))
                if any(not close(audit[field],v) for field,v in expected.items()):
                    raise AssertionError("External fresh receiver check mismatch")
                external=external and expected["coupling"]<=.5+1e-9 and expected["eigenvalue_min"]>=.5-1e-9 and expected["cancellation_residual"]<=1e-8
            if external!=record["external_mu_valid"] or record["selected_mu_actions"]!=sum(candidates[i].is_mu2 for i in selected) or record["allowed_mu_actions"]!=sum(candidates[i].is_mu2 for i in allowed):
                raise AssertionError("MU external validity or candidate count mismatch")
            rows.append(mu_row(record))
    summaries=mu_summary(rows)
    for name,expected in (("runs.csv",rows),("summary.csv",summaries),("tolerance_summary.csv",tolerance_summary(summaries))):
        if csv_text(expected)!=(out/name).read_text(encoding="utf-8"):
            raise AssertionError(f"MU table does not reconstruct: {name}")
    if len(rows)!=manifest["calls"] or len(references)!=manifest["references"]:
        raise AssertionError("MU record totals mismatch")
    receipt=dict(calls=len(rows),references=len(references),independent_objectives=len(rows),
        inner_events_checked=event_count,inner_rounds_reconstructed=round_count,inner_wire_records_reconstructed=wire_count,
        refresh_exchanges_reconstructed=refresh_count,fresh_receivers_recomputed=receiver_count,
        independent_cache_streams=len(ledgers),frozen_sources_and_inputs_match=True,
        actual_network_bytes=0,tables_reconstruct=True,
        actual_complete_window_checks=len(rows),uncovered_complete_windows=sum(not r["external_complete_lease_valid"] for r in rows),
        minimum_complete_coupling_margin=min((r["minimum_complete_coupling_margin"] for r in rows if r["minimum_complete_coupling_margin"] is not None),default=None))
    print(json.dumps(receipt,indent=2),flush=True)
    return receipt



def verify_gate_trace(result,candidates,model,config):
    if "value_gate" not in result:
        return
    records=result["gate_records"]
    if not result["value_gate"] and records:
        raise AssertionError("Disabled value gate produced decisions")
    if result["value_gate_checks"]!=len(records):
        raise AssertionError("Value-gate check count mismatch")
    history_stops=bound_stops=0
    initial=result["events"][0]["objective"]
    for item in records:
        before=[r for r in result["round_records"] if r["round_id"]<item["round_id"]]
        gains=[max(0.,r["after_objective"]-r["before_objective"]) for r in before][-2:]
        completed=sum(r["phase"]=="worker_reply" and r["round_id"]<item["round_id"] for r in result["transport_records"])
        predicted=max(gains[-1] if gains else 0.,result["history_decay"]*gains[-2] if len(gains)>1 else 0.)
        scale=max(abs(initial),1.)
        cost=result["rtt_bound_ms"]+result["commit_delay_ms"]
        threshold=result["min_relative_gain_per_ms"]*scale*cost
        protected=completed<result["min_exploration_rounds"]
        local=item["phase"]=="prepared_regions"
        bounds=item["current_region_upper_bounds"]
        opportunity=sum(bounds) if local else predicted
        expected=result["rtt_bound_ms"]==0 or protected or opportunity>=threshold
        if item["completed_waves"]!=completed or item["protected"]!=protected or len(item["recent_gains"])!=len(gains) or any(abs(a-b)>1e-8 for a,b in zip(item["recent_gains"],gains)):
            raise AssertionError("Gate exploration protection or historical gains do not reconstruct")
        for field,value in (("historical_prediction",predicted),("objective_scale",scale),("transport_cost_ms",cost),("threshold_gain",threshold),("opportunity_gain",opportunity)):
            if abs(item[field]-value)>1e-8:
                raise AssertionError("Gate threshold or opportunity arithmetic mismatch")
        if item["admitted"]!=expected or any(b<0 for b in bounds):
            raise AssertionError("Gate admission mismatch")
        if local and (len(bounds)!=len(item["prepared_roots"]) or len(bounds)!=len(item["prepared_sizes"]) or any(size>14 for size in item["prepared_sizes"])):
            raise AssertionError("Prepared-region gate coverage mismatch")
        if local:
            current=set(result["events"][0]["selected"])
            for prior in before:
                accepted=prior["accepted_proposals"]
                current=(current-{i for p in accepted for i in p["removed"]})|{i for p in accepted for i in p["added"]}
            if len(item["prepared_regions"])!=len(bounds):
                raise AssertionError("Missing prepared-region bound witnesses")
            for region,root,size,bound in zip(item["prepared_regions"],item["prepared_roots"],item["prepared_sizes"],bounds):
                if len(region)!=size or len(set(region))!=size or root not in region or any(i<0 or i>=len(candidates) for i in region):
                    raise AssertionError("Invalid prepared-region witness")
                outside=sorted(current-set(region))
                effective=[candidates[i].weight-float(model.soft_penalty[i,outside].sum()) for i in region]
                eligible=[j for j,i in enumerate(region) if effective[j]>0 and not model.adjacency[i,outside].any()]
                eligible.sort(key=lambda j:(-effective[j],j))
                cliques=[]
                maxima=[]
                for j in eligible:
                    for clique in cliques:
                        if all(model.adjacency[region[j],region[k]] for k in clique):
                            clique.append(j)
                            break
                    else:
                        cliques.append([j]);maxima.append(effective[j])
                old=independent_objective(candidates,sorted(current),model,config)-independent_objective(candidates,outside,model,config)
                tight=max(0.,sum(maxima)-old)
                if bound<tight-1e-8:
                    raise AssertionError("Recorded local upper bound is tighter than the valid independently reconstructed certificate")
        if not expected:
            if local:bound_stops+=1
            else:history_stops+=1
    if result["history_gate_stops"]!=history_stops or result["local_bound_gate_stops"]!=bound_stops:
        raise AssertionError("Gate stop totals mismatch")


def verify_slack_trace(record,history,n,groups,config,due_count):
    if record["method"] not in ("margin_only","margin_value_gate"):
        return
    result=record["result"]
    prior_tail=history.get("tail",0.)
    prior_cert=history.get("cert",0.)
    cold=max(1.,.25+.000005*n*n+.02*groups)
    predicted=max(cold,1.25*prior_tail)
    reused=result["reused_groups"]
    unit=.05+.0001*config.num_users*config.channel_dim
    def certification(count):
        return max(.25,unit*count,1.25*prior_cert*count) if count else 0.
    saved_cpu=max(0.,certification(groups)-certification(groups-reused))
    saved_rtt=record["injected_rtt_ms"] if reused and not due_count else 0.
    saved=saved_cpu+saved_rtt
    retained=.5*saved
    reserve=1.+predicted+retained
    inner=result["solver_result"]
    expected=dict(outer_tail_cold_estimate_ms=cold,outer_tail_history_ms=prior_tail,
        predicted_outer_tail_ms=predicted,saved_refresh_rtt_estimate_ms=saved_rtt,
        saved_certification_estimate_ms=saved_cpu,saved_refresh_estimate_ms=saved,
        retained_savings_ms=retained,total_external_reserve_ms=reserve,
        inner_budget_ms=inner["time_budget_ms"],effective_search_budget_ms=max(0.,inner["time_budget_ms"]-reserve),
        outer_tail_prediction_error_ms=result["actual_outer_tail_ms"]-predicted,
        remaining_caller_budget_ms=max(0.,record["budget_ms"]-result["runtime_ms"]),
        caller_reserve_shortfall_ms=max(0.,1.-(record["budget_ms"]-result["runtime_ms"])))
    if any(abs(result[k]-v)>1e-7 for k,v in expected.items()) or abs(inner["external_validation_reserve_ms"]-reserve)>1e-7:
        raise AssertionError("MU retained savings or shared external reserve fails independent reconstruction")
    if result["savings_reused_groups"]!=reused or result["retained_fraction"]!=.5 or not result["reserve_outer_tail"] or result["value_gate"]!=(record["method"]=="margin_value_gate"):
        raise AssertionError("MU experimental control mismatch")
    if result["reserve_exhausted"]!=(result["inner_budget_ms"]<=reserve) or result["margin_limited"]!=(reserve>1.):
        raise AssertionError("MU margin status mismatch")
    history["tail"]=max(prior_tail,result["actual_outer_tail_ms"])
    if result["refreshed_groups"]:
        history["cert"]=max(prior_cert,result["refresh_cpu_ms"]/result["refreshed_groups"])


def plot_mu(out):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows=list(csv.DictReader((out/"summary.csv").open(encoding="utf-8",newline="")))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    budgets=sorted({float(r["budget_ms"]) for r in rows if r["cohort"]=="slow"})
    for filename,field,label,title in (
        ("joint_service.png","joint_success_95_fraction","Timely + valid + 95% reference gain","Saved refresh time: completion margin and value-aware exchanges"),
        ("completion_tails.png","p95_complete_ms","95th percentile complete time (ms)","Complete-call tails include caller validation")):
        fig,axes=plt.subplots(1,len(budgets),figsize=(5*len(budgets),4.8),squeeze=False)
        for axis,budget in zip(axes[0],budgets):
            for method in METHODS:
                group=sorted((r for r in rows if r["cohort"]=="slow" and r["phase"]=="whole_stream" and r["method"]==method and float(r["budget_ms"])==budget),key=lambda r:float(r["injected_rtt_ms"]))
                axis.plot([float(r["injected_rtt_ms"]) for r in group],[float(r[field]) for r in group],marker="o",label=LABELS[method],color=COLORS[method])
            axis.axhline(.9 if field=="joint_success_95_fraction" else budget,color="gray",linestyle="--",linewidth=1)
            if field=="joint_success_95_fraction":axis.set_ylim(-.03,1.04)
            axis.set(xlabel="Injected refresh and worker RTT (ms)",ylabel=label,title=f"Deadline {budget:g} ms")
            axis.grid(alpha=.2)
        fig.legend(*axes[0][0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
        fig.suptitle(title);fig.tight_layout(rect=(0,.11,1,.92));fig.savefig(out/filename,dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for axis,field,title in zip(axes,("mean_total_exchange_waves","mean_total_logical_bytes","mean_gain_over_original_wdr_pct"),("Refresh + worker exchanges / call","Total encoded bytes / call","Gain over original WDR (%)")):
        for method in METHODS:
            group=sorted((r for r in rows if r["cohort"]=="slow" and r["phase"]=="whole_stream" and r["method"]==method and float(r["budget_ms"])==50.),key=lambda r:float(r["injected_rtt_ms"]))
            axis.plot([float(r["injected_rtt_ms"]) for r in group],[float(r[field]) for r in group],marker="o",color=COLORS[method],label=LABELS[method])
        axis.set(xlabel="Injected RTT (ms)",title=title);axis.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.suptitle("50 ms deadline: whole streams include cold initialization")
    fig.tight_layout(rect=(0,.11,1,.92));fig.savefig(out/"communication.png",dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(15,4.8))
    for axis,field,title in zip(axes,("joint_success_95_fraction","mean_total_exchange_waves","mean_gain_over_original_wdr_pct"),("Joint service fraction","Refresh + worker exchanges / call","Gain over original WDR (%)")):
        for method in METHODS:
            values=[]
            for cohort in ("static","slow","fast"):
                group=[r for r in rows if r["cohort"]==cohort and r["phase"]=="whole_stream" and r["method"]==method and float(r["budget_ms"])==50. and float(r["injected_rtt_ms"])==10.]
                values.append(float(group[0][field]) if group else float("nan"))
            axis.plot(range(3),values,marker="o",color=COLORS[method],label=LABELS[method])
        axis.set(xticks=range(3),xticklabels=["Static","Slow","Fast"],title=title);axis.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=4,frameon=False)
    fig.suptitle("Drift controls: D=50 ms, RTT=10 ms, all calls")
    fig.tight_layout(rect=(0,.11,1,.92));fig.savefig(out/"drift_controls.png",dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run-fixed","run-mu","verify","plot"))
    parser.add_argument("--out",type=Path,default=ROOT/"reports/mu_slack")
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--replays",type=int,default=3)
    parser.add_argument("--structured-trials",type=int,default=4)
    parser.add_argument("--larger-trials",type=int,default=2)
    parser.add_argument("--timed-trials",type=int,default=3)
    parser.add_argument("--frames",type=int,default=6)
    parser.add_argument("--budgets",type=float,nargs="+",default=[25.,50.,100.])
    parser.add_argument("--rtts",type=float,nargs="+",default=[0.,2.,5.,10.])
    args=parser.parse_args()
    if args.action=="run-fixed":run_fixed(args.out/"fixed",args.trials,args.replays,args.structured_trials,args.larger_trials)
    elif args.action=="run-mu":run_mu(args.out/"mu",args.replays,args.timed_trials,args.frames,tuple(args.budgets),tuple(args.rtts))
    elif args.action=="verify":
        if (args.out/"fixed/manifest.json").exists():verify_fixed(args.out/"fixed")
        if (args.out/"mu/manifest.json").exists():verify_mu(args.out/"mu")
    else:plot_mu(args.out/"mu")


if __name__=="__main__":
    main()
