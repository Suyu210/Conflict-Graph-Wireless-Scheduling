"""Measure lossless boundary coding and bandwidth-aware scheduling.

All methods use actual encode/decode and the same serialized shared-link model.
Frozen snapshots, physical channel trajectories and quality references are reused.
Equivalent-service frontiers require every paired objective to be no worse.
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
import math
import csv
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
from experiments.run_mu_slack_study import SOURCES as SLACK_SOURCES,mu_row as slack_mu_row,mu_summary as slack_mu_summary,verify_slack_trace as previous_verify_slack_trace

SEED=20261010
METHODS=("reference_raw_unaware","candidate_compact_aware")
ABLATIONS=("ablation_raw_aware","ablation_compact_unaware")
ALL_METHODS=METHODS+ABLATIONS
FIXED_METHODS=("fixed_reference","fixed_compact")
METHOD_CONFIG={"reference_raw_unaware":("reference",False),"candidate_compact_aware":("compact",True),
    "ablation_raw_aware":("reference",True),"ablation_compact_unaware":("compact",False)}
LABELS={"reference_raw_unaware":"Current policy + reference packets", "candidate_compact_aware":"Bandwidth budget + compact packets",
    "ablation_raw_aware":"Bandwidth budget + reference packets","ablation_compact_unaware":"Current policy + compact packets"}
COLORS=dict(zip(ALL_METHODS,("tab:gray","tab:green","tab:orange","tab:blue")))
SOURCES=SLACK_SOURCES+("rrmbg/boundary_wire.py","rrmbg/bandwidth_scheduler.py","rrmbg/mu_bandwidth_scheduler.py","experiments/run_bandwidth_study.py")
LINK_FIELDS=("link_serialization_ms","link_propagation_ms","link_actual_wait_ms","mu_wire_encode_ms","mu_wire_decode_ms")
INNER_LINK_FIELDS=("codec_encode_ms","codec_decode_ms","serialization_ms","propagation_ms","link_wait_ms","physical_packets","wire_context_ms")


def rate_label(value):
    return "inf" if math.isinf(float(value)) else format(float(value),"g")


def json_safe(value):
    value=plain(value)
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,list):return [json_safe(v) for v in value]
    if isinstance(value,float) and math.isinf(value):return "inf" if value>0 else "-inf"
    if isinstance(value,float) and math.isnan(value):raise ValueError("NaN is not research evidence")
    return value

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
    for field in (*INNER_LINK_FIELDS,"codec"):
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
        for field in ("proposals","scored_candidates","communication_bytes",*INNER_LINK_FIELDS):
            row["mean_"+field]=float(np.mean([r[field] for r in group]))
        output.append(row)
    return output


def run_fixed(out,trials=12,replays=3,structured_trials=4,larger_trials=2):
    from rrmbg.bandwidth_scheduler import bandwidth_boundary_schedule
    from rrmbg.boundary_wire import LinkTransport
    out.mkdir(parents=True,exist_ok=True)
    source=ROOT/"reports/completion_mu/snapshots.json"
    original=json.loads(source.read_text(encoding="utf-8"))
    snapshots=[s for s in original if (s["preset"] in PRESET_NAMES and s["trial"]<trials) or (s["preset"]=="blocks-8" and s["trial"]<structured_trials) or (s["preset"]=="blocks-16" and s["trial"]<larger_trials)]
    write_json(out/"snapshots.json",snapshots)
    hashes=source_hashes()
    manifest=dict(status="running",created_utc=datetime.now(timezone.utc).isoformat(),source_hashes=hashes,
        source_snapshots_sha256=text_hash(source),execution=environment(),seed=SEED,replays=replays,
        methods=FIXED_METHODS,settings=dict(max_rounds=4,max_regions_per_round=8,max_region_size=14,proposal_budget_per_round=40,value_gate=False,time_budget_ms=None,link_rate_mbps="inf",codec_controls=list(FIXED_METHODS)))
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
                        link=LinkTransport(rate_mbps=float("inf"),rtt_ms=0.)
                        result=bandwidth_boundary_schedule(candidates,model,config,**common_kwargs(seed),
                            value_gate=False,link=link,codec="reference" if method=="fixed_reference" else "compact",
                            bandwidth_admission=True)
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
                            call_wall_ms=call_ms,external_validation_ms=validation_ms,complete_wall_ms=complete_ms,result=json_safe(result))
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
            checked=verify_bandwidth_inner(result,candidates,model,config,record["call_wall_ms"],record["seed"])
            verify_gate_trace(result,candidates,model,config)
            counts=[a+b for a,b in zip(counts,checked)]
            equivalence=dict(selected=sorted(record["selected"]),objective=record["objective"])
            for field in ("proposals","scored_candidates","generated_proposals","transmitted_proposals","worker_exchange_waves"):
                equivalence[field]=result[field]
            pair_key=(*key,record["replay"])
            if pair_key in pairs and pairs[pair_key]!=equivalence:
                raise AssertionError("Lossless codec changed fixed selection or algorithmic work")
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
                frame,method,replay,budget,rtt,rate,seed,original_wdr):
    from rrmbg.mu_bandwidth_scheduler import mu_bandwidth_schedule
    policy="lease"
    physical_start=150.*frame
    codec,aware=METHOD_CONFIG[method]
    kwargs=dict(cache=cache,snapshot_key=snapshot["snapshot_id"]+"|"+config.condition,
        channels_at=provider,start_time_ms=physical_start,time_budget_ms=budget,
        drift_per_ms=drift,policy=policy,refresh_rtt_ms=rtt,hold_ms=1.,
        link_rate_mbps=float(rate),codec=codec,bandwidth_admission=aware,
        scheduler_kwargs=dict(**common_kwargs(seed),rtt_bound_ms=rtt))
    start=time.perf_counter()
    answer=mu_bandwidth_schedule(candidates,model,config,**kwargs,
        retained_fraction=.5,reserve_outer_tail=True,outer_tail_floor_ms=1.,
        caller_validation_reserve_ms=1.,value_gate=True)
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
        trial=snapshot["trial"],replay=replay,frame=frame,method=method,policy=policy,seed=seed,link_rate_mbps=rate_label(rate),codec=codec,bandwidth_admission=aware,
        budget_ms=budget,injected_rtt_ms=rtt,drift_per_ms=drift,start_time_ms=physical_start,
        result=json_safe(answer),reference=reference,objective=objective,selected=selected,
        original_wdr_objective=original_wdr,call_wall_ms=call_ms,external_validation_ms=validation_ms,
        complete_wall_ms=complete_ms,external_mu_valid=bool(receiver_valid and complete_valid),
        external_guard_valid=bool(guard_valid),external_guard_window_end_ms=checked_window_end,
        external_complete_lease_valid=bool(complete_valid),minimum_complete_coupling_margin=min(margins) if margins else None,
        external_channel_time_ms=channel_check_ms,external_use_end_ms=use_end,external_receiver_records=external_grams,
        selected_mu_actions=sum(candidates[i].is_mu2 for i in selected),
        allowed_mu_actions=sum(candidates[i].is_mu2 for i in answer.allowed_indices),
        total_mu_actions=sum(c.is_mu2 for c in candidates))


def mu_row(record):
    row=slack_mu_row(dict(record,method="margin_value_gate"))
    row.update(method=record["method"],link_rate_mbps=record["link_rate_mbps"],
        codec=record["codec"],bandwidth_admission=record["bandwidth_admission"],
        study_role="primary" if record["method"] in METHODS else "ablation")
    for name in LINK_FIELDS:row[name]=record["result"].get(name,0.)
    inner=record["result"]["solver_result"] or {}
    for name in INNER_LINK_FIELDS:row["inner_"+name]=inner.get(name,0.)
    row["total_physical_packets"]=sum(len(t["packet_lengths"]) for t in record["result"]["link_records"])
    row["total_codec_ms"]=row["mu_wire_encode_ms"]+row["mu_wire_decode_ms"]+row["inner_codec_encode_ms"]+row["inner_codec_decode_ms"]
    return row


def mu_summary(rows):
    output=[]
    for rate in sorted({r["link_rate_mbps"] for r in rows},key=float):
        local=[r for r in rows if r["link_rate_mbps"]==rate]
        for item in slack_mu_summary(local):
            item["link_rate_mbps"]=rate
            item["study_role"]="primary" if item["method"] in METHODS else "ablation"
            group=[r for r in local if all(r[k]==item[k] for k in ("cohort","method","budget_ms","injected_rtt_ms","drift_per_ms"))
                and (item["phase"]=="whole_stream" or (r["frame"]==0)==(item["phase"]=="cold"))]
            for field in (*LINK_FIELDS,*("inner_"+k for k in INNER_LINK_FIELDS),"total_codec_ms","total_physical_packets"):
                item["mean_"+field]=float(np.mean([r[field] for r in group]))
            output.append(item)
    return output


def tolerance_summary(summaries):
    output=[]
    for method in ALL_METHODS:
        keys=sorted({(r["cohort"],r["budget_ms"],r["link_rate_mbps"]) for r in summaries if r["method"]==method},key=lambda x:(x[0],x[1],float(x[2])))
        for cohort,budget,rate in keys:
            group=[r for r in summaries if r["cohort"]==cohort and r["phase"]=="whole_stream" and r["method"]==method and r["budget_ms"]==budget and r["link_rate_mbps"]==rate]
            good=[r["injected_rtt_ms"] for r in group if r["joint_success_95_fraction"]>=.9]
            output.append(dict(method=method,cohort=cohort,budget_ms=budget,link_rate_mbps=rate,
                required_quality_fraction=.95,required_joint_success_fraction=.9,
                tested_rtts_ms=sorted(r["injected_rtt_ms"] for r in group),qualifying_rtts_ms=sorted(good),
                largest_tested_qualifying_rtt_ms=max(good) if good else None,monotonicity_assumed=False))
    return output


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
            key=tuple(record[k] for k in ("cohort","snapshot_id","condition","budget_ms","injected_rtt_ms","link_rate_mbps","replay","method"))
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
                counts=verify_bandwidth_inner(inner,subc,submodel,config,record["call_wall_ms"],record["seed"])
                verify_gate_trace(inner,subc,submodel,config)
                previous_verify_slack_trace(dict(record,method="margin_value_gate"),slack_history.setdefault(key,{}),len(candidates),len(expected_groups),config,len(due))
                event_count+=counts[0];round_count+=counts[1];wire_count+=counts[2]
                mapped=[allowed[i] for i in inner["selected"]]
                if abs(independent_objective(candidates,mapped,model,config)-result["solver_objective"])>1e-8:
                    raise AssertionError("MU nested local-to-global mapping mismatch")
            verify_mu_link(record,ledger)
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
    comparisons,frontiers=service_frontiers(rows)
    verify_frontier_arithmetic(comparisons,rows)
    for name,expected in (("runs.csv",rows),("summary.csv",summaries),("tolerance_summary.csv",tolerance_summary(summaries)),("frontier_comparisons.csv",comparisons),("service_frontier.csv",frontiers)):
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



def study_settings(budgets,rtts,rates):
    settings=[dict(cohort="slow",drift_per_ms=.0002,budget_ms=d,injected_rtt_ms=r,
        link_rate_mbps=rate_label(b),methods=list(METHODS)) for d in budgets for r in rtts for b in rates]
    settings += [dict(cohort=name,drift_per_ms=nu,budget_ms=50.,injected_rtt_ms=r,
        link_rate_mbps=rate_label(b),methods=list(METHODS))
        for name,nu in (("static",0.),("fast",.002)) for r in (0.,10.) for b in rates]
    for setting in settings:
        if setting["cohort"]=="slow" and setting["budget_ms"] in (50.,100.) and setting["injected_rtt_ms"]==5. and float(setting["link_rate_mbps"]) in (5.,20.):
            setting["methods"]+=list(ABLATIONS)
    return settings


def run_mu(out,replays=3,timed_trials=3,frames=6,budgets=(25.,50.,100.),
           rtts=(0.,2.,5.,10.),rates=(2.,5.,20.,float("inf"))):
    from rrmbg.mu_bandwidth_scheduler import MUBandwidthCache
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
    raw_files=[f"runs_{i+1:03d}.jsonl.gz" for i in range(len(cases))]
    settings=study_settings(budgets,rtts,rates)
    expected_calls=len(cases)*replays*frames*sum(len(s["methods"]) for s in settings)
    manifest=dict(status="running",created_utc=datetime.now(timezone.utc).isoformat(),seed=SEED,
        source_hashes=hashes,source_snapshots_sha256=text_hash(source),
        source_references_sha256=hashlib.sha256(source_refs.read_bytes()).hexdigest(),
        replays=replays,frames_per_stream=frames,frame_interval_ms=150.,hold_ms=1.,
        timed_trials=timed_trials,methods=ALL_METHODS,raw_trace_files=raw_files,case_conditions_per_shard=1,
        settings=settings,expected_calls=expected_calls,execution=environment(),
        preregistered_full_study=dict(fixed=972,slow_primary=20736,drift_controls=6912,ablations=1728,total=30348),
        controls=dict(max_rounds=4,max_regions_per_round=8,max_region_size=14,num_proposals=8,
            proposal_budget_per_round=40,retained_fraction=.5,outer_tail_floor_ms=1.,caller_validation_reserve_ms=1.,
            protected_completed_worker_waves=2,min_relative_gain_per_ms=.0001,history_decay=.5,
            codec_and_admission={m:dict(zip(("codec","bandwidth_admission"),METHOD_CONFIG[m])) for m in ALL_METHODS}),
        accounting=dict(cold_and_warm="Independent six-frame cache stream per method, case, D, RTT, bandwidth and replay; cold frames are included",
            input_contract="Exact preserved54 snapshots and360 nominal fresh-at-frame references; unchanged original objectives and candidate rewards",
            link="One serialized aggregate bottleneck shared by refresh, request, reply and all unicast commit payloads; no parallel link overlap",
            transport="Every direction actually waits half an RTT plus8*encoded_bytes/rate; a worker request/reply pair contains exactly one RTT",
            sampling="MU sampling occurs only after the refresh request reaches the provider for every method",
            codec="Actual encoded packets are decoded and used by workers and the coordinator; encode/decode CPU belongs to total call time",
            actual_network_bytes=0,gpu_execution=False,
            complete="Synchronous API return plus independent objective, fresh-receiver and certificate checks; exact actual complete+hold checked independently",
            serialized_output="JSON compression and disk writes occur after the measured call; result packaging and live decode remain inside",
            reserves="MU saved-time estimate retains prior CPU+RTT definition; bandwidth admission uses information available before dispatch, not offline reference quality",
            joint95="Timely complete return, valid actual use window, and at least95% fresh-reference improvement over SU WDR",
            equivalent_service="All paired objectives no worse, timely fraction no worse, and every named completion statistic no worse; all_four is primary",
            interconnect_dominance="Candidate RTT at least anchor RTT and candidate bandwidth at most anchor bandwidth, with one strict; no interpolation or monotonicity assumption"))
    write_json(out/"manifest.json",manifest)
    rows=[]
    for index,(snapshot,condition) in enumerate(cases):
        with gzip.open(out/raw_files[index],"wt",encoding="utf-8",newline="\n") as stream:
            candidates,model,config=load_snapshot(snapshot,condition)
            original_wdr=independent_objective(candidates,greedy_wdr(candidates,model).selected,model,config)
            seed=SEED+snapshot["trial"]*17+CONDITIONS.index(condition)*101
            providers={s["drift_per_ms"]:channel_trajectory(snapshot,s["drift_per_ms"]) for s in settings}
            ordered=list(settings)
            np.random.default_rng(seed+index*101).shuffle(ordered)
            for setting in ordered:
                cohort,drift,budget,rtt,rate=(setting[k] for k in ("cohort","drift_per_ms","budget_ms","injected_rtt_ms","link_rate_mbps"))
                provider=providers[drift]
                for replay in range(replays):
                    caches={m:MUBandwidthCache() for m in setting["methods"]}
                    for frame in range(frames):
                        order=list(setting["methods"])
                        np.random.default_rng(seed+replay*1009+frame*7919+int(rtt)+int(0 if rate=="inf" else float(rate)*11)).shuffle(order)
                        reference=references[mu_reference_key(snapshot["snapshot_id"],condition,drift,budget,frame)]
                        for method in order:
                            record=measured_mu(snapshot,candidates,model,config,provider,caches[method],reference,
                                cohort,drift,frame,method,replay,budget,rtt,rate,seed,original_wdr)
                            stream.write(canonical(record)+"\n")
                            rows.append(mu_row(record))
                    stream.flush()
        if (out/raw_files[index]).stat().st_size>=100*1024**2:
            raise RuntimeError("The completed raw shard exceeds the predeclared100MiB limit")
        print(f"Bandwidth completed {index+1}/{len(cases)} case conditions ({len(rows)}/{expected_calls} calls)",flush=True)
    if source_hashes()!=hashes or len(rows)!=expected_calls:
        raise RuntimeError("Changed source or incomplete measured grid")
    summaries=mu_summary(rows)
    write_csv(out/"runs.csv",rows)
    write_csv(out/"summary.csv",summaries)
    write_csv(out/"tolerance_summary.csv",tolerance_summary(summaries))
    comparisons,frontiers=service_frontiers(rows)
    write_csv(out/"frontier_comparisons.csv",comparisons)
    write_csv(out/"service_frontier.csv",frontiers)
    plot_mu(out)
    names=("snapshots.json","references.jsonl.gz","runs.csv","summary.csv","tolerance_summary.csv",
        "frontier_comparisons.csv","service_frontier.csv","service_frontier.png","serialization_cost.png")+tuple(raw_files)
    manifest.update(status="complete",completed_utc=datetime.now(timezone.utc).isoformat(),
        calls=len(rows),case_conditions=len(cases),references=len(references),
        artifacts={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in names})
    write_json(out/"manifest.json",manifest)
    verify_mu(out)


def service_frontiers(rows):
    groups=defaultdict(dict)
    for row in rows:
        cell=(row["cohort"],row["budget_ms"],row["injected_rtt_ms"],row["link_rate_mbps"],row["method"])
        pair=(row["snapshot_id"],row["condition"],row["replay"],row["frame"])
        if pair in groups[cell]:raise AssertionError("Duplicate call in service grid")
        groups[cell][pair]=row
    def stats(group):
        v=np.asarray([r["complete_wall_ms"] for _,r in sorted(group.items())])
        return dict(mean=float(v.mean()),median=float(np.median(v)),p95=float(np.percentile(v,95)),p99=float(np.percentile(v,99)))
    comparisons,frontiers=[],[]
    anchor_keys=sorted((k for k in groups if k[-1]==METHODS[0]),key=lambda x:(x[0],x[1],x[2],float(x[3])))
    for cohort,deadline,anchor_rtt,anchor_rate,_ in anchor_keys:
        anchor=groups[(cohort,deadline,anchor_rtt,anchor_rate,METHODS[0])]
        astats=stats(anchor)
        ahits=sum(r["timely_return"] for r in anchor.values())
        anchor_gain=float(np.mean([r["gain_over_original_wdr_pct"] for r in anchor.values()]))
        positive_gain_calls=sum(r["gain_over_original_wdr_pct"]>1e-8 for r in anchor.values())
        for method in ALL_METHODS:
            keys=sorted((k for k in groups if k[0]==cohort and k[1]==deadline and k[-1]==method),key=lambda k:(float(k[3]),k[2]))
            local=[]
            for key in keys:
                candidate=groups[key]
                if candidate.keys()!=anchor.keys():raise AssertionError("Equivalent-service pairing changed")
                cstats=stats(candidate)
                changes=[candidate[k]["objective"]-anchor[k]["objective"] for k in anchor]
                chits=sum(r["timely_return"] for r in candidate.values())
                quality=all(v>=-1e-8 for v in changes)
                timely=chits>=ahits
                costs={name:cstats[name]<=astats[name] for name in astats}
                dominance=key[2]>=anchor_rtt and float(key[3])<=float(anchor_rate) and (key[2]>anchor_rtt or float(key[3])<float(anchor_rate))
                common=dict(cohort=cohort,budget_ms=deadline,anchor_rtt_ms=anchor_rtt,anchor_rate_mbps=anchor_rate,
                    method=method,candidate_rtt_ms=key[2],candidate_rate_mbps=key[3],paired_calls=len(anchor),
                    worse_quality_pairs=sum(v < -1e-8 for v in changes),minimum_objective_delta=min(changes),
                    anchor_mean_gain_over_original_wdr_pct=anchor_gain,anchor_positive_gain_calls=positive_gain_calls,
                    anchor_has_positive_mean_gain=anchor_gain>1e-8,
                    all_quality_no_worse=quality,anchor_timely_hits=ahits,candidate_timely_hits=chits,
                    timely_no_worse=timely,anchor_timely_candidate_late_pairs=sum(anchor[k]["timely_return"] and not candidate[k]["timely_return"] for k in anchor),
                    anchor_late_candidate_timely_pairs=sum(not anchor[k]["timely_return"] and candidate[k]["timely_return"] for k in anchor),
                    interconnect_dominates_anchor=dominance)
                for name in astats:
                    common["anchor_"+name+"_complete_ms"]=astats[name]
                    common["candidate_"+name+"_complete_ms"]=cstats[name]
                    common[name+"_no_worse"]=costs[name]
                for profile in ("mean","median","p95","p99","all_four"):
                    required=tuple(astats) if profile=="all_four" else (profile,)
                    failures=(["paired_quality"] if not quality else [])+(["timely_fraction"] if not timely else [])
                    failures += ["complete_"+k for k in required if not costs[k]]
                    row=dict(common,profile=profile,passes=not failures,failed_conditions=";".join(failures))
                    comparisons.append(row);local.append(row)
            for profile in ("mean","median","p95","p99","all_four"):
                good=[r for r in local if r["profile"]==profile and r["passes"]]
                if not keys:continue
                pareto=[r for r in good if not any(t["candidate_rtt_ms"]>=r["candidate_rtt_ms"] and float(t["candidate_rate_mbps"])<=float(r["candidate_rate_mbps"])
                    and (t["candidate_rtt_ms"]>r["candidate_rtt_ms"] or float(t["candidate_rate_mbps"])<float(r["candidate_rate_mbps"])) for t in good)]
                frontiers.append(dict(cohort=cohort,budget_ms=deadline,anchor_rtt_ms=anchor_rtt,anchor_rate_mbps=anchor_rate,
                    method=method,profile=profile,paired_calls=len(anchor),
                    anchor_mean_gain_over_original_wdr_pct=anchor_gain,anchor_positive_gain_calls=positive_gain_calls,anchor_has_positive_mean_gain=anchor_gain>1e-8,
                    tested_points=[[k[2],k[3]] for k in keys],qualifying_points=[[r["candidate_rtt_ms"],r["candidate_rate_mbps"]] for r in good],
                    nondominated_points=[[r["candidate_rtt_ms"],r["candidate_rate_mbps"]] for r in pareto],
                    dominating_anchor_points=[[r["candidate_rtt_ms"],r["candidate_rate_mbps"]] for r in good if r["interconnect_dominates_anchor"]],
                    any_interconnect_relaxation=any(r["interconnect_dominates_anchor"] for r in good),interpolation_used=False))
    return comparisons,frontiers


def plot_mu(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    comparisons=list(csv.DictReader((out/"frontier_comparisons.csv").open(encoding="utf-8")))
    candidates=[r for r in comparisons if r["cohort"]=="slow" and r["profile"]=="all_four"]
    deadline=max(float(r["budget_ms"]) for r in candidates)
    anchors=sorted({(float(r["anchor_rtt_ms"]),r["anchor_rate_mbps"]) for r in candidates if float(r["budget_ms"])==deadline},key=lambda x:(abs(x[0]-2),abs(float(x[1])-20)))
    ar,ab=anchors[0]
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for axis,method in zip(axes,METHODS):
        group=[r for r in candidates if float(r["budget_ms"])==deadline and float(r["anchor_rtt_ms"])==ar and r["anchor_rate_mbps"]==ab and r["method"]==method]
        rates=sorted({r["candidate_rate_mbps"] for r in group},key=float)
        for r in group:
            passed=r["passes"]=="True"
            axis.scatter(rates.index(r["candidate_rate_mbps"]),float(r["candidate_rtt_ms"]),marker="o" if passed else "x",s=70,c="tab:green" if passed else "tab:gray")
        axis.set(xticks=range(len(rates)),xticklabels=["Unlimited" if r=="inf" else r for r in rates],xlabel="Shared link rate (Mbit/s)",ylabel="Injected RTT (ms)",title=LABELS[method])
        axis.grid(alpha=.2)
    fig.suptitle(f"Equivalent service: D={deadline:g} ms, reference anchor RTT={ar:g} ms / B={ab} Mbit/s\nGreen: all paired quality, timely fraction, mean, median, P95 and P99 pass")
    fig.tight_layout(rect=(0,0,1,.87));fig.savefig(out/"service_frontier.png",dpi=180);plt.close(fig)
    rows=list(csv.DictReader((out/"summary.csv").open(encoding="utf-8")))
    chosen=[r for r in rows if r["cohort"]=="slow" and r["phase"]=="whole_stream" and float(r["budget_ms"])==deadline]
    rtt=min({float(r["injected_rtt_ms"]) for r in chosen},key=lambda r:abs(r-5))
    rates=sorted({r["link_rate_mbps"] for r in chosen},key=float)
    fig,axes=plt.subplots(1,3,figsize=(14,4.7))
    for method in ALL_METHODS:
        group=sorted((r for r in chosen if float(r["injected_rtt_ms"])==rtt and r["method"]==method),key=lambda r:float(r["link_rate_mbps"]))
        for axis,key,title in zip(axes,("mean_total_logical_bytes","mean_total_codec_ms","p95_complete_ms"),("Encoded bytes per call","Encode + decode CPU (ms)","Complete-time P95 (ms)")):
            axis.plot([rates.index(r["link_rate_mbps"]) for r in group],[float(r[key]) for r in group],marker="o",label=LABELS[method],color=COLORS[method])
            axis.set(title=title,xticks=range(len(rates)),xticklabels=["Unlimited" if b=="inf" else b for b in rates],xlabel="Shared link rate (Mbit/s)");axis.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.suptitle(f"D={deadline:g} ms / RTT={rtt:g} ms: actual encoding, transfer waits and caller validation")
    fig.tight_layout(rect=(0,.15,1,.92));fig.savefig(out/"serialization_cost.png",dpi=180);plt.close(fig)


def verify_bandwidth_inner(result,candidates,model,config,call_wall,expected_seed):
    events=result["events"]
    previous=-float("inf")
    previous_time=-1.
    for event in events:
        value=independent_objective(candidates,event["selected"],model,config)
        if abs(value-event["objective"])>1e-8 or value<previous-1e-8 or event["elapsed_ms"]<previous_time or event["elapsed_ms"]>call_wall+1e-6:
            raise AssertionError("MU inner event fails independent monotonicity or timing verification")
        previous,previous_time=value,event["elapsed_ms"]
    current=set(events[0]["selected"])
    round_starts={}
    for entry in result["round_records"]:
        round_starts[entry["round_id"]]=sorted(current)
        before=independent_objective(candidates,sorted(current),model,config)
        if abs(before-entry["before_objective"])>1e-8:
            raise AssertionError("MU inner round start mismatch")
        accepted=entry["accepted_proposals"]
        predicted=sum(p["gain"] for p in accepted)
        for proposal in accepted:
            proposed=(current-set(proposal["removed"]))|set(proposal["added"])
            gain=independent_objective(candidates,sorted(proposed),model,config)-before
            if gain<=0 or abs(gain-proposal["gain"])>1e-8:
                raise AssertionError("MU inner proposal gain mismatch")
        current=(current-{i for p in accepted for i in p["removed"]})|{i for p in accepted for i in p["added"]}
        after=independent_objective(candidates,sorted(current),model,config)
        if abs(predicted-entry["predicted_gain"])>1e-8 or abs(after-entry["after_objective"])>1e-8 or abs(after-before-predicted)>1e-8:
            raise AssertionError("MU inner batch gains are not additive")
    if sorted(current)!=sorted(result["selected"]) or abs(independent_objective(candidates,result["selected"],model,config)-result["objective"])>1e-8:
        raise AssertionError("MU inner final selection mismatch")
    from rrmbg.boundary_wire import BoundaryWireContext,decode_request_wave,decode_response_wave,decode_commit_packet
    wire=result["proposal_transmission_records"]
    for item in wire:
        ordered=sorted((p for p in item["generated"] if p["gain"]>1e-10),key=lambda p:(-p["gain"],p["region_id"],p["proposal_id"]))
        expected,seen=[],set()
        for proposal in ordered:
            support=(tuple(proposal["removed"]),tuple(proposal["added"]))
            if support not in seen:expected.append(proposal);seen.add(support)
        if expected!=item["transmitted"]:raise AssertionError("Portfolio compaction changed its canonical witnesses")
        current=set(round_starts[item["round_id"]])
        before=independent_objective(candidates,sorted(current),model,config)
        for proposal in item["generated"]:
            proposed=sorted((current-set(proposal["removed"]))|set(proposal["added"]))
            if model.adjacency[np.ix_(proposed,proposed)].any():raise AssertionError("Generated proposal is hard-infeasible")
            gain=independent_objective(candidates,proposed,model,config)-before
            if abs(gain-proposal["gain"])>1e-8:raise AssertionError("Generated proposal gain does not match original objective")
    for name in ("request_bytes","response_bytes"):
        if sum(i[name] for i in wire)!=result[name]:raise AssertionError("Region envelope byte allocation mismatch")
    if sum(len(i["generated"]) for i in wire)!=result["generated_proposals"] or sum(len(i["transmitted"]) for i in wire)!=result["transmitted_proposals"]:
        raise AssertionError("Generated or transmitted proposal total mismatch")
    quotas=defaultdict(int)
    for item in result["quota_records"]:
        quotas[item["round_id"]]+=item["quota"]
        if item["generated"]>item["quota"] or item["transmitted"]>item["generated"]:raise AssertionError("Worker exceeded preassigned quota")
    if any(v>40 for v in quotas.values()) or result["rounds"]>4 or result["regions_attempted"]>32 or result["proposals"]>160 or result["packing_pair_checks"]>4096*result["rounds"]:
        raise AssertionError("Fixed complexity caps exceeded")
    if result["communication_bytes"]!=sum(result[k] for k in ("request_bytes","response_bytes","commit_bytes")) or result["actual_network_bytes"]!=0:
        raise AssertionError("Total packet byte accounting mismatch")
    links=result["link_records"]
    packet_records=result["wire_records"]
    if len(links)!=len(packet_records):raise AssertionError("Missing actual packet witnesses")
    verify_link_records(links,call_wall,result["rtt_bound_ms"])
    for field,entry in (("serialization_ms","serialization_ms"),("propagation_ms","propagation_ms"),("link_wait_ms","actual_wait_ms")):
        if abs(result[field]-sum(t[entry] for t in links))>1e-7:raise AssertionError("Inner link duration totals mismatch")
    if result["physical_packets"]!=sum(len(t["packet_lengths"]) for t in links) or result["communication_bytes"]!=sum(t["payload_bytes"] for t in links):
        raise AssertionError("Actual physical packet totals mismatch")
    if sum(t["phase"]=="worker_request" for t in links)!=result["worker_exchange_waves"] or sum(t["phase"]=="worker_reply" for t in links)!=result["worker_exchange_waves"]:
        raise AssertionError("A worker exchange must have one request and one reply phase")
    context=BoundaryWireContext(candidates,model,config)
    requests={}
    transmissions={(t["round_id"],t["region_id"]):t for t in wire}
    attempts={t["round_id"]:t for t in result["commit_attempt_records"]}
    for item,transfer in zip(packet_records,links):
        packets=[bytes.fromhex(v) for v in item["packet_hex"]]
        check_packet_witness(packets,transfer)
        rid=item["round_id"]
        if item["phase"]!=transfer["phase"] or rid!=transfer["round_id"] or item["codec"]!=result["codec"]:
            raise AssertionError("Wire phase provenance mismatch")
        if item["phase"]=="worker_request":
            decoded=decode_request_wave(context,packets);requests[rid]=decoded
            current=set(round_starts[rid])
            for request in decoded:
                prepared=request.prepared;p=prepared.problem;region=list(p.region)
                outside=sorted(current-set(region));warm=sorted(current&set(region))
                effective=np.asarray([candidates[i].weight-float(model.soft_penalty[i,outside].sum()) for i in region])
                blocked=model.adjacency[np.ix_(region,outside)].any(axis=1)
                touched=list(prepared.touched_resources)
                incidence=np.zeros((len(region),len(touched)),dtype=int)
                outside_load=np.zeros(len(touched),dtype=int)
                for j,i in enumerate(region):
                    if candidates[i].is_pusch:
                        incidence[j]=[int(candidates[i].start_prb<=r<candidates[i].end_prb) for r in touched]
                for i in outside:
                    if candidates[i].is_pusch:outside_load += np.asarray([int(candidates[i].start_prb<=r<candidates[i].end_prb) for r in touched],dtype=int)
                old=independent_objective(candidates,sorted(current),model,config)-independent_objective(candidates,outside,model,config)
                if list(p.warm_start)!=warm or not np.allclose(p.effective_weights,effective,rtol=0,atol=1e-12) or not np.array_equal(p.blocked,blocked) or not np.array_equal(p.incidence,incidence) or not np.array_equal(p.outside_load,outside_load) or abs(prepared.old_value-old)>1e-8:
                    raise AssertionError("Decoded boundary differs from original snapshot and incumbent")
                quota=next(q for q in result["quota_records"] if q["round_id"]==rid and q["region_id"]==request.region_id)
                if request.quota!=quota["quota"] or request.seed!=expected_seed or request.round_id!=rid:
                    raise AssertionError("Decoded execution controls mismatch")
        elif item["phase"]=="worker_reply":
            decoded=decode_response_wave(context,requests[rid],packets)
            for region_id,proposals in enumerate(decoded):
                expected=transmissions[(rid,region_id)]["transmitted"]
                actual=[dict(region_id=p.region_id,proposal_id=p.proposal_id,removed=list(p.removed),added=list(p.added),gain=p.gain) for p in proposals]
                if actual!=expected:raise AssertionError("Decoded response differs from the recorded proposals actually considered")
        elif item["phase"]=="commit_notice":
            attempt=attempts[rid]
            if len(packets)!=attempt["recipients"] or any(len(p)!=attempt["packet_bytes"] for p in packets):raise AssertionError("Commit unicast multiplicity mismatch")
            for packet in packets:
                decoded=decode_commit_packet(context,packet)
                if list(decoded.removed)!=attempt["removed"] or list(decoded.added)!=attempt["added"] or decoded.round_id!=rid:
                    raise AssertionError("Decoded commit changes the accepted update")
        else:raise AssertionError("Unexpected inner link phase")
    if sum(t["recipients"]*t["packet_bytes"] for t in attempts.values())!=result["commit_bytes"] or sum(t["recipients"]>0 for t in attempts.values())!=result["commit_notices"]:
        raise AssertionError("Commit attempt totals mismatch")
    for attempt in attempts.values():
        current=set(round_starts[attempt["round_id"]]);before=independent_objective(candidates,sorted(current),model,config)
        after=independent_objective(candidates,sorted((current-set(attempt["removed"]))|set(attempt["added"])),model,config)
        if abs(before-attempt["objective_before"])>1e-8 or abs(after-attempt["objective_after"])>1e-8 or abs(after-before-attempt["conditional_gain"])>1e-8:raise AssertionError("Commit objective is not original objective")
        if attempt["accepted"] and (attempt["commit_complete_ms"] is None or (result["time_budget_ms"] is not None and attempt["commit_complete_ms"]>result["time_budget_ms"])):
            raise AssertionError("A late commit changed the selected solution")
    rate=float("inf") if result["rate_mbps"] is None else result["rate_mbps"]
    for item in result["wire_budget_records"]:
        for source,target in (("request_bytes","request_serialization_ms"),("reply_bytes_bound","reply_serialization_ms"),("commit_bytes_bound","commit_serialization_ms")):
            if abs(item[source]*.008/rate-item[target])>1e-8:raise AssertionError("Bandwidth reserve fails byte-rate identity")
        if item["phase"]=="dispatch" and item["admitted"]:
            actual_reply=next(t["payload_bytes"] for t in links if t["round_id"]==item["round_id"] and t["phase"]=="worker_reply")
            if actual_reply>item["reply_bytes_bound"]:raise AssertionError("Reply violated pre-dispatch upper bound")
    for item in result["phase_budget_records"]:
        if item["admitted"]!=(item["remaining_ms"]>=item["stage_estimate_ms"]+item["tail_reserve_ms"]) or item["observed_ms"]<0:raise AssertionError("Stage admission arithmetic mismatch")
    if result["runtime_ms"]>call_wall+1e-6:raise AssertionError("Result packaging exceeds measured call")
    return len(events),len(result["round_records"]),len(wire)


def check_packet_witness(packets,transfer):
    if [len(p) for p in packets]!=transfer["packet_lengths"] or [hashlib.sha256(p).hexdigest() for p in packets]!=transfer["packet_hashes"]:
        raise AssertionError("Packet witness does not match transmitted lengths and hashes")


def verify_link_records(records,call_wall,rtt):
    previous=-1.
    for item in records:
        rate=float("inf") if item["rate_mbps"] is None else float(item["rate_mbps"])
        serial=sum(item["packet_lengths"])*.008/rate
        if item["payload_bytes"]!=sum(item["packet_lengths"]) or abs(serial-item["serialization_ms"])>1e-9 or item["propagation_ms"]!=rtt/2:
            raise AssertionError("Shared link double-counts or omits payload/propagation cost")
        if abs(item["planned_wait_ms"]-serial-rtt/2)>1e-9 or abs(item["actual_wait_ms"]-(item["completed_ms"]-item["started_ms"]))>1e-7:
            raise AssertionError("Actual link wait duration identity fails")
        if item["started_ms"]<previous-1e-7 or item["completed_ms"]>call_wall+1e-6 or item["actual_wait_ms"]<0:
            raise AssertionError("Shared bottleneck phases overlap or extend outside call")
        if item["actual_wait_ms"]+1e-5<item["planned_wait_ms"]:
            raise AssertionError("Requested serialization/propagation wait was not actually paid")
        previous=item["completed_ms"]


def verify_mu_link(record,ledger):
    import struct
    result=record["result"];links=result["link_records"]
    verify_link_records(links,record["call_wall_ms"],record["injected_rtt_ms"])
    for field,key in (("link_serialization_ms","serialization_ms"),("link_propagation_ms","propagation_ms"),("link_actual_wait_ms","actual_wait_ms")):
        if abs(result[field]-sum(r[key] for r in links))>1e-7:raise AssertionError("MU full-link total mismatch")
    if result["communication_bytes"]!=sum(r["payload_bytes"] for r in links):raise AssertionError("MU actual encoded byte total mismatch")
    mu_links=[r for r in links if r["phase"].startswith("mu_")]
    if len(mu_links)!=2*len(result["refresh_records"]) or len(result["mu_wire_packets"])!=len(result["refresh_records"]):raise AssertionError("Refresh wire witnesses missing")
    offset=result["link_origin_elapsed_ms"]
    for index,(refresh,packets) in enumerate(zip(result["refresh_records"],result["mu_wire_packets"])):
        request=bytes.fromhex(packets["request_hex"]);response=bytes.fromhex(packets["response_hex"])
        request_link,response_link=mu_links[index*2:index*2+2]
        if (request_link["phase"],response_link["phase"])!=("mu_request","mu_response"):raise AssertionError("Refresh request/reply order mismatch")
        check_packet_witness([request],request_link);check_packet_witness([response],response_link)
        version,count,requested_at=struct.unpack_from("<IId",request)
        groups=[list(struct.unpack_from("<II",request,16+8*i)) for i in range(count)]
        if version!=1 or groups!=refresh["groups"] or len(request)!=16+8*count:raise AssertionError("Refresh request semantics mismatch")
        version,count,sampled=struct.unpack_from("<IId",response)
        if version!=1 or sampled!=refresh["sampled_at_ms"] or len(response)!=16+25*count:raise AssertionError("Refresh response sampling timestamp mismatch")
        for i,group in enumerate(groups):
            u,v,coupling,kappa,admitted=struct.unpack_from("<IIddB",response,16+25*i)
            cert=ledger[tuple(group)]
            if [u,v]!=group or abs(coupling-cert["coupling"])>1e-8 or abs(kappa-cert["coupling_drift_per_ms"])>1e-12 or bool(admitted)!=cert["initially_admissible"]:
                raise AssertionError("Decoded certificate differs from independent channel reconstruction")
        start=record["start_time_ms"]
        if not requested_at<=start+offset+request_link["started_ms"]+1e-7 or sampled<start+offset+request_link["completed_ms"]-1e-7 or sampled>start+offset+response_link["started_ms"]+1e-7 or refresh["completed_at_ms"]<start+offset+response_link["completed_ms"]-1e-7:
            raise AssertionError("MU sample occurred before request arrival or after response departure")
    inner=result["solver_result"] or {}
    if [r for r in links if not r["phase"].startswith("mu_")]!=inner.get("link_records",[]):raise AssertionError("MU and inner use different link histories")


def verify_frontier_arithmetic(comparisons,rows):
    groups=defaultdict(dict)
    for r in rows:
        groups[(r["cohort"],r["budget_ms"],r["injected_rtt_ms"],r["link_rate_mbps"],r["method"])][(r["snapshot_id"],r["condition"],r["replay"],r["frame"])]=r
    def independently_sorted_stats(group):
        values=sorted(r["complete_wall_ms"] for r in group.values())
        def quantile(q):
            x=(len(values)-1)*q;i=math.floor(x);j=math.ceil(x)
            return values[i]+(x-i)*(values[j]-values[i])
        return dict(mean=math.fsum(values)/len(values),median=quantile(.5),p95=quantile(.95),p99=quantile(.99))
    cache={k:independently_sorted_stats(v) for k,v in groups.items()}
    for row in comparisons:
        akey=(row["cohort"],row["budget_ms"],row["anchor_rtt_ms"],row["anchor_rate_mbps"],METHODS[0])
        bkey=(row["cohort"],row["budget_ms"],row["candidate_rtt_ms"],row["candidate_rate_mbps"],row["method"])
        a,b=groups[akey],groups[bkey]
        if a.keys()!=b.keys() or row["paired_calls"]!=len(a):raise AssertionError("Frontier pair inventory mismatch")
        quality=all(b[k]["objective"]-a[k]["objective"]>=-1e-8 for k in a)
        timely=sum(r["complete_wall_ms"]<=row["budget_ms"] for r in b.values())>=sum(r["complete_wall_ms"]<=row["budget_ms"] for r in a.values())
        sa,sb=cache[akey],cache[bkey]
        for name in sa:
            if abs(row["anchor_"+name+"_complete_ms"]-sa[name])>1e-9 or abs(row["candidate_"+name+"_complete_ms"]-sb[name])>1e-9:raise AssertionError("Frontier order statistic mismatch")
        names=tuple(sa) if row["profile"]=="all_four" else (row["profile"],)
        okay=quality and timely and all(sb[n]<=sa[n] for n in names)
        dominance=bkey[2]>=akey[2] and float(bkey[3])<=float(akey[3]) and (bkey[2]>akey[2] or float(bkey[3])<float(akey[3]))
        if okay!=row["passes"] or dominance!=row["interconnect_dominates_anchor"]:raise AssertionError("Equivalent-service or interconnect dominance condition mismatch")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run-fixed","run-mu","verify","plot"))
    parser.add_argument("--out",type=Path,default=ROOT/"reports/bandwidth")
    parser.add_argument("--trials",type=int,default=12)
    parser.add_argument("--replays",type=int,default=3)
    parser.add_argument("--structured-trials",type=int,default=4)
    parser.add_argument("--larger-trials",type=int,default=2)
    parser.add_argument("--timed-trials",type=int,default=3)
    parser.add_argument("--frames",type=int,default=6)
    parser.add_argument("--budgets",type=float,nargs="+",default=[25.,50.,100.])
    parser.add_argument("--rtts",type=float,nargs="+",default=[0.,2.,5.,10.])
    parser.add_argument("--rates",type=float,nargs="+",default=[2.,5.,20.,float("inf")])
    args=parser.parse_args()
    if args.action=="plan":
        settings=study_settings(args.budgets,args.rtts,args.rates)
        timed=args.timed_trials*4*args.replays*args.frames*sum(len(s["methods"]) for s in settings)
        fixed=(4*args.trials+args.structured_trials+args.larger_trials)*3*args.replays*2
        print(json.dumps(dict(fixed=fixed,timed=timed,total=fixed+timed,settings=settings),indent=2))
    elif args.action=="run-fixed":run_fixed(args.out/"fixed",args.trials,args.replays,args.structured_trials,args.larger_trials)
    elif args.action=="run-mu":run_mu(args.out/"mu",args.replays,args.timed_trials,args.frames,tuple(args.budgets),tuple(args.rtts),tuple(args.rates))
    elif args.action=="verify":
        if (args.out/"fixed/manifest.json").exists():verify_fixed(args.out/"fixed")
        if (args.out/"mu/manifest.json").exists():verify_mu(args.out/"mu")
    else:plot_mu(args.out/"mu")


if __name__=="__main__":
    main()
