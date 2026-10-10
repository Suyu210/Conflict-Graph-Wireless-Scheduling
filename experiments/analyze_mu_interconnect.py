"""Compare measured MU service at equal paired quality and completion cost.

This analysis reads the preserved MU slack study; it schedules no new work.
Each original-lease cell anchors an observed service contract.  Candidate RTTs
are tested only on the recorded grid, without interpolation or monotonicity.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("old_refresh", "old_lease", "margin_only", "margin_value_gate")
PROFILES = ("mean", "median", "p95", "p99", "all_four")
QUALITY_TOLERANCE = 1e-8
DECISIONS_PER_SECOND = 100.0


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pair_key(row):
    return row["snapshot_id"], row["condition"], int(row["replay"]), int(row["frame"])


def cell_key(row):
    return row["cohort"], float(row["budget_ms"]), float(row["injected_rtt_ms"]), row["method"]


def record_key(row):
    return cell_key(row) + pair_key(row)


def load_inputs(source):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    files = ["manifest.json", "runs.csv", *manifest["raw_trace_files"]]
    hashes = {name: digest(source / name) for name in files}
    rows = read_csv(source / "runs.csv")
    index = {record_key(r): r for r in rows}
    if len(index) != len(rows) or len(rows) != 13824:
        raise AssertionError("The preserved study must contain 13,824 unique calls")
    seen = set()
    for name in manifest["raw_trace_files"]:
        with gzip.open(source / name, "rt", encoding="utf-8") as f:
            for line in f:
                trace = json.loads(line)
                key = record_key(trace)
                if key in seen or key not in index:
                    raise AssertionError("Duplicate or unmatched raw trace")
                seen.add(key)
                row = index[key]
                for field in ("objective", "complete_wall_ms"):
                    if float(row[field]) != trace[field]:
                        raise AssertionError("CSV does not match the raw measured call")
                if float(row["total_logical_bytes"]) != trace["result"]["communication_bytes"]:
                    raise AssertionError("Total encoded bytes do not match the raw result")
                valid = trace["external_mu_valid"] and trace["external_complete_lease_valid"]
                if not valid or float(row["actual_network_bytes"]) != 0:
                    raise AssertionError("Expected valid emulated-transport study")
                row["selected"] = tuple(sorted(trace["selected"]))
                row["value"] = float(row["objective"])
                row["elapsed"] = float(row["complete_wall_ms"])
                row["bytes"] = int(row["total_logical_bytes"])
                row["timely"] = row["elapsed"] <= float(row["budget_ms"])
    if seen != set(index):
        raise AssertionError("Some CSV calls lack a raw trace")
    groups = defaultdict(dict)
    for row in rows:
        groups[cell_key(row)][pair_key(row)] = row
    if len(groups) != 64 or any(len(g) != 216 for g in groups.values()):
        raise AssertionError("Expected 64 complete method cells, each with 216 calls")
    return groups, hashes


def statistics(group):
    values = np.asarray([group[k]["elapsed"] for k in sorted(group)], dtype=float)
    q = np.quantile(values, [.5, .95, .99], method="linear")
    return dict(mean=float(values.mean()), median=float(q[0]), p95=float(q[1]), p99=float(q[2]))


def comparison_tables(groups):
    comparisons, paired, frontier = [], [], []
    anchors = sorted(k for k in groups if k[3] == "old_lease")
    for cohort, deadline, anchor_rtt, _ in anchors:
        anchor = groups[(cohort, deadline, anchor_rtt, "old_lease")]
        anchor_stats = statistics(anchor)
        anchor_hits = sum(r["timely"] for r in anchor.values())
        for method in METHODS:
            candidates = sorted(k for k in groups if k[0] == cohort and k[1] == deadline and k[3] == method)
            profile_rows = defaultdict(list)
            for candidate_key in candidates:
                candidate_rtt = candidate_key[2]
                candidate = groups[candidate_key]
                if set(candidate) != set(anchor):
                    raise AssertionError("Anchor and candidate do not have identical paired calls")
                deltas = [candidate[k]["value"] - anchor[k]["value"] for k in sorted(anchor)]
                worse = sum(d < -QUALITY_TOLERANCE for d in deltas)
                better = sum(d > QUALITY_TOLERANCE for d in deltas)
                candidate_hits = sum(r["timely"] for r in candidate.values())
                candidate_stats = statistics(candidate)
                equal_sets = sum(candidate[k]["selected"] == anchor[k]["selected"] for k in anchor)
                common = dict(cohort=cohort, budget_ms=deadline, anchor_method="old_lease",
                    anchor_rtt_ms=anchor_rtt, method=method, candidate_rtt_ms=candidate_rtt,
                    paired_calls=len(anchor), quality_tolerance=QUALITY_TOLERANCE,
                    worse_quality_pairs=worse, equal_quality_pairs=len(deltas)-worse-better,
                    better_quality_pairs=better, minimum_objective_delta=min(deltas),
                    identical_selected_sets=equal_sets, all_quality_no_worse=worse == 0,
                    anchor_timely_hits=anchor_hits, candidate_timely_hits=candidate_hits,
                    anchor_timely_fraction=anchor_hits/len(anchor),
                    candidate_timely_fraction=candidate_hits/len(anchor),
                    timely_no_worse=candidate_hits >= anchor_hits,
                    anchor_timely_candidate_late_pairs=sum(anchor[k]["timely"] and not candidate[k]["timely"] for k in anchor),
                    anchor_late_candidate_timely_pairs=sum(not anchor[k]["timely"] and candidate[k]["timely"] for k in anchor))
                for name in PROFILES[:-1]:
                    common[f"anchor_{name}_complete_ms"] = anchor_stats[name]
                    common[f"candidate_{name}_complete_ms"] = candidate_stats[name]
                    common[f"{name}_no_worse"] = candidate_stats[name] <= anchor_stats[name]
                for profile in PROFILES:
                    targets = PROFILES[:-1] if profile == "all_four" else (profile,)
                    failed_stats = [name for name in targets if not common[f"{name}_no_worse"]]
                    failures = (["paired_quality"] if worse else [])
                    if candidate_hits < anchor_hits:
                        failures.append("timely_fraction")
                    failures.extend(f"complete_{name}" for name in failed_stats)
                    row = dict(common, profile=profile, completion_no_worse=not failed_stats,
                        passes=not failures, failed_conditions=";".join(failures))
                    comparisons.append(row)
                    profile_rows[profile].append(row)
                for k in sorted(anchor):
                    paired.append(dict(cohort=cohort, budget_ms=deadline, anchor_rtt_ms=anchor_rtt,
                        method=method, candidate_rtt_ms=candidate_rtt,
                        snapshot_id=k[0], condition=k[1], replay=k[2], frame=k[3],
                        anchor_objective=anchor[k]["value"], candidate_objective=candidate[k]["value"],
                        objective_delta=candidate[k]["value"]-anchor[k]["value"],
                        quality_no_worse=candidate[k]["value"]-anchor[k]["value"] >= -QUALITY_TOLERANCE,
                        anchor_timely=anchor[k]["timely"], candidate_timely=candidate[k]["timely"],
                        identical_selected_set=candidate[k]["selected"] == anchor[k]["selected"]))
            for profile in PROFILES:
                records = profile_rows[profile]
                passed = [r["candidate_rtt_ms"] for r in records if r["passes"]]
                largest = max(passed) if passed else None
                frontier.append(dict(cohort=cohort, budget_ms=deadline, anchor_method="old_lease",
                    anchor_rtt_ms=anchor_rtt, method=method, profile=profile,
                    paired_calls=len(anchor), tested_rtts_ms=json.dumps([r["candidate_rtt_ms"] for r in records]),
                    qualifying_rtts_ms=json.dumps(passed), maximum_tested_rtt_ms=largest,
                    rtt_change_from_anchor_ms=largest-anchor_rtt if largest is not None else None,
                    monotonicity_assumed=False, interpolation_used=False))
    return comparisons, paired, frontier


def payload_table(groups):
    anchor = groups[("slow", 100., 5., "old_lease")]
    candidate = groups[("slow", 100., 5., "margin_value_gate")]
    if any(anchor[k]["selected"] != candidate[k]["selected"] for k in anchor):
        raise AssertionError("The payload design example requires all paired selected sets to match")
    rows = []
    baseline_bytes = sum(r["bytes"] for r in anchor.values())/len(anchor)
    for method, group in (("old_lease", anchor), ("margin_value_gate", candidate)):
        mean_bytes = sum(r["bytes"] for r in group.values())/len(group)
        rows.append(dict(cohort="slow", budget_ms=100., injected_rtt_ms=5., method=method,
            paired_calls=len(group), identical_selected_sets=len(group),
            mean_encoded_bytes=mean_bytes, byte_reduction_from_old_lease_fraction=1-mean_bytes/baseline_bytes,
            decisions_per_second=DECISIONS_PER_SECOND,
            derived_payload_mbit_per_second=8*DECISIONS_PER_SECOND*mean_bytes/1e6,
            actual_network_bytes=0, measured_throughput=False,
            interpretation="Aggregate encoded-payload load at a fixed offered decision rate; necessary average payload capacity only, not sufficient provisioned link bandwidth"))
    return rows


def analyze(source, out):
    groups, inputs = load_inputs(source)
    comparisons, paired, frontier = comparison_tables(groups)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"comparisons.csv": comparisons, "paired_objectives.csv": paired,
        "service_frontier.csv": frontier, "payload_load.csv": payload_table(groups)}
    for name, rows in tables.items():
        write_csv(out/name, rows)
    meta = dict(study="Paired equivalent service and interconnect load", source_directory=source.relative_to(ROOT).as_posix(),
        input_hashes=inputs, analyzer_sha256=digest(Path(__file__)),
        output_hashes={name:digest(out/name) for name in tables},
        input_calls=13824, anchor_cells=16, calls_per_cell=216,
        candidate_comparisons=len(comparisons)//len(PROFILES), profile_rows=len(comparisons),
        paired_rows=len(paired), frontier_rows=len(frontier), profiles=list(PROFILES),
        definitions=dict(anchor="Every original-lease cohort/deadline/RTT cell, including cold and warm frames",
            pair="Same snapshot, objective condition, replay, and physical frame; same cohort and deadline",
            quality="Every paired candidate objective is at least the anchor objective minus 1e-8; no reference or aggregate-quality substitution",
            timely="Candidate fraction of actual complete_wall_ms <= deadline is no smaller than the anchor fraction",
            completion="Each named profile requires that complete-time statistic be no larger than its anchor; all_four requires mean, median, P95 and P99 simultaneously",
            quantile="Linear interpolation at (n-1)*q within the recorded complete-time sample, as NumPy method=linear; RTT values themselves are never interpolated",
            frontier="Largest passing recorded RTT in the same cohort/deadline; empty if none; no monotonicity assumption",
            scope="An empirical comparison of these repeated calls, not a distributional or reliability guarantee",
            input_accounting="Original measured completion includes injected refresh/worker RTT, half-RTT commit waits and caller validation; actual network bytes remain zero",
            payload="8*f*mean_encoded_bytes bits/s at fixed f; 100 decisions/s is a derived design example, not an achieved single-worker rate or measured throughput",
            capacity="Payload rate is an aggregate average capacity lower bound for stable service. Header, framing, retries, burst queues, topology, concurrency, and bandwidth-induced delay are not modeled; sufficient link capacity and hardware cost are not established"))
    (out/"metadata.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    verify(source,out)


def checked_statistics(group):
    """Independent order-statistic calculation, without NumPy quantiles."""
    values = sorted(r["elapsed"] for r in group.values())
    def quantile(probability):
        position = (len(values)-1)*probability
        lower = math.floor(position)
        upper = math.ceil(position)
        return values[lower]+(position-lower)*(values[upper]-values[lower])
    return dict(mean=math.fsum(values)/len(values), median=quantile(.5),
        p95=quantile(.95), p99=quantile(.99))


def assert_fields(row, expected):
    for key, value in expected.items():
        observed = row[key]
        if isinstance(value, bool):
            okay = observed == str(value)
        elif value is None:
            okay = observed == ""
        elif isinstance(value, (int, float)):
            okay = math.isfinite(float(observed)) and abs(float(observed)-value) <= 1e-9
        else:
            okay = observed == value
        if not okay:
            raise AssertionError(f"Mismatch for {key}: {observed!r} != {value!r}")


def verify(source, out):
    metadata = json.loads((out/"metadata.json").read_text(encoding="utf-8"))
    groups, inputs = load_inputs(source)
    if inputs != metadata["input_hashes"] or digest(Path(__file__)) != metadata["analyzer_sha256"]:
        raise AssertionError("Analysis source or preserved input hash changed")
    for name, expected in metadata["output_hashes"].items():
        if digest(out/name) != expected:
            raise AssertionError(f"Output hash changed: {name}")
    comparisons = read_csv(out/"comparisons.csv")
    if len(comparisons) != 1120:
        raise AssertionError("Incomplete anchor/profile comparison grid")
    seen = set()
    passed_rtts = defaultdict(list)
    tested_rtts = defaultdict(list)
    for row in comparisons:
        cohort, deadline = row["cohort"], float(row["budget_ms"])
        anchor_rtt, candidate_rtt = float(row["anchor_rtt_ms"]), float(row["candidate_rtt_ms"])
        method, profile = row["method"], row["profile"]
        identity = (cohort, deadline, anchor_rtt, method, candidate_rtt, profile)
        if identity in seen or profile not in PROFILES:
            raise AssertionError("Duplicate or unknown comparison profile")
        seen.add(identity)
        a = groups[(cohort,deadline,anchor_rtt,"old_lease")]
        b = groups[(cohort,deadline,candidate_rtt,method)]
        if a.keys() != b.keys():
            raise AssertionError("Paired instances differ")
        changes = [b[k]["value"]-a[k]["value"] for k in a]
        worse = sum(x < -1e-8 for x in changes)
        better = sum(x > 1e-8 for x in changes)
        anchor_hits = sum(r["timely"] for r in a.values())
        candidate_hits = sum(r["timely"] for r in b.values())
        sa, sb = checked_statistics(a), checked_statistics(b)
        conditions = {name: sb[name] <= sa[name] for name in PROFILES[:-1]}
        expected = dict(paired_calls=len(a), quality_tolerance=1e-8,
            worse_quality_pairs=worse, equal_quality_pairs=len(a)-worse-better,
            better_quality_pairs=better, minimum_objective_delta=min(changes),
            identical_selected_sets=sum(a[k]["selected"] == b[k]["selected"] for k in a),
            all_quality_no_worse=worse == 0, anchor_timely_hits=anchor_hits,
            candidate_timely_hits=candidate_hits, anchor_timely_fraction=anchor_hits/len(a),
            candidate_timely_fraction=candidate_hits/len(a), timely_no_worse=candidate_hits >= anchor_hits,
            anchor_timely_candidate_late_pairs=sum(a[k]["timely"] and not b[k]["timely"] for k in a),
            anchor_late_candidate_timely_pairs=sum(not a[k]["timely"] and b[k]["timely"] for k in a))
        for name in PROFILES[:-1]:
            expected[f"anchor_{name}_complete_ms"] = sa[name]
            expected[f"candidate_{name}_complete_ms"] = sb[name]
            expected[f"{name}_no_worse"] = conditions[name]
        relevant = PROFILES[:-1] if profile == "all_four" else (profile,)
        errors = (["paired_quality"] if worse else [])
        if candidate_hits < anchor_hits:
            errors.append("timely_fraction")
        errors.extend(f"complete_{name}" for name in relevant if not conditions[name])
        expected.update(completion_no_worse=all(conditions[k] for k in relevant),
            passes=not errors, failed_conditions=";".join(errors))
        assert_fields(row,expected)
        fkey = (cohort,deadline,anchor_rtt,method,profile)
        tested_rtts[fkey].append(candidate_rtt)
        if not errors:
            passed_rtts[fkey].append(candidate_rtt)
    frontiers = read_csv(out/"service_frontier.csv")
    if len(frontiers) != 320 or len(tested_rtts) != 320:
        raise AssertionError("Incomplete service frontier grid")
    frontier_seen = set()
    for row in frontiers:
        key = (row["cohort"],float(row["budget_ms"]),float(row["anchor_rtt_ms"]),row["method"],row["profile"])
        if key in frontier_seen:
            raise AssertionError("Duplicate frontier")
        frontier_seen.add(key)
        passed = sorted(passed_rtts[key])
        maximum = max(passed) if passed else None
        assert_fields(row,dict(paired_calls=216, tested_rtts_ms=json.dumps(sorted(tested_rtts[key])),
            qualifying_rtts_ms=json.dumps(passed), maximum_tested_rtt_ms=maximum,
            rtt_change_from_anchor_ms=maximum-key[2] if maximum is not None else None,
            monotonicity_assumed=False, interpolation_used=False))
    pairs = read_csv(out/"paired_objectives.csv")
    if len(pairs) != 48384:
        raise AssertionError("Incomplete pairwise objective evidence")
    pair_seen = set()
    for row in pairs:
        cohort, deadline = row["cohort"],float(row["budget_ms"])
        ar, cr = float(row["anchor_rtt_ms"]),float(row["candidate_rtt_ms"])
        key = pair_key(row)
        identity = (cohort,deadline,ar,row["method"],cr)+key
        if identity in pair_seen:
            raise AssertionError("Duplicate paired comparison")
        pair_seen.add(identity)
        a = groups[(cohort,deadline,ar,"old_lease")][key]
        b = groups[(cohort,deadline,cr,row["method"])][key]
        delta = b["value"]-a["value"]
        assert_fields(row,dict(anchor_objective=a["value"], candidate_objective=b["value"],
            objective_delta=delta, quality_no_worse=delta >= -1e-8,
            anchor_timely=a["timely"], candidate_timely=b["timely"],
            identical_selected_set=a["selected"] == b["selected"]))
    payload = read_csv(out/"payload_load.csv")
    if len(payload) != 2:
        raise AssertionError("Expected two methods in the payload design example")
    a = groups[("slow",100.,5.,"old_lease")]
    baseline = math.fsum(r["bytes"] for r in a.values())/216
    for row in payload:
        b = groups[("slow",100.,5.,row["method"])]
        same = sum(a[k]["selected"] == b[k]["selected"] for k in a)
        if same != 216:
            raise AssertionError("Payload comparison changes a selected schedule")
        mean_bytes = math.fsum(r["bytes"] for r in b.values())/216
        assert_fields(row,dict(paired_calls=216, identical_selected_sets=same,
            mean_encoded_bytes=mean_bytes, byte_reduction_from_old_lease_fraction=1-mean_bytes/baseline,
            decisions_per_second=100., derived_payload_mbit_per_second=mean_bytes*.0008,
            actual_network_bytes=0, measured_throughput=False))
    receipt = dict(input_calls=13824, input_cells=64, anchor_cells=16,
        comparison_profiles_verified=len(comparisons), objective_pairs_verified=len(pairs),
        service_frontiers_verified=len(frontiers), payload_rows_verified=2,
        source_and_input_hashes_match=True, output_hashes_match=True,
        independent_order_statistics=True, measured_calls_added=0)
    (out/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(receipt,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("analyze","verify"))
    parser.add_argument("--source",type=Path,default=ROOT/"reports/mu_slack/mu")
    parser.add_argument("--out",type=Path,default=ROOT/"reports/mu_slack/interconnect")
    args = parser.parse_args()
    (analyze if args.action == "analyze" else verify)(args.source,args.out)


if __name__ == "__main__":
    main()
