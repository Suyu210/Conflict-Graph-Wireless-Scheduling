"""Verify returned MU leases through the measured complete-call use window.

This check reads the saved physical frame time and measured caller completion.
It does not change a schedule or rerun timing. The experiment's internal final
checkpoint and the complete-call window are explicitly checked separately.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path


def verify(out):
    raw=out/"runs.jsonl.gz"
    calls=mu_calls=mu_groups=late_mu_calls=validity_changes=joint_changes=0
    minimum_margin=None
    failures=[]
    with gzip.open(raw,"rt",encoding="utf-8") as stream:
        for line in stream:
            record=json.loads(line)
            result=record["result"]
            use_end=record["start_time_ms"]+record["complete_wall_ms"]+result["hold_ms"]
            valid=True
            for certificate in result["final_validity_records"]:
                age=use_end-certificate["sampled_at_ms"]
                margin=.5-certificate["coupling"]-certificate["coupling_drift_per_ms"]*age
                minimum_margin=margin if minimum_margin is None else min(minimum_margin,margin)
                group_valid=certificate["initially_admissible"] and age>=0 and margin>=-1e-9
                valid=valid and group_valid
                mu_groups+=1
                if not group_valid:
                    failures.append(dict(snapshot_id=record["snapshot_id"],condition=record["condition"],
                        cohort=record["cohort"],replay=record["replay"],frame=record["frame"],policy=record["policy"],
                        budget_ms=record["budget_ms"],injected_rtt_ms=record["injected_rtt_ms"],
                        users=certificate["users"],complete_use_end_ms=use_end,coupling_margin=margin))
            has_mu=bool(result["final_validity_records"])
            timely=record["complete_wall_ms"]<=record["budget_ms"]
            ref=record["reference"]
            quality=record["objective"]-ref["su_objective"]>=.95*max(0.,ref["objective"]-ref["su_objective"])-1e-8
            # Existing external checks additionally enforce a fresh receiver.
            receiver_ok=all(r["coupling"]<=.5+1e-9 and r["eigenvalue_min"]>=.5-1e-9 and r["cancellation_residual"]<=1e-8
                            for r in record["external_receiver_records"])
            full_valid=valid and receiver_ok
            validity_changes+=full_valid!=record["external_mu_valid"]
            joint_changes+=(timely and quality and full_valid)!=(timely and quality and record["external_mu_valid"])
            calls+=1
            mu_calls+=has_mu
            late_mu_calls+=has_mu and not timely
    report=dict(verified_utc=datetime.now(timezone.utc).isoformat(),
        source_raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        window="physical frame start + complete_wall_ms + hold_ms; includes independent caller validation",
        calls=calls,calls_selecting_mu=mu_calls,selected_mu_group_certificates=mu_groups,
        late_calls_selecting_mu=late_mu_calls,minimum_coupling_margin=minimum_margin,
        uncovered_groups=len(failures),external_validity_classification_changes=validity_changes,
        joint95_classification_changes=joint_changes,failures=failures)
    destination=out/"completion_windows.json"
    if destination.exists():
        existing=json.loads(destination.read_text(encoding="utf-8"))
        keys=set(report)-{"verified_utc"}
        if any(report[k]!=existing[k] for k in keys):
            raise AssertionError("Saved completion-window analysis does not reconstruct")
    else:
        destination.write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path(__file__).resolve().parents[1]/"reports/completion_mu/mu")
    verify(parser.parse_args().out)
