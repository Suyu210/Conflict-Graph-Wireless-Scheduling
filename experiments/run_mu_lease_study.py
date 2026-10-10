"""Evaluate finite-age certificates on the frozen main-study MU2 groups."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rrmbg.mu_orthogonality import certify_mu_group, zero_forcing_combiner


def run(source, output):
    snapshots = json.loads(source.read_text(encoding="utf-8"))
    rows, summary = [], []
    selected = [s for s in snapshots if s["role"] == "main"]
    for snapshot in selected:
        channels = np.asarray(snapshot["user_state"]["channel_vectors"])
        groups = sorted({tuple(sorted(c["users"])) for c in snapshot["candidates"]
                         if c["channel"] == "PUSCH_MU2"})
        for users in groups:
            group = channels[list(users)]
            combiner = zero_forcing_combiner(group)
            for drift in (.002, .01):
                cert = certify_mu_group(channels, users, drift)
                assert cert.initially_admissible
                assert np.allclose(combiner @ group.T, np.eye(2), atol=1e-10)
                noise = float(np.linalg.norm(combiner, "fro")**2)
                assert noise <= 2 / (1-cert.coupling) + 1e-9
                row = dict(snapshot_id=snapshot["snapshot_id"], preset=snapshot["preset"],
                           user_a=users[0], user_b=users[1], drift_per_user_per_ms=drift,
                           initial_coupling=cert.coupling, coupling_limit=cert.coupling_limit,
                           certified_age_ms=cert.max_age_ms, fresh_zf_noise_factor=noise)
                for age in (0, 2, 5, 10, 25, 50):
                    row[f"valid_at_{age}ms"] = cert.valid_at(age)
                rows.append(row)
    for drift in (.002, .01):
        for preset in ["all"] + sorted({s["preset"] for s in selected}):
            group = [r for r in rows if r["drift_per_user_per_ms"] == drift
                     and (preset == "all" or r["preset"] == preset)]
            ages = [r["certified_age_ms"] for r in group]
            result = dict(preset=preset, drift_per_user_per_ms=drift, groups=len(group),
                          certified_age_median_ms=float(np.median(ages)),
                          certified_age_p10_ms=float(np.quantile(ages,.1)),
                          certified_age_p90_ms=float(np.quantile(ages,.9)))
            for age in (0, 2, 5, 10, 25, 50):
                result[f"valid_at_{age}ms_fraction"] = float(np.mean([r[f"valid_at_{age}ms"] for r in group]))
            summary.append(result)
    output.mkdir(parents=True,exist_ok=True)
    for name,data in [("groups.csv",rows),("summary.csv",summary)]:
        with (output/name).open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(data[0])); writer.writeheader(); writer.writerows(data)
    sources=[source,ROOT/"rrmbg/mu_orthogonality.py",Path(__file__)]
    manifest=dict(snapshot_count=len(selected), unique_snapshot_groups=len(rows)//2,
                  rows=len(rows), coupling_limit=.5, assumed_drifts_per_user_per_ms=[.002,.01],
                  evaluated_ages_ms=[0,2,5,10,25,50],
                  interpretation="Deterministic channel-drift sensitivity; no measured channel aging or changed scheduling objective.",
                  source_sha256={str(p.relative_to(ROOT)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(manifest=manifest,summary=[r for r in summary if r["preset"]=="all"]),indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshots",type=Path,default=ROOT/"reports/local_adaptive/snapshots.json")
    parser.add_argument("--output",type=Path,default=ROOT/"reports/mu_lease")
    args=parser.parse_args()
    run(args.snapshots,args.output)
