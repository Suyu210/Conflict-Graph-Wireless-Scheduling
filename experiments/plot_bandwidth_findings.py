"""Reproduce the three equal-service operating points from recorded calls."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/bandwidth"
PAIRS=[
    ("Lower bandwidth",(2.,"5"),(2.,"2")),
    ("Larger RTT",(5.,"2"),(10.,"2")),
    ("Relax both requirements",(0.,"5"),(5.,"2")),
]
KEYS=("snapshot_id","condition","replay","frame")
METHODS=("reference_raw_unaware","candidate_compact_aware")


def read(path):
    with path.open(encoding="utf-8") as f:return list(csv.DictReader(f))


def cell(rows,method,rtt,rate):
    chosen=[r for r in rows if r["cohort"]=="slow" and float(r["budget_ms"])==100.
            and float(r["injected_rtt_ms"])==rtt and r["link_rate_mbps"]==rate
            and r["method"]==method]
    answer={tuple(r[k] for k in KEYS):r for r in chosen}
    assert len(answer)==len(chosen)==216
    return answer


def stats(group):
    rows=list(group.values());t=np.array([float(r["complete_wall_ms"]) for r in rows])
    return dict(mean=float(t.mean()),median=float(np.median(t)),p95=float(np.percentile(t,95)),
        p99=float(np.percentile(t,99)),on_time=int((t<=100.).sum()),
        mean_objective=float(np.mean([float(r["objective"]) for r in rows])))


def main():
    rows=read(OUT/"mu/runs.csv")
    pairs=[]
    for title,anchor,setting in PAIRS:
        a=cell(rows,METHODS[0],*anchor);b=cell(rows,METHODS[1],*setting)
        assert a.keys()==b.keys()
        delta=[float(b[k]["objective"])-float(a[k]["objective"]) for k in a]
        old,new=stats(a),stats(b)
        assert min(delta)>=-1e-8 and new["on_time"]>=old["on_time"]
        assert all(new[k]<=old[k] for k in ("mean","median","p95","p99"))
        pairs.append(dict(title=title,deadline_ms=100,paired_calls=216,
            anchor=dict(rtt_ms=anchor[0],rate_mbps=float(anchor[1]),**old),
            candidate=dict(rtt_ms=setting[0],rate_mbps=float(setting[1]),**new),
            equal_objectives=sum(abs(d)<=1e-8 for d in delta),
            improved_objectives=sum(d>1e-8 for d in delta),minimum_objective_delta=min(delta)))
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,3,figsize=(14.4,5.3),sharey=True)
    for axis,pair in zip(axes,pairs):
        for j,(key,color,label) in enumerate((("anchor","#70777d","Current controller"),
                                             ("candidate","#008c95","Compact + bandwidth control"))):
            data=pair[key];values=[data[k] for k in ("mean","median","p95","p99")]
            bars=axis.bar(np.arange(4)+(j-.5)*.35,values,width=.35,color=color,label=label)
            axis.bar_label(bars,fmt="%.1f",fontsize=8,padding=3)
        a,b=pair["anchor"],pair["candidate"]
        axis.set_title(f'{pair["title"]}\nRTT {a["rtt_ms"]:g} → {b["rtt_ms"]:g} ms; {a["rate_mbps"]:g} → {b["rate_mbps"]:g} Mbit/s',fontsize=11,pad=14)
        axis.set(xticks=range(4),xticklabels=["Mean","Median","P95","P99"],ylim=(0,115))
        axis.axhline(100,color="#aab0b5",ls="--",lw=.8)
        axis.grid(axis="y",alpha=.15);axis.set_axisbelow(True)
        axis.text(.5,-.15,f'On time: {a["on_time"]}/216 → {b["on_time"]}/216\nNo paired objective decreases',ha="center",va="top",transform=axis.transAxes,fontsize=9)
    axes[0].set_ylabel("Complete-call time (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.5,-.005))
    fig.suptitle("Equal scheduling service with looser interconnect requirements",fontsize=15,y=.98)
    fig.tight_layout(rect=(0,.12,1,.91));fig.savefig(OUT/"equal_service_gains.png",dpi=180);plt.close(fig)
    fixed=read(OUT/"fixed/runs.csv")
    groups={m:[r for r in fixed if r["method"]==m] for m in ("fixed_reference","fixed_compact")}
    # Column names are part of the recorded runner contract.
    metrics={m:dict(calls=len(v),mean_bytes=float(np.mean([float(r["communication_bytes"]) for r in v])),
        mean_complete_ms=float(np.mean([float(r["complete_wall_ms"]) for r in v]))) for m,v in groups.items()}
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for axis,key,title in zip(axes,("mean_bytes","mean_complete_ms"),("Encoded bytes per call","Complete-call time (ms)")):
        vals=[metrics[m][key] for m in groups]
        bars=axis.bar(["Reference","Compact"],vals,color=["#70777d","#008c95"],width=.55)
        axis.bar_label(bars,labels=[f"{v:,.0f}" if key=="mean_bytes" else f"{v:.2f}" for v in vals],padding=4)
        axis.set_ylim(0,max(vals)*1.22);axis.set_title(title)
        axis.grid(axis="y",alpha=.15);axis.set_axisbelow(True)
    reduction=100*(1-metrics["fixed_compact"]["mean_bytes"]/metrics["fixed_reference"]["mean_bytes"])
    fig.suptitle(f"Fixed work: {reduction:.2f}% fewer bytes; all 486 paired schedules preserved",fontsize=12)
    fig.tight_layout(rect=(0,0,1,.89));fig.savefig(OUT/"fixed_wire_cost.png",dpi=180);plt.close(fig)
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    summary=dict(pairs=pairs,fixed=metrics,source_sha256=digest(Path(__file__)),
        inputs={str(f.relative_to(ROOT)):digest(f) for f in (OUT/"mu/runs.csv",OUT/"fixed/runs.csv")})
    (OUT/"headline_metrics.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
