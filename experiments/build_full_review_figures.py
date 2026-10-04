"""Rebuild the expanded figures from committed evidence and a seeded toy instance."""
from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
TABLES=ROOT/'reports'/'tables'
FIGURES=ROOT/'reports'/'figures'
ALGS=['first_fit','greedy_weight','mask_matrix','greedy_wdr']
LABELS=['First Fit','Weight Greedy','Mask Matrix','WDR']
COLORS=['#6B7280','#23866C','#387EBC','#BE661A']
CONDITIONS=['hard_binary','soft_interference','higher_order']

def read(path):
    with path.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def save(fig,name,title,subtitle,note,top=.82,bottom=.15):
    fig.suptitle(title,x=.045,y=.975,ha='left',fontsize=18,fontweight='bold')
    fig.text(.045,.975-.56/fig.get_size_inches()[1],subtitle,fontsize=10,color='#374151')
    fig.text(.045,.02,note,fontsize=9,color='#374151')
    fig.tight_layout(rect=(.025,bottom,.99,top),h_pad=3,w_pad=3)
    FIGURES.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIGURES/name,dpi=155,facecolor='white')
    plt.close(fig)

def tidy(ax):
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.22)
    ax.set_axisbelow(True)

def scheduling():
    datasets=[{r['algorithm']:r for r in read(TABLES/f'default-c-{c}_summary.csv')} for c in CONDITIONS]
    fig,axes=plt.subplots(2,3,figsize=(14,8.6))
    fields=['throughput','utilization','spatial_reuse','jain_fairness','selected_mu2','penalties']
    titles=['Throughput proxy','PRB utilization','Candidate occupancy / PRBs','Jain fairness','Selected MU2 actions','Pair + aggregate penalty']
    units=['synthetic rate units','fraction covered','ratio (may exceed 1)','index','actions per slot','objective units']
    for ax,field,title,unit in zip(axes.flat,fields,titles,units):
        for a,(alg,label,color) in enumerate(zip(ALGS,LABELS,COLORS)):
            vals=[float(d[alg]['soft_penalty'])+float(d[alg]['higher_order_penalty']) if field=='penalties' else float(d[alg][field]) for d in datasets]
            ax.bar(np.arange(3)+(a-1.5)*.19,vals,width=.18,label=label,color=color)
        ax.set_xticks(range(3),['Hard','Pairwise','Aggregate'])
        ax.set_title(title,loc='left',fontweight='bold',fontsize=12)
        ax.set_ylabel(unit); tidy(ax)
        if field in {'utilization','jain_fairness'}:ax.set_ylim(0,1)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,loc='lower center',bbox_to_anchor=(.5,.075),frameon=False)
    save(fig,'scheduling_dimensions.png','Scheduling outcomes beyond the objective',
         'Default-C | same candidates across conditions | 3 seeds x 50 slots | mean per method',
         'Conditions change constraints and scoring. PUCCH counts in occupancy; MU2 counts one action. No calibrated radio throughput.',top=.88,bottom=.16)

def coordination():
    data=read(TABLES/'distributed-c_distributed_summary.csv')
    schemes=['local_only','distributed_mask_matrix','distributed_conflict_graph','centralized_conflict_graph']
    labels=['Local WDR','Distributed masks','Distributed graph','Central WDR (uncapped)']
    budgets=[0,512,2048,8192,32768]
    grouped={s:{int(float(r['budget_bytes'])):r for r in data if r['scheme']==s} for s in schemes}
    fig,axes=plt.subplots(2,2,figsize=(13,8.3))
    for ax,field,title,unit in zip(axes.flat,
          ['objective_gain_over_local','bytes_per_slot','messages_per_slot','total_latency_ms'],
          ['Signed gain over local WDR','Modeled communication','Modeled messages','Partial latency: compute + hop model'],
          ['objective units','bytes / slot','messages / slot','milliseconds / slot']):
        for s,label,color in zip(schemes,labels,COLORS):
            ax.plot(range(5),[float(grouped[s][b][field]) for b in budgets],marker='o',label=label,color=color)
        ax.set_xticks(range(5),['0','512','2,048','8,192','32,768'])
        ax.set_xlabel('Configured distributed byte budget (categorical spacing)')
        ax.set_ylabel(unit); ax.set_title(title,loc='left',fontsize=12,fontweight='bold');tidy(ax)
        if field=='objective_gain_over_local':ax.axhline(0,color='#111827',lw=.7)
        else:ax.set_ylim(bottom=0)
    handles,names=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,names,ncol=4,loc='lower center',bbox_to_anchor=(.5,.075),frameon=False)
    save(fig,'coordination_budget_response.png','Coordination under all five message budgets',
         '7 cells x 8 users | 52 PRBs per cell | 2 seeds x 24 slots per budget | synthetic aggregate-cost model',
         'Local and central outcomes repeat across budgets. Central WDR is not an optimum. Timing excludes graph and message construction.',top=.875,bottom=.17)
    fig,axes=plt.subplots(1,3,figsize=(14,5.3))
    for ax,field,title,unit in zip(axes,['boundary_vertices','boundary_edges','effective_rounds'],
          ['Exported boundary vertices','Exported boundary relations','Effective rounds'],['items / slot','items / slot','rounds / slot']):
        for s,label,color in zip(schemes[1:3],labels[1:3],COLORS[1:3]):
            ax.plot(range(5),[float(grouped[s][b][field]) for b in budgets],marker='o',label=label,color=color)
        ax.set_xticks(range(5),['0','512','2,048','8,192','32,768'])
        ax.set_xlabel('Distributed byte budget');ax.set_ylabel(unit)
        ax.set_title(title,fontsize=12,fontweight='bold',loc='left');ax.set_ylim(bottom=0);tidy(ax)
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,ncol=2,loc='lower center',bbox_to_anchor=(.5,.07),frameon=False)
    save(fig,'coordination_boundary.png','What the coordination budget actually carries',
         'Mean over 48 seed-slot instances | repeated exports are counted | boundary is an algorithmic shortlist',
         'Mask schemes send occupancy arrays, not graph vertices or edges. Their zero boundary counts do not mean zero communication.',top=.86,bottom=.22)

def tradeoff():
    data={r['algorithm']:r for r in read(TABLES/'default-c-hard_binary_summary.csv')}
    fig,ax=plt.subplots(figsize=(10,5.8))
    offsets=[(8,10),(8,9),(-95,10),(10,-18)]
    for alg,label,col,offset in zip(ALGS,LABELS,COLORS,offsets):
        x=float(data[alg]['runtime_ms']);y=float(data[alg]['objective'])
        ax.scatter(x,y,s=85,c=col,zorder=3)
        ax.annotate(label,(x,y),xytext=offset,textcoords='offset points',fontsize=11,color=col)
    ax.set_xlim(0,.45);ax.set_ylim(0,80)
    ax.set_xlabel('Observed mean solver CPU time (ms / slot; lower is better)')
    ax.set_ylabel('Weighted objective (higher is better)');tidy(ax)
    save(fig,'quality_cost_tradeoff.png','Quality and CPU cost remain separate outcomes',
         'Hard Default-C | 150 instances per method | no composite capability score',
         'One local timing execution; no confidence intervals or universal frontier. Graph construction is excluded.',top=.85,bottom=.14)

def toy_illustrations():
    from rrmbg.config import PRESETS
    from rrmbg.synthetic import make_user_state,generate_slot_candidates,PUCCH_SU,PUSCH_MU2
    from rrmbg.graph import build_conflict_model
    from rrmbg.algorithms import run_all_algorithms
    config=PRESETS['toy'];rng=np.random.default_rng(0)
    state=make_user_state(config,rng)
    candidates=generate_slot_candidates(config,state,0,rng)
    model=build_conflict_model(candidates,config,state)
    chosen=next(r.selected for r in run_all_algorithms(candidates,model) if r.name=='greedy_wdr')
    assert not model.adjacency[np.ix_(chosen,chosen)].any()
    fig,ax=plt.subplots(figsize=(7.6,7))
    ax.imshow(model.adjacency,cmap='Greys',interpolation='nearest')
    ax.set_xticks(range(len(candidates)),[str(c.id) for c in candidates],fontsize=8)
    ax.set_yticks(range(len(candidates)),[str(c.id) for c in candidates],fontsize=8)
    for tick in [*ax.get_xticklabels(),*ax.get_yticklabels()]:
        if int(tick.get_text()) in {candidates[i].id for i in chosen}:tick.set_color('#BE661A');tick.set_fontweight('bold')
    ax.set_xlabel('Candidate ID');ax.set_ylabel('Candidate ID')
    save(fig,'toy_slot0_conflict_matrix.png','Candidate-action hard conflicts',
         'Toy | seed 0, slot 0 | black = hard edge; orange labels = WDR-selected actions',
         'The selected actions have no hard edge between them. Matrix diagonal is zero.',top=.86,bottom=.12)
    selected=sorted((candidates[i] for i in chosen),key=lambda c:(c.channel!=PUCCH_SU,c.start_prb,c.users))
    fig,ax=plt.subplots(figsize=(11,5.1))
    palette={PUCCH_SU:'#387EBC',PUSCH_MU2:'#BE661A'}
    for y,c in enumerate(selected):
        ax.broken_barh([(c.start_prb,c.length)],(y-.3,.6),facecolors=palette.get(c.channel,'#23866C'))
        ax.text(c.start_prb+c.length/2,y,f'[{c.start_prb}, {c.start_prb+c.length})',ha='center',va='center',fontsize=10,color='white')
    labels=[f'#{c.id}  {c.channel}  users {", ".join(map(str,c.users))}' for c in selected]
    ax.set_yticks(range(len(selected)),labels);ax.invert_yaxis()
    ax.set_xlim(0,config.num_prbs);ax.set_xticks(range(config.num_prbs+1))
    ax.set_xlabel('PRB index (half-open intervals)');ax.set_ylim(len(selected)-.5,-.5)
    ax.grid(axis='x',alpha=.2);ax.set_axisbelow(True);ax.spines[['top','right']].set_visible(False)
    save(fig,'toy_slot0_greedy_wdr_schedule.png','A selected schedule as resource intervals',
         'WDR | hard toy | seed 0, slot 0 | one MU2 action jointly serves users 1 and 3',
         'Candidate IDs match the conflict matrix. Each selected user and PRB is used by at most one action.',top=.85,bottom=.15)

def computation():
    data={(r['case'],r['algorithm']):r for r in read(TABLES/'computation'/'computation_summary.csv')}
    hard=[data[('default-c-hard_binary',a)] for a in ALGS]
    fig,axes=plt.subplots(1,3,figsize=(15,5.7))
    left=np.zeros(4)
    for field,label,color in [('scalar_share','Scalar','#6B7280'),('vector_share','Vector','#23866C'),('tensor_share','Matrix-shaped','#387EBC')]:
        vals=np.array([float(r[field])*100 for r in hard])
        axes[0].barh(LABELS,vals,left=left,color=color,label=label)
        left+=vals
    axes[0].invert_yaxis();axes[0].set_xlim(0,100)
    axes[0].set_xlabel('Share of modeled work (%)');axes[0].set_title('Handcrafted operation shape',loc='left',fontsize=12,fontweight='bold')
    handles,names=axes[0].get_legend_handles_labels()
    fig.legend(handles,names,loc='lower left',bbox_to_anchor=(.07,.07),ncol=3,fontsize=9,frameon=False)
    axes[1].barh(LABELS,[float(r['gpu_affinity']) for r in hard],color=COLORS)
    axes[1].invert_yaxis();axes[1].set_xlim(0,1.05)
    axes[1].set_xlabel('Matrix share + 0.5 x vector share')
    axes[1].set_title('Assigned affinity proxy',loc='left',fontsize=12,fontweight='bold')
    for i,r in enumerate(hard):
        score=float(r['gpu_affinity'])
        axes[1].text(score-.015 if score>.8 else score+.015,i,f'{score:.3f}',
                     ha='right' if score>.8 else 'left',color='white' if score>.8 else '#27313B',va='center',fontsize=9)
    med=np.array([float(r['runtime_median_ms']) for r in hard]);low=np.array([float(r['runtime_p10_ms']) for r in hard]);high=np.array([float(r['runtime_p90_ms']) for r in hard])
    axes[2].errorbar(med,range(4),xerr=[med-low,high-med],fmt='o',color='#27313B',capsize=4)
    axes[2].set_yticks(range(4),LABELS);axes[2].invert_yaxis();axes[2].set_xlim(left=0)
    axes[2].set_xlabel('CPU ms / slot; median and P10-P90')
    axes[2].set_title('Observed solver time',loc='left',fontsize=12,fontweight='bold')
    for ax in axes:tidy(ax)
    save(fig,'computation_shape_cpu.png','Operation shape is different from hardware speed',
         'Hard Default-C | profiles: 150 instances per algorithm | CPU: 3 repetitions of those instances',
         'No GPU execution. Percentiles describe pooled observations, not confidence intervals. Graph construction is excluded.',top=.85,bottom=.20)
    fig,axes=plt.subplots(1,2,figsize=(12,5.3))
    full=[data[(f'default-c-{c}-reuse0.8','greedy_wdr')] for c in CONDITIONS]
    inc=[data[(f'default-c-{c}-reuse0.8-incremental','greedy_wdr')] for c in CONDITIONS]
    for ax,field,title,unit in zip(axes,['graph_pair_evals','graph_build_ms'],
          ['Pair relations recomputed','Observed graph-construction time'],['pairs / slot','mean CPU ms / slot']):
        for shift,series,label,color in [(-.18,full,'Full','#6B7280'),(.18,inc,'Cached','#387EBC')]:
            marks=ax.bar(np.arange(3)+shift,[float(r[field]) for r in series],width=.35,color=color,label=label)
            ax.bar_label(marks,fmt='%.1f' if field=='graph_pair_evals' else '%.3f',padding=4,fontsize=9)
        ax.set_xticks(range(3),['Hard','Pairwise','Aggregate']);ax.set_ylabel(unit)
        ax.set_title(title,loc='left',fontweight='bold',fontsize=12);ax.set_ylim(0,ax.get_ylim()[1]*1.15);tidy(ax)
    handles,names=axes[0].get_legend_handles_labels();fig.legend(handles,names,ncol=2,loc='lower center',bbox_to_anchor=(.5,.08),frameon=False)
    save(fig,'cache_all_conditions.png','Candidate-pair reuse under all three conditions',
         'Default-C | candidate reuse probability 0.8 | 3 seeds x 50 slots, replayed 3 times',
         'All matched quality metrics and solver profiles agree. Fewer relation evaluations do not guarantee lower CPU time.',top=.85,bottom=.22)
    fig,axes=plt.subplots(1,2,figsize=(12,5.5))
    prof=[data[('default-c-higher_order-reuse0.8-incremental',a)] for a in ALGS]
    for ax,field,title in zip(axes,['mac_ops','reduction_ops'],['MAC-equivalent accounting','Reduction entries']):
        marks=ax.barh(LABELS,[float(r[field]) for r in prof],color=COLORS)
        ax.invert_yaxis();ax.bar_label(marks,fmt='%.0f',padding=4,fontsize=9)
        ax.set_xlim(0,max(float(r[field]) for r in prof)*1.2)
        ax.set_title(title,loc='left',fontweight='bold');ax.set_xlabel('modeled units per slot');tidy(ax)
    save(fig,'direct_workload_counts.png','Direct workload views expose different operators',
         'Default-C | aggregate condition | reuse 0.8, incremental | 150 profile instances per algorithm',
         'Columns overlap: do not add them together. WDR row sums and Mask Boolean products are not measured floating-point MACs.',top=.84,bottom=.14)
    fig,ax=plt.subplots(figsize=(11,5.8))
    cases=['toy-hard_binary','default-a-hard_binary','default-c-hard_binary']
    for i,(alg,label,color) in enumerate(zip(ALGS,LABELS,COLORS)):
        ax.bar(np.arange(3)+(i-1.5)*.19,[float(data[(c,alg)]['runtime_ms']) for c in cases],width=.18,color=color,label=label)
    ax.set_xticks(range(3),['Toy: 5 users / 12 PRBs','Default-A: 10 / 24','Default-C: 20 / 52'])
    ax.set_ylabel('mean solver CPU ms / slot');ax.legend(ncol=4,frameon=False,loc='upper left');tidy(ax)
    save(fig,'cpu_configured_sizes.png','CPU observations at three configured sizes',
         'Hard conditions, full construction | 3 repetitions | four retained heuristics',
         'Candidate counts and graph structure change together. These points are not an empirical asymptotic scaling law.',top=.85,bottom=.14)

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    scheduling();coordination();tradeoff();toy_illustrations();computation()
    print('Wrote ten expanded figures to reports/figures.')

if __name__=='__main__':main()
