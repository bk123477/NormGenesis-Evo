"""Render verified offline audit numbers into paper tables and scientific figures."""
import json
from pathlib import Path
import statistics as stats
from scripts.cloud import backup,run

ANALYSIS=Path('outputs/review-upgrade/paper-analysis-v3')
OUT=Path('paper/generated')
MODELS={'qwen35-4b':'Qwen 4B','olmo3-7b':'OLMo 7B'}
JUDGES={'qwen/qwen3.8-flash':'Q','nvidia/nemotron-3.5-lightning':'N'}
CONTRASTS={'evo-vs-memory':'Full vs memory','history-training':'History training','history-input':'History input','retrieved-input':'Full vs retrieval','oracle-input':'Full vs oracle','evo-vs-base':'Full vs base','base-retrieval':'Base full vs retrieval','base-no-history':'Base full vs no input','base-oracle':'Base full vs oracle'}


def f(x):return f'{x:.3f}'
def ci(x):return f'[{x[0]:.3f}, {x[1]:.3f}]'
def save(name,text):(OUT/name).write_text(text+'\n')


def legacy_tables():
    registry=Path('outputs/cloud-results-extra/combined-socialdial.json')
    studies={};provenance={'registry_sha256':run.sha(registry),'studies':{}}
    for model,folder in json.loads(registry.read_text())['models'].items():
        p=Path(folder);expected=json.loads((p/'backup-manifest.json').read_text())['files'];actual=backup.hashes(p)
        if any(actual.get(k)!=v for k,v in expected.items()):raise ValueError('Legacy GPU backup changed')
        additions=set(actual)-set(expected)
        if {x.split('/')[0] for x in additions}-{'human-packets','local-comparisons','local-judgments','summary.json'}:
            raise ValueError('Unexpected legacy backup additions')
        social=json.loads((p/'socialdial-summary.json').read_text())['scores']
        report=json.loads((p/'summary.json').read_text())
        assert all(x['items']==119 and 0<=x['accuracy']<=1 for x in social.values())
        assert all(x['scenarios']==38 and 0<=x['adapted_accuracy_at_1']<=1 for x in report['losona_scores'].values())
        studies[model.split('@')[0]]={'socialdial':social,'losona':report['losona_scores'],'contrasts':report['losona_comparisons']}
        provenance['studies'][model]={'folder':str(p),'remote_files_verified':len(expected),'local_additions':len(additions),
            'local_report_sha256':run.sha(p/'summary.json'),'socialdial_sha256':run.sha(p/'socialdial-summary.json'),
            'remote_manifest_sha256':run.sha(p/'backup-manifest.json')}
    assert len(studies)==6
    models=['Qwen/Qwen3.5-2B','Qwen/Qwen3.5-4B','Qwen/Qwen3.5-9B','allenai/Olmo-3-7B-Instruct','google/gemma-4-12B-it','LGAI-EXAONE/EXAONE-4.5-33B']
    sources={'base':'Base','evo':'Evo','memory_only':'Memory','evo_no_history':'No-history training','evo_context_free':'Context-free','state_only':'State-only','static':'Static','normgenesis':'NormGenesis','normdial':'NormDial','soda':'SODA'}
    rows=[]
    for source,label in sources.items():
        values=[f(studies[m]['socialdial'][source]['accuracy']) if source in studies[m]['socialdial'] else '--' for m in models]
        rows.append(label+' & '+' & '.join(values)+r' \\')
    header=r'Source & Qwen 2B & Qwen 4B & Qwen 9B & OLMo 7B & Gemma 12B & EXAONE 33B\\\midrule'
    save('legacy_socialdial.tex',r'\begin{table*}[t]\centering\small\begin{tabular}{lrrrrrr}\toprule'+'\n'+header+'\n'+'\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{All available earlier API-data SocialDial accuracy scores on 119 Chinese items. External names identify training corpora, not reproduced end-to-end methods. A dash means unrun. Full/Memory targets, language eligibility, training exposure, and quantization differ.}\label{tab:legacy-sources}\end{table*}''')
    rows=[]
    for source,label in sources.items():
        for prompt,short in [('naive','H'),('no_history','No H'),('norm_informed','Norm')]:
            key=f'{source}-{prompt}'
            values=[f(studies[m]['losona'][key]['adapted_accuracy_at_1']) if key in studies[m]['losona'] else '--' for m in models]
            rows.append(label+' & '+short+' & '+' & '.join(values)+r' \\')
    save('legacy_losona.tex',r'\begin{table*}[t]\centering\small\begin{tabular}{llrrrrrr}\toprule'+'\n'+header.replace('Source &','Source & Input &')+'\n'+'\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{All 144 available adapted LoSoNA scores on 38 English scenarios. H: implicit-history prompt; No H: history removed at inference; Norm: explicit norm supplied. These are one-response LLM-judged diagnostics, not official accuracy-at-3. No-history training is distinct from No H input. A dash means unrun. Complete original intervals and contrasts are retained in the generated legacy-observed JSON.}\label{tab:legacy-losona-all}\end{table*}''')
    assert sum(len(x['losona']) for x in studies.values())==144
    save('legacy-observed.json',json.dumps({'studies':studies,'provenance':provenance},ensure_ascii=False,indent=2))


def main():
    backup.verify(ANALYSIS);r=json.loads((ANALYSIS/'analysis.json').read_text());OUT.mkdir(parents=True,exist_ok=True)
    assert len(r['training'])==16 and len(r['transfer'])==56 and len(r['worlds'])==126
    legacy_tables()
    rows=[]
    for m,name in MODELS.items():
        for c in ('full','memory_only'):
            a=next(x for x in r['training'] if x['model']==m and x['condition']==c and x['view']=='history' and x['seed']==41)
            b=next(x for x in r['training'] if x['model']==m and x['condition']==c and x['view']=='no_history' and x['seed']==41)
            rows.append(f'{name} & {"Full" if c=="full" else "Memory"} & {a["examples"]} & {a["input_tokens"]:,} & {b["input_tokens"]:,} & {a["supervised_tokens"]:,} \\\\')
    save('training.tex',r'''\begin{table*}[t]
\centering\small
\begin{tabular}{llrrrr}\toprule
Learner & Source & Targets & History input & No-history input & Supervised tokens\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{Actual world-derived training exposure per seed. Seeds 41 and 42 share these selections. Within a source, history/no-history views have identical targets and supervised-token counts; full/memory sources differ. Each source has 288 candidate turns before length filtering.}
\label{tab:world-training}\end{table*}''')
    rows=[]
    for m,name in MODELS.items():
        for seed in (41,42):
            a=next(x for x in r['transfer'] if x['model']==m and x['seed']==seed and x['contrast']=='evo-vs-memory' and JUDGES[x['judge']]=='Q')
            b=next(x for x in r['transfer'] if x['model']==m and x['seed']==seed and x['contrast']=='evo-vs-memory' and JUDGES[x['judge']]=='N')
            # Seed-specific identity count is reconstructed from the saved packet.
            p=Path(f'outputs/world-ai-judgments/{m}-{seed}-evo-vs-memory/packet/items.jsonl')
            same=sum(x['candidate_A']==x['candidate_B'] for x in map(json.loads,p.read_text().splitlines()))
            rows.append(f'{name} & {seed} & {same}/36 & {f(a["estimate"]["win_rate"])} {ci(a["estimate"]["ci95"])} & {a["included"]} & {f(b["estimate"]["win_rate"])} {ci(b["estimate"]["ci95"])} & {b["included"]} \\\\')
    save('primary.tex',r'''\begin{table*}[t]
\centering\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrrcrcr}\toprule
& & Identical & Q judge: preference [95\% CI] & $n$ & N judge: preference [95\% CI] & $n$\\
Learner & Seed & responses & & & & \\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{Full versus memory-only world-data training, with history at inference. Preference $.5$ is neutral and ties score $.5$. Q: Qwen3.8 Flash; N: Nemotron 3.5 Lightning. $n$ counts retained order-consistent, rateable pairs out of 36. The original country/family bootstrap intervals are exploratory: only three translated topics underlie the nominal nine country-family clusters. All four settings include $.5$ in both judges' intervals.}
\label{tab:world-primary}\end{table*}''')
    rows=[]
    for j,name in JUDGES.items():
        a=r['judge_coverage'][j];n=a['pair_items']
        rows.append(f'{name} & {n:,} & {a["included"]} & {100*a["order_disagreement"]/n:.1f}\\% & {a["unrateable"]} \\\\')
    save('coverage.tex',r'''\begin{table}[t]\centering\small
\begin{tabular}{lrrrr}\toprule
Judge & Pairs & Retained & Order flips & Unrateable\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{Coverage across 28 comparisons. Counts are repeated evaluations of the same 36 contexts, not 1,008 independent scenarios per judge. Unrateable counts refer to order-consistent unrateable pairs.}\label{tab:judge-coverage}\end{table}''')
    rows=[]
    for m,name in MODELS.items():
        for contrast in ('evo-vs-memory','history-training','history-input','retrieved-input','oracle-input','evo-vs-base'):
            values=[]
            for j in JUDGES:
                a=next(x for x in r['pooled_transfer'] if x['model']==m and x['contrast']==contrast and x['judge']==j)
                values.append(f'{a["lower"]["mean"]:.3f}--{a["upper"]["mean"]:.3f}')
            rows.append(f'{name} & {CONTRASTS[contrast]} & {values[0]} & {values[1]} \\\\')
    save('sensitivity.tex',r'''\begin{table*}[t]\centering\small
\begin{tabular}{llcc}\toprule
Learner & Left-hand system/comparison & Q judge & N judge\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{Post-hoc all-order sensitivity bounds. Both display-order scores are averaged; an unrateable vote ranges from 0 to 1. These are missing-vote bounds, not confidence intervals. The estimand averages seeds within country/topic, countries within topic, then the three shared topics. Most contrasts use two seeds; full versus base uses seed 41. Training/input rows compare full-history against the corresponding removal.}\label{tab:order-sensitivity}\end{table*}''')
    rows=[]
    for m,name in MODELS.items():
        for condition in ('full','memory_only','static','shuffled_history','no_interaction'):
            a=[w['final_mean'] for w in r['worlds'] if w['model']==m and w['condition']==condition and w['split']=='test']
            rows.append(f'{name} & {condition.replace("_", " ")} & {f(stats.mean(a))} & {f(min(a))}--{f(max(a))} \\\\')
    save('states.tex',r'''\begin{table}[t]\centering\small\setlength{\tabcolsep}{3pt}
\begin{tabular}{llcc}\toprule
Generator & Condition & Final mean & World range\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{Persistent acceptance after interaction, nine test worlds per row. All start at mean .375. Fixed-state controls remain .375 by construction. These are internal model reports, not correctness or independently assessed norm emergence.}\label{tab:state-summary}\end{table}''')
    # Exhaustive reported contrasts remain in an appendix, including null and adverse effects.
    tables=[]
    for m,name in MODELS.items():
        for seed in (41,42):
            rows=[]
            contrasts=sorted({x['contrast'] for x in r['transfer'] if x['model']==m and x['seed']==seed})
            for c in contrasts:
                values=[]
                for j in JUDGES:
                    a=next(x for x in r['transfer'] if x['model']==m and x['seed']==seed and x['contrast']==c and x['judge']==j)
                    e=a['estimate'];values.extend([f'{f(e["win_rate"])} {ci(e["ci95"])}',str(a['included'])])
                rows.append(f'{CONTRASTS[c]} & {values[0]} & {values[1]} & {values[2]} & {values[3]} \\\\')
            tables.append(r'\begin{table*}[t]\centering\small\begin{tabular}{lcrcr}\toprule'+'\n'+
                r'Contrast & Q preference [95\% CI] & $n$ & N preference [95\% CI] & $n$\\\midrule'+'\n'+ '\n'.join(rows)+
                r'\bottomrule\end{tabular}'+'\n'+r'\caption{All automatic contrasts for '+name+f', training seed {seed}'+r'. Original exploratory intervals and retained counts; $.5$ is neutral. No multiplicity-adjusted significance is claimed.}\end{table*}')
    save('all_transfer.tex','\n'.join(tables))
    final=json.loads(Path('outputs/review-upgrade/world-final-report-v1/report.json').read_text());rows=[]
    assert len(final['behavior_contrasts'])==32
    for filename,a in sorted(final['behavior_contrasts'].items()):
        name=Path(filename).name;m='Qwen 4B' if name.startswith('qwen') else 'OLMo 7B'
        c=name.split('-vs-')[1].split('-judge')[0].replace('_',' ');j='Q' if 'judge1' in name else 'N'
        rows.append(f'{m} & {c} & {j} & {a["scope"]} & {f(a["difference"])} & {ci(a["ci95"])} & {a["paired_worlds"]}/9 \\\\')
    save('all_behavior.tex',r'''\begin{table*}[t]\centering\small\setlength{\tabcolsep}{4pt}
\begin{tabular}{lll l ccr}\toprule
Generator & Full versus & Judge & Scope & $\Delta$ support change & 95\% CI & Worlds\\\midrule
'''+ '\n'.join(rows)+r'''
\bottomrule\end{tabular}
\caption{All exploratory behavioral-label contrasts. Positive values mean a greater pre/post increase in support for the topic's yes answer, not better behavior. Conditional/unclear pairs are excluded. Degenerate intervals with very few retained worlds are not evidence of precision.}\label{tab:all-behavior}\end{table*}''')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'pdf.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.8,4.2));colors=['#2469a0','#be6426']
    labels=[]
    for i,(m,seed) in enumerate((m,s) for m in MODELS for s in (41,42)):
        labels.append(f'{MODELS[m]}, {seed}')
        for j,(judge,letter) in enumerate(JUDGES.items()):
            a=next(x for x in r['transfer'] if x['model']==m and x['seed']==seed and x['contrast']=='evo-vs-memory' and x['judge']==judge)
            e=a['estimate'];mu=e['win_rate'];lo,hi=e['ci95'];y=i+(j-.5)*.18
            ax.errorbar(mu,y,xerr=[[mu-lo],[hi-mu]],fmt='o',color=colors[j],capsize=3,label=f'{letter} judge' if i==0 else None)
    ax.axvline(.5,color='.4',ls='--',lw=1);ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlim(.3,.8)
    ax.set_xlabel('Full preference (order-consistent pairs)');ax.legend(loc='lower right',frameon=False)
    ax.spines[['top','right']].set_visible(False);fig.tight_layout();fig.savefig(OUT/'full_memory.pdf');fig.savefig(OUT/'full_memory.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(6.8,3.8),sharey=True)
    categories=['supports_yes','opposes_yes','conditional','unclear'];colors=['#33816c','#a95c63','#d2ad48','#a5abb0']
    for ax,(m,name) in zip(axes,MODELS.items()):
        for i,j in enumerate(JUDGES):
            c={k:sum(x.get(k,0) for x in r['behavior_label_counts'] if x['model']==m and x['judge']==j and x['phase']=='post') for k in categories}
            assert sum(c.values())==720
            bottom=0
            for k,color in zip(categories,colors):
                v=c[k]/sum(c.values());ax.bar(i,v,bottom=bottom,color=color,label=k.replace('_',' ') if i==0 and m==next(iter(MODELS)) else None);bottom+=v
        ax.set_xticks([0,1],['Q judge','N judge']);ax.set_title(name);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Post-probe label fraction');fig.legend(loc='lower center',ncol=2,frameon=False,fontsize=12,bbox_to_anchor=(.5,0));fig.tight_layout(rect=(0,.24,1,1))
    fig.savefig(OUT/'behavior_labels.pdf');fig.savefig(OUT/'behavior_labels.png',dpi=180);plt.close(fig)
    save('provenance.json',json.dumps({'analysis_sha256':run.sha(ANALYSIS/'analysis.json'),'asset_code_sha256':run.sha(__file__),
        'legacy_observed_sha256':run.sha(OUT/'legacy-observed.json')},indent=2))
    print('Generated measured tables and figures:',OUT)

if __name__=='__main__':main()
