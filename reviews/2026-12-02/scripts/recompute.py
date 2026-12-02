"""Read existing small records only. Never load checkpoints, replay, or train.
Writes derived audit tables and figures into this analysis directory.
"""
from __future__ import annotations
import csv, hashlib, io, itertools, json, math, statistics, tarfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RETRO = Path('E:/Codex/projects/safe-graph-fed-research-retrospective-20261015')
REPO = Path('E:/Codex/projects/case69-round3-module-screening-20261115/repo')
PKG = REPO/'september_original_retune/package'
R2 = PKG/'13_causal_followup_20261114'
R3 = PKG/'14_module_screening_20261115'
R4 = Path('E:/Codex/projects/case69-round4-kaggle-20261126')
OLD = Path('E:/Codex/projects/sac-rf-three-case-experiment-archive')
H144 = Path('C:/Users/ASUS/Desktop/case69_成果梳理与Reward讨论_20260908/01_数据与实验矩阵/已完成实验_逐种子数据_144行.csv')
METRICS = {'violation':'bus_time_violation_frequency', 'cvar':'cvar90_voltage_cost',
 'loss':'active_loss_mw_mean_normal_pf','dq':'executed_q_mvar_device_delta_l1_sum',
 'depth':'mean_violation_magnitude_pu_normal_pf'}
SOURCES = {}
CHECKS = []
RECORDS = []

def sha(data): return hashlib.sha256(data).hexdigest()
def register(path, data=None, member=''):
    path = Path(path)
    data = path.read_bytes() if data is None else data
    key = str(path) + ('::'+member if member else '')
    if key not in SOURCES:
        SOURCES[key] = dict(source_id=f'E{len(SOURCES)+1:03}',local_path=str(path),member=member,
          bytes=len(data),sha256=sha(data),git_blob_sha1=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest(),
          origin='existing_local_file' if not member else 'existing_local_archive_text_member',github_url='',verification='local_bytes_hashed')
    return SOURCES[key]['source_id'], data
def readcsv(path):
    sid,data=register(path)
    return sid,list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
def readjson(path):
    sid,data=register(path);return sid,json.loads(data)
def writecsv(name,rows):
    rows=list(rows)
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (ROOT/'tables'/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def check(name,ok,detail=''):
    CHECKS.append(dict(check=name,pass_=bool(ok),detail=detail))
    if not ok: raise AssertionError((name,detail))
def num(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None
def mean(v):return statistics.fmean(v)
def sd(v):return statistics.stdev(v) if len(v)>1 else None

def add_rows(rows,sid,study,stage,case='69',arm='candidate_id',seed='seed',split='development',mode='deterministic',aliases=None):
    aliases=aliases or METRICS
    for lineno,r in enumerate(rows,2):
        condition=r.get('condition',r.get('evaluation_condition','nominal'))
        if isinstance(condition,str) and condition.startswith('{'):
            condition=json.loads(condition).get('id',condition)
        row=dict(study=study,training_stage=stage,case=str(r.get('case',r.get('feeder',case))),
          arm=r[arm],seed=str(r[seed]),split=r.get('split',split),
          condition=condition,mode=r.get('mode',mode),
          epoch=r.get('epoch',r.get('completed_epochs','')),source_id=sid,source_line=lineno,
          checkpoint_sha256=r.get('checkpoint_sha256',r.get('result_checkpoint_sha256','')),
          config_sha256=r.get('candidate_config_sha256',''),source_sha256=r.get('execution_source_sha256',''),
          scientific_valid=r.get('scientific_valid',r.get('result_available','not_recorded_in_this_table')),
          pf_failure_count=r.get('pf_failure_count',r.get('power_flow_failure_count',r.get('PF_failure_count',r.get('PF_failure','')))),
          invalid_action_count=r.get('invalid_action_count',''),episode_count=r.get('episode_count',''))
        for short,key in aliases.items():row[short]=num(r.get(key))
        RECORDS.append(row)

def ingest():
    # Original 144-row index verified against all five original source CSV hashes and source rows.
    sid,old=readcsv(H144)
    for src in sorted({r['source_csv'] for r in old}):
        src_path=Path(src.replace('\\\\','/').replace('\\','/'))
        rsid,raw=readcsv(src_path)
        subset=[r for r in old if r['source_csv']==src]
        check('144_original_sha_'+src_path.name,{r['source_sha256'] for r in subset}=={SOURCES[str(src_path)]['sha256']})
        for r in subset:
            rr=raw[int(r['source_line'])-2]
            pk=next(k for k in ['primary','bus_time_voltage_violation_rate','bus_time_voltage_violation'] if k in rr)
            check('144_primary_'+r['study_id']+'_'+r['feeder']+'_'+r['arm']+'_'+r['seed'],float(rr[pk])==float(r['primary']))
            for index_key,raw_keys in [('continuous_cost',['continuous_cost','continuous_safety_cost']),('CVaR90',['CVaR90','cvar90_voltage_cost','cvar90']),('active_loss',['active_loss','active_power_loss']),('control_cost',['control_cost'])]:
                rk=next(k for k in raw_keys if k in rr)
                check('144_'+index_key+'_'+r['study_id']+'_'+r['feeder']+'_'+r['arm']+'_'+r['seed'],math.isclose(float(rr[rk]),float(r[index_key]),rel_tol=1e-12,abs_tol=1e-15))
        for r in subset:
            add_rows([r],rsid,r['study_id'],'historical',case=r['feeder'],arm='arm',split='historical_fixed_scenes',mode='historical_deterministic',
              aliases={'violation':'primary','depth':'continuous_cost','cvar':'CVaR90','loss':'active_loss','legacy_control_cost':'control_cost'})
            RECORDS[-1].update(source_line=int(r['source_line']),checkpoint_sha256=r['checkpoint_sha256_as_recorded_not_rehashed'],
              region_identity=r['regional_partition'],action_dims=r['action_dims'],region_sha256=r['region_sha256'],checkpoint_local_exists=Path(r['checkpoint'].replace('\\\\','/')).is_file())
    sid,rows=readcsv(OLD/'code_and_data/02_final_results/three_cases_results_by_seed.csv')
    check('36_completed',len(rows)==36 and all(r['status']=='COMPLETED' and r['result_checkpoint_epoch']=='200' for r in rows))
    add_rows(rows,sid,'SAC_RF_36','historical',arm='arm',split='historical_common20',mode='historical_protocol')
    # R2 raw endpoint exports, not rounded presentation tables.
    for group,filename,stage in [('structure','seed_endpoints.csv','development'),('gfs','seed_endpoints.csv','development'),('confirmation','confirmation_seed_endpoints.csv','confirmation')]:
        sid,rows=readcsv(R2/'evidence/current/analysis'/group/filename)
        add_rows(rows,sid,'R2_'+group,stage)
    for filename in ['stress_seed_endpoints.csv','noise_seed_endpoints.csv']:
        sid,rows=readcsv(R2/'analysis_artifacts/sensitivity'/filename)
        add_rows(rows,sid,'R2_sensitivity','confirmation')
    # R3 combination table subsumes the 18 initial models: no duplicate ingestion.
    sid,rows=readcsv(R3/'evidence/cpu_20261116/development_with_combinations/analysis/development/seed_endpoints.csv')
    add_rows(rows,sid,'R3','development')
    sid,rows=readcsv(R3/'evidence/cpu_20261116/final_report/seed_endpoints.csv')
    add_rows(rows,sid,'R3','confirmation')
    # Read ONLY small text members from an already-existing local final archive.
    arc=next((R4/'resume-20261127/final').glob('campaign_snapshot*.tar.gz'))
    sid,_=register(arc)
    check('R4_archive_known_digest',SOURCES[str(arc)]['sha256']=='1e88a37d57e2c5b911f3a4b89aced9d360219c8731c1c51708a2399c039a17c3')
    with tarfile.open(arc) as t:
        for stage in ['development','confirmation']:
            member=f'analysis/{stage}/seed_endpoints.csv'
            data=t.extractfile(member).read();sid,_=register(arc,data,member)
            rows=list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))
            add_rows(rows,sid,'R4',stage)
        _,pbytes=register(arc,t.extractfile('plan_lock.json').read(),'plan_lock.json')
        plan=json.loads(pbytes)
        (ROOT/'evidence/r4_plan_identity.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    keys=[tuple(r.get(k,'') for k in ['study','training_stage','case','arm','seed','split','condition','mode','epoch']) for r in RECORDS]
    check('unique_normalized_endpoint_identity',len(keys)==len(set(keys)),f'{len(keys)} endpoints')
    writecsv('seed_endpoints_normalized.csv',RECORDS)

def pairs_for(study,arms):
    rows=[r for r in RECORDS if r['study']==study]
    result=[]
    for ref,cand in arms:
        idx={tuple(r[k] for k in ['training_stage','case','split','condition','mode','epoch','seed']):r for r in rows if r['arm']==ref}
        for r in rows:
            key=tuple(r[k] for k in ['training_stage','case','split','condition','mode','epoch','seed'])
            if r['arm']!=cand or key not in idx:continue
            a=idx[key]
            for metric in [*METRICS,'legacy_control_cost']:
                if r.get(metric) is None or a.get(metric) is None:continue
                result.append({**{k:r[k] for k in ['study','training_stage','case','split','condition','mode','epoch','seed']},
                   'reference':ref,'candidate':cand,'metric':metric,'reference_value':a[metric],'candidate_value':r[metric],
                   'delta':r[metric]-a[metric],'relative_percent':100*(r[metric]/a[metric]-1) if a[metric]!=0 else None,
                   'source_id':r['source_id'],'reference_source_line':a['source_line'],'candidate_source_line':r['source_line']})
    return result

def summarize(pairs):
    groups=defaultdict(list)
    keys=['study','training_stage','case','split','condition','mode','epoch','reference','candidate','metric']
    for r in pairs:groups[tuple(r[k] for k in keys)].append(r)
    out=[]
    for key,rs in groups.items():
        check('unique_seeds_in_pair_'+'|'.join(map(str,key)),len({r['seed'] for r in rs})==len(rs))
        d=[r['delta'] for r in rs];a=mean([r['reference_value'] for r in rs]);b=mean([r['candidate_value'] for r in rs])
        out.append({**dict(zip(keys,key)),'n_seeds':len(rs),'reference_mean':a,'candidate_mean':b,'delta_mean':mean(d),'delta_sample_sd':sd(d),
          'relative_percent':100*(b/a-1) if a!=0 else None,'lower_seeds':sum(x<0 for x in d),'higher_seeds':sum(x>0 for x in d),
          'equal_seeds':sum(x==0 for x in d),'worst_delta':max(d),'best_delta':min(d),
          'worst_relative_percent':max((r['relative_percent'] for r in rs if r['relative_percent'] is not None),default=None)})
    return out

def compare_all():
    specs={
      'SAFE_R1':[('A','B'),('A','C'),('B','C')], 'BINDING_P03R1':[('A','B'),('A','C'),('B','C')],
      'FED_R1':[('F0','F1'),('F1','F2'),('F2','F3'),('F0','F3')],
      'GNN_R4':[('G0','G1'),('G0','G2'),('G0','G3'),('G2','G3')],
      'MULTIFEEDER_REACTIVE':[('G0','G2')],
      'SAC_RF_36':[('S0','S1'),('S0','P0'),('S1','P1'),('P0','P1'),('S0','P1')],
      'R3':[('ANCHOR000',a) for a in sorted({r['arm'] for r in RECORDS if r['study']=='R3'}) if a!='ANCHOR000'],
      'R4':[('SINGLE_ANCHOR','SINGLE_S_INDEPENDENT'),('SINGLE_ANCHOR','TWIN_ANCHOR'),('SINGLE_ANCHOR','TWIN_S_INDEPENDENT'),('TWIN_ANCHOR','TWIN_S_INDEPENDENT'),('SINGLE_S_INDEPENDENT','TWIN_S_INDEPENDENT')],
    }
    for study in ['R2_structure','R2_gfs','R2_confirmation','R2_sensitivity']:
        arms=sorted({r['arm'] for r in RECORDS if r['study']==study})
        ref= next((a for a in arms if ('C0B0_A005_' in a and '_COST0' in a)),None) if study=='R2_structure' else next((a for a in arms if 'G0F0S0_COST1' in a or a=='ANCHOR000'),None)
        if ref:specs[study]=[(ref,a) for a in arms if a!=ref]
        if study in ['R2_confirmation','R2_sensitivity']:
            native=next((a for a in arms if 'C0B0_A005_' in a and '_COST0' in a),None)
            if native:specs[study]+=[(native,a) for a in arms if a!=native]
    pairs=[r for study,arms in specs.items() for r in pairs_for(study,arms)]
    sums=summarize(pairs)
    writecsv('paired_seed_differences.csv',pairs);writecsv('paired_summary.csv',sums)
    # Respect all metrics and distinguish mean preference from consistency for each seed.
    ids=['study','training_stage','case','split','condition','mode','epoch','reference','candidate']
    gr=defaultdict(dict)
    for r in sums:gr[tuple(r[k] for k in ids)][r['metric']]=r
    sensitivity=[]
    for key,m in gr.items():
        if not {'violation','cvar','loss','dq'}<=m.keys():continue
        for cap in [1,2,5]:
            safety=all(m[k]['delta_mean']<0 for k in ['violation','cvar'])
            econ=all(m[k]['relative_percent'] is not None and m[k]['relative_percent']<=cap for k in ['loss','dq'])
            seed_ok=[]
            seed_rows=defaultdict(dict)
            for p in pairs:
                if tuple(p[k] for k in ids)==key:seed_rows[p['seed']][p['metric']]=p
            for s,sm in seed_rows.items():
                seed_ok.append(all(sm[k]['delta']<0 for k in ['violation','cvar']) and all(sm[k]['relative_percent'] is not None and sm[k]['relative_percent']<=cap for k in ['loss','dq']))
            sensitivity.append({**dict(zip(ids,key)),'cost_cap_percent':cap,'mean_safety_both_improve':safety,'mean_cost_within_cap':econ,'mean_preference_pass':safety and econ,
               'seedwise_pass_count':sum(seed_ok),'n_seeds':len(seed_ok),'not_equivalence_or_significance':True})
    writecsv('tolerance_sensitivity_1_2_5.csv',sensitivity)
    # Original eight-seed inference reproduced separately; do not pool rounds.
    inf=[]
    for ref,cand in [('F0','F1'),('F0','F3'),('F1','F2'),('F2','F3')]:
        ps=[p for p in pairs if p['study']=='FED_R1' and p['reference']==ref and p['candidate']==cand and p['metric']=='violation']
        ds=[p['delta'] for p in ps];obs=abs(mean(ds))
        exact=sum(abs(mean([x*s for x,s in zip(ds,signs)]))>=obs-1e-15 for signs in itertools.product([-1,1],repeat=len(ds)))/(2**len(ds))
        inf.append(dict(reference=ref,candidate=cand,n=len(ds),paired_mean=mean(ds),exact_two_sided_signflip_p=exact))
    writecsv('historical_federation_exact_test.csv',inf)
    return pairs,sums

def federation_events():
    sid,rows=readcsv(R2/'analysis_artifacts/federation/plot_data.csv')
    out=[]
    for r in rows:
        delta=float(r['right'])-float(r['left'])
        check('federation_arithmetic_'+r['event_id']+'_'+r['mode']+'_'+r['metric'],math.isclose(delta,float(r['delta_right_minus_left']),abs_tol=1e-14))
        out.append({**r,'delta_recomputed':delta,'source_id':sid})
    writecsv('federation_same_event_pairs.csv',out)
    groups=defaultdict(list)
    for r in out:groups[r['comparison'],r['mode'],r['metric']].append(r)
    sums=[]
    for (c,mode,m),rs in groups.items():
        ds=[float(r['delta_recomputed']) for r in rs]
        sums.append(dict(comparison=c,mode=mode,metric=m,events=len(rs),independent_training_seeds=len({r['seed'] for r in rs}),
          lower_events=sum(d<0 for d in ds),higher_events=sum(d>0 for d in ds),equal_events=sum(d==0 for d in ds),
          descriptive_event_mean=mean(ds),best_event=min(ds),worst_event=max(ds)))
    writecsv('federation_same_event_summary.csv',sums)

def validate_published(pairs):
    look={tuple(r[k] for k in ['study','training_stage','split','condition','mode','candidate','metric','seed']):r for r in pairs if r['reference'] in ['ANCHOR000','SINGLE_ANCHOR']}
    mapping={v:k for k,v in METRICS.items()}
    for study,path in [('R3',R3/'evidence/cpu_20261116/final_report/paired_seed_summary.csv'),('R4',R4/'resume-20261127/final/paired_seed_summary.csv')]:
        sid,rows=readcsv(path);n=0
        for r in rows:
            short=mapping.get(r['metric'])
            if short is None:continue
            vals=json.loads(r['seed_values'])
            for v in vals:
                key=(study,'confirmation',r['split'],r['condition'],r['mode'],r['candidate_id'],short,str(v['seed']))
                if key not in look:continue
                check('published_delta_'+str(key),math.isclose(look[key]['delta'],v['delta'],abs_tol=1e-13));n+=1
        check(study+'_nonempty_published_verification',n>0,f'{n} per-seed metric differences')

def history_tables():
    for fn in ['版本谱系.csv','实验批次.csv','运行尝试.csv','缺口与冲突.csv']:
        sid,rows=readcsv(RETRO/'csv'/fn)
        for r in rows:r.update(source_id=sid,coverage='historical_index_through_20261015; later archive notes separately dated')
        writecsv('historical_'+fn,rows)
    batches=[]
    groups=defaultdict(list)
    for r in RECORDS:groups[r['study'],r['training_stage']].append(r)
    for (study,stage),rs in groups.items():
        batches.append(dict(study=study,training_stage=stage,endpoint_rows=len(rs),unique_training_identities=len({(r['case'],r['arm'],r['seed']) for r in rs}),
          seeds=';'.join(sorted({r['seed'] for r in rs})),cases=';'.join(sorted({r['case'] for r in rs})),
          source_ids=';'.join(sorted({r['source_id'] for r in rs})),warning='Do not add overlapping R2 sensitivity/confirmation identities; endpoint rows are not new models.'))
    writecsv('analysis_coverage.csv',batches)

def figures(pairs,sums):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'font.size':10})
    # Separate within-round paired effects: never pool the six seeds.
    fig,axs=plt.subplots(1,4,figsize=(13.6,4.2))
    labels={'violation':'越限率（百分点）','cvar':'CVaR90（原成本单位）','loss':'网损（kW）','dq':'累计 ΔQ（Mvar）'}
    for ax,(metric,label) in zip(axs,labels.items()):
        scale={'violation':100,'loss':1000}.get(metric,1)
        for j,(st,cand) in enumerate([('R3','S_independent'),('R4','SINGLE_S_INDEPENDENT')]):
            values=[p['delta']*scale for p in pairs if p['study']==st and p['training_stage']=='confirmation' and p['split']=='holdout' and p['condition']=='nominal' and p['mode']=='deterministic' and p['candidate']==cand and p['metric']==metric]
            ax.scatter(np.full(len(values),j)+np.linspace(-.08,.08,len(values)),values,s=42,color=['#1e7490','#b55d34'][j]);ax.scatter(j,mean(values),marker='D',color='black',s=44,zorder=4)
        ax.axhline(0,color='#888',lw=1);ax.set_xticks([0,1],['Round3','Round4']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
    fig.suptitle('独立安全模块相对各轮匹配基准：3 个种子分别显示，黑菱形为均值\n负值表示改善；两轮种子、留出场景和训练后端不同，不构成跨轮配对',fontsize=12)
    fig.tight_layout();fig.savefig(ROOT/'figures/r3_r4_safety_paired.png',dpi=180);fig.savefig(ROOT/'figures/r3_r4_safety_paired.svg');plt.close(fig)
    keep=[r for r in sums if r['study']=='SAC_RF_36' and r['reference']=='S0' and r['candidate']=='P0' and r['metric'] in ['violation','loss','dq']]
    fig,axs=plt.subplots(1,3,figsize=(11,3.8))
    for ax,metric in zip(axs,['violation','loss','dq']):
        rs=sorted([r for r in keep if r['metric']==metric],key=lambda r:int(r['case']))
        vals=[r['delta_mean']*({'violation':100,'loss':1000}.get(metric,1)) for r in rs]
        ax.bar([r['case'] for r in rs],vals,color=['#b45c3b' if v>0 else '#217e85' for v in vals]);ax.axhline(0,color='#888',lw=1);ax.set_title(labels[metric]);ax.set_xlabel('算例');ax.grid(axis='y',alpha=.2)
    fig.suptitle('九月原始完整方法 P0 − 原生 S0：同批同种子比较（n=3）\n协议与后续 Round2—4 不同；越限率基准为零时只报告绝对差')
    fig.tight_layout();fig.savefig(ROOT/'figures/original_p0_minus_s0.png',dpi=180);plt.close(fig)

def main():
    for name in ['tables','figures','evidence']:(ROOT/name).mkdir(exist_ok=True)
    ingest();pairs,sums=compare_all();federation_events();validate_published(pairs);history_tables();figures(pairs,sums)
    writecsv('source_manifest.csv',SOURCES.values())
    (ROOT/'evidence/recalculation_checks.json').write_text(json.dumps({'passed':all(x['pass_'] for x in CHECKS),'checks':CHECKS,'normalized_endpoints':len(RECORDS),'paired_seed_metric_rows':len(pairs),'comparison_rows':len(sums),'weights_loaded':0,'training_steps':0},ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'sources':len(SOURCES),'endpoints':len(RECORDS),'paired_rows':len(pairs),'summary_rows':len(sums),'checks':len(CHECKS)},ensure_ascii=False))
if __name__=='__main__':main()
