"""Static code, existing calibration samples and already-exported temporal data.
No import of the training project and no model load or environment execution.
"""
import ast,csv,hashlib,json,math,re,statistics,tarfile
from collections import defaultdict
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PKG=Path('E:/Codex/projects/case69-round3-module-screening-20261115/repo/september_original_retune/package')
R4=Path('E:/Codex/projects/case69-round4-kaggle-20261126')
RETRO=Path('E:/Codex/projects/safe-graph-fed-research-retrospective-20261015')
MAN=[];CHECKS=[]
def source(p,member=''):
    p=Path(p)
    if member:
        with tarfile.open(p) as t:data=t.extractfile(member).read()
    else:data=p.read_bytes()
    key=str(p)+'::'+member
    old=next((m for m in MAN if m['identity']==key),None)
    if old:return old['source_id'],data
    sid=f'M{len(MAN)+1:03}'
    MAN.append(dict(source_id=sid,identity=key,local_path=str(p),member=member,bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
      git_blob_sha1=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()))
    return sid,data
def js(p,member=''):
    sid,b=source(p,member);return sid,json.loads(b)
def csvout(name,rows):
    rows=list(rows)
    with (ROOT/'tables'/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def check(label,ok,detail=''):
    CHECKS.append(dict(check=label,pass_=bool(ok),detail=detail))
    if not ok:raise AssertionError((label,detail))
def temporal():
    base=PKG/'12_causal_diagnostics/evidence/current'
    for n in ['TEMPORAL_AREA_RISK.csv','DEVICE_Q_DELTAQ.csv','ALL_ENDPOINTS.csv','SEED_METRICS.csv']:source(base/n)
    t=pd.read_csv(base/'TEMPORAL_AREA_RISK.csv');e=pd.read_csv(base/'ALL_ENDPOINTS.csv');q=pd.read_csv(base/'DEVICE_Q_DELTAQ.csv')
    ids=['candidate','seed','mode','k','repeat','scene_id']
    t['violations']=t.low_bus_time_count+t.high_bus_time_count
    g=t.groupby(ids).agg(v=('violations','sum'),n=('normal_bus_time_count','sum'),day=('area_day_mean_cost_contribution_normal_pf','sum'),mc=('area_gamma09_cost_contribution_normal_pf','sum'))
    j=e.set_index(ids).join(g,validate='one_to_one')
    check('temporal_all_1500_endpoints_present',len(j)==1500 and not j[['v','n','day','mc']].isna().any().any())
    for label,calc,ref in [('violation',j.v/j.n,j.bus_time_violation_frequency),('day_cost',j.day,j.safety_day_mean),('gamma09_cost',j.mc,j.safety_mc_gamma09)]:
        err=float((calc-ref).abs().max());check('temporal_sum_'+label,err<1e-12,str(err))
    qg=q.groupby(ids).agg(dq=('delta_q_abs_sum','sum'),abs_q=('executed_q_abs_sum','sum'))
    jq=e.set_index(ids).join(qg,validate='one_to_one')
    for col,ref in [('dq','executed_q_mvar_device_delta_l1_sum'),('abs_q','executed_q_mvar_abs_sum')]:
        err=float((jq[col]-jq[ref]).abs().max());check('device_sum_'+col,err<1e-9,str(err))
    # Equal-weight within seed; then equal-weight between training seeds.
    t=t[(t['mode']=='explicit_noise')&(t.k==0)].copy()
    columns=['violations','area_day_mean_cost_contribution_normal_pf','area_gamma09_cost_contribution_normal_pf']
    seed_window=t.groupby(['candidate','seed','time_window'])[columns].sum()
    denominators=seed_window.groupby(['candidate','seed']).transform('sum')
    shares=seed_window/denominators
    shares.reset_index().to_csv(ROOT/'tables/temporal_seed_shares.csv',index=False,encoding='utf-8-sig')
    summary=shares.groupby(['candidate','time_window']).agg(['mean','min','max'])
    summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(ROOT/'tables/temporal_window_summary.csv',index=False,encoding='utf-8-sig')
    area=t.groupby(['candidate','seed','area'])[columns].sum();area=area/area.groupby(['candidate','seed']).transform('sum')
    ag=area.groupby(['candidate','area']).mean();ag.reset_index().to_csv(ROOT/'tables/region_risk_shares.csv',index=False,encoding='utf-8-sig')
    # Re-aggregate old 150 seed means from their 1500 episodes independently.
    seeds=pd.read_csv(base/'SEED_METRICS.csv');means=e.groupby(['candidate','seed','mode','k']).mean(numeric_only=True)
    sj=seeds.set_index(['candidate','seed','mode','k'])
    for field in ['bus_time_violation_frequency','cvar90_voltage_cost','active_loss_mw_mean_normal_pf','executed_q_mvar_device_delta_l1_sum']:
        err=float((means[field]-sj[field]).abs().max());check('150_seed_reaggregation_'+field,err<1e-9,str(err))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.4))
    for ax,c in zip(axes,['s0_tuned','full_a_current']):
        v=summary.loc[c];x=list(range(4))
        ax.bar([k-.2 for k in x],v['violations_mean']*100,.2,label='越限事件占比')
        ax.bar(x,v['area_day_mean_cost_contribution_normal_pf_mean']*100,.2,label='全天成本占比')
        ax.bar([k+.2 for k in x],v['area_gamma09_cost_contribution_normal_pf_mean']*100,.2,label='起点折扣成本占比')
        ax.set_xticks(x,['0—23','24—47','48—71','72—95']);ax.set_title(c);ax.set_ylabel('占比（%）');ax.set_xlabel('时步窗口');ax.grid(axis='y',alpha=.2)
    handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=3,bbox_to_anchor=(.5,-.01))
    fig.suptitle('已有 5 种子诊断：风险发生时段与起点折扣成本的权重不同\n先在种子内计算占比，再等权汇总；不是 Round3/4 新实验',fontsize=12)
    fig.tight_layout(rect=[0,.07,1,.94]);fig.savefig(ROOT/'figures/time_objective_mismatch.png',dpi=180);plt.close(fig)

def calibration():
    paths=list((PKG/'09_september_retune/verification').glob('cost_calibration_p0*epoch080.json'))
    paths+=list((PKG/'09_september_retune/results/lambda_balance_e200_archive_replay_v1/cost').glob('*/cost_calibration.json'))
    rows=[]
    for p in paths:
        sid,d=js(p)
        if 'samples' not in d:continue
        samples=d['samples'];scenes=defaultdict(list)
        for s in samples:scenes[s['scene_id']].append(s)
        maxerr=0
        for scene,ss in scenes.items():
            ss=sorted(ss,key=lambda x:x['step_in_scene']);acc=0
            for s in reversed(ss):
                acc=float(s['safety_cost_t'])+.9*acc
                maxerr=max(maxerr,abs(acc-float(s['mc_gamma09'])))
        check('calibration_discount_recomputed_'+sid,maxerr<1e-12,str(maxerr))
        for scope,ss in [('episode_start',[s for s in samples if s['step_in_scene']==1]),('all_times',samples)]:
            q=[s['cost_q'] for s in ss];mc=[s['mc_gamma09'] for s in ss];err=[a-b for a,b in zip(q,mc)]
            mae=statistics.fmean(abs(x) for x in err);bias=statistics.fmean(err)
            check('calibration_mae_'+sid+scope,math.isclose(mae,d[scope]['mae'],rel_tol=1e-11,abs_tol=1e-13))
            rows.append(dict(source_id=sid,source_file=str(p),scope=scope,n_correlated_samples=len(ss),independent_training_seeds=1,
              q_mean=statistics.fmean(q),mc_mean=statistics.fmean(mc),mae=mae,bias=bias,negative_q_count=sum(x<0 for x in q),
              nominal_budget=.0011929982555374692,mae_over_budget=mae/.0011929982555374692,not_a_cross_policy_fit_comparison=True))
    csvout('cost_calibration_recomputed.csv',rows)

def static_audit():
    r3=PKG/'14_module_screening_20261115';r4=R4/'september_original_retune/package/15_twinq_safety_20261126'
    sid3,p3=js(r3/'experiment_plan.json');sid4,p4=js(r4/'experiment_plan.json')
    check('R3_R4_declared_fixed_recipe_equal',p3['fixed_recipe']==p4['fixed_recipe'])
    invariants=[]
    for n in ['runtime/r3_learning.py','runtime/r3_graph.py']:
        sa,a=source(r3/n);sb,b=source(R4/'september_original_retune/package/14_module_screening_20261115'/n)
        check('R3_R4_inherited_'+n,a==b)
        invariants.append({'item':n,'comparison':'identical inherited bytes','source_ids':[sa,sb]})
    arc=next((R4/'resume-20261127/final').glob('campaign_snapshot*.tar.gz'))
    sid,d=js(arc,'engineering/r4_preflight_1795762760470858454/physics/REPORT.json')
    physics={'source_id':sid,'status':d['status'],'trajectory_count':d['trajectory_count'],'steps_per_trajectory':d['steps_per_trajectory'],
      'stress_cases':len(d['stress']),'max_absolute_errors':d['max_absolute_errors'],'limits':d['limits'],
      'interpretation':'Good agreement on checked physical trajectories; not proof of identical CPU/GPU training outcomes.'}
    files={
      'environment_reward':PKG/'01_training_code/02_case69实验原版/project/source/env_69.py',
      'safety_cost':PKG/'01_training_code/02_case69实验原版/project/source/safety_cost.py',
      'cost_value':PKG/'01_training_code/02_case69实验原版/project/source/safe_rl_cost_critic.py',
      'actor_federation':PKG/'01_training_code/02_case69实验原版/project/dynamic_actor_federation.py',
      'federation_optimizer':PKG/'01_training_code/02_case69实验原版/project/dynamic_actor_optimizer.py',
      'r3_learning':r3/'runtime/r3_learning.py', 'r4_training':r4/'runtime/train_gnn.py','r4_twinq':r4/'runtime/r4_twinq.py',
      'r2_profile':PKG/'13_causal_followup_20261114/round2_profile.py'}
    patterns={'environment_reward':['p_loss_val =','for i, area_buses','raw_reward =','rewards.append'],
     'safety_cost':['SAFETY_COST_DEFINITION_ID','def compute_voltage','np.mean'],
     'cost_value':['detach()','mix_component','joint_cost_from_components','cost_value_update','mse_loss'],
     'actor_federation':['SHARED_ACTOR_KEYS','l2.weight','l3.weight'],
     'federation_optimizer':['moment','def '],
     'r3_learning':['class IndependentCostCritic','raw =','self.encoder(raw)','proximal_shared_penalty','class Round3FederationController'],
     'r4_training':['b_rew.sum','loss_actor_reward =','loss_actor_entropy =','joint_cost_for_actor(','constrained_actor_objective(','COMPLETE_EPISODE_START_REPLAY'],
     'r4_twinq':['def clipped_complete_reward','torch.minimum','def mean_twin_td_loss'],
     'r2_profile':['effective.update(frozen','topology_seed=','safe_rl_dual_sampling_semantics']}
    excerpts=[]
    for role,p in files.items():
        sid,b=source(p);lines=b.decode('utf-8-sig').splitlines()
        for i,line in enumerate(lines,1):
            if any(s in line for s in patterns[role]):excerpts.append(dict(role=role,source_id=sid,file=str(p),line=i,text=line.strip()))
    csvout('code_evidence_lines.csv',excerpts)
    # Register original historical closure/report documents, without copying them.
    docs=[]
    for p in sorted((RETRO/'sources').glob('S[0-9][0-9].md')):
        text=p.read_text(encoding='utf-8-sig');m=re.search(r'原文件：.*?<([^>]+)>',text)
        if not m:continue
        original=Path(m.group(1))
        if original.is_file() and original.suffix.lower() in ['.md','.json','.csv','.txt'] and original.stat().st_size<2_000_000:
            sid,_=source(original);docs.append(dict(old_evidence_id=p.stem,source_id=sid,path=str(original)))
    csvout('historical_source_crosswalk.csv',docs)
    for p in [PKG/'12_causal_diagnostics/evidence/current/ROOT_CAUSE_REPORT.md',r3/'evidence/cpu_20261116/final_report/REPORT_ZH.md',
      PKG/'13_causal_followup_20261114/analysis_artifacts/REPORT_ZH.md',r4/'MAINLINE_PLAN.md',
      PKG/'09_september_retune/verification/negative_cost_q_followup_recovered.md',
      PKG/'09_september_retune/verification/cost_calibration_epoch080_comparison.md',
      PKG/'11_single_gpu_fullcuda/verification/mixed22/FROZEN_MECHANISM_SELECTION.json']:
        source(p)
    result={'fixed_recipe_equal':True,'fixed_recipe_source_ids':[sid3,sid4],'inherited_mechanisms':invariants,'r4_physics':physics,
      'gamma09_weights':{str(t):.9**t for t in [0,10,24,48,72,95]},
      'complete_source_equivalence_claimed':False,'new_training_steps':0,'checkpoint_payloads_read':0}
    (ROOT/'evidence/static_mechanism_audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    temporal();calibration();static_audit();csvout('mechanism_source_manifest.csv',MAN)
    (ROOT/'evidence/mechanism_checks.json').write_text(json.dumps({'passed':all(x['pass_'] for x in CHECKS),'checks':CHECKS},ensure_ascii=False,indent=2),encoding='utf-8')
    print('MECHANISM_PASS',len(CHECKS),'checks',len(MAN),'sources')
if __name__=='__main__':main()
