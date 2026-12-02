"""Build local research documents and check reported numbers/source integrity."""
import hashlib
import html
import json
import re
import tarfile
from pathlib import Path
from urllib.parse import unquote

import markdown
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent
checks=[]


def check(name,condition,detail=''):
    checks.append({'check':name,'passed':bool(condition),'detail':detail})
    if not condition: raise AssertionError((name,detail))


def main():
    summary=pd.read_csv(ROOT/'tables/within_round_summary.csv')
    pairs=pd.read_csv(ROOT/'tables/within_round_seed_pairs.csv')
    means=pd.read_csv(ROOT/'tables/holdout_mode_means.csv')
    conflict=pd.read_csv(ROOT/'tables/proxy_sign_conflicts.csv')
    names={'discounted_start_cost':'起点折扣成本','day_total_depth_cost':'全天累计深度',
           'violation_rate':'越限率（比例）','cvar90':'CVaR90','loss_mw':'网损 MW',
           'actual_delta_q':'实际 ΔQ 累计 Mvar'}
    focus=summary[(summary['round']=='R4')&(summary.candidate=='SINGLE_S_INDEPENDENT')]
    text=['# 关键数据与来源','',
          '范围：只读取原有 E014/E017 确认轮文本；nominal holdout；每个比较 3 个训练种子。先在种子内汇总场景，再同种子配对。',
          '', '## Round4：独立 Safety 相对 SINGLE_ANCHOR', '',
          '负相对变化表示指标下降。越限率的绝对差以比例表示；换算百分点须乘 100。相对变化按种子均值比计算，最差种子按逐种子比计算。', '']
    for mode in ['deterministic','stochastic']:
        d=focus[focus['mode']==mode].copy()
        d['metric']=d['metric'].map(names)
        d=d[['metric','base_mean','candidate_mean','absolute_delta','relative_delta_pct','seeds_lower','worst_seed_relative_pct']]
        d.columns=['指标','base均值','候选均值','绝对变化','相对变化%','下降种子数/3','最差种子变化%']
        text.extend(['### '+mode,'',d.to_markdown(index=False,floatfmt='.9g'),''])
    d=pairs[(pairs['round']=='R4')&(pairs.candidate=='SINGLE_S_INDEPENDENT')&(pairs['mode']=='deterministic')]
    d=d.pivot(index='seed',columns='metric',values='relative_delta_pct').rename(columns=names)
    text.extend(['## 确定性执行逐种子相对变化（%）','',d.to_markdown(floatfmt='.6f'),''])
    r3=summary[(summary['round']=='R3') & (summary.candidate=='S_INDEPENDENT')]
    if len(r3)==0:
        # The original identifiers are case-sensitive; resolve explicitly without changing data.
        r3=summary[(summary['round']=='R3') & (summary.candidate.str.lower()=='s_independent')]
    check('r3_independent_candidate_resolved',len(r3)==12)
    r3=r3[['mode','metric','relative_delta_pct','seeds_lower','worst_seed_relative_pct']].copy()
    r3['metric']=r3['metric'].map(names)
    text.extend(['## Round3 边界：同机制曾在确定性执行中获益','',
                 '以下相对同轮 ANCHOR000，不能与 Round4 合并为配对训练。', '',r3.to_markdown(index=False,floatfmt='.6f'),''])
    budget=means[(means['round']=='R4') & means.candidate.isin(['SINGLE_ANCHOR','SINGLE_S_INDEPENDENT'])]
    text.extend(['## 评价成本 / 已报告训练预算','',
                 'd=0.0011929982555374692；下列仅为评价 MC/d，不能证明训练期间 λ 失效。', '',
                 budget[['candidate','mode','evaluation_mc_to_training_budget']].to_markdown(index=False,floatfmt='.9f'),'',
                 '## 文件与来源索引','',
                 '- [逐种子配对](tables/within_round_seed_pairs.csv)：216 个指标行，36 个种子—候选—模式配对。',
                 '- [汇总](tables/within_round_summary.csv)、[各模式绝对均值](tables/holdout_mode_means.csv)。',
                 '- [同模型跨执行模式](tables/execution_mode_seed_pairs.csv)：只作执行行为比较。',
                 '- [代理符号冲突](tables/proxy_sign_conflicts.csv)、[代数时间权重](tables/algebraic_time_weights.csv)。',
                 '- [输入回执](evidence/numeric_checks.json)、[本地源码审计](evidence/local_mechanism_audit.json)。',
                 '- [GitHub Round4 Release](https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases/tag/untagged-8a1bc0a23cb57be256c3)。',
                 '- [上一轮完整来源表](../tables/source_manifest.csv)与[GitHub 对应位置](../tables/github_evidence_locations.csv)。', '',
                 '原始结果中的权重哈希仅作身份引用，本轮没有下载、加载或重新校验权重本体。'])
    (ROOT/'关键数据与来源.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

    # Independent consistency checks on emitted pair/summaries.
    check('216_metric_seed_rows',len(pairs)==216)
    check('72_summary_rows',len(summary)==72)
    for (rnd,cand,mode,metric),group in pairs.groupby(['round','candidate','mode','metric']):
        check(f'paired_seed_count_{rnd}_{cand}_{mode}_{metric}',group.seed.nunique()==3)
        out=summary[(summary['round']==rnd)&(summary.candidate==cand)&(summary['mode']==mode)&(summary.metric==metric)].iloc[0]
        change=100*(group.candidate_value.mean()/group.base_value.mean()-1)
        check(f'ratio_{rnd}_{cand}_{mode}_{metric}',np.isclose(change,out.relative_delta_pct,rtol=1e-10,atol=1e-9))
    cs=conflict[(conflict['round']=='R4')&(conflict.candidate=='SINGLE_S_INDEPENDENT')&(conflict['mode']=='deterministic')]
    check('r4_det_two_depth_conflicts',cs.start_lower_day_depth_higher.sum()==2)
    check('r4_det_two_cvar_conflicts',cs.start_lower_cvar_higher.sum()==2)
    expected={'discounted_start_cost':-11.778583,'day_total_depth_cost':4.011721,
              'violation_rate':4.805915,'cvar90':2.827149,'loss_mw':-1.130926,'actual_delta_q':-.237915}
    for key,value in expected.items():
        actual=focus[(focus['mode']=='deterministic')&(focus.metric==key)].iloc[0].relative_delta_pct
        check('report_number_'+key,abs(actual-value)<1e-6)
    w=pd.read_csv(ROOT/'tables/algebraic_time_weights.csv')
    g=.9;t=np.arange(96)
    direct=np.array([sum(g**(j-i) for i in range(j+1))/96 for j in t]);direct/=direct.sum()
    check('time_coefficient_identity',np.allclose(direct,w.iloc[:,2]))
    for c in w.columns[1:]:check('weight_sum_'+c,np.isclose(w[c].sum(),1))

    # No previous deliverable or analysis input was altered.
    previous=pd.read_csv(PARENT/'evidence/delivery_files.csv')
    for row in previous.itertuples():
        p=PARENT/row.relative_path
        check('previous_artifact_unchanged_'+row.relative_path,hashlib.sha256(p.read_bytes()).hexdigest()==row.sha256)
    numeric=json.loads((ROOT/'evidence/numeric_checks.json').read_text(encoding='utf-8'))
    for item in numeric['input_sources']:
        if item['member']:
            with tarfile.open(item['path'],'r:*') as archive:raw=archive.extractfile(item['member']).read()
        else:raw=Path(item['path']).read_bytes()
        check('original_endpoint_unchanged_'+item['source_id'],hashlib.sha256(raw).hexdigest()==item['sha256'])
    local=json.loads((ROOT/'evidence/local_mechanism_audit.json').read_text(encoding='utf-8'))
    for record in local['sources']:
        check('implementation_unchanged_'+record['label'],hashlib.sha256(Path(record['local_path']).read_bytes()).hexdigest()==record['sha256'])
        if 'r4_inherited_source_path' in record:
            check('r4_inherited_source_'+record['label'],hashlib.sha256(Path(record['r4_inherited_source_path']).read_bytes()).hexdigest()==record['sha256'])
    check('extra_github_blob_checks',all(r['github_bytes_match'] for r in local['sources'] if 'github_bytes_match' in r))
    remote=json.loads((ROOT/'evidence/remote_project_audit.json').read_text(encoding='utf-8'))
    check('remote_selected_bytes',sum(f['bytes'] for r in remote for f in r['files'])==65313)
    check('no_model_artifacts',not any(p.suffix.lower() in ['.pt','.pth','.ckpt','.onnx','.bin'] for p in ROOT.rglob('*')))
    check('main_plan_budget_development',8*200*96==153600)
    check('main_plan_budget_confirmation',9*200*96==172800)

    css='''body{max-width:1120px;margin:44px auto;padding:0 28px;font:18px/1.8 "Times New Roman",SimSun,serif;color:#22313c;background:#fcfcf9}h1,h2,h3{font-family:"Microsoft YaHei",sans-serif;line-height:1.4}h1{font-size:30px}h2{font-size:24px;border-bottom:1px solid #ccd5d6;padding-bottom:8px;margin-top:38px}h3{font-size:20px}table{border-collapse:collapse;width:100%;font-size:15px;line-height:1.65;display:block;overflow-x:auto}td,th{padding:9px 12px;border:1px solid #d6dddd;vertical-align:top}th{background:#eaf0ee}tr:nth-child(even){background:#f4f7f5}a{color:#146476}img{max-width:100%;height:auto}pre{white-space:pre-wrap;word-break:break-word;padding:18px;background:#eef2f2;font-size:14px}code{font-family:Consolas,monospace}p,li{overflow-wrap:anywhere}nav{font:14px "Microsoft YaHei",sans-serif;color:#52666b}@media print{body{margin:0;max-width:none;font-size:11pt}table{font-size:9pt}h2,h3{break-after:avoid}img,tr{break-inside:avoid}}'''
    docs=list(ROOT.glob('*.md'))
    for p in docs:
        content=p.read_text(encoding='utf-8')
        for groups in re.findall(r'\]\((?:<([^>]+)>|([^\s)]+))\)',content):
            link=unquote(groups[0] or groups[1]).split('#')[0]
            if not link or link.startswith(('https://','http://')):continue
            check('local_link_'+p.name+'_'+link,(ROOT/link).exists() or link=='evidence/delivery_validation.json',link)
        check('no_template_placeholder_'+p.name,'{{' not in content)
        check('no_unicode_corruption_'+p.name,'\ufffd' not in content)
        rendered=markdown.markdown(content,extensions=['tables','fenced_code','sane_lists'])
        rendered=re.sub(r'href="([^":]+)\.md(#[^"]*)?"',lambda m:'href="'+m.group(1)+'.html'+(m.group(2) or '')+'"',rendered)
        page='<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(p.stem)+'</title><style>'+css+'</style></head><body><nav><a href="README.html">本轮研究索引</a> · 2026-12-02 · 未执行新实验</nav>'+rendered+'</body></html>'
        p.with_suffix('.html').write_text(page,encoding='utf-8')
    files=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and p.name not in ['delivery_validation.json','delivery_files.csv'] and '__pycache__' not in str(p):
            files.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,
                          'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    pd.DataFrame(files).to_csv(ROOT/'evidence/delivery_files.csv',index=False)
    report={'passed':True,'checks':checks,'check_count':len(checks),'files':len(files),
            'bytes':sum(f['bytes'] for f in files),'previous_files_unchanged':len(previous),
            'new_training_steps':0,'new_inference_calls':0,'new_power_flow_calls':0,
            'weight_downloads':0,'clones':0,'selected_remote_source_bytes':65313,
            'review':'Two self-review passes; no independent reviewer or subagent',
            'visual_review':'Both PNGs visually inspected; HTML generated and links checked, no browser pixel-layout claim'}
    (ROOT/'evidence/delivery_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='checks'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
