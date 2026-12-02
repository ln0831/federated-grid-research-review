"""Build Chinese reports from verified tables. No environment simulation or training."""
from pathlib import Path
import json,hashlib,re,html
import pandas as pd
import numpy as np
import markdown
ROOT=Path(__file__).resolve().parents[1]
TAB=ROOT/'tables'
def read(n):return pd.read_csv(TAB/n,encoding='utf-8-sig').fillna('')
def md(rows):return pd.DataFrame(rows).to_markdown(index=False,disable_numparse=True)
def save(name,rows):pd.DataFrame(rows).to_csv(TAB/name,index=False,encoding='utf-8-sig')
s=read('paired_summary.csv');p=read('paired_seed_differences.csv')
sources=pd.concat([read('source_manifest.csv'),read('mechanism_source_manifest.csv')],ignore_index=True)
match=read('github_source_matches.csv')
audit=json.loads((ROOT/'evidence/github_audit.json').read_text())
release='https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases/tag/untagged-8a1bc0a23cb57be256c3'
def slink(sid):
    m=match[(match.source_id==sid)&(match.github_url!='')]
    src=sources[sources.source_id==sid].iloc[0]
    if len(m):return f'[{sid} · GitHub]({m.iloc[0].github_url})'
    if src.member or sid=='E015':return f'[{sid} · Release]({release})'
    return f'[{sid} · 已有原始文件](<{str(src.local_path).replace(chr(92),"/")}>)'
def sub_sources(text):return re.sub(r'\{\{source:([EM]\d+)\}\}',lambda x:slink(x[1]),text)
def pick(st,stage,case,split,cond,mode,ref,cand):
    out=s[(s.study==st)&(s.training_stage==stage)&(s['case']==case)&(s['split']==split)&(s.condition==cond)&(s['mode']==mode)&(s.reference==ref)&(s.candidate==cand)]
    if not len(out):raise ValueError((st,stage,case,split,cond,mode,ref,cand))
    return out.set_index('metric')
def pct(v):return '不定义（基准为零）' if v=='' else f'{float(v):+.2f}%'
def four(g):return [pct(g.loc[k,'relative_percent']) for k in ['violation','cvar','loss','dq']]
keyframes=[]
original=[]
for c in [33,69,141]:
    for ref,cand in [('S0','P0'),('S1','P1')]:
        g=pick('SAC_RF_36','historical',c,'historical_common20','nominal','historical_protocol',ref,cand);keyframes.append(g.reset_index())
        original.append({'算例/对照':f'{c}: {cand}−{ref}','越限率（基准→候选）':f'{g.loc["violation","reference_mean"]*100:.5f}% → {g.loc["violation","candidate_mean"]*100:.5f}%','越限绝对差':f'{g.loc["violation","delta_mean"]*100:+.5f} pp','CVaR相对差':pct(g.loc['cvar','relative_percent']),'网损相对差':pct(g.loc['loss','relative_percent']),'ΔQ相对差':pct(g.loc['dq','relative_percent']),'越限改善种子':f'{g.loc["violation","lower_seeds"]}/3'})
r2ref='C1B1_A005_G0F0S0_COST1';r2s0='C0B0_A005_G0F0S0_COST0';r2full='C1B1_A005_G1F1S1_COST1'
choices=[('R2_confirmation','development',r2s0,r2ref,'R2 anchor−S0_TUNED'),('R2_confirmation','development',r2ref,r2full,'R2 Full−anchor'),('R3','holdout','ANCHOR000','S_independent','R3 S−anchor'),('R3','holdout','ANCHOR000','GS_fixed_independent','R3 GS−anchor'),('R3','holdout','ANCHOR000','FS_proximal_independent','R3 FS−anchor'),('R4','holdout','SINGLE_ANCHOR','SINGLE_S_INDEPENDENT','R4 Single-S−Single'),('R4','holdout','SINGLE_ANCHOR','TWIN_ANCHOR','R4 Twin−Single'),('R4','holdout','SINGLE_ANCHOR','TWIN_S_INDEPENDENT','R4 Twin-S−Single'),('R4','holdout','TWIN_ANCHOR','TWIN_S_INDEPENDENT','R4 Twin-S−Twin')]
rounds=[]
for st,split,ref,cand,label in choices:
    g=pick(st,'confirmation',69,split,'nominal','deterministic',ref,cand);keyframes.append(g.reset_index())
    rounds.append(dict(zip(['同轮确定性比较，n=3','越限相对差','CVaR相对差','网损相对差','ΔQ相对差','越限/CVaR改善种子'],[label,*four(g),f'{g.loc["violation","lower_seeds"]}/3；{g.loc["cvar","lower_seeds"]}/3'])))
conditional=[]
extra=[('R3','GS_fixed_independent','stochastic','nominal'),('R3','GS_fixed_independent','noise_diagnostic','nominal'),('R3','S_independent','stochastic','nominal'),('R3','FS_proximal_independent','deterministic','load_high'),('R3','FS_proximal_independent','deterministic','pv_high'),('R3','FS_proximal_independent','deterministic','load_high_pv_low'),('R3','FS_proximal_independent','deterministic','load_low_pv_high'),('R4','SINGLE_S_INDEPENDENT','stochastic','nominal'),('R4','TWIN_S_INDEPENDENT','stochastic','nominal')]
for st,cand,mode,cond in extra:
    ref='ANCHOR000' if st=='R3' else 'SINGLE_ANCHOR'
    g=pick(st,'confirmation',69,'holdout',cond,mode,ref,cand);keyframes.append(g.reset_index())
    conditional.append(dict(zip(['各自相对同轮anchor','条件/执行','越限','CVaR','网损','ΔQ'],[f'{st} {cand}',f'{cond}/{mode}',*four(g)])))
tol=read('tolerance_sensitivity_1_2_5.csv');trows=[]
for st,cand,mode in [('R3','S_independent','deterministic'),('R3','GS_fixed_independent','deterministic'),('R3','GS_fixed_independent','stochastic'),('R4','SINGLE_S_INDEPENDENT','deterministic'),('R4','SINGLE_S_INDEPENDENT','stochastic'),('R4','TWIN_S_INDEPENDENT','stochastic')]:
    ref='ANCHOR000' if st=='R3' else 'SINGLE_ANCHOR'
    g=tol[(tol.study==st)&(tol.training_stage=='confirmation')&(tol['split']=='holdout')&(tol.condition=='nominal')&(tol['mode']==mode)&(tol.reference==ref)&(tol.candidate==cand)]
    row={'相对同轮anchor':f'{st} {cand} / {mode}'}
    for cap in [1,2,5]:
        t=g[g.cost_cap_percent==cap].iloc[0];row[f'{cap}%容差：均值/逐种子']=f'{"通过" if t.mean_preference_pass else "不通过"}；{t.seedwise_pass_count}/3'
    trows.append(row)
cal=read('cost_calibration_recomputed.csv');calrows=[]
for sid,label in [('M005','λ1 / epoch80'),('M006','λ30 / epoch80'),('M007','λ10 / epoch200'),('M008','λ3 / epoch200')]:
    a=cal[(cal.source_id==sid)&(cal.scope=='episode_start')].iloc[0];b=cal[(cal.source_id==sid)&(cal.scope=='all_times')].iloc[0]
    calrows.append({'已有校准':label,'起点MAE':f'{a.mae:.8f}','起点MAE/d':f'{a.mae_over_budget*100:.2f}%','全时刻MAE':f'{b.mae:.8f}','负Qc数量':f'{int(b.negative_q_count)}/480','来源':slink(sid)})
compute=[]
for sid in ['E002','E003','E004']:
    raw=pd.read_csv(sources[sources.source_id==sid].iloc[0].local_path)
    arm='arm' if 'arm' in raw else 'method'
    if 'feeder' not in raw:raw['feeder']=69
    for (feeder,a),g in raw.groupby(['feeder',arm]):
        row={'source_id':sid,'case':int(feeder),'arm':a,'n_seeds':len(g),'interpretation':'Descriptive timings in original batch; no isolated causal overhead inference'}
        for k in ['training_wall_seconds','evaluation_latency_seconds_per_episode','parameter_count','model_serialized_bytes']:
            row[k+'_mean']=g[k].mean();row[k+'_median']=g[k].median()
        compute.append(row)
save('computational_cost_summary.csv',compute)
hist=read('historical_版本谱系.csv');rows=[]
for _,v in hist.iterrows():rows.append({'版本':v['版本ID'],'父版本':v['父版本ID'],'研究问题/变化':v['版本名称']+'：'+v['关键变化与目的'],'完成与边界':v['截至期状态'],'来源':v['证据ID'],'本次处理':'原始冻结记录交叉核验；详见历史来源表'})
new=[('V14','V09/V10','十一月原路线再调优与原因诊断：动作可行区间、执行状态、温度/λ、Context、风险分时区域拆解','五种子诊断25模型；旧场景/多执行方式记录；不等同R3确认','M001—M008'),('V15','V14','Round2因果跟进：结构/温度与GFS、聚合事件、三新种子确认','41新训练+12复用角色；六INVALID_RECIPE排除；400E未执行','E008—E012/E019'),('V16','V15','Round3：弱/近端F，固定/边界G，安全独立编码，分区温度，GS/FS','22开发含组合+12确认=34模型；CPU；200E；保留未胜候选','E013/E014/M009'),('V17','V16','Round4：单/双Reward Critic×安全独立编码2×2','8开发+12确认=20模型；实际CUDA网络及潮流；Release已完成','E016—E018/M010/M015')]
for a,b,c,d,e in new:rows.append({'版本':a,'父版本':b,'研究问题/变化':c,'完成与边界':d,'来源':e,'本次处理':'原表复算与实际计划、源码、GitHub分支/Release核查'})
save('version_lineage_updated.csv',rows)
lineage=md([{k:v for k,v in r.items() if k not in ['本次处理']} for r in rows])
causes=[
('C01','当前联邦可立即恶化安全，同时改善确定性效率','直接证据支持','早期F1/F3相对F0八种子全差；R2同事件11/12越限、12/12 CVaR变差','不能断定全程唯一原因；12事件仅2训练种子','E002/E019','先Local；共享收益不存在则停联邦'),
('C02','l2/l3参数语义错位或Adam状态是联邦根因','间接支持','输入/动作/区域异构；只共享中间层','没有对齐/重置优化器的独立反事实','M019/M020及代码行表','如保留联邦，先查表示及聚合后适应'),
('C03','起点折扣风险与全天目标的时空权重不同','直接证据支持','后半天60.62%越限只占4.66%起点Cost；代码γ=.9','不等于改γ必改善；Actor仍采样后续状态','M001—M004/M016—M018','方向1优先'),
('C04','目标错位是性能落后的主要因果根因','无法判定','时间分解及奖励/Cost公式提供合理解释','缺同容量同预算的目标反事实；基线也有时间错位','同C03','先轨迹排序及可控性诊断'),
('C05','Cost估计有偏差和负预测','直接证据支持','四组MC/MAE复算；epoch200仍有负Qc','单种子相关样本；不等于动作梯度错误','M005—M008','先校准与动作风险排序'),
('C06','reward梯度直接压坏Cost，所以独立编码解决根因','存在反证','旧Cost更新detach，优化器独立；R4确定性收益反转','独立编码同时改变容量/表示，机制未拆开','M018/M011/E014/E017','避免错误梯度解释'),
('C07','Safe RL未激活，只有增加训练才会好','存在反证','紧预算有激活/约束响应；200E仍有校准误差','不同版本机制不能混用；不排除某些配置欠训练','E005/E006/M007/M008','不默认延长至400E'),
('C08','图结构或Context已带来普适收益','存在反证','GNN跨馈线不稳定；Context同时增加信息及容量','后期G关闭仍有Bus；不能推出所有图无用','E003/E004/E008','同信息同容量后才识别结构作用'),
('C09','Twin-Q更标准所以必然更安全','存在反证','R4确定性网损/ΔQ下降，安全平均恶化','随机执行和Twin-S存在局部收益','E016/E017','保留效率比较，不当安全主线默认项'),
('C10','R3/R4反转已由GPU潮流错误解释','存在反证','物理轨迹校验误差很小；公共配方及继承机制一致','训练后端、种子、场景同时变，无法拆因果','M009—M015','共同场景复评，必要时同种子后端桥接'),
('C11','安全收益受种子、场景、执行方式影响','直接证据支持','逐种子方向及det/stochastic反转','少种子不能量化总体失败概率','E014/E017','预设执行方式，最差种子并列'),
('C12','现有设备能力足够消除主要越限','无法判定','动作边界可行不等于电压可行','没有统一可行性证书/闭环工程上限','M016及历史设备记录','方向2先查可改进空间'),
('C13','部分比较身份被错误等同','直接证据支持','原始S0≠S0_TUNED≠anchor；配置哈希不含Twin维度','身份风险不意味着同轮所有比较无效','E007/E010/M009/M010','严格对照名、源码、场景、后端'),
]
causecols=['编号','原因命题','证据等级','观察','限制/反事实缺口','证据来源','决策']
causes=[dict(zip(causecols,x)) for x in causes];save('cause_decision_ledger.csv',causes)
# Recalculate October confirmation from the actual long-form seed table, excluding the development seed.
cross=read('historical_source_crosswalk.csv');octsrc=cross[cross.old_evidence_id=='S41'].iloc[0];oct=pd.read_csv(octsrc.path)
oct=oct[(oct.dataset=='fixed20_previously_seen')&(oct.seed_role=='NEW_FROZEN_CONFIRMATION_SEED')]
o=[]
for metric,g in oct.groupby('metric'):
    a=g[g.candidate=='P1_D0'].set_index('seed').value if 'P1_D0' in set(g.candidate) else g[g.candidate=='D0'].set_index('seed').value
    b=g[g.candidate=='P1_D6'].set_index('seed').value if 'P1_D6' in set(g.candidate) else g[g.candidate=='D6'].set_index('seed').value
    if len(a)!=2 or len(b)!=2:raise ValueError(('October identity',metric,list(g.candidate.unique())))
    for seed in a.index:o.append({'source_id':octsrc.source_id,'seed':seed,'reference':'D0','candidate':'D6','metric':metric,'reference_value':a.loc[seed],'candidate_value':b.loc[seed],'delta':b.loc[seed]-a.loc[seed],'relative_percent':100*(b.loc[seed]-a.loc[seed])/a.loc[seed] if a.loc[seed]!=0 else None})
save('october_d6_paired.csv',o)
key=pd.concat(keyframes,ignore_index=True).drop_duplicates();key.to_csv(TAB/'key_comparisons_long.csv',index=False,encoding='utf-8-sig')
blocks={'lineage':lineage,'original':md(original),'rounds':md(rounds),'conditional':md(conditional),'tolerances':md(trows),'calibration':md(calrows),'causes':md(causes),'release':f'[Round4最终Release]({release})'}
for template,out in [('report_template.md','原项目评估报告.md'),('directions_template.md','原因与方向决策表.md')]:
    text=(ROOT/'scripts'/template).read_text(encoding='utf-8')
    for k,v in blocks.items():text=text.replace('{{'+k+'}}',v)
    text=sub_sources(text)
    assert '{{' not in text
    (ROOT/out).write_text(text,encoding='utf-8')
annex='''# 可核查证据附件

2026-12-02。本附件解释每个数字从哪里来、如何复算，以及没有被验证的部分。

## 复算方法和统计单位

先按训练种子内汇总场景/噪声，再配对同种子。定义差=候选−参照；表中相对差=100×(候选种子均值−参照种子均值)/参照种子均值。最差相对差使用逐种子百分比取最大，因而不与均值百分比混用。基准为零留空，不造无穷改善。没有把时间步当样本做显著性。历史八种子联邦使用对所有2^8符号分配的均值差检验；其它小样本结果描述方向与最差值，不给虚假的高置信度。

R3/R4确认表同时含development及holdout复评，本分析按split分开，未混在一起。R2 confirmation指新训练种子，不等于新场景。压力情景、k=.5噪声与随机执行分开；相同模型在多个情景的端点不增加训练次数。旧control_cost与实际执行ΔQ分列。

## 与原表的差异及验证结果

- 历史144行与五份独立原表的记录及SHA核对；没有把这份合并表另算144次训练。
- R3/R4已保存的逐种子差与本次重算一致。主表均采用各自确认种子、holdout、nominal、deterministic；旧报告的development值因切片不同而不同，不属于计算矛盾。
- 十月D6由S41实际长表重新计算，仅取NEW_FROZEN_CONFIRMATION_SEED两种子；开发种子不混入确认。
- 1,500回合的分区风险合计、设备ΔQ及|Q|与ALL_ENDPOINTS核对，150种子端点重新汇总；全局重复字段没有按区域重复累加。
- 四份校准数据逐轨迹倒序求γ=.9 MC，重算MAE和负Q数量；没有读取或执行模型。
- 3196项端点检查与25项机制检查全部通过；源数据不同精度的容差写在脚本中。不声称核对了所有历史表、所有逐步日志或权重内容。
- Release哈希由GitHub资产元数据与已有本地小包核对；未下载任何资产或模型。GitHub blob匹配允许明确标注CRLF/LF转换，不把换行等价说成原字节相同。

## 关键比较的完整量级和最差表现

越限与深度保存为原始fraction/pu；网损MW、实际ΔQ为逐设备逐步绝对变化累计后对场景平均。CVaR为各回合时间尾部，不是训练种子之间的CVaR。每个对照的完整逐种子数值见paired_seed_differences.csv。

'''
detail=[]
for _,r in key.iterrows():
    detail.append({'比较':f'{r.study}/{r["case"]}/{r["split"]}/{r["mode"]}/{r.condition}: {r.candidate}−{r.reference}','指标':r.metric,'n':r.n_seeds,'参照均值':f'{r.reference_mean:.8g}','候选均值':f'{r.candidate_mean:.8g}','绝对差':f'{r.delta_mean:+.6g}','相对差':pct(r.relative_percent),'下降/上升/同':f'{r.lower_seeds}/{r.higher_seeds}/{r.equal_seeds}','最差绝对差':f'{r.worst_delta:+.6g}','最差相对差':pct(r.worst_relative_percent)})
annex+=md(detail)
annex+='\n\n## 文件索引\n\n'+md([
 {'文件':f'[{f}](tables/{f})','用途':purpose} for f,purpose in [
 ('experiment_evidence_index.csv','811行实验身份：源码/模型/配方/种子/后端/场景/原始行/GitHub路径；缺值不推断'),
 ('source_manifest.csv','结果来源E编号、字节数、SHA256与Git blob'),('mechanism_source_manifest.csv','机制/历史原文来源M编号'),('github_source_matches.csv','本地文本对固定GitHub提交的匹配；未定位不等于未归档'),('github_evidence_locations.csv','云端分支中的证据路径和大小，仅元数据'),('version_lineage_updated.csv','早期至Round4谱系与完成状态'),('analysis_coverage.csv','不同研究/阶段/场景的端点及模型角色数'),('seed_endpoints_normalized.csv','同口径整理，未填补缺失物理指标'),('paired_seed_differences.csv','3729行种子—指标配对差'),('paired_summary.csv','1188行对照—指标汇总及最差值'),('tolerance_sensitivity_1_2_5.csv','网损/ΔQ上限的描述性敏感性；不是统计等效'),('federation_same_event_pairs.csv','同事件聚合前后差'),('historical_federation_exact_test.csv','旧8种子精确符号翻转复核'),('temporal_seed_shares.csv','种子内风险时间份额'),('region_risk_shares.csv','种子内区域份额及汇总'),('cost_calibration_recomputed.csv','γ=.9 MC及成本校准误差'),('october_d6_paired.csv','十月两新种子D6对D0；不混开发种子'),('code_evidence_lines.csv','关键公式、detach、优化器及Twin实现的行定位'),('cause_decision_ledger.csv','因果命题证据分级')]])
annex+='\n\n## 云端源码与原始来源\n\n归档commit是该文本可追溯的固定位置，不自动等同实际训练源码。各行记录的source/config/model hash需联合使用。\n\n'
sr=[]
for _,v in sources.iterrows():
    sr.append({'编号':slink(v.source_id),'文件':Path(v.local_path).name+('::'+v.member if v.member else ''),'SHA256':v.sha256})
annex+=md(sr)
annex+='''

## 本地可复算入口

以下脚本只处理已有文本或只读远端元数据；均没有训练/仿真入口、模型加载或仓库克隆。

```powershell
python E:/Codex/projects/federated-grid-reassessment-20261202/scripts/recompute.py
python E:/Codex/projects/federated-grid-reassessment-20261202/scripts/mechanism_audit.py
python E:/Codex/projects/federated-grid-reassessment-20261202/scripts/assemble_identity.py
python E:/Codex/projects/federated-grid-reassessment-20261202/scripts/build_report.py
```

需要重新核查云端时再运行github_audit.py与literature_audit.py；正常复算无需重新请求网络。输入路径记录在source_manifest、mechanism_source_manifest及脚本常量中。报告可重建，但不是脱离原归档材料的完整训练复现包；本轮有意不复制模型和大型项目。
'''
(ROOT/'可核查证据附件.md').write_text(annex,encoding='utf-8')
readme='''# 联邦电网复盘交付

2026-12-02。本轮研究已完成，停止在报告与讨论建议，没有进入新训练。

1. [原项目评估报告](原项目评估报告.md)：版本、基线、结果、原因及Round3/Round4的判断边界。
2. [原因与方向决策表](原因与方向决策表.md)：13项原因命题分级、最多三个方向、最小验证与停止条件。
3. [可核查证据附件](可核查证据附件.md)：绝对/相对差、最差种子、GitHub来源、输入哈希和复算说明。

也可打开[网页阅读版](原项目评估报告.html)。统计表在tables/，图在figures/，检查回执在evidence/，复算脚本在scripts/。所有新文件仅位于本目录；没有克隆项目、下载权重或修改训练实现。已有本地小型结果文件用哈希校验后复用。

优先讨论：先检查全天风险与安全目标/Cost估计的匹配，保留确定性和随机执行的不同结论；随后才决定是否开展小规模验证。1/2/5%的动作与网损容差只是敏感性展示，尚不是正式实验接受界限。
'''
(ROOT/'README.md').write_text(readme,encoding='utf-8')
style='''body{font:17px/1.8 "Microsoft YaHei",sans-serif;color:#23313c;max-width:1160px;margin:40px auto;padding:0 24px}h1{font-size:34px;color:#173b43}h2{margin-top:2.5em;border-bottom:2px solid #b7cecd}h3{margin-top:2em}a{color:#156c7b}table{border-collapse:collapse;font-size:14px;display:block;overflow-x:auto;margin:20px 0}td,th{padding:9px 12px;border:1px solid #cdd6db;vertical-align:top}th{background:#edf4f4}tr:nth-child(even){background:#f8fafb}img{max-width:100%;height:auto}pre{background:#eff3f5;padding:16px;overflow:auto}code{font-size:.88em}p{margin:14px 0}nav{padding:12px 0;border-bottom:1px solid #ddd} @media print{body{font-size:11pt;max-width:none;margin:0}table{font-size:8pt;display:table;width:100%;overflow-wrap:anywhere}img{max-height:230mm}h2,h3{break-after:avoid}tr{break-inside:avoid}}'''
for f in [ROOT/x for x in ['原项目评估报告.md','原因与方向决策表.md','可核查证据附件.md','README.md']]:
    body=markdown.markdown(f.read_text(encoding='utf-8'),extensions=['tables','fenced_code'])
    body=re.sub(r'href="([^"#]+)\.md"',r'href="\1.html"',body)
    page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+html.escape(f.stem)+'</title><style>'+style+'</style><nav><a href="原项目评估报告.html">评估报告</a> · <a href="原因与方向决策表.html">方向决策</a> · <a href="可核查证据附件.html">证据附件</a></nav>'+body+'</html>'
    f.with_suffix('.html').write_text(page,encoding='utf-8')
print('Reports built',len(key),'key comparison rows; October',len(o),'seed-metric pairs')
