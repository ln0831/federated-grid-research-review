"""Offline evidence, arithmetic, preservation and document-link validation."""
from pathlib import Path
import ast
import hashlib
import json
import re
from urllib.parse import unquote
from html.parser import HTMLParser

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent
PREV=PARENT/'optimization-design-20261202'
checks=[]


def check(name, ok, detail=None):
    checks.append({'check':name,'pass':bool(ok),'detail':detail})
    if not ok:
        raise AssertionError(name, detail)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


class Links(HTMLParser):
    def __init__(self):super().__init__();self.links=[];self.tables=0;self.scripts=0
    def handle_starttag(self, tag, attrs):
        if tag=='table':self.tables+=1
        if tag=='script':self.scripts+=1
        for key,value in attrs:
            if key in ['href','src']:self.links.append(value)


def main():
    preserved={}
    for folder,field,label in [(PARENT,'relative_path','original'),(PREV,'path','previous_design')]:
        rows=pd.read_csv(folder/'evidence/delivery_files.csv')
        for _,row in rows.iterrows():
            path=folder/row[field]
            check(f'preserved:{label}:{row[field]}',path.is_file() and sha(path)==row.sha256)
        preserved[label]=len(rows)
    source=json.loads((ROOT/'evidence/source_audit.json').read_text(encoding='utf-8'))
    for item in source:
        check('source_preserved:'+item['id'],sha(Path(item['local_path']))==item['sha256'])
        check('github_identity:'+item['id'],item['github_match'] in ['EXACT','LF_NORMALIZED'])
        text=Path(item['local_path']).read_text(encoding='utf-8').splitlines()
        check('source_lines:'+item['id'],all(text[x['line']-1]==x['text'] for x in item['lines']))
    cloud=json.loads((ROOT/'evidence/cloud_inventory.json').read_text(encoding='utf-8'))
    check('metadata_digest',cloud['metadata_asset']['server_digest']=='sha256:'+cloud['metadata_asset']['sha256'])
    check('no_weights_in_inspected_archive',not any(x['path'].endswith(('.pt','.pth','.ckpt','.onnx')) for x in cloud['metadata_members']))
    check('metadata_small',cloud['metadata_asset']['bytes']==219749 and cloud['restore_index']['bytes']==18015)
    check('restore_status_not_overclaimed',cloud['restore_index']['runtime_restore_tested'] is False)
    manifests=[v for k,v in cloud['selected_json'].items() if 'EPSILON_BANK_MANIFEST' in k]
    check('19_action_coordinates',len(manifests)==2 and all(sum(v['action_dimensions'])==19 for v in manifests))
    resource=json.loads((ROOT/'evidence/resource_accounting.json').read_text(encoding='utf-8'))
    q=resource['parameter_counts']['cost_critics']+resource['parameter_counts']['cost_mixer']
    check('cost_chain_params',q==699367)
    check('cost_extra_memory',resource['extra_fp32_parameter_gradient_adam_target_bytes']==2*q*4*5==27974680)
    check('optimizer_count_gap',resource['optimizer_counts']['actor_0']-resource['optimizer_counts']['cost_critic_0']==290)
    check('time_observable_configuration',resource['effective_subset']['retune_execution_state'] is True and resource['effective_subset']['cost_time_context_enabled'] is False)
    numerical=json.loads((ROOT/'evidence/numerical_audit.json').read_text(encoding='utf-8'))
    check('suffix_cost',numerical['full_suffix_replays_20_days']==20*sum(range(1,97))==93120)
    check('sparse_suffix_cost',20*sum([96,72,48,24])==4800)
    check('finite_difference_count',960*19==18240 and 2*960*19==36480)
    check('training_budgets',8*200*96==153600 and 9*200*96==172800)
    sign=pd.read_csv(ROOT/'tables/sign_test_resolution.csv')
    for _,row in sign.iterrows():
        n=int(row.independent_seeds)
        check('sign_test:'+str(n),np.isclose(binomtest(n,n,.5,alternative='two-sided').pvalue,row.all_directions_improve_two_sided_sign_test_p))
    scalar=pd.read_csv(ROOT/'tables/scalar_dual_illustration.csv')
    check('scalar_example_not_history',scalar.iloc[-1]['step']==17200 and np.isclose(scalar.iloc[-1].lambda_illustration,4.849636319268746))
    tol=pd.read_csv(ROOT/'tables/historical_budget_feasibility.csv')
    r3=tol[(tol.study=='R3') & tol.candidate.isin(['S_independent','GS_fixed_independent']) & (tol.cost_cap_percent==2)]
    check('r3_mean_vs_seed_feasibility',len(r3)==2 and r3.mean_preference_pass.all() and (r3.seedwise_pass_count==1).all() and (r3.n_seeds==3).all())
    r4=tol[(tol.study=='R4') & (tol.reference=='SINGLE_ANCHOR') & (tol.cost_cap_percent==2)]
    check('r4_safety_mean_not_joint',len(r4)==3 and not r4.mean_safety_both_improve.any())
    old=pd.read_csv(PREV/'tables/within_round_summary.csv')
    expected=[('deterministic','discounted_start_cost',-11.78),('deterministic','day_total_depth_cost',4.01),('deterministic','violation_rate',4.81),('deterministic','cvar90',2.83),('stochastic','violation_rate',-5.64),('stochastic','cvar90',-11.96)]
    for mode,metric,value in expected:
        row=old[(old['round']=='R4')&(old.candidate=='SINGLE_S_INDEPENDENT')&(old.base=='SINGLE_ANCHOR')&(old['mode']==mode)&(old.metric==metric)]
        check('reported_metric:'+mode+':'+metric,len(row)==1 and round(row.iloc[0].relative_delta_pct,2)==value)
    issues=pd.read_csv(ROOT/'tables/审查问题与修正.csv')
    check('17_review_items',len(issues)==17 and issues.issue_id.nunique()==17)
    documents=list(ROOT.glob('*.md'))
    check('five_documents',len(documents)==5)
    for path in documents:
        text=path.read_text(encoding='utf-8')
        check('no_placeholders:'+path.name,'[[F' not in text and '\ufffd' not in text)
        rendered=path.with_suffix('.html').read_text(encoding='utf-8')
        parser=Links();parser.feed(rendered)
        check('offline_html:'+path.name,parser.scripts==0 and '<meta charset="UTF-8">' in rendered)
        for link in parser.links:
            if link.startswith(('https://','http://','#','mailto:')):continue
            target=(path.parent/unquote(link.split('#')[0])).resolve()
            # Generated immediately below; allow only these two known self-referential receipts.
            future=target in [(ROOT/'evidence/delivery_validation.json').resolve(),(ROOT/'evidence/delivery_files.csv').resolve()]
            check('local_link:'+path.name+':'+link,target.is_file() or future)
    for path in (ROOT/'scripts').glob('*.py'):
        parsed=ast.parse(path.read_text(encoding='utf-8'))
        imports=[]
        for node in ast.walk(parsed):
            if isinstance(node,ast.Import):imports += [a.name.split('.')[0] for a in node.names]
            elif isinstance(node,ast.ImportFrom):imports.append((node.module or '').split('.')[0])
        check('no_ml_pf_import:'+path.name,not set(imports)&{'torch','pandapower','gym','gymnasium','tensorflow'})
    artifact_rows=[]
    excluded={'evidence/delivery_files.csv','evidence/delivery_validation.json'}
    for path in sorted(ROOT.rglob('*')):
        if not path.is_file():continue
        relative=path.relative_to(ROOT).as_posix()
        if relative in excluded:continue
        artifact_rows.append({'path':relative,'bytes':path.stat().st_size,'sha256':sha(path)})
    pd.DataFrame(artifact_rows).to_csv(ROOT/'evidence/delivery_files.csv',index=False)
    result={'status':'PASS','scope':'Offline document/source preservation, arithmetic and links; not algorithm validation.',
            'checks_passed':len(checks),'preserved_deliveries':preserved,'source_files_checked':len(source),
            'artifact_files_excluding_receipts':len(artifact_rows),'artifact_bytes_excluding_receipts':sum(x['bytes'] for x in artifact_rows),
            'training_or_inference_or_powerflow_executed':False,'original_training_files_modified':False,
            'review_type':'Two self-review passes; no independent agent or expert review.','checks':checks}
    (ROOT/'evidence/delivery_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
