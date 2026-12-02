"""Read-only feasibility audit: source text, small metadata, existing CSVs, scalar math.

No torch import, model loading, training, environment construction or power flow.
No repository clone; all Release payloads are explicitly allowlisted and <=1MB.
Archives are inspected in memory; only selected JSON metadata is retained.
"""
import hashlib
import io
import json
import math
import subprocess
import tarfile
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent
PREV=PARENT/'optimization-design-20261202'
REPO='ln0831/sac-rf-three-case-experiment-archive'
COMMIT='627e3e4b8ac8003728f026e117a03b68ee014df1'


def gh(path,*,binary=False):
    command=['gh','api',path]
    if binary:command+=['-H','Accept: application/octet-stream']
    result=subprocess.run(command,capture_output=True,timeout=60)
    if result.returncode:raise RuntimeError(result.stderr.decode('utf-8'))
    return result.stdout if binary else json.loads(result.stdout)


def sha(raw):return hashlib.sha256(raw).hexdigest()


def main():
    for name in ['evidence','tables']:(ROOT/name).mkdir(parents=True,exist_ok=True)
    sources=pd.read_csv(PARENT/'tables/mechanism_source_manifest.csv').set_index('source_id')
    matches=pd.read_csv(PARENT/'tables/github_source_matches.csv')
    source_dir=Path(sources.loc['M016','local_path']).parent
    remote_source=matches[matches.source_id=='M016'].iloc[0].remote_path.rsplit('/',1)[0]
    r4pkg=Path(sources.loc['M021','local_path']).parents[2]
    original_r4_source=next((r4pkg/'01_training_code').glob('*/project/source/networks.py')).parent
    spec=[
        ('F01',source_dir/'networks.py',[(13,49)],remote_source+'/networks.py'),
        ('F02',source_dir/'legacy_execution_state.py',[(1,11),(26,35),(64,81),(95,120)],remote_source+'/legacy_execution_state.py'),
        ('F03',source_dir/'env_69.py',[(629,677),(774,799)],remote_source+'/env_69.py'),
        ('F04',source_dir/'q1_vvc_protocol.py',[(467,495),(576,645),(675,720)],remote_source+'/q1_vvc_protocol.py'),
        ('F05',Path(sources.loc['M021','local_path']),[(499,553),(2873,2899),(3034,3096),(3115,3138),(3160,3228),(3325,3389)],
         'september_original_retune/package/15_twinq_safety_20261126/runtime/train_gnn.py'),
        ('F06',source_dir/'safe_rl_finite_horizon.py',[(13,17),(70,94)],remote_source+'/safe_rl_finite_horizon.py'),
        ('F07',source_dir/'fmasac_utils.py',[(346,430)],remote_source+'/fmasac_utils.py'),
        ('F08',source_dir/'lagrangian_constraint.py',[(168,205),(207,262)],remote_source+'/lagrangian_constraint.py'),
        ('F09',r4pkg/'09_september_retune/runtime/search_profile.py',[(1,39),(75,83),(305,350)],
         'september_original_retune/package/09_september_retune/runtime/search_profile.py'),
        ('F10',source_dir/'sac_rf_200e_profile.py',[(270,295),(325,340),(373,397)],remote_source+'/sac_rf_200e_profile.py'),
        ('F11',Path(sources.loc['M011','local_path']),[(95,137)],
         'september_original_retune/package/14_module_screening_20261115/runtime/r3_learning.py'),
        ('F12',r4pkg/'09_september_retune/runtime/retune_evaluation.py',[(57,73),(104,124)],
         'september_original_retune/package/09_september_retune/runtime/retune_evaluation.py'),
    ]
    tree=gh(f'repos/{REPO}/git/trees/{COMMIT}?recursive=1')
    assert not tree.get('truncated')
    tree_by_path={e['path']:e for e in tree['tree'] if e['type']=='blob'}
    records=[]
    for sid,path,ranges,remote in spec:
        raw=path.read_bytes();lines=raw.decode('utf-8').splitlines()
        blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        lf=raw.replace(b'\r\n',b'\n');lf_blob=hashlib.sha1(f'blob {len(lf)}\0'.encode()+lf).hexdigest()
        expected=tree_by_path[remote]['sha']
        assert expected in [blob,lf_blob],(sid,remote,expected,blob)
        record={'id':sid,'local_path':str(path),'sha256':sha(raw),'github_blob':expected,
                'github_match':'EXACT' if expected==blob else 'LF_NORMALIZED',
                'github_url':f'https://github.com/{REPO}/blob/{COMMIT}/{quote(remote)}',
                'lines':[{'line':i+1,'text':l} for i,l in enumerate(lines) if any(a<=i+1<=b for a,b in ranges)]}
        inherited=original_r4_source/path.name
        if path.parent==source_dir and inherited.exists():
            record['r4_copy_sha256']=sha(inherited.read_bytes())
            record['r4_copy_identical']=record['r4_copy_sha256']==record['sha256']
            assert record['r4_copy_identical']
        records.append(record)
    (ROOT/'evidence/source_audit.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')

    log_terms=['actor_gradient_diagnostics','safe_rl_metrics','lambda_history','train_metrics','training_metrics','epoch_summary','cost_diagnostics','engineering_trace']
    tree_logs=[{'path':p,'bytes':v.get('size'),'blob':v['sha']} for p,v in tree_by_path.items() if any(k in p.lower() for k in log_terms)]
    release=gh(f'repos/{REPO}/releases/460104809')
    # This small, explicitly named metadata archive is not a model checkpoint.
    asset=next(a for a in release['assets'] if a['id']==799651530)
    assert asset['name'].startswith('checkpoint_metadata_') and asset['size']==219749
    raw=gh(f'repos/{REPO}/releases/assets/{asset["id"]}',binary=True)
    assert len(raw)==asset['size'] and len(raw)<1_000_000
    selected_json={};member_table=[]
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        assert sum(m.size for m in archive.getmembers())<1_000_000
        for item in archive.getmembers():
            member_table.append({'path':item.name,'bytes':item.size,'type':str(item.type)})
            assert not item.name.endswith(('.pt','.pth','.ckpt','.onnx'))
            if item.name.endswith('.json') and (item.name.endswith('plan_lock.json') or 'EPSILON_BANK_MANIFEST' in item.name or '/manifests/' in item.name):
                selected_json[item.name]=json.load(archive.extractfile(item))
    restore_asset=next(a for a in release['assets'] if a['id']==799703969)
    assert restore_asset['size']<30000 and restore_asset['name'].endswith('.json')
    restore_raw=gh(f'repos/{REPO}/releases/assets/{restore_asset["id"]}',binary=True)
    restore=json.loads(restore_raw)
    cloud={'repo':REPO,'branch_commit':COMMIT,'tree_entries':len(tree['tree']),
           'tree_search_terms':log_terms,'matching_tracked_logs':tree_logs,
           'release_id':release['id'],'release_tag':release['tag_name'],'release_draft':release['draft'],
           'metadata_asset':{'id':asset['id'],'name':asset['name'],'bytes':len(raw),'sha256':sha(raw),'server_digest':asset.get('digest')},
           'metadata_members':member_table,'selected_json':selected_json,
           'restore_index':{'id':restore_asset['id'],'bytes':len(restore_raw),'sha256':sha(restore_raw),
                            'runtime_restore_tested':restore['runtime_restore_tested'],'scope':restore['scope'],
                            'object_roles':[{'kind':x['kind'],'size_bytes':x.get('size_bytes'),'asset_name':x.get('asset_name')} for x in restore['objects']]},
           'large_payloads_not_read':[{'id':a['id'],'name':a['name'],'bytes':a['size']} for a in release['assets'] if a['size']>1_000_000],
           'limits':'One frozen tree, one R4 run release and small metadata only; not a proof that all historical logs are absent.',
           'payload_policy':'Archive held in memory, JSON only decoded; epsilon.npy members not loaded; no checkpoint bytes fetched.'}
    (ROOT/'evidence/cloud_inventory.json').write_text(json.dumps(cloud,ensure_ascii=False,indent=2),encoding='utf-8')

    manifest=pd.read_csv(PARENT/'tables/source_manifest.csv').set_index('source_id')
    with tarfile.open(manifest.loc['E015','local_path']) as archive:
        name=next(n for n in archive.getnames() if n.endswith('run_result.json') and 'SINGLE_S_' in n)
        run=json.load(archive.extractfile(name))
    counts=run['neural_training']['parameter_counts'];q=counts['cost_critics']+counts['cost_mixer']
    resource={'run_member':name,'parameter_counts':counts,'optimizer_counts':run['optimizer_counts'],
              'effective_subset':{k:run['effective_options'].get(k) for k in ['gamma','cost_n_step_horizon','cost_data_control_horizon','cost_time_context_enabled','retune_execution_state','lambda_lr','initial_lambda','development_constraint_budget']},
              'extra_cost_trainable_parameters_for_three_chains':2*q,'extra_target_parameters':2*q,
              'extra_fp32_parameter_gradient_adam_target_bytes':2*q*4*5,
              'extra_fp32_state_mib_excluding_activations_replay':2*q*4*5/2**20,
              'timing_scope':{k:run.get(k) for k in ['elapsed_scope','active_elapsed_seconds','resumed','training_start_epoch','new_environment_steps']},
              'interpretation':'Parameter-state accounting only, not a measured peak-memory or wall-clock forecast.'}
    (ROOT/'evidence/resource_accounting.json').write_text(json.dumps(resource,ensure_ascii=False,indent=2),encoding='utf-8')

    tolerance=pd.read_csv(PARENT/'tables/tolerance_sensitivity_1_2_5.csv')
    chosen=tolerance[(tolerance['split']=='holdout')&(tolerance['condition']=='nominal')&(tolerance['mode']=='deterministic')&tolerance['cost_cap_percent'].isin([1,2,5])]
    chosen.to_csv(ROOT/'tables/historical_budget_feasibility.csv',index=False)
    # Historical averages are not estimates of a future method's success probability.
    pd.DataFrame([{'independent_seeds':n,'all_directions_improve_two_sided_sign_test_p':min(1,2**(1-n)),
                   'interpretation':'Exact binomial sign test under independent fair signs, no ties; not a power calculation.'} for n in [2,3,4,5,6,8]]).to_csv(ROOT/'tables/sign_test_resolution.csv',index=False)
    # Deterministic scalar recurrence, no neural network or original training replay.
    rho=math.log(math.expm1(10.0));mom=var=0.;budget=.0011929982555374692
    adam_rows=[]
    for step in range(17201):
        if step in [0,1000,5000,10000,17200]:adam_rows.append({'step':step,'lambda_illustration':float(np.logaddexp(0,rho)),'assumed_predicted_cost':0.,'budget':budget})
        if step==17200:break
        grad=budget/(1+math.exp(-rho))
        mom=.9*mom+.1*grad;var=.999*var+.001*grad*grad
        rho-=.0003*(mom/(1-.9**(step+1)))/(math.sqrt(var/(1-.999**(step+1)))+1e-8)
    pd.DataFrame(adam_rows).to_csv(ROOT/'tables/scalar_dual_illustration.csv',index=False)
    numerical={'scalar_example':'Softplus-rho Adam, initial lambda10, lr0.0003, predicted cost identically zero, budget fixed,17200 updates. Not original lambda history.',
               'scalar_final_lambda':adam_rows[-1]['lambda_illustration'],'n3_two_sided_best_sign_p':.25,
               'actor_minus_cost_updates_observed':17200-16910,
               'closed_loop_horizon':96,'full_suffix_replays_20_days':20*96*97//2,
               'original_D0_20_days_steps':20*96}
    (ROOT/'evidence/numerical_audit.json').write_text(json.dumps(numerical,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'sources_verified':len(records),'tracked_log_matches':len(tree_logs),
                      'metadata_archive_bytes':len(raw),'restore_index_bytes':len(restore_raw),
                      'cost_state_extra_mib':resource['extra_fp32_state_mib_excluding_activations_replay'],
                      **numerical},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
