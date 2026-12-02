"""Build a traceable experiment identity annex from existing text only."""
import io,json,hashlib,tarfile
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
PKG=Path('E:/Codex/projects/case69-round3-module-screening-20261115/repo/september_original_retune/package')
sources=pd.read_csv(ROOT/'tables/source_manifest.csv',encoding='utf-8-sig').fillna('')
matches=pd.read_csv(ROOT/'tables/github_source_matches.csv',encoding='utf-8-sig').fillna('')
endpoints=pd.read_csv(ROOT/'tables/seed_endpoints_normalized.csv',encoding='utf-8-sig').fillna('')
extra=[]
def readjson(p):
    data=p.read_bytes(); extra.append({'path':str(p),'sha256':hashlib.sha256(data).hexdigest(),'git_blob_sha1':hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()})
    return json.loads(data)
r3=readjson(PKG/'14_module_screening_20261115/evidence/cpu_20261116/development_with_combinations/plan_lock.json')
r3scene=readjson(PKG/'14_module_screening_20261115/evidence/cpu_20261116/development_with_combinations/inputs/scene_registration.json')
r4=json.loads((ROOT/'evidence/r4_plan_identity.json').read_text())
archive=Path(sources.loc[sources.source_id=='E015','local_path'].iloc[0])
with tarfile.open(archive,'r:gz') as tar:
    names=[x.name for x in tar.getmembers() if 'scene_registration' in x.name]
    r4scene=json.load(tar.extractfile(names[0])) if names else {'status':'not present in text-only snapshot; see remote per-run evaluation manifests'}
raw={}
for sid in endpoints.source_id.unique():
    s=sources[sources.source_id==sid].iloc[0]
    if s.member:
        with tarfile.open(s.local_path,'r:gz') as tar:data=tar.extractfile(s.member).read()
    else:data=Path(s.local_path).read_bytes()
    raw[sid]=pd.read_csv(io.BytesIO(data),encoding='utf-8-sig').fillna('')
rows=[]
keep=['training_backend','evaluation_backend','scene_set_sha256','evaluation_identity_sha256','epsilon_sha256','parameter_count','parameter_count_scope','completed_horizon','minimum_steps','scene_count','noise_repeats','source_group','code_tree_sha256','partition_sha256','eval_scene_set_sha256','run_id','stage','seed_role','context','bus','g','f','s','cost_sidecar','init_alpha','training_code_sha256','training_source_sha256','source_sha256','checkpoint_sha256','candidate_config_sha256']
for _,e in endpoints.iterrows():
    sid=e.source_id; src=sources[sources.source_id==sid].iloc[0]
    rr=raw[sid].iloc[int(e.source_line)-2].to_dict()
    row={k:e[k] for k in ['study','training_stage','case','arm','seed','split','condition','mode','epoch','source_id','source_line','checkpoint_sha256','config_sha256','region_identity','action_dims','region_sha256']}
    row.update({k:rr[k] for k in keep if k in rr})
    ms=matches[(matches.source_id==sid)&(matches.github_url!='')]
    row['github_result_url']=ms.iloc[0].github_url if len(ms) else ''
    row['archive_commit_not_necessarily_training_commit']=ms.iloc[0].commit if len(ms) else ''
    row['local_original']=str(src.local_path)+('::'+src.member if src.member else '')
    if e.study in ['R3','R4']:
        p=r3 if e.study=='R3' else r4
        row.update(training_epochs=200,steps_per_epoch=96,training_steps=19200,training_backend=p['module_backend'],power_flow_backend=p['module_power_flow_backend'],plan_sha256=p['plan_sha256'],code_root_recorded=p['code_root'],action_dims='[8,3,3,5]',partition='fixed contiguous four regions A; static topology',recipe_json=json.dumps(p['fixed_recipe'],ensure_ascii=False),candidate_config_json=json.dumps(p['registered_candidates'].get(e.arm,{}),ensure_ascii=False),reward_critic_mode=p.get('factor_cells',{}).get(e.arm,{}).get('reward_critic_mode','single'),scene_identity_annex='evidence/scene_identity.json')
        if e.study=='R4':row['github_result_url']='https://github.com/ln0831/sac-rf-three-case-experiment-archive/releases/tag/untagged-8a1bc0a23cb57be256c3'
    elif str(e.study).startswith('R2'):
        row.update(training_epochs=200,steps_per_epoch=96,training_steps=19200,partition='fixed contiguous four regions A; static topology',action_dims='[8,3,3,5]',recipe_note='R2 frozen recipe; invalid alpha/LR-floor attempts excluded; full flags retained in original row')
    elif e.study=='SAC_RF_36':row.update(training_epochs=200,steps_per_epoch=96,training_steps=19200,recipe_note='S0/S1 native and P0/P1 full; R0/RF; three bound source trees; not Round2 tuned recipe')
    else:row['recipe_note']='Historical block-specific recipe; see original row and historical source crosswalk. Blank identity fields are not inferred.'
    row['all_original_identity_columns_json']=json.dumps({k:v for k,v in rr.items() if any(t in k.lower() for t in ['sha','hash','backend','config','source','path','region','partition','seed','epoch','scene','valid','attempt','elapsed','time','step'])},ensure_ascii=False)
    row['identity_limit']='Recorded checkpoint hashes only; no weights downloaded/read/rehashed. Archive commit is not asserted as executed source commit.'
    rows.append(row)
pd.DataFrame(rows).to_csv(ROOT/'tables/experiment_evidence_index.csv',index=False,encoding='utf-8-sig')
locations=pd.read_csv(ROOT/'tables/github_evidence_locations.csv',encoding='utf-8-sig')
for x in extra:
    mt=locations[locations.blob_sha1==x['git_blob_sha1']]
    x['remote_matches']=mt.to_dict('records')
(ROOT/'evidence/scene_identity.json').write_text(json.dumps({'R3':r3scene,'R4':r4scene,'local_source_receipts':extra,'scope':'Scene registration is retained separately from endpoints; blank hashes are not reconstructed from seed alone.'},ensure_ascii=False,indent=2),encoding='utf-8')
print('Experiment identity rows',len(rows))
