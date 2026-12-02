"""Cloud-only source inspection. Save bibliographic/implementation metadata, no projects or datasets."""
import subprocess,json,base64,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def gh(p):
    x=subprocess.run(['gh','api',p],capture_output=True,timeout=60)
    if x.returncode:raise RuntimeError(x.stderr.decode(errors='replace')[:200])
    return json.loads(x.stdout)
targets={
 'PKU-Alignment/omnisafe':['omnisafe/algorithms/off_policy/sac_lag.py','omnisafe/algorithms/off_policy/sac_pid.py','omnisafe/common/lagrange.py'],
 'learnsyslab/safe-control-gym':['safe_control_gym/safety_filters/cbf/cbf.py','safe_control_gym/safety_filters/mpsc/linear_mpsc.py'],
 'TsingZ0/PFLlib':['system/flcore/clients/clientrep.py','system/flcore/servers/serverrep.py'],
 'yg-smile/RL_VVC_dataset':['README.md'],
 'Safe-RL-Power-Systems-Control/Voltage-Control':['README.md']}
rows=[]
for repo,paths in targets.items():
    d=gh('repos/'+repo);c=gh('repos/'+repo+'/commits/'+d['default_branch'])
    row={'repo':repo,'commit':c['sha'],'commit_date':c['commit']['committer']['date'],'license':(d.get('license') or {}).get('spdx_id'),'files':[]}
    for p in paths:
        f=gh(f'repos/{repo}/contents/{p}?ref={c["sha"]}');b=base64.b64decode(f['content'])
        row['files'].append({'path':p,'bytes':len(b),'git_blob_sha1':f['sha'],'sha256':hashlib.sha256(b).hexdigest(),'url':f'https://github.com/{repo}/blob/{c["sha"]}/{p}'})
    rows.append(row);print(repo,'checked',flush=True)
(ROOT/'evidence/literature_implementation_audit.json').write_text(json.dumps({'query_date':'2026-12-02','repos':rows,'unavailable_historical_links':['https://github.com/lgcollins/FedRep','https://github.com/astooke/safe-rlpyt'],'projects_cloned':0,'dataset_or_model_payloads_downloaded':0,'note':'Only selected small code/README text read in memory. Metadata saved. VVC author PDF and publisher full text returned 403; use indexed author manuscript excerpts and publisher abstract with access limitation.'},ensure_ascii=False,indent=2),encoding='utf-8')
