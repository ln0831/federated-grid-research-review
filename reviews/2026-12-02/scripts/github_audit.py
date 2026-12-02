"""Read-only GitHub metadata audit. No asset payload, model, replay or clone download.
Only derived source-location and hash comparisons are saved locally.
"""
import concurrent.futures, csv, hashlib, json, subprocess
from pathlib import Path
from urllib.parse import quote
ROOT=Path(__file__).resolve().parents[1]
OWNER='ln0831'
ARCHIVE='sac-rf-three-case-experiment-archive'
REFS=[(ARCHIVE,'main'),(ARCHIVE,'work/case69-round2-parallel-20261114'),
 (ARCHIVE,'work/case69-round3-module-screening-20261115'),(ARCHIVE,'work/case69-twinq-mainline-20261126'),
 (ARCHIVE,'work/case69-round4-gpu-20261126'),(ARCHIVE,'analysis/round4-results-20261127'),
 ('case69-safe-rl-experiments','main'),('case69-safe-rl-graph-federated','main'),('case69-static-paper','main'),
 ('reward-dev-33-69-141','backup/reward-rounds-20260908'),('federa-sac','main')]

def gh(endpoint):
    r=subprocess.run(['gh','api',endpoint],capture_output=True,timeout=90)
    if r.returncode:raise RuntimeError(r.stderr.decode('utf-8',errors='replace')[:400])
    return json.loads(r.stdout)
def read_ref(item):
    repo,ref=item
    c=gh(f'repos/{OWNER}/{repo}/commits/{quote(ref,safe="")}')
    commit=c['sha'];t=gh(f'repos/{OWNER}/{repo}/git/trees/{commit}?recursive=1')
    return {'repo':repo,'ref':ref,'commit':commit,'commit_date':c['commit']['committer']['date'],'message':c['commit']['message'].splitlines()[0],
      'truncated':t.get('truncated'), 'tree':t['tree']}
def blob(data):return hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
def main():
    sources=[]
    for filename in ['source_manifest.csv','mechanism_source_manifest.csv']:
        with (ROOT/'tables'/filename).open(encoding='utf-8-sig',newline='') as f:sources.extend(csv.DictReader(f))
    snapshots=[];errors=[]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(read_ref,x):x for x in REFS}
        for future in concurrent.futures.as_completed(futures):
            key=futures[future]
            try:
                item=future.result();snapshots.append(item)
                print(item['repo'],item['ref'],len(item['tree']),flush=True)
            except Exception as e:errors.append({'repo':key[0],'ref':key[1],'error':str(e)})
    indexes={}
    for snap in snapshots:
        for x in snap['tree']:
            if x['type']=='blob':indexes.setdefault(x['sha'],[]).append((snap,x))
    matches=[]
    for s in sources:
        if s['member']:continue
        data=Path(s['local_path']).read_bytes()
        candidates=[(s['git_blob_sha1'],'EXACT_GIT_BLOB_BYTES'),(blob(data.replace(b'\r\n',b'\n')),'LF_NORMALIZED_GIT_BLOB')]
        found=[]
        for digest,status in candidates:
            for snap,x in indexes.get(digest,[]):
                row={'source_id':s['source_id'],'local_path':s['local_path'],'repo':snap['repo'],'ref':snap['ref'],'commit':snap['commit'],
                  'remote_path':x['path'],'remote_blob_sha1':x['sha'],'verification':status,
                  'github_url':f'https://github.com/{OWNER}/{snap["repo"]}/blob/{snap["commit"]}/{quote(x["path"],safe="/")}' }
                found.append(row)
            if found:break
        matches.extend(found or [dict(source_id=s['source_id'],local_path=s['local_path'],verification='NOT_LOCATED_IN_QUERIED_GIT_TREES; may be in Release or other refs')])
    # Inventory only text evidence and manifests, never fetch checkpoint payloads.
    markers=['P0_FED','P0_GNN','FORMAL_SEED','ABC_POLICY','MULTI_FEEDER','plan_lock','scene_registration',
       'RESULTS','REPORT_ZH','manifest','MANIFEST','calibration','CALIBRATION','cpu','cuda']
    evidence=[]
    for snap in snapshots:
        for x in snap['tree']:
            p=x['path']
            if x['type']=='blob' and p.endswith(('.json','.csv','.md')) and any(m in p for m in markers):
                evidence.append({'repo':snap['repo'],'ref':snap['ref'],'commit':snap['commit'],'path':p,'blob_sha1':x['sha'],'size':x.get('size')})
    asset=gh(f'repos/{OWNER}/{ARCHIVE}/releases/assets/799731821')
    receipt={k:asset.get(k) for k in ['id','name','size','digest','state','updated_at','browser_download_url']}
    receipt['payload_downloaded_this_task']=False
    receipt['matches_existing_local_archive_sha256']=receipt['digest']=='sha256:1e88a37d57e2c5b911f3a4b89aced9d360219c8731c1c51708a2399c039a17c3'
    def savecsv(name,rows):
        fields=list(dict.fromkeys(k for r in rows for k in r))
        with (ROOT/'tables'/name).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    savecsv('github_source_matches.csv',matches);savecsv('github_evidence_locations.csv',evidence)
    (ROOT/'evidence/github_audit.json').write_text(json.dumps({'query_date_cst':'2026-12-02','refs':[{k:v for k,v in x.items() if k!='tree'}|{'entries':len(x['tree'])} for x in snapshots],
      'errors':errors,'round4_final_asset_metadata':receipt,'matched_local_sources':len({r['source_id'] for r in matches if r.get('github_url')}),
      'weights_downloaded':0,'replay_downloaded':0,'asset_payloads_downloaded':0},ensure_ascii=False,indent=2),encoding='utf-8')
    print('DONE',len(snapshots),'refs',len(matches),'matches',len(errors),'errors')
if __name__=='__main__':main()
