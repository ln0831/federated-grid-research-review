"""Static source and metadata inspection only. Never import project training code."""
import hashlib
import json
import pathlib
import subprocess
import tarfile
import urllib.parse

import pandas as pd

ROOT=pathlib.Path(__file__).resolve().parents[1]
PARENT=ROOT.parent
M=pd.read_csv(PARENT/'tables/mechanism_source_manifest.csv').set_index('source_id')
S=pd.read_csv(PARENT/'tables/source_manifest.csv').set_index('source_id')
MATCH=pd.read_csv(PARENT/'tables/github_source_matches.csv')
source_dir=pathlib.Path(M.loc['M016','local_path']).parent
pkg=pathlib.Path(M.loc['M011','local_path']).parents[2]


def record(label,path,ranges,url=None):
    raw=path.read_bytes(); lines=raw.decode('utf-8').splitlines()
    return {'label':label,'local_path':str(path),'sha256':hashlib.sha256(raw).hexdigest(),
            'git_blob_sha1':hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest(),
            'github_url':url,'lines':[{'line':i+1,'text':lines[i]} for i in range(len(lines))
                                     if any(a<=i+1<=b for a,b in ranges)]}


def main():
    records=[]
    for sid,ranges in [('M021',[(499,553),(2840,2862),(3034,3096),(3160,3230),(3325,3376)]),
                       ('M016',[(250,277)])]:
        url=MATCH[MATCH.source_id==sid].iloc[0].github_url
        p=pathlib.Path(M.loc[sid,'local_path'])
        rec=record(sid,p,ranges,url)
        assert rec['sha256']==M.loc[sid,'sha256']
        records.append(rec)
    base=MATCH[MATCH.source_id=='M016'].iloc[0]
    for filename,ranges in [('fmasac_utils.py',[(265,285),(321,348)]),
                            ('q1_vvc_protocol.py',[(467,499),(670,723)])]:
        p=source_dir/filename
        remote_path=base.remote_path.rsplit('/',1)[0]+'/'+filename
        commit=base.commit
        url=f'https://github.com/ln0831/{base.repo}/blob/{commit}/'+urllib.parse.quote(remote_path)
        rec=record(filename,p,ranges,url)
        result=subprocess.run(['gh','api',f'repos/ln0831/{base.repo}/contents/{urllib.parse.quote(remote_path)}?ref={commit}',
                               '--jq','{sha,size,path}'],capture_output=True,text=True,encoding='utf-8',timeout=60)
        if result.returncode: rec['remote_check_error']=result.stderr.strip()
        else:
            meta=json.loads(result.stdout);rec['github_metadata']=meta
            rec['github_bytes_match']=meta['sha']==rec['git_blob_sha1']
        records.append(rec)
    p=pkg/'09_september_retune/analyze_cost_calibration.py'
    calibration_remote='september_original_retune/package/09_september_retune/analyze_cost_calibration.py'
    calibration_commit='abbc5f5491c9e956854d54cb18ff6924bc98e02f'
    calibration_url=f'https://github.com/ln0831/sac-rf-three-case-experiment-archive/blob/{calibration_commit}/{calibration_remote}'
    rec=record('cost_calibration_policy_semantics',p,[(1,7),(100,105),(177,193),(232,246)],calibration_url)
    result=subprocess.run(['gh','api',f'repos/ln0831/sac-rf-three-case-experiment-archive/contents/{calibration_remote}?ref={calibration_commit}',
                           '--jq','{sha,size,path}'],capture_output=True,text=True,encoding='utf-8',timeout=60)
    if result.returncode:rec['remote_check_error']=result.stderr.strip()
    else:
        rec['github_metadata']=json.loads(result.stdout)
        rec['github_bytes_match']=rec['github_metadata']['sha']==rec['git_blob_sha1']
    records.append(rec)
    r4_package=pathlib.Path(M.loc['M021','local_path']).parents[2]
    for filename in ['q1_vvc_protocol.py','fmasac_utils.py']:
        r4_path=next((r4_package/'01_training_code').glob('*/project/source/'+filename))
        rec=next(r for r in records if r['label']==filename)
        rec['r4_inherited_source_path']=str(r4_path)
        rec['r4_inherited_source_sha256']=hashlib.sha256(r4_path.read_bytes()).hexdigest()
        rec['r4_inherited_bytes_identical']=rec['r4_inherited_source_sha256']==rec['sha256']
        assert rec['r4_inherited_bytes_identical']
    # Inventory an existing text-only evidence bundle in memory. No extraction and no model loading.
    with tarfile.open(S.loc['E015','local_path'],'r:*') as archive:
        names=archive.getnames()
        source_report={n:archive.extractfile(n).read().decode('utf-8') for n in names if n.endswith('SOURCE_COMMIT.txt')}
        runs=[]
        for n in names:
            if n.endswith('run_result.json'):
                d=json.load(archive.extractfile(n))
                runs.append({'member':n,'candidate':d['candidate_id'],'seed':d['seed'],
                             'source_sha256':d['source_sha256'],'execution_source_sha256':d['execution_source_sha256'],
                             'completed_epochs':d['completed_epochs'],'effective_options':d['effective_options'],
                             'mechanism_contract':d['mechanism_contract'],'optimizer_counts':d['optimizer_counts']})
    report={'sources':records,'r4_archive_reported_source':source_report,
            'r4_bundle_member_count':len(names),'r4_bundle_members':names,'r4_run_metadata':runs,
            'scope':'static text only; reported model/source IDs are not model revalidation',
            'missing':'This small final bundle does not contain full per-epoch lambda or actor-gradient histories.'}
    (ROOT/'evidence/local_mechanism_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps([{'source':r['label'],'sha256':r['sha256'],'github_bytes_match':r.get('github_bytes_match')} for r in records],indent=2))
    print('Source commit reported by archive:',source_report)


if __name__=='__main__':main()
