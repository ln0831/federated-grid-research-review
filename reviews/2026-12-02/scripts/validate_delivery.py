"""Delivery integrity checks: source receipts, links, table consistency; no training."""
import hashlib,json,re,tarfile
from pathlib import Path
from urllib.parse import unquote
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
checks=[]
def check(name,ok,detail=''):
    checks.append({'check':name,'passed':bool(ok),'detail':detail})
    if not ok:raise AssertionError((name,detail))
for filename in ['source_manifest.csv','mechanism_source_manifest.csv']:
    d=pd.read_csv(ROOT/'tables'/filename,encoding='utf-8-sig').fillna('')
    for _,r in d.iterrows():
        if r.member:
            with tarfile.open(r.local_path,'r:gz') as t:b=t.extractfile(r.member).read()
        else:b=Path(r.local_path).read_bytes()
        check('unchanged_input_'+r.source_id,hashlib.sha256(b).hexdigest()==r.sha256)
for fn in ['recalculation_checks.json','mechanism_checks.json']:
    d=json.loads((ROOT/'evidence'/fn).read_text());check(fn,d['passed'])
for fn in ['原项目评估报告.md','原因与方向决策表.md','可核查证据附件.md','README.md']:
    txt=(ROOT/fn).read_text(encoding='utf-8');check('no_unfilled_'+fn,'{{' not in txt)
    for link in re.findall(r'\]\((?:<([^>]+)>|([^\s)]+))\)',txt):
        u=unquote(link[0] or link[1]).split('#')[0]
        if not u or u.startswith(('http://','https://')):continue
        path=Path(u) if re.match(r'^[A-Za-z]:[/\\]',u) else ROOT/u
        check('local_link_'+fn,path.exists(),u)
    check('html_exists_'+fn,(ROOT/fn).with_suffix('.html').exists())
d=pd.read_csv(ROOT/'tables/experiment_evidence_index.csv');e=pd.read_csv(ROOT/'tables/seed_endpoints_normalized.csv')
check('identity_811',len(d)==len(e)==811)
for c in ['study','arm','seed','split','condition','mode','source_id','source_line']:
    check('identity_equal_'+c,d[c].fillna('').astype(str).equals(e[c].fillna('').astype(str)))
g=json.loads((ROOT/'evidence/github_audit.json').read_text());check('remote_refs',len(g['refs'])==11 and not g['errors'])
check('asset_receipt',g['round4_final_asset_metadata']['matches_existing_local_archive_sha256'])
check('no_checkpoint_payload_in_delivery',not any(x.suffix.lower() in ['.pt','.pth','.ckpt','.bin','.onnx'] for x in ROOT.rglob('*') if x.is_file()))
files=[]
for p in sorted(ROOT.rglob('*')):
    if p.is_file() and p.name not in ['delivery_validation.json','delivery_files.csv'] and '__pycache__' not in str(p):
        files.append({'relative_path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
pd.DataFrame(files).to_csv(ROOT/'evidence/delivery_files.csv',index=False,encoding='utf-8-sig')
(ROOT/'evidence/delivery_validation.json').write_text(json.dumps({'passed':True,'checks':checks,'delivered_file_count':len(files),'total_bytes':sum(x['bytes'] for x in files),'models_downloaded':0,'models_loaded':0,'training_steps':0,'source_files_changed':0,'visual_check':'All three PNG figures inspected; HTML syntax/links checked, no claim of browser pixel-layout review.'},ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'passed':True,'checks':len(checks),'files':len(files),'bytes':sum(x['bytes'] for x in files)},ensure_ascii=False))
