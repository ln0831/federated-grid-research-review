"""Verify published file hashes; standard library only, no network or model loading."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    path=ROOT/'indexes/bundle_manifest.csv'
    rows=list(csv.DictReader(path.open(encoding='utf-8',newline='')))
    failures=[]
    for row in rows:
        p=ROOT/row['path']
        if not p.is_file():failures.append({'path':row['path'],'reason':'missing'});continue
        if p.stat().st_size!=int(row['bytes']) or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:
            failures.append({'path':row['path'],'reason':'hash_or_size_mismatch'})
    print(json.dumps({'status':'FAIL' if failures else 'PASS','files_checked':len(rows),'failures':failures,'scope':'Bytes only; this does not validate training reproducibility or algorithm efficacy.'},ensure_ascii=False,indent=2))
    if failures:raise SystemExit(1)

if __name__=='__main__':main()
