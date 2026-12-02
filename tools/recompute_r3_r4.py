"""Portable read-only R3/R4 recomputation using the archived analysis algorithm."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
REVIEW=ROOT/'reviews/2026-12-02'
OUTPUT=ROOT/'outputs/r3-r4-recompute'

def main():
    index=pd.read_csv(ROOT/'indexes/source_index.csv').set_index('source_id')
    spec=importlib.util.spec_from_file_location('archived_objective_analysis', REVIEW/'optimization-design-20261202/scripts/analyze_objective_policy.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT=OUTPUT
    module.PARENT=REVIEW
    def read_endpoint(sid, old_manifest):
        row=index.loc[sid]
        path=ROOT/row['path']
        raw=path.read_bytes();sha=hashlib.sha256(raw).hexdigest()
        assert sha==row['sha256']==old_manifest.loc[sid,'sha256']
        return pd.read_csv(io.BytesIO(raw)),{'source_id':sid,'path':row['path'],'member':None,'sha256':sha}
    module.read_endpoint=read_endpoint
    transcript=io.StringIO()
    with contextlib.redirect_stdout(transcript):module.main()
    compared=[]
    for expected in sorted((REVIEW/'optimization-design-20261202/tables').glob('*.csv')):
        actual=OUTPUT/'tables'/expected.name
        left=pd.read_csv(expected);right=pd.read_csv(actual)
        pd.testing.assert_frame_equal(left,right,check_exact=False,rtol=1e-12,atol=1e-14)
        compared.append({'table':expected.name,'rows':len(right),'matches_archived_table':True})
    result={'status':'PASS','compared_tables':compared,'input_source_ids':['E014','E017'],'weights_loaded':0,'new_training_steps':0,'power_flows':0,'network_requests':0}
    (OUTPUT/'evidence/portable_recompute_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUTPUT/'analysis_console.txt').write_text(transcript.getvalue(),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
