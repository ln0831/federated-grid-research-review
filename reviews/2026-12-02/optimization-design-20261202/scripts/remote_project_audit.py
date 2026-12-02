"""Read selected small GitHub text files in memory; never clone or fetch weights.

Only metadata, hashes, and line-numbered relevant excerpts are saved.
Requires authenticated gh; no remote writes.
"""
import base64
import hashlib
import json
import pathlib
import subprocess
from datetime import datetime, timezone

ROOT = pathlib.Path(__file__).resolve().parents[1]
PROJECTS = {
    'ZifanWu/CAL': {
        'files': ['README.md', 'agent/cal.py', 'agent/model.py', 'arguments.py'],
        'terms': ['cost', 'ucb', 'std', 'lagrange', 'pid', 'lambda', 'select_action', 'evaluate'],
    },
    'jby90/safe-zero-shot-graph-avc': {
        'files': ['README.md', 'universal_graph_marl/safety.py',
                  'universal_graph_marl/environment.py', 'scripts/run_shield_model_mismatch.py'],
        'terms': ['shield', 'screen', 'candidate', 'fallback', 'risk', 'runpp', 'loss',
                  'deepcopy', 'simulate', 'droop', 'restore', 'ramp', 'delta'],
    },
    'RLattempt/safeMARL-for-MAPDN': {'files': [], 'terms': []},
    'osqp/osqp': {'files': ['README.md'], 'terms': ['solver', 'license', 'quadratic', 'python']},
}


def api(path):
    result = subprocess.run(['gh', 'api', path], capture_output=True, text=True,
                            encoding='utf-8', timeout=60)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return json.loads(result.stdout)


def main():
    records = []
    for repo, spec in PROJECTS.items():
        meta = api('repos/' + repo)
        record = {'repo': repo, 'url': meta['html_url'], 'default_branch': meta['default_branch'],
                  'license': (meta.get('license') or {}).get('spdx_id'),
                  'inspected_at_utc': datetime.now(timezone.utc).isoformat(), 'files': []}
        try:
            record['commit'] = api(f'repos/{repo}/commits/{meta["default_branch"]}')['sha']
        except RuntimeError as exc:
            record['status'] = 'commit_unavailable'
            record['error'] = str(exc)
            records.append(record)
            continue
        record['status'] = 'selected_text_inspected'
        for path in spec['files']:
            data = api(f'repos/{repo}/contents/{path}?ref={record["commit"]}')
            if data['size'] > 150_000 or not path.endswith(('.py', '.md', '.txt')):
                raise ValueError('Refusing large/non-text file: ' + path)
            raw = base64.b64decode(data['content'])
            lines = raw.decode('utf-8').splitlines()
            keep = set()
            for index, line in enumerate(lines):
                if any(term.lower() in line.lower() for term in spec['terms']):
                    keep.update(range(max(0, index-2), min(len(lines), index+4)))
            record['files'].append({
                'path': path, 'bytes': len(raw), 'blob_sha': data['sha'],
                'sha256': hashlib.sha256(raw).hexdigest(),
                'url': f'https://github.com/{repo}/blob/{record["commit"]}/{path}',
                'selected_lines': [{'line': i+1, 'text': lines[i]} for i in sorted(keep)],
            })
        records.append(record)
    target = ROOT / 'evidence' / 'remote_project_audit.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps([{'repo': r['repo'], 'status': r['status'], 'commit': r.get('commit'),
                       'read_bytes': sum(f['bytes'] for f in r['files'])} for r in records], indent=2))


if __name__ == '__main__':
    main()
