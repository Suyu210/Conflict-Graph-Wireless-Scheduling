"""Verify the complete preserved historical output snapshot, using only stdlib."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1] / 'reports' / 'baseline'

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify():
    manifest=json.loads((ROOT/'artifact_manifest.json').read_text(encoding='utf-8'))
    entries=manifest['artifacts']
    require(len(entries)==manifest['source_count']==82, 'Incomplete historical source inventory')
    require(len({e['source_artifact'] for e in entries})==82, 'Duplicate source identity')
    require(sum(e['source_artifact'].endswith('.csv') for e in entries)==59, 'Expected 59 historical tables')
    require(sum(e['source_artifact'].endswith('.png') for e in entries)==23, 'Expected 23 historical figures')
    expected={e['public_artifact'] for e in entries}
    actual={p.relative_to(ROOT).as_posix() for sub in ('tables','figures') for p in (ROOT/sub).iterdir() if p.is_file()}
    require(expected==actual and len(actual)==manifest['unique_public_files'], 'Public inventory mismatch')
    for e in entries:
        p=(ROOT/e['public_artifact']).resolve()
        require(p.is_relative_to(ROOT), 'Unsafe artifact path')
        data=p.read_bytes()
        if p.suffix=='.csv':
            data=data.replace(b'\r\n',b'\n')
            with p.open(encoding='utf-8',newline='') as f:
                reader=csv.DictReader(f); rows=list(reader)
                require(reader.fieldnames==e['columns'] and len(rows)==e['rows'], f'CSV structure mismatch: {p.name}')
        require(hashlib.sha256(data).hexdigest()==e['public_sha256'], f'Hash mismatch: {p.name}')
    print(f"PASS: all 59 historical tables and 23 figures mapped to {len(actual)} preserved files; hashes and CSV structure agree.")
    print('Historical scientific claims and execution provenance require the qualifications in reports/baseline/README.md.')

if __name__=='__main__':verify()
