"""Retry every actual phase-three journal with its original identity, including interruptions."""
import json
from pathlib import Path
import re
import sys
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from sync_registered_journals import sync

def folders():
    for study in sorted((ROOT/'artifacts').iterdir()):
        stamp=re.search(r'20261126T(\d{6})',study.name)
        if not study.is_dir() or not stamp or stamp[1]<'135311':continue
        if (study/'swanlog').is_dir() and any((study/name).exists() for name in ('run.json','execution.json')):yield study
        for p in study.glob('*/result.json'):yield p.parent

if __name__=='__main__':
    pending=[]
    for folder in folders():
        p=folder/'swanlab_publication.json';r=json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
        if not r.get('cloud_record_verified'):pending.append(folder)
    print('PENDING_ORIGINAL_JOURNALS',len(pending),flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:result=list(pool.map(sync,pending))
    raise SystemExit(int(not all(result)))
