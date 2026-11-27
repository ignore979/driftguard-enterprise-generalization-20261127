"""Retry stable native journals in parallel, preserving original IDs and crashed states."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from publish_enterprise_runs import materialize
from zhixun.bearing_swanlab import connect,publish_run

def sync(folder):
    folder=folder.resolve()
    folder.relative_to(ROOT/'artifacts')
    config,logs=materialize(folder)
    failed=(folder/'failure.json').exists()
    for name in ('execution.json','result.json'):
        path=folder/name
        if path.exists():
            failed |= json.loads(path.read_text(encoding='utf-8')).get('status')=='interrupted'
    receipt=publish_run(ROOT,folder,config,connect(),log_root=logs,expected_state='CRASHED' if failed else 'FINISHED')
    print(folder.name,receipt['status'],receipt.get('cloud_url',''),flush=True)
    return receipt['cloud_record_verified']

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folders',type=Path,nargs='+')
    args=ap.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=list(pool.map(sync,args.folders))
    raise SystemExit(int(not all(results)))
