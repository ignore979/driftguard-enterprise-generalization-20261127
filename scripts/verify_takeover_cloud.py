"""Read back known 20261125 journals without resuming/uploading them again."""
from __future__ import annotations
import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from zhixun.bearing_swanlab import connect, publish_run, verify_remote
from zhixun.cloud import expected_points, normalize_config
from zhixun.data import digest, write_json
import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folders', nargs='+', type=Path)
    args = ap.parse_args()
    api = connect()
    for folder in args.folders:
        folder = folder.resolve()
        folder.relative_to(ROOT/'artifacts')
        receipt_file = folder/'swanlab_publication.json'
        if not receipt_file.exists():
            print(folder.name, 'upload_pending', flush=True)
            continue
        receipt = json.loads(receipt_file.read_text(encoding='utf-8'))
        run_id = receipt['remote_run_id']
        history = folder/'history.jsonl'
        points = expected_points([json.loads(s) for s in history.read_text(encoding='utf-8').splitlines() if s.strip()])
        if digest(history) != receipt['history_sha256']:
            raise ValueError('History mutated after upload')
        log = next((folder/'swanlog').glob('run-*'), None)
        if log is None:
            log = next((ROOT/'lab'/digest(folder/'result.json')[:16]).glob('run-*'))
        config = normalize_config(yaml.safe_load((log/'files/config.yaml').read_text(encoding='utf-8')))
        state = 'CRASHED' if (folder/'failure.json').exists() else 'FINISHED'
        try:
            details = verify_remote(api, run_id, folder.name, config, points, expected_state=state)
        except Exception as exc:
            print(folder.name, 'readback_pending', type(exc).__name__,
                  str(exc)[:200] if isinstance(exc,ValueError) else '', flush=True)
        else:
            receipt.update(status='verified', cloud_record_verified=True, cloud_url=receipt['target_url'],
                           updated_utc=datetime.now(UTC).isoformat(), **details)
            write_json(receipt_file, receipt)
            run_file=folder/'run.json'
            if run_file.exists():
                run_record=json.loads(run_file.read_text(encoding='utf-8'))
                if 'tracking' in run_record:
                    run_record['tracking']=receipt
                    write_json(run_file,run_record)
            print(folder.name, 'verified', receipt['cloud_url'], details['checked_scalar_points'], flush=True)


if __name__ == '__main__':
    main()
