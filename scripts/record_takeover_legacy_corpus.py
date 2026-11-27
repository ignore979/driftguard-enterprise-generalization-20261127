"""Preserve the first, uninstrumented corpus success and exception without inventing resource data."""
from datetime import UTC,datetime
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from zhixun.bearing_swanlab import PROJECT,WORKSPACE,connect,publish_run
from zhixun.data import digest,write_json
from zhixun.tracking import Recorder

if __name__=='__main__':
    out=ROOT/'artifacts'/f'c-study-corpus-audit-{datetime.now(UTC):%Y%m%dT%H%M%S}'
    out.mkdir()
    for name,source,failed in (
        ('first-interrupted-generation','c-policy-20261125T140431-ef9db834',True),
        ('first-successful-generation','c-policy-20261125T140539-046ddc9d',False)):
        folder=out/name
        folder.mkdir()
        original=ROOT/'artifacts'/source
        registration=json.loads((original/'registration.json').read_text(encoding='utf-8'))
        config={'scope':'retrospective_journal_of_actual_local_corpus_generation','original_source':source,
                'original_registration_sha256':digest(original/'registration.json'),'seed':20261125,
                'source_registration':registration,'new_annotation_rows':0,
                'resources':{'cpu_seconds':None,'wall_seconds':None,
                             'limitation':'Initial generator did not instrument CPU or wall time; no estimates are presented'},
                'interruption_reason':'zero_epoch_retention_control_rejected_by_vendor_fit' if failed else '',
                'adoption':'no_partial_data_used' if failed else 'used_for_new_sampler_training'}
        write_json(folder/'registration.json',config)
        rec=Recorder(folder,config,mode='offline',project=PROJECT,workspace=WORKSPACE)
        rec.log(0,{'execution/completed':int(not failed),'resources/cpu_measurement_available':0,
                   'resources/wall_measurement_available':0,'resources/new_annotation_rows':0})
        if not failed:
            for partition in ('training','evaluation'):
                evidence=json.loads((original/f'{partition}_evidence.json').read_text(encoding='utf-8'))
                for i,row in enumerate(evidence):
                    rec.log(i+1, {f'{partition}/'+role+'/'+k:v for role,key in (('parent','before'),('candidate','after'))
                                  for k,v in row[key].items() if isinstance(v,(int,float))})
        rec.finish(failed=failed)
        write_json(folder/'result.json',{'status':'interrupted' if failed else 'completed','source':source,
                                         'resource_measurement_available':False})
        if failed:
            write_json(folder/'failure.json',{'error_type':'ValueError','source':'original generator','partial_data_used':False})
        receipt=publish_run(ROOT,folder,config,connect(),expected_state='CRASHED' if failed else 'FINISHED')
        print(name,receipt['status'],receipt.get('cloud_url',''),flush=True)
