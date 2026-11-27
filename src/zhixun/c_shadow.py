"""Validated CPU search state, separate from the deployed bounded predictor.

Only a raw continuation passing its own original same-panel gate is committed
to SDK state. A complete bounded model still needs the deployment gate and
Sampler approval. State and primary artifacts are separately hashed/audited.
"""
import copy
import json
from pathlib import Path
import numpy as np
from zhixun.vendor.model import Model
from zhixun.c_boost_runtime import HEAD_KEY
from zhixun.c_round_model import continue_c,promote_c
from zhixun.contest_c_runtime import C_SCHEDULE
from zhixun.data import digest,write_json

def prefix(parent):
    model=copy.deepcopy(parent)
    model.meta.pop(HEAD_KEY,None)
    model.meta.pop('dg_generalization_readout_v3',None)
    if hasattr(model,'generalization_booster'):del model.generalization_booster
    if hasattr(model,'booster'):del model.booster
    model.__class__=Model
    return model

def continuation(parent,training,validation,state,index,deadline,panel_revision,measure):
    folder=state/'c-confirmed-search';folder.mkdir(exist_ok=True)
    checkpoint=folder/'checkpoint.npz';receipt_file=folder/'receipt.json'
    previous={};recovery=''
    if checkpoint.exists() and receipt_file.exists():
        try:
            previous=json.loads(receipt_file.read_text(encoding='utf-8'))
            if digest(checkpoint)!=previous['checkpoint_sha256']:raise ValueError('Search checkpoint digest mismatch')
            search=Model.load(checkpoint)
            if search.meta.get('profile')!='C' or HEAD_KEY in search.meta or 'dg_generalization_readout_v3' in search.meta:raise ValueError('Search checkpoint identity mismatch')
            if not np.array_equal(search.mean,parent.mean) or not np.array_equal(search.scale,parent.scale):
                raise ValueError('Search checkpoint scaling differs from received primary')
            if search.meta['paths']!=parent.meta['paths']:raise ValueError('Search checkpoint feature schema differs')
        except (ValueError,KeyError,OSError) as exc:
            search=prefix(parent);previous={};recovery=type(exc).__name__
    else:search=prefix(parent)
    before,before_detail=measure('C',search,validation)
    origin=previous['origin'] if previous.get('panel_revision')==panel_revision else before_detail
    old_steps=search.meta['steps'];epochs,rate=C_SCHEDULE[min(index,len(C_SCHEDULE))-1]
    proposed,losses,audit=continue_c(search,training.x,training.y,epochs=epochs,learning_rate=rate,strategy='condition',deadline=deadline)
    after,after_detail=measure('C',proposed,validation)
    # This is validation of a search state, never authorization to deploy it.
    gate=promote_c(origin,before_detail,after_detail)
    if gate['pass']:search=proposed
    temporary=folder/'checkpoint.pending'
    search.save(temporary);temporary.replace(checkpoint)
    saved={'checkpoint_sha256':digest(checkpoint),'origin':origin,'panel_revision':panel_revision,
           'last_validated_round':index,'search_adopted':gate['pass'],'search_gate':gate,
           'search_before':before,'search_candidate':after,'role':'non_deployed_CPU_search_state',
           'confirmation':'included_in_SDK_save_state_with_file_hash_manifest'}
    write_json(receipt_file,saved)
    report={**audit,'strategy':'confirmed_shadow_continuation','search_checkpoint_sha256':saved['checkpoint_sha256'],
            'search_gate':gate,'search_before':before,'search_candidate':after,
            'search_steps_before':old_steps,'search_steps_after':search.meta['steps'],
            'search_state_recovery':recovery,'search_is_not_deployed':True}
    return copy.deepcopy(search),losses,report
