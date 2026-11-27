"""Bounded, class-balanced memory of authorized A training rows only."""
import hashlib,json,zipfile
from pathlib import Path
import numpy as np
from zhixun.data import Dataset,digest,write_json
from zhixun.a_next_round import train_candidate
from zhixun.a_gas_runtime import fit_gas_head
def selected(data,indices):
    ix=np.asarray(indices,dtype=int)
    return Dataset(tuple(data.ids[i] for i in ix),data.x[ix],data.y[ix],data.groups)
def merge_training(current,previous=None,*,forbidden_ids=(),cap=2048):
    if type(cap) is not int or cap<18:raise ValueError('Training memory must support all six classes')
    forbidden=set(forbidden_ids)
    if set(current.ids)&forbidden:raise ValueError('Current training overlaps validation')
    if len(set(current.ids))!=len(current.ids):raise ValueError('Duplicate current training IDs')
    if previous is None:combined=current;past=0
    else:
        lookup={key:i for i,key in enumerate(current.ids)};keep=[]
        for i,key in enumerate(previous.ids):
            if key in forbidden:continue
            if key in lookup:
                j=lookup[key]
                if previous.y[i]!=current.y[j] or not np.array_equal(previous.x[i],current.x[j]):
                    raise ValueError('A training ID changed its feature/target values')
            else:keep.append(i)
        # Current rows are never downsampled; extra replay overhead is bounded.
        if len(keep)>cap:
            keep=balanced_indices(previous,keep,cap)
        past=len(keep)
        combined=current if not keep else Dataset(current.ids+tuple(previous.ids[i] for i in keep),
           np.concatenate((current.x,previous.x[keep])),np.concatenate((current.y,previous.y[keep])),current.groups|previous.groups)
    memory=combined if len(combined.ids)<=cap else selected(combined,balanced_indices(combined,list(range(len(combined.ids))),cap))
    return combined,memory,{'current_rows':len(current.ids),'replayed_past_rows':past,'readout_rows':len(combined.ids),
                          'stored_rows':len(memory.ids),'memory_cap':cap,'validation_rows_used_for_fitting':0}
def balanced_indices(data,indices,cap):
    groups={k:[] for k in range(6)}
    for i in indices:groups[int(data.y[i])].append(i)
    for k in groups:groups[k].sort(key=lambda i:hashlib.sha256(('DG-A-memory42/'+data.ids[i]).encode()).digest())
    out=[];position=0
    while len(out)<cap:
        added=False
        for k in groups:
            if position<len(groups[k]) and len(out)<cap:out.append(groups[k][position]);added=True
        if not added:break
        position+=1
    return sorted(out)
def replay_candidate(parent,current,readout,round_index,deadline):
    # Native Adam still sees only the current authorized projection. Memory
    # only refits the original 65% shape readout; no new predictor at inference.
    m,losses,info=train_candidate(parent,current,round_index,deadline,defer_readout=True)
    m,fit=fit_gas_head(m,readout.x,readout.y)
    info['gas_readout']=fit;info['readout_memory_rows']=len(readout.ids)
    return m,losses,info

def remember_training(state,parent,current,forbidden_ids,*,cap=2048):
    """Persist only observed authorized training data; never cache a model choice."""
    folder=state/'a-readout-training-memory';file=folder/'training.npz';receipt=folder/'receipt.json'
    if state.is_symlink() or folder.is_symlink() or file.is_symlink() or receipt.is_symlink():
        return current,{'replayed_past_rows':0,'cache_recovery':'unsafe_cache_path_disabled','role':'training_only'}
    folder.mkdir(exist_ok=True)
    identity=hashlib.sha256(json.dumps({'profile':parent.meta['profile'],'paths':parent.meta['paths'],
                 'classes':parent.meta['classes'],'cap':cap,'source':digest(Path(__file__))},sort_keys=True).encode()).hexdigest()
    previous=None;recovery=''
    if file.exists() and receipt.exists():
        try:
            meta=json.loads(receipt.read_text(encoding='utf-8'))
            if meta['identity']!=identity or digest(file)!=meta['sha256']:raise ValueError('Invalid training memory digest/schema')
            with zipfile.ZipFile(file) as z:
                if sum(i.file_size for i in z.infolist())>6*1024*1024:raise ValueError('Memory exceeds byte budget')
            with np.load(file,allow_pickle=False) as data:
                ids,x,y=data['ids'],data['x'],data['y']
                if ids.dtype.kind!='U' or ids.ndim!=1 or len(ids)>cap or x.shape!=(len(ids),128) or y.shape!=(len(ids),):
                    raise ValueError('Invalid memory shapes')
                if not np.isfinite(x).all() or y.dtype.kind not in 'iu' or np.any((y<0)|(y>=6)) or len(set(ids))!=len(ids):
                    raise ValueError('Invalid training memory values')
                previous=Dataset(tuple(map(str,ids)),x.copy(),y.copy(),frozenset())
        except (ValueError,KeyError,OSError,zipfile.BadZipFile) as e:
            previous=None;recovery=type(e).__name__
    try:
        pool,memory,report=merge_training(current,previous,forbidden_ids=forbidden_ids,cap=cap)
    except ValueError:
        if previous is None:raise
        # A revised projection must not let stale cached rows stop the round.
        # Preserve the original current-only training behavior on incompatibility.
        pool,memory,report=merge_training(current,None,forbidden_ids=forbidden_ids,cap=cap)
        recovery='ValueError_changed_training_projection'
    if max(map(len,memory.ids),default=0)>256:
        return current,{'replayed_past_rows':0,'cache_recovery':'oversized_training_ID_disabled','role':'training_only'}
    pending=folder/'training.pending'
    with pending.open('wb') as f:
        np.savez_compressed(f,ids=np.asarray(memory.ids,dtype=str),x=np.asarray(memory.x,dtype=np.float64),y=np.asarray(memory.y,dtype=np.int64))
    pending.replace(file)
    write_json(receipt,{'identity':identity,'sha256':digest(file),'rows':len(memory.ids),
                         'role':'authorized_training_memory_not_deployment_authorization'})
    return pool,{**report,'cache_recovery':recovery,'memory_sha256':digest(file),
                   'role':'authorized_training_memory_not_deployment_authorization'}
