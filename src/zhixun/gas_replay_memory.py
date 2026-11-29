"""Bounded class-stratified training-only rehearsal; inference head stays unchanged."""
import copy,hashlib,json
import numpy as np
from zhixun.a_gas_runtime import _shape
from zhixun.stage_calibration import fit_gas_calibration
KEY='dg_a_replay_memory_v1'
def identity(x,y):return hashlib.sha256(np.ascontiguousarray(x,dtype='<f8').tobytes()+np.ascontiguousarray(y,dtype='<i8').tobytes()).hexdigest()
def contract(model):return hashlib.sha256(json.dumps({'paths':model.meta['paths'],'classes':model.meta['classes']},sort_keys=True).encode()).hexdigest()
def restore_memory(parent):
    p=parent.meta.get(KEY)
    if p is None:return np.empty((0,128)),np.empty(0,dtype=int)
    x=np.asarray(p['x'],dtype=float);y=np.asarray(p['y'])
    if p['contract']!=contract(parent) or x.ndim!=2 or x.shape!=(len(y),128) or len(y)>384 or y.dtype.kind not in 'iu' or np.any((y<0)|(y>=6)) or not np.isfinite(x).all() or identity(x,y)!=p['sha256']:raise ValueError('Invalid training replay memory')
    return x,y.astype(int)
def coreset(x,y,per_class):
    scale=np.maximum(np.median(np.abs(x),axis=0),1e-8);z=_shape(x,scale);selected=[]
    for c in range(6):
        ix=np.flatnonzero(y==c)
        if len(ix)<=per_class:selected.extend(ix.tolist());continue
        a=z[ix];first=int(np.argmin(np.sum((a-a.mean(axis=0))**2,axis=1)));keep=[first];distance=np.sum((a-a[first])**2,axis=1)
        while len(keep)<per_class:
            distance[keep]=-1;index=int(np.argmax(distance));keep.append(index);distance=np.minimum(distance,np.sum((a-a[index])**2,axis=1))
        selected.extend(ix[keep].tolist())
    return x[selected],y[selected]
def fit_memory(parent,x,y,*,per_class=32):
    if per_class not in (8,32,64) or x.shape!=(len(y),128) or not len(y) or y.dtype.kind not in 'iu' or np.any((y<0)|(y>=6)) or not np.isfinite(x).all():raise ValueError('Invalid gas memory training')
    old_x,old_y=restore_memory(parent);pool_x=np.concatenate((x,old_x));pool_y=np.r_[y,old_y]
    keys=[hashlib.sha256(row.astype('<f8').tobytes()+np.array([label],dtype='<i8').tobytes()).digest() for row,label in zip(pool_x,pool_y,strict=True)]
    keep=[];seen=set()
    for i,key in enumerate(keys):
        if key not in seen:keep.append(i);seen.add(key)
    pool_x,pool_y=pool_x[keep],pool_y[keep]
    model=copy.deepcopy(parent);model,head=fit_gas_calibration(model,pool_x,pool_y,noise=.04,share=.85,toluene_penalty=1.)
    mx,my=coreset(pool_x,pool_y,per_class)
    model.meta[KEY]={'x':mx.tolist(),'y':my.tolist(),'sha256':identity(mx,my),'contract':contract(model),'per_class':per_class,'scope':'authorized_training_rows_only_no_public_or_hidden'}
    return model,{'strategy':'bounded_class_coreset_rehearsal','per_class':per_class,'current_rows':len(y),'prior_memory_rows':len(old_y),'unique_fit_rows':len(pool_y),'saved_memory_rows':len(my),'fit_class_support':np.bincount(pool_y,minlength=6).tolist(),'seed':42,'native_parameters_scaler_adam_preserved':True,'head':head}
