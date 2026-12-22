"""Windowed features for TI xWR6843 Out of Box Demo point clouds."""
import json
from pathlib import Path
import numpy as np

WINDOW=10
GAP_MS=100.0
# The first three columns are XYZ coordinates in the OOB point cloud. This
# project has no SDK schema file to verify the remaining four columns, so they
# are deliberately excluded (including Doppler/SNR).

def load_recording(path):
    with open(path, encoding='utf-8') as f: obj=json.load(f)
    if obj.get('device')!='xWR6843' or obj.get('demo')!='x843 Out of Box Demo': raise ValueError('Unexpected radar format')
    return obj

def frame_features(frame):
    rows=frame.get('frameData',{}).get('pointCloud',[])
    a=np.asarray(rows,dtype=float)
    if a.size==0: a=np.empty((0,7))
    if a.ndim!=2 or a.shape[1]!=7: raise ValueError('Expected seven values per point')
    a=a[np.isfinite(a[:,:3]).all(axis=1)]
    n=len(a); out=[float(n)]
    if n:
        xyz=a[:,:3]
        for k in range(3):
            v=xyz[:,k]; out += [float(np.median(v)),float(np.quantile(v,.1)),float(np.quantile(v,.9)),float(np.quantile(v,.9)-np.quantile(v,.1)),float(np.median(np.abs(v-np.median(v))))]
        r=np.linalg.norm(xyz,axis=1)
        out += [float(np.median(r)),float(np.quantile(r,.1)),float(np.quantile(r,.9)),float(np.quantile(r,.9)-np.quantile(r,.1))]
    else: out += [0.0]*19
    return np.asarray(out)

def feature_names():
    n=['point_count']
    for c in 'xyz': n += [f'{c}_{s}' for s in ('median','p10','p90','robust_extent','mad')]
    n += ['range_median','range_p10','range_p90','range_extent']
    return n+[f'temporal_{i}' for i in range(len(n)+1)]

def extract_windows(obj, window=WINDOW, gap_ms=GAP_MS):
    fs=obj['data']; rows=[]
    valid=[]
    for f in fs:
        fd=f.get('frameData',{}); valid.append((frame_features(f),fd.get('frameNum'),f.get('timestamp')))
    for start in range(0,len(valid)-window+1,window):
        chunk=valid[start:start+window]
        ok=True
        for a,b in zip(chunk,chunk[1:]):
            if a[1] is None or b[1] is None or b[1]-a[1]!=1: ok=False
            if a[2] is None or b[2] is None or not (0 < b[2]-a[2] <= gap_ms): ok=False
        if not ok: continue
        m=np.vstack([x[0] for x in chunk]); d=np.diff(m,axis=0)
        row=np.r_[np.median(m,axis=0),np.quantile(m,.9,axis=0)-np.quantile(m,.1,axis=0),np.median(np.abs(d),axis=0)]
        rows.append(row)
    return np.asarray(rows,dtype=float)
