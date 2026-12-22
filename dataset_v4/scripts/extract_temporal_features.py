#!/usr/bin/env python3
"""Extract measured XYZ/count temporal summaries for the verified V2 windows."""
import csv,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
V2=ROOT.parent/'dataset_v2'
CLASSES=('Human','Dog')
META=('recording_id','label','original_filename','first_frame_index','last_frame_index')

NAMES=(
 ['point_count_mean','point_count_sd','point_count_min','point_count_max','point_count_p90_minus_p10','point_count_mean_abs_step','point_count_step_sd']+
 [f'centroid_{a}_{s}' for a in 'xyz' for s in ('temporal_sd','temporal_p90_minus_p10')]+
 [f'spread_{a}_{s}' for a in 'xyz' for s in ('temporal_mean','temporal_sd','mean_signed_step','mean_abs_step')]+
 [f'centroid_step_{a}_{s}' for a in 'xyz' for s in ('mean_signed','sd','mean_abs')]+
 ['centroid_step_magnitude_mean','centroid_step_magnitude_median','centroid_step_magnitude_sd','centroid_step_magnitude_max','centroid_path_length','centroid_net_displacement','centroid_path_efficiency','centroid_direction_cosine_mean','centroid_direction_cosine_sd','centroid_direction_cosine_min','centroid_near_zero_step_fraction']
)

def feature_vector(chunk):
    counts=[];centroids=[];spreads=[]
    for f in chunk:
        cloud=np.asarray(f['frameData']['pointCloud'],dtype=float)
        if cloud.ndim!=2 or cloud.shape[1]!=7 or not len(cloud) or not np.isfinite(cloud[:,:3]).all(): raise ValueError('invalid pointCloud XYZ for temporal extraction')
        xyz=cloud[:,:3]
        counts.append(len(xyz)); centroids.append(np.mean(xyz,axis=0))
        q10,q90=np.quantile(xyz,[.1,.9],axis=0);spreads.append(q90-q10)
    counts=np.asarray(counts,dtype=float);centroids=np.asarray(centroids);spreads=np.asarray(spreads)
    steps=np.diff(centroids,axis=0);mags=np.linalg.norm(steps,axis=1); spread_steps=np.diff(spreads,axis=0)
    out=[np.mean(counts),np.std(counts),np.min(counts),np.max(counts),np.quantile(counts,.9)-np.quantile(counts,.1),np.mean(np.abs(np.diff(counts))),np.std(np.diff(counts))]
    for k in range(3):
        v=centroids[:,k];out.extend([np.std(v),np.quantile(v,.9)-np.quantile(v,.1)])
    for k in range(3): out.extend([np.mean(spreads[:,k]),np.std(spreads[:,k]),np.mean(spread_steps[:,k]),np.mean(np.abs(spread_steps[:,k]))])
    for k in range(3): out.extend([np.mean(steps[:,k]),np.std(steps[:,k]),np.mean(np.abs(steps[:,k]))])
    path=float(np.sum(mags));net=float(np.linalg.norm(centroids[-1]-centroids[0]))
    unit=[]
    for s,m in zip(steps,mags):
        if m>1e-12: unit.append(s/m)
    cos=[]
    for a,b in zip(unit,unit[1:]): cos.append(float(np.clip(np.dot(a,b),-1,1)))
    c=np.asarray(cos,dtype=float)
    out.extend([np.mean(mags),np.median(mags),np.std(mags),np.max(mags),path,net,net/path if path>0 else 0.0,
        np.mean(c) if len(c) else 0.0,np.std(c) if len(c) else 0.0,np.min(c) if len(c) else 0.0,float(np.mean(mags<=1e-12))])
    a=np.asarray(out,dtype=float)
    if len(a)!=len(NAMES) or not np.isfinite(a).all(): raise ValueError('bad temporal feature vector')
    return a

def main():
    base=list(csv.DictReader((V2/'features.csv').open(encoding='utf8')))
    output={};count=0
    for label in CLASSES:
        for p in sorted((ROOT.parent/'dataset_v2'/label).glob('*.json')):
            obj=json.loads(p.read_text(encoding='utf8'));rid=f'{label.lower()}_{p.stem}'
            for start in range(0,len(obj['data'])-9,10):
                chunk=obj['data'][start:start+10];valid=True
                for a,b in zip(chunk,chunk[1:]):
                    fa,fb=a.get('frameData',{}),b.get('frameData',{})
                    ta,tb=a.get('timestamp'),b.get('timestamp')
                    if fb.get('frameNum')-fa.get('frameNum')!=1 or not (0<tb-ta<=100):valid=False
                if not valid:continue
                try: output[(rid,start)]=feature_vector(chunk);count+=1
                except (KeyError,TypeError,ValueError): continue
    if len(output)!=len(base): raise RuntimeError(f'Temporal windows {len(output)} != V2 windows {len(base)}')
    for r in base:
        key=(r['recording_id'],int(r['first_frame_index']))
        if key not in output or int(r['last_frame_index'])!=key[1]+9: raise RuntimeError(f'V2 temporal window mismatch: {key}')
    def write(path,fields,rows):
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    fields=list(META)+NAMES;rows=[]
    for r in base:
        k=(r['recording_id'],int(r['first_frame_index'])); row={x:r[x] for x in META};row.update(dict(zip(NAMES,output[k].tolist())));rows.append(row)
    write(ROOT/'temporal_features.csv',fields,rows)
    original=[k for k in base[0] if k not in META];combined=[]
    for b,t in zip(base,rows):
        if tuple(b[k] for k in META)!=tuple(t[k] for k in META):raise RuntimeError('V2 row alignment failed')
        combined.append({**b,**{n:t[n] for n in NAMES}})
    write(ROOT/'combined_features.csv',list(base[0])+NAMES,combined)
    print(json.dumps({'windows':count,'temporal_feature_count':len(NAMES),'combined_feature_count':len(original)+len(NAMES),'source':'dataset_v2 raw JSON copies and features.csv'},indent=2))
if __name__=='__main__': main()
