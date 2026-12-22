#!/usr/bin/env python3
"""Create V2-compatible original-60 and V4-compatible temporal-45 V6 features."""
import csv,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;MANIFEST=ROOT/'recording_manifest.csv' if (ROOT/'recording_manifest.csv').exists() else ROOT/'recording_manifest_template.csv'
META=['recording_id','session_id','label','original_filename','first_frame_index','last_frame_index']
BASE=['point_count']+[f'{c}_{s}' for c in 'xyz' for s in ('median','p10','p90','robust_extent','mad')]+['range_median','range_p10','range_p90','range_extent']
ORIGINAL=[f'{pre}{n}' for pre in ('window_median_','window_p90_minus_p10_','median_abs_frame_change_') for n in BASE]
TEMPORAL=(['point_count_mean','point_count_sd','point_count_min','point_count_max','point_count_p90_minus_p10','point_count_mean_abs_step','point_count_step_sd']+
 [f'centroid_{a}_{s}' for a in 'xyz' for s in ('temporal_sd','temporal_p90_minus_p10')]+
 [f'spread_{a}_{s}' for a in 'xyz' for s in ('temporal_mean','temporal_sd','mean_signed_step','mean_abs_step')]+
 [f'centroid_step_{a}_{s}' for a in 'xyz' for s in ('mean_signed','sd','mean_abs')]+
 ['centroid_step_magnitude_mean','centroid_step_magnitude_median','centroid_step_magnitude_sd','centroid_step_magnitude_max','centroid_path_length','centroid_net_displacement','centroid_path_efficiency','centroid_direction_cosine_mean','centroid_direction_cosine_sd','centroid_direction_cosine_min','centroid_near_zero_step_fraction'])
def save(path,rows,fields):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def original_frame(cloud):
    a=np.asarray(cloud,dtype=float)
    if a.ndim!=2 or a.shape[1]!=7 or not len(a) or not np.isfinite(a).all():raise ValueError('invalid_or_empty_7_value_pointCloud')
    xyz=a[:,:3];out=[float(len(xyz))]
    for k in range(3):
        v=xyz[:,k];med=np.median(v);q10,q90=np.quantile(v,[.1,.9]);out.extend([med,q10,q90,q90-q10,np.median(np.abs(v-med))])
    r=np.linalg.norm(xyz,axis=1);q10,q90=np.quantile(r,[.1,.9]);out.extend([np.median(r),q10,q90,q90-q10])
    return np.asarray(out,dtype=float)
def temporal_vector(chunk):
    counts=[];cent=[];spread=[]
    for f in chunk:
        a=np.asarray(f['frameData']['pointCloud'],dtype=float);xyz=a[:,:3]
        counts.append(len(xyz));cent.append(np.mean(xyz,axis=0));q10,q90=np.quantile(xyz,[.1,.9],axis=0);spread.append(q90-q10)
    counts=np.asarray(counts,float);cent=np.asarray(cent);spread=np.asarray(spread);steps=np.diff(cent,axis=0);mags=np.linalg.norm(steps,axis=1);ds=np.diff(spread,axis=0)
    out=[np.mean(counts),np.std(counts),np.min(counts),np.max(counts),np.quantile(counts,.9)-np.quantile(counts,.1),np.mean(np.abs(np.diff(counts))),np.std(np.diff(counts))]
    for k in range(3):out.extend([np.std(cent[:,k]),np.quantile(cent[:,k],.9)-np.quantile(cent[:,k],.1)])
    for k in range(3):out.extend([np.mean(spread[:,k]),np.std(spread[:,k]),np.mean(ds[:,k]),np.mean(np.abs(ds[:,k]))])
    for k in range(3):out.extend([np.mean(steps[:,k]),np.std(steps[:,k]),np.mean(np.abs(steps[:,k]))])
    path=float(np.sum(mags));net=float(np.linalg.norm(cent[-1]-cent[0]));unit=[s/m for s,m in zip(steps,mags) if m>1e-12];cos=[float(np.clip(np.dot(a,b),-1,1)) for a,b in zip(unit,unit[1:])]
    out.extend([np.mean(mags),np.median(mags),np.std(mags),np.max(mags),path,net,net/path if path else 0.0,np.mean(cos) if cos else 0.0,np.std(cos) if cos else 0.0,np.min(cos) if cos else 0.0,float(np.mean(mags<=1e-12))])
    a=np.asarray(out,float)
    if len(a)!=45 or not np.isfinite(a).all():raise ValueError('invalid_temporal_features')
    return a
def main():
    val=list(csv.DictReader((ROOT/'validated_recordings.csv').open(encoding='utf8')))
    accepted=[r for r in val if r['status']=='accepted'];manifest={}
    with MANIFEST.open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):manifest[r['recording_id']]=r
    output=[];rejected=[]
    for r in accepted:
        m=manifest[r['recording_id']];path=(ROOT/m['json_path']).resolve();obj=json.loads(path.read_text(encoding='utf8'));data=obj['data']
        for start in range(0,len(data)-9,10):
            chunk=data[start:start+10];why=[]
            for i,f in enumerate(chunk):
                try:original_frame(f['frameData']['pointCloud'])
                except (KeyError,TypeError,ValueError):why.append(f'frame_{start+i}:invalid_or_empty_pointCloud')
            for a,b in zip(chunk,chunk[1:]):
                fa,fb=a.get('frameData',{}),b.get('frameData',{});ta,tb=a.get('timestamp'),b.get('timestamp');na,nb=fa.get('frameNum'),fb.get('frameNum')
                if not isinstance(na,int) or not isinstance(nb,int) or nb-na!=1:why.append('frame_number_discontinuity')
                try:dt=float(tb)-float(ta)
                except (TypeError,ValueError):dt=-1
                if not 0<dt<=100:why.append('timestamp_missing_nonpositive_or_gap_over_100ms')
            if why:
                rejected.append({'recording_id':r['recording_id'],'session_id':r['session_id'],'label':r['label'],'first_frame_index':start,'last_frame_index':start+9,'reason':'|'.join(sorted(set(why)))});continue
            try:
                frame=np.vstack([original_frame(f['frameData']['pointCloud']) for f in chunk]);d=np.diff(frame,axis=0)
                orig=np.r_[np.median(frame,axis=0),np.quantile(frame,.9,axis=0)-np.quantile(frame,.1,axis=0),np.median(np.abs(d),axis=0)]
                temp=temporal_vector(chunk);allv=np.r_[orig,temp]
                if len(orig)!=60 or len(allv)!=105 or not np.isfinite(allv).all():raise ValueError('nonfinite_or_wrong_feature_count')
                row={'recording_id':r['recording_id'],'session_id':r['session_id'],'label':r['label'],'original_filename':path.name,'first_frame_index':start,'last_frame_index':start+9};row.update(dict(zip(ORIGINAL+TEMPORAL,allv.tolist())));output.append(row)
            except (ValueError,KeyError,TypeError) as e:rejected.append({'recording_id':r['recording_id'],'session_id':r['session_id'],'label':r['label'],'first_frame_index':start,'last_frame_index':start+9,'reason':'feature_error:'+str(e)})
    save(ROOT/'features.csv',output,META+ORIGINAL+TEMPORAL)
    save(ROOT/'rejected_windows.csv',rejected,['recording_id','session_id','label','first_frame_index','last_frame_index','reason'])
    missing=sum(not np.isfinite(float(r[n])) for r in output for n in ORIGINAL+TEMPORAL)
    print(json.dumps({'recordings':len(accepted),'windows':len(output),'original_features':60,'temporal_features':45,'combined_features':105,'rejected_windows':len(rejected),'nonfinite_feature_values':missing},indent=2))
if __name__=='__main__':main()
