#!/usr/bin/env python3
"""Validate only files listed in the V6 manifest; never discovers old data as new."""
import csv,datetime,hashlib,json,math
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT=Path(__file__).resolve().parent
MANIFEST=ROOT/'recording_manifest.csv' if (ROOT/'recording_manifest.csv').exists() else ROOT/'recording_manifest_template.csv'
FIELDS=['recording_id','session_id','label','json_path','recording_date_utc','radar_device','radar_position','radar_orientation_deg','subject_distance_m','subject_orientation','operator_id','environment_notes','configuration_id','notes']
def write_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def finite_num(x):
    try:return math.isfinite(float(x))
    except (TypeError,ValueError):return False
def parse_date(x):
    try:
        d=datetime.datetime.fromisoformat(x.replace('Z','+00:00'));return d.tzinfo is not None and d.utcoffset()==datetime.timedelta(0)
    except Exception:return False
def json_fingerprint(obj):
    sig=[];counts=[]
    for f in obj.get('data',[]):
        cloud=f.get('frameData',{}).get('pointCloud',[]) if isinstance(f,dict) else []
        rows=[]
        for p in cloud if isinstance(cloud,list) else []:
            if isinstance(p,list) and len(p)==7 and all(finite_num(z) for z in p[:3]):rows.append([float(z) for z in p[:3]])
        if rows:
            a=np.asarray(rows);q10,q90=np.quantile(a,[.1,.9],axis=0);sig.append(np.r_[len(a),np.mean(a,axis=0),q90-q10]);counts.append(len(a))
        else:sig.append(np.zeros(7));counts.append(0)
    return np.asarray(sig,dtype=float),np.asarray(counts)
def main():
    with MANIFEST.open(encoding='utf8',newline='') as f:
        reader=csv.DictReader(f);missing=set(FIELDS)-set(reader.fieldnames or []);rows=list(reader)
    if missing:raise ValueError(f'Manifest missing required columns: {sorted(missing)}')
    recordings=[];frames=[];rejected=[];loaded=[];seen_ids=set();seen_hash={}
    for row in rows:
        rid=row['recording_id'].strip();label=row['label'].strip();session=row['session_id'].strip();reasons=[]
        if not rid or rid in seen_ids:reasons.append('missing_or_duplicate_recording_id')
        seen_ids.add(rid)
        if label not in ('Human','Dog'):reasons.append('invalid_label')
        if not session:reasons.append('missing_session_id')
        for key in ('recording_date_utc','radar_position','radar_orientation_deg','subject_distance_m','subject_orientation','configuration_id'):
            if not row.get(key,'').strip():reasons.append('missing_metadata:'+key)
        if row.get('recording_date_utc') and not parse_date(row['recording_date_utc']):reasons.append('recording_date_not_UTC_ISO8601')
        if row.get('radar_device')!='xWR6843':reasons.append('wrong_or_missing_radar_device')
        if not finite_num(row.get('radar_orientation_deg')):reasons.append('invalid_radar_orientation_deg')
        if not finite_num(row.get('subject_distance_m')) or (finite_num(row.get('subject_distance_m')) and float(row['subject_distance_m'])<=0):reasons.append('invalid_subject_distance_m')
        rel=Path(row.get('json_path',''));p=(ROOT/rel).resolve()
        try:p.relative_to((ROOT/'recordings').resolve())
        except ValueError:reasons.append('json_path_outside_dataset_v6_recordings')
        digest='';obj=None;fs=[];parse_error=''
        if not p.is_file():reasons.append('json_file_missing')
        else:
            raw=p.read_bytes();digest=hashlib.sha256(raw).hexdigest()
            if digest in seen_hash:reasons.append('exact_duplicate_of:'+seen_hash[digest])
            else:seen_hash[digest]=rid
            try:
                obj=json.loads(raw);fs=obj.get('data',[])
                if not isinstance(obj,dict) or not isinstance(fs,list):raise ValueError('root object/data list invalid')
            except Exception as e:parse_error=str(e);reasons.append('invalid_json_or_data:'+parse_error);obj=None;fs=[]
        frame_nums=[];timestamps=[];valid_count=0;empty_count=0;nonempty=0;signature=None;counts=None
        if obj is not None:
            if obj.get('device')!='xWR6843':reasons.append('json_device_mismatch')
            if obj.get('demo')!='x843 Out of Box Demo':reasons.append('unsupported_demo')
            if not isinstance(obj.get('cfg'),list):reasons.append('cfg_missing_or_not_list')
            for i,frame in enumerate(fs):
                fr=[]
                if not isinstance(frame,dict):frame={};fr.append('malformed_frame_object')
                fd=frame.get('frameData');fd=fd if isinstance(fd,dict) else {};ts=frame.get('timestamp');num=fd.get('frameNum');cloud=fd.get('pointCloud')
                if not isinstance(ts,(int,float)) or isinstance(ts,bool) or not finite_num(ts):fr.append('missing_or_invalid_timestamp')
                if not isinstance(num,int) or isinstance(num,bool):fr.append('missing_or_invalid_frameNum')
                if not isinstance(cloud,list):fr.append('missing_or_invalid_pointCloud');cloud=[]
                if len(cloud)==0:empty_count+=1;fr.append('empty_point_cloud')
                else:nonempty+=1
                bad=0
                for point in cloud:
                    if not isinstance(point,list) or len(point)!=7 or not all(finite_num(v) for v in point[:3]):bad+=1
                if bad:fr.append(f'invalid_xyz_rows:{bad}')
                if not fr:valid_count+=1
                if isinstance(ts,(int,float)) and finite_num(ts):timestamps.append(float(ts))
                else:timestamps.append(None)
                frame_nums.append(num if isinstance(num,int) and not isinstance(num,bool) else None)
                if fr:frames.append({'recording_id':rid,'session_id':session,'label':label,'frame_index':i,'frame_num':num,'timestamp':ts,'point_count':len(cloud),'reason':';'.join(fr)})
            num_breaks=sum(a is None or b is None or b-a!=1 for a,b in zip(frame_nums,frame_nums[1:]))
            intervals=[b-a for a,b in zip(timestamps,timestamps[1:]) if a is not None and b is not None]
            big_gaps=sum(d>100 for d in intervals);bad_intervals=sum(d<=0 for d in intervals)
            signature,counts=json_fingerprint(obj)
            loaded.append({'recording_id':rid,'label':label,'session_id':session,'sha256':digest,'signature':signature,'counts':counts})
        else:num_breaks=big_gaps=bad_intervals=0;intervals=[]
        status='accepted' if obj is not None and label in ('Human','Dog') and valid_count>=10 and not reasons else 'rejected'
        recordings.append({**row,'sha256':digest,'json_readable':obj is not None,'frame_count':len(fs),'valid_frames':valid_count,'empty_frames':empty_count,'nonempty_frames':nonempty,'frame_number_discontinuities':num_breaks,'timestamp_gaps_over_100ms':big_gaps,'nonpositive_timestamp_intervals':bad_intervals,'timestamp_start':min([x for x in timestamps if x is not None],default=''),'timestamp_end':max([x for x in timestamps if x is not None],default=''),'duration_source_units':(max([x for x in timestamps if x is not None])-min([x for x in timestamps if x is not None])) if len([x for x in timestamps if x is not None])>1 else '','status':status,'recording_reasons':';'.join(reasons)})
        if status=='rejected':rejected.append({'recording_id':rid,'session_id':session,'label':label,'reason':';'.join(reasons) or 'fewer_than_10_valid_frames'})
    dups=[]
    for i,a in enumerate(loaded):
        for b in loaded[i+1:]:
            if not len(a['counts']) or len(a['counts'])!=len(b['counts']):continue
            eq=float(np.mean(a['counts']==b['counts']))
            aa=a['signature'][:,1:];bb=b['signature'][:,1:]
            scale=np.maximum(np.quantile(np.vstack([aa,bb]),.9,axis=0)-np.quantile(np.vstack([aa,bb]),.1,axis=0),1e-9)
            delta=float(np.mean(np.abs(aa-bb)/scale))
            if eq>=.98 and delta<=.02 and a['sha256']!=b['sha256']:
                dups.append({'recording_a':a['recording_id'],'recording_b':b['recording_id'],'exact_duplicate':False,'equal_point_count_frame_fraction':eq,'mean_normalized_centroid_spread_delta':delta,'action':'suspicious_near_duplicate_review_required'})
    write_csv(ROOT/'validated_recordings.csv',recordings,list(recordings[0]) if recordings else FIELDS+['sha256','json_readable','frame_count','valid_frames','empty_frames','nonempty_frames','frame_number_discontinuities','timestamp_gaps_over_100ms','nonpositive_timestamp_intervals','timestamp_start','timestamp_end','duration_source_units','status','recording_reasons'])
    write_csv(ROOT/'rejected_frames.csv',frames,['recording_id','session_id','label','frame_index','frame_num','timestamp','point_count','reason'])
    write_csv(ROOT/'rejected_recordings.csv',rejected,['recording_id','session_id','label','reason'])
    write_csv(ROOT/'duplicate_pairs.csv',dups,['recording_a','recording_b','exact_duplicate','equal_point_count_frame_fraction','mean_normalized_centroid_spread_delta','action'])
    by=defaultdict(set)
    for r in recordings:
        if r['status']=='accepted':by[r['session_id']].add(r['label'])
    report=['# V6 dataset quality report','',f'Manifest used: `{MANIFEST.name}`. New recordings listed: **{len(recordings)}**; accepted: **{sum(r["status"]=="accepted" for r in recordings)}**; rejected: **{len(rejected)}**; rejected frames: **{len(frames)}**; suspicious near-duplicate pairs: **{len(dups)}**. Exact byte duplicates are rejected and identified in `validated_recordings.csv`; near-duplicate flags require review and are not silently removed.','', '## Session/class coverage','']
    if not recordings:report.append('The manifest is currently header-only. No new physical V6 recordings are available, and the existing V1–V5 recordings were not imported or relabeled as V6 sessions. No new-session evaluation can run.')
    else:
        report += ['| Session | Accepted Human recordings | Accepted Dog recordings | Both labels present |','|---|---:|---:|---|']
        for s,labels in sorted(by.items()):report.append(f"| {s} | {sum(r['status']=='accepted' and r['session_id']==s and r['label']=='Human' for r in recordings)} | {sum(r['status']=='accepted' and r['session_id']==s and r['label']=='Dog' for r in recordings)} | {'yes' if labels=={'Human','Dog'} else 'no'} |")
    report += ['', '## Checks and outputs','', 'Each listed JSON is checked for root/device/demo/config/data structure, frame count, seven-value point rows, finite XYZ, timestamps, frame numbers, empty clouds, timestamp gaps, and frame discontinuities. Frame timestamps are retained in their source units; adjacent intervals above 100 are counted using the V2 threshold, and nonpositive intervals are counted separately. Only XYZ numeric validity is required for feature use; other tuple fields are not interpreted. `rejected_frames.csv`, `rejected_recordings.csv`, and `duplicate_pairs.csv` provide row-level details.', '', 'Near-duplicate screening is a conservative heuristic: equal frame count, at least 98% matching per-frame point counts, and mean normalized difference no more than 0.02 across per-frame XYZ centroid/spread signatures. It can miss duplicates with changed timing/frame alignment and can flag genuinely similar repeated behavior. It is only a review signal, not proof or an automatic exclusion.', '', 'No metrics should be computed until new multi-session recordings are present and each session contains both classes.']
    (ROOT/'dataset_quality_report.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    print(json.dumps({'manifest':MANIFEST.name,'recordings':len(recordings),'accepted':sum(r['status']=='accepted' for r in recordings),'rejected':len(rejected),'rejected_frames':len(frames),'near_duplicate_pairs':len(dups)},indent=2))
if __name__=='__main__':main()
