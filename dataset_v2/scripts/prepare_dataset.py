#!/usr/bin/env python3
"""Audit the preserved recordings and write frame-level dataset metadata."""
import csv, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
CLASSES = (("Human", PROJECT / "human"), ("Dog", PROJECT / "dog" / "mud dog"))

def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

def main():
    meta=[]; rejected=[]; recs=[]; seen={}
    for label, source in CLASSES:
        for p in sorted(source.glob("*.json")):
            rid=f"{label.lower()}_{p.stem}"
            copied=ROOT/label/p.name
            raw=p.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
            parse_error=""
            try:
                obj=json.loads(raw)
                if not isinstance(obj,dict): raise ValueError("root is not an object")
                frames=obj.get("data")
                if not isinstance(frames,list): raise ValueError("data is not a list")
            except Exception as e:
                parse_error=str(e); obj={}; frames=[]
            if digest in seen: duplicate_of=seen[digest]
            else: duplicate_of=""; seen[digest]=str(p.relative_to(PROJECT))
            if not copied.exists() or copied.read_bytes()!=raw:
                raise RuntimeError(f"Preserved copy mismatch: {copied}")
            valid=0; stamps=[]; nums=[]
            recs.append(dict(recording_id=rid,label=label,original_filename=p.name,
                original_path=str(p.relative_to(PROJECT)),sha256=digest,bytes=len(raw),
                json_readable=not parse_error,parse_error=parse_error,frame_count=len(frames),
                duplicate_of=duplicate_of,device=obj.get("device",""),demo=obj.get("demo",""),
                cfg_lines=len(obj.get("cfg",[])) if isinstance(obj.get("cfg"),list) else ""))
            if parse_error:
                rejected.append(dict(recording_id=rid,frame_index="",frame_num="",timestamp="",reason="invalid_json: "+parse_error)); continue
            for i, frame in enumerate(frames):
                fd=frame.get("frameData") if isinstance(frame,dict) else None
                fd=fd if isinstance(fd,dict) else {}
                ts=frame.get("timestamp") if isinstance(frame,dict) else None
                num=fd.get("frameNum"); cloud=fd.get("pointCloud")
                reasons=[]
                if not isinstance(ts,(int,float)): reasons.append("missing_or_non_numeric_timestamp")
                elif not __import__('math').isfinite(ts): reasons.append("non_finite_timestamp")
                if not isinstance(num,int): reasons.append("missing_or_non_integer_frameNum")
                if not isinstance(cloud,list): reasons.append("missing_or_non_list_pointCloud"); cloud=[]
                good=0; invalid=0
                for row in cloud:
                    if not isinstance(row,list) or len(row)!=7:
                        invalid+=1; continue
                    try: ok=all(__import__('math').isfinite(float(x)) for x in row)
                    except (TypeError,ValueError): ok=False
                    if ok: good+=1
                    else: invalid+=1
                if not cloud: reasons.append("empty_point_cloud")
                if invalid: reasons.append(f"invalid_point_rows:{invalid}")
                if good and not reasons: valid+=1
                if ts is not None: stamps.append(ts)
                if num is not None: nums.append(num)
                if reasons:
                    rejected.append(dict(recording_id=rid,frame_index=i,frame_num=num,timestamp=ts,reason=";".join(reasons)))
                meta.append(dict(recording_id=rid,label=label,original_filename=p.name,frame_index=i,
                    frame_num=num,timestamp=ts,point_count=len(cloud),valid_point_rows=good,
                    invalid_point_rows=invalid,frame_valid=bool(good and not reasons),rejection_reason=";".join(reasons),
                    detected_points=fd.get("numDetectedPoints",""),detected_tracks=fd.get("numDetectedTracks",""),
                    has_track_data=isinstance(fd.get("trackData"),list),has_height_data=isinstance(fd.get("heightData"),list)))
            recs[-1]["valid_frames"]=valid
            recs[-1]["timestamp_start"]=min(stamps) if stamps else ""
            recs[-1]["timestamp_end"]=max(stamps) if stamps else ""
            recs[-1]["duration_ms"]=(max(stamps)-min(stamps)) if len(stamps)>1 else ""
            recs[-1]["frame_number_discontinuities"]=sum(b-a!=1 for a,b in zip(nums,nums[1:]))
            recs[-1]["timestamp_gaps_over_100ms"]=sum(b-a>100 for a,b in zip(stamps,stamps[1:]))
    write_csv(ROOT/"metadata.csv",meta,list(meta[0]) if meta else ["recording_id"])
    write_csv(ROOT/"rejected_frames.csv",rejected,["recording_id","frame_index","frame_num","timestamp","reason"])
    write_csv(ROOT/"rejected_recordings.csv",[r for r in recs if not r["json_readable"] or r["duplicate_of"]],["recording_id","label","original_filename","original_path","sha256","bytes","json_readable","parse_error","frame_count","duplicate_of","device","demo","cfg_lines"])
    write_csv(ROOT/"recordings.csv",recs,list(recs[0]))
    print(json.dumps({"recordings":len(recs),"labels":{l:sum(r['label']==l for r in recs) for l,_ in CLASSES},"frames":len(meta),"valid_frames":sum(r["frame_valid"] for r in meta),"rejected_frames":len(rejected),"unreadable":sum(not r['json_readable'] for r in recs)},indent=2))

if __name__=="__main__": main()
