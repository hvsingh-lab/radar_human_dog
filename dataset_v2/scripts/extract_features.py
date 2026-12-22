#!/usr/bin/env python3
"""Extract verified XYZ point-cloud summaries in non-overlapping 10-frame windows."""
import csv, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WINDOW=10
def frame_vector(cloud):
    a=np.asarray(cloud,dtype=float)
    xyz=a[:,:3]; out=[float(len(xyz))]
    for k,c in enumerate("xyz"):
        v=xyz[:,k]; q10,q90=np.quantile(v,[.1,.9]); med=np.median(v)
        out.extend([float(med),float(q10),float(q90),float(q90-q10),float(np.median(np.abs(v-med)))])
    r=np.linalg.norm(xyz,axis=1); q10,q90=np.quantile(r,[.1,.9])
    out.extend([float(np.median(r)),float(q10),float(q90),float(q90-q10)])
    return np.asarray(out)
BASE_NAMES=["point_count"]+[f"{c}_{s}" for c in "xyz" for s in ("median","p10","p90","robust_extent","mad")]+["range_median","range_p10","range_p90","range_extent"]
NAMES=[f"window_median_{x}" for x in BASE_NAMES]+[f"window_p90_minus_p10_{x}" for x in BASE_NAMES]+[f"median_abs_frame_change_{x}" for x in BASE_NAMES]
def main():
    records=[]
    for label in ("Human","Dog"):
        for path in sorted((ROOT/label).glob("*.json")):
            obj=json.loads(path.read_text(encoding="utf-8")); rid=f"{label.lower()}_{path.stem}"
            data=obj["data"]
            for start in range(0,len(data)-WINDOW+1,WINDOW):
                chunk=data[start:start+WINDOW]; vectors=[]; valid=True; why=[]
                for f in chunk:
                    fd=f.get("frameData",{}); cloud=fd.get("pointCloud",[])
                    try: a=np.asarray(cloud,dtype=float)
                    except (TypeError,ValueError): valid=False; why.append("bad_point_numeric"); break
                    if a.ndim!=2 or a.shape[1]!=7 or not len(a) or not np.isfinite(a).all(): valid=False; why.append("invalid_or_empty_point_cloud"); break
                    vectors.append(frame_vector(a))
                if valid:
                    for a,b in zip(chunk,chunk[1:]):
                        fa,fb=a.get("frameData",{}),b.get("frameData",{})
                        ta,tb=a.get("timestamp"),b.get("timestamp"); na,nb=fa.get("frameNum"),fb.get("frameNum")
                        if not isinstance(na,int) or not isinstance(nb,int) or nb-na!=1: valid=False; why.append("frame_number_discontinuity")
                        if not isinstance(ta,(int,float)) or not isinstance(tb,(int,float)) or not (0<tb-ta<=100): valid=False; why.append("timestamp_missing_or_gap_over_100ms")
                if not valid: continue
                m=np.vstack(vectors); feat=np.r_[np.median(m,axis=0),np.quantile(m,.9,axis=0)-np.quantile(m,.1,axis=0),np.median(np.abs(np.diff(m,axis=0)),axis=0)]
                records.append(dict(recording_id=rid,label=label,original_filename=path.name,first_frame_index=start,last_frame_index=start+WINDOW-1,feature_values=feat))
    out=ROOT/"features.csv"
    with out.open("w",newline="",encoding="utf-8") as f:
        fields=["recording_id","label","original_filename","first_frame_index","last_frame_index"]+NAMES
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for r in records:
            row={k:r[k] for k in fields[:5]};row.update(dict(zip(NAMES,r["feature_values"].tolist())));w.writerow(row)
    print(json.dumps({"windows":len(records),"feature_count":len(NAMES),"feature_names":NAMES},indent=2))
if __name__=="__main__":main()
