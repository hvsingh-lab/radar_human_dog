#!/usr/bin/env python3
"""Read-only fixture check: V6 formulas match verified V2/V4 definitions."""
import csv,json,importlib.util,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent;V6=ROOT/'dataset_v6';V2=ROOT/'dataset_v2';V4=ROOT/'dataset_v4'
sys.dont_write_bytecode=True
def loadmod(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
extract=loadmod('v6_extract',V6/'extract_features.py');v4=loadmod('v4_extract',V4/'scripts'/'extract_temporal_features.py')
def main():
    original=list(csv.DictReader((V2/'features.csv').open(encoding='utf8')));temporal=list(csv.DictReader((V4/'temporal_features.csv').open(encoding='utf8')))
    assert len(original)==len(temporal)==97
    raw={}
    for label in ('Human','Dog'):
        for p in (V2/label).glob('*.json'):
            raw[f'{label.lower()}_{p.stem}']=json.loads(p.read_text(encoding='utf8'))
    max_orig=max_temp=0.0
    for a,b in zip(original,temporal):
        key=a['recording_id'];start=int(a['first_frame_index']);chunk=raw[key]['data'][start:start+10]
        frame=np.vstack([extract.original_frame(f['frameData']['pointCloud']) for f in chunk]);d=np.diff(frame,axis=0)
        ov=np.r_[np.median(frame,axis=0),np.quantile(frame,.9,axis=0)-np.quantile(frame,.1,axis=0),np.median(np.abs(d),axis=0)]
        tv=extract.temporal_vector(chunk);v4v=v4.feature_vector(chunk)
        orig_names=[n for n in a if n not in {'recording_id','label','original_filename','first_frame_index','last_frame_index'}]
        tnames=[n for n in b if n not in {'recording_id','label','original_filename','first_frame_index','last_frame_index'}]
        max_orig=max(max_orig,float(np.max(np.abs(np.asarray([float(a[n]) for n in orig_names])-ov))))
        max_temp=max(max_temp,float(np.max(np.abs(np.asarray([float(b[n]) for n in tnames])-v4v))),float(np.max(np.abs(tv-v4v))))
    result={'purpose':'formula compatibility only; historical recordings are read-only fixtures, not V6 observations','windows_checked':97,'v2_original_feature_count':60,'v4_temporal_feature_count':45,'max_abs_difference_original_vs_v2':max_orig,'max_abs_difference_temporal_vs_v4_and_v6':max_temp,'pass':max_orig<1e-12 and max_temp<1e-12}
    (V6/'feature_compatibility_check.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['pass'];print(json.dumps(result,indent=2))
if __name__=='__main__':main()
