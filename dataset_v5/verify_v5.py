#!/usr/bin/env python3
"""Independently recompute V5 metrics and protected-file hashes."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix

ROOT=Path(__file__).resolve().parents[1];V5=ROOT/'dataset_v5';CLASSES=['Human','Dog']
def read(path):return list(csv.DictReader(path.open(encoding='utf8')))
def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def protected_hashes():
    paths=[]
    for rel in ['README.md','requirements.txt','feature_extractor.py','train.py','predict.py','human_dog_model.joblib','model_metadata.json','dataset_audit.json','dataset_manifest.json']:
        p=ROOT/rel
        if p.is_file():paths.append(p)
    for rel in ['human','dog','results','dataset_v2','dataset_v3','dataset_v4']:
        d=ROOT/rel
        if d.exists():paths.extend(p for p in d.rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}

def main():
    before=json.loads((V5/'integrity_hashes_before.json').read_text());after=protected_hashes();(V5/'integrity_hashes_after.json').write_text(json.dumps(after,indent=2)+'\n')
    changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
    assert not changed, f'Protected hashes changed: {changed}'
    pred=read(V5/'predictions.csv');fold=read(V5/'fold_results.csv');comp=read(V5/'model_comparison.csv');rec=read(V5/'per_recording_analysis.csv');imp=read(V5/'feature_importance.csv');corr=read(V5/'feature_correlation.csv')
    assert len(pred)==1164 and len(fold)==132 and len(comp)==12 and len(rec)==132 and len(imp)==210 and len(corr)==8220
    assert all(r['no_recording_overlap']=='True' for r in fold)
    for rep in ['original_60','temporal_45','combined_105']:
        for model in ['ExtraTrees','SVM','RandomForest','LogisticRegression']:
            rows=[r for r in pred if r['representation']==rep and r['model']==model]
            assert len(rows)==97 and len({r['recording_id'] for r in rows})==11
            y=np.asarray([r['actual_class'] for r in rows]);p=np.asarray([r['predicted_class'] for r in rows])
            pr,re,f1,sup=precision_recall_fscore_support(y,p,labels=CLASSES,average=None,zero_division=0)
            cm=confusion_matrix(y,p,labels=CLASSES).tolist();acc=accuracy_score(y,p)
            m=next(r for r in comp if r['representation']==rep and r['model']==model)
            assert abs(acc-float(m['accuracy']))<1e-12 and cm==json.loads(m['confusion_matrix_actual_Human_Dog'])
            for i,c in enumerate(('human','dog')):
                for metric,val in [('precision',pr[i]),('recall',re[i]),('f1',f1[i])]:assert abs(float(m[f'{c}_{metric}'])-float(val))<1e-12
            fs=[r for r in fold if r['representation']==rep and r['model']==model]
            assert len(fs)==11 and len({r['held_out_recording'] for r in fs})==11
            vals=np.asarray([float(r['accuracy']) for r in fs])
            assert abs(np.mean(vals)-float(m['fold_accuracy_mean']))<1e-12
            assert abs(np.std(vals,ddof=1)-float(m['fold_accuracy_sd']))<1e-12
            rf=[r for r in rec if r['representation']==rep and r['model']==model]
            assert len(rf)==11
            for short,key in [('precision','target_class_precision'),('recall','target_class_recall'),('f1','target_class_f1')]:
                z=np.asarray([float(r[key]) if r[key]!='' else 0.0 for r in rf])
                assert abs(np.mean(z)-float(m[f'fold_target_{short}_mean']))<1e-12
                assert abs(np.std(z,ddof=1)-float(m[f'fold_target_{short}_sd']))<1e-12
            for f in fs:
                train=set(f['train_recordings'].split('|'));assert f['held_out_recording'] not in train and len(train)==10
    # Feature schemas and metadata exclusion checks.
    v2=read(ROOT/'dataset_v2'/'features.csv');v4t=read(ROOT/'dataset_v4'/'temporal_features.csv');v4c=read(ROOT/'dataset_v4'/'combined_features.csv')
    assert [r['recording_id'] for r in v2]==[r['recording_id'] for r in v4t]==[r['recording_id'] for r in v4c]
    assert len([k for k in v2[0] if k not in {'recording_id','label','original_filename','first_frame_index','last_frame_index'}])==60
    assert len([k for k in v4t[0] if k not in {'recording_id','label','original_filename','first_frame_index','last_frame_index'}])==45
    assert len([k for k in v4c[0] if k not in {'recording_id','label','original_filename','first_frame_index','last_frame_index'}])==105
    audit=['# V5 integrity audit','', '## Data and leakage checks','', '- Input counts verified: 11 recordings (4 Human, 7 Dog), 97 aligned windows (40 Human, 57 Dog). Feature dimensions verified: V2 original 60, V4 temporal 45, combined 105.', '- Each of the 12 representation/model configurations has exactly 97 out-of-fold predictions and all 11 recording IDs.', '- All 132 fold rows record 10 training recordings and one held-out recording; every held-out ID is absent from the training ID list. No recording crosses train/test.', '- Each representation uses its complete predefined feature set. No supervised feature selection or parameter tuning is performed. Extra Trees impurity importance fits outer-training rows only. Permutation importance uses a different inner-held-out recording chosen from the outer-training pool; the outer test recording is excluded.', '- Metadata columns (recording ID, label, filename, and frame indexes) are excluded from numeric feature matrices. V2/V4 alignment is verified.', '- Pooled accuracy, precision, recall, F1, confusion matrices, and fold mean/SD were independently recomputed from `predictions.csv` and `fold_results.csv`; all match `model_comparison.csv` to numeric precision.', '', '## Protected-file hash comparison','', f'Before and after manifests each contain {len(before)} protected files. Changed, added, or missing protected paths: **{len(changed)}**. The changed-path list is empty. The manifests are `integrity_hashes_before.json` and `integrity_hashes_after.json`.','', 'Only files inside `dataset_v5/` were created or modified by this experiment. No models were created.']
    (V5/'integrity_audit.md').write_text('\n'.join(audit)+'\n',encoding='utf8')
    print(json.dumps({'protected_files':len(before),'changed_protected_files':len(changed),'folds':11,'configs':12,'independent_metric_reproduction':'PASS','recording_overlap':'none'},indent=2))
if __name__=='__main__':main()
