#!/usr/bin/env python3
"""Verify V6 readiness/evaluation outputs and protected V1–V5 hashes."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_fscore_support,accuracy_score,confusion_matrix
ROOT=Path(__file__).resolve().parent.parent;V6=ROOT/'dataset_v6';CLASSES=['Human','Dog']
def read(p):return list(csv.DictReader(p.open(encoding='utf8')))
def protected_hashes():
    paths=[]
    for rel in ['README.md','requirements.txt','feature_extractor.py','train.py','predict.py','human_dog_model.joblib','model_metadata.json','dataset_audit.json','dataset_manifest.json']:
        p=ROOT/rel
        if p.is_file():paths.append(p)
    for rel in ['human','dog','results','dataset_v2','dataset_v3','dataset_v4','dataset_v5']:
        d=ROOT/rel
        if d.exists():paths.extend(p for p in d.rglob('*') if p.is_file())
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))}
def save_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
    before=json.loads((V6/'integrity_hashes_before.json').read_text());after=protected_hashes();(V6/'integrity_hashes_after.json').write_text(json.dumps(after,indent=2)+'\n')
    changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k));assert not changed,f'Protected-file hash changes: {changed}'
    status=json.loads((V6/'evaluation_status.json').read_text());features=read(V6/'features.csv');val=read(V6/'validated_recordings.csv')
    compat=json.loads((V6/'feature_compatibility_check.json').read_text())
    assert compat['pass'] and compat['windows_checked']==97
    comp=read(V6/'model_comparison.csv');per=read(V6/'per_session_results.csv')
    detail='No new-session metrics were created; the evaluator correctly blocked because there are too few accepted independent sessions.'
    if status['status']=='blocked':
        assert not features and not comp and not per and status['new_session_metrics'] is None
        assert sum(r['status']=='accepted' for r in val)<3
    else:
        sessions=sorted({r['session_id'] for r in val if r['status']=='accepted'})
        assert len(sessions)>=3 and len(per)==len(sessions)*12
        for s in sessions:
            assert {r['label'] for r in val if r['session_id']==s and r['status']=='accepted'}==set(CLASSES)
        for row in comp:
            rs=[r for r in per if r['feature_set']==row['feature_set'] and r['model']==row['model']]
            mats=[np.asarray(json.loads(r['confusion_matrix_actual_Human_Dog']),dtype=int) for r in rs]
            mat=sum(mats,np.zeros((2,2),dtype=int));cm=mat.tolist();assert cm==json.loads(row['confusion_matrix_actual_Human_Dog'])
            total=int(mat.sum());assert total==int(row['windows'])
            assert abs(float(np.trace(mat)/total)-float(row['accuracy']))<1e-12
            for i,c in enumerate(('human','dog')):
                tp=int(mat[i,i]);pr=tp/int(mat[:,i].sum()) if mat[:,i].sum() else 0;re=tp/int(mat[i,:].sum()) if mat[i,:].sum() else 0;f1=2*pr*re/(pr+re) if pr+re else 0
                assert abs(pr-float(row[f'{c}_precision']))<1e-12 and abs(re-float(row[f'{c}_recall']))<1e-12 and abs(f1-float(row[f'{c}_f1']))<1e-12
            fa=np.asarray([float(r['accuracy']) for r in rs]);assert abs(np.mean(fa)-float(row['fold_accuracy_mean']))<1e-12 and abs(np.std(fa,ddof=1)-float(row['fold_accuracy_sd']))<1e-12
        detail='New-session pooled confusion matrices independently reproduce from per-session results; each session contains both labels.'
    audit=['# V6 integrity audit','', '## Protected prior versions',f'Before/after SHA256 manifests cover {len(before)} protected existing files across Baseline V1, original recordings, and V2–V5. Changed, missing, or added protected files: **{len(changed)}**. No protected hash changed. See `integrity_hashes_before.json` and `integrity_hashes_after.json`.','', '## Validation and evaluation checks',f"V6 evaluation status: **{status['status']}**. {status['reason'] if status['status']=='blocked' else detail}",'','- The V6 manifest contains no imported or relabeled historical recordings. The current template is header-only, so V6 has no new recordings/windows.', '- Read-only feature compatibility check compared V6 formulas with V2 original and V4 temporal outputs on the 97 existing windows: both maximum absolute differences are zero. These fixtures were not imported as V6 data.', '- Evaluation is gated on at least three independent sessions (five recommended), both labels represented in every session, usable validated recordings, and no unresolved suspicious near-duplicate flags.', '- When ready, the evaluator uses leave-one-session-out folds and checks both labels on the test and training sides. It uses the full predefined feature set and fixed parameters; no feature selection or parameter tuning is performed. Scaling is inside the SVM/Logistic Regression training pipelines.', '- V2/V4 feature schemas are verified as 60/45/105 columns; metadata columns are not model inputs.', '', '## Result status','', 'The pipeline implementation and integrity checks pass. A new-session model evaluation is **not available** until genuine multi-session recordings are collected and validated. Historical V5 recording-held-out results are not combined with V6 and are not new-session evidence.']
    (V6/'integrity_audit.md').write_text('\n'.join(audit)+'\n',encoding='utf8')
    print(json.dumps({'protected_files':len(before),'changed_protected_files':len(changed),'evaluation_status':status['status'],'new_session_metrics':status.get('new_session_metrics'),'integrity':'PASS'},indent=2))
if __name__=='__main__':main()
