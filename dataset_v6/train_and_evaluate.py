#!/usr/bin/env python3
"""Session-held-out evaluation, gated on genuinely new class-balanced sessions."""
import csv,json,time
from pathlib import Path
from collections import defaultdict
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix
ROOT=Path(__file__).resolve().parent;CLASSES=['Human','Dog'];META={'recording_id','session_id','label','original_filename','first_frame_index','last_frame_index'}
def read(p):return list(csv.DictReader(p.open(encoding='utf8')))
def save(p,rows,fields):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def make_model(name):
    if name=='ExtraTrees':return ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=42)
    if name=='RandomForest':return RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42)
    if name=='SVM':return make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf',class_weight='balanced'))
    return make_pipeline(StandardScaler(),LogisticRegression(alpha=1,class_weight='balanced',max_iter=5000,random_state=42))
def blocked(reason,extra=''):
    save(ROOT/'model_comparison.csv',[],['feature_set','model','status','reason'])
    save(ROOT/'per_session_results.csv',[],['session_id','feature_set','model','status','reason'])
    save(ROOT/'feature_importance.csv',[],['feature_set','feature','mean_outer_training_extra_trees_importance','sd_outer_training_extra_trees_importance','top10_fold_count','mean_inner_training_session_permutation_accuracy_drop','permutation_repeats_per_fold'])
    text=['# V6 model evaluation report','','**V6 evaluation not run.** '+reason,extra,'','## Historical V5 reference (not V6 performance)','', 'These values are from V5 recording-held-out folds over the existing class-confounded sessions. They are shown only as historical context and are not combined with, or presented as, new-session evaluation.']
    old=read(ROOT.parent/'dataset_v5'/'model_comparison.csv')
    text += ['', '| Feature set | Model | Recording-held-out accuracy |','|---|---|---:|']
    for x in old:text.append(f"| {x['representation']} | {x['model']} | {float(x['accuracy']):.4f} |")
    text += ['', 'No V6 performance numbers are produced from historical V1–V5 recordings. After the manifest contains sufficient independently collected sessions, both labels in every session, validated files, and no unresolved near-duplicate flags, run this script again. The evaluation then uses leave-one-session-out folds; no model tuning or supervised feature selection occurs.']
    (ROOT/'model_evaluation_report.md').write_text('\n'.join(x for x in text if x is not None)+'\n',encoding='utf8')
    (ROOT/'evaluation_status.json').write_text(json.dumps({'status':'blocked','reason':reason,'detail':extra,'new_session_metrics':None},indent=2)+'\n')
    print(json.dumps({'status':'blocked','reason':reason,'new_session_metrics':None},indent=2))
def main():
    val=read(ROOT/'validated_recordings.csv');accepted=[r for r in val if r['status']=='accepted'];sessions=defaultdict(set)
    for r in accepted:sessions[r['session_id']].add(r['label'])
    pairs=read(ROOT/'duplicate_pairs.csv');unresolved=[r for r in pairs if r['action']=='suspicious_near_duplicate_review_required']
    if unresolved:return blocked(f'{len(unresolved)} suspicious near-duplicate pair(s) require review.','No pair is automatically excluded or accepted as independent.')
    if len(sessions)<3:return blocked(f'Only {len(sessions)} accepted session(s) are available; at least 3 independent sessions are required (5 or more recommended).')
    incomplete=[s for s,labs in sessions.items() if labs!={'Human','Dog'}]
    if incomplete:return blocked('Every session must include both Human and Dog recordings.','Incomplete session IDs: '+', '.join(sorted(incomplete)))
    rows=read(ROOT/'features.csv')
    if not rows:return blocked('No valid V6 feature windows are available.','Validate genuinely new recordings and run extract_features.py first.')
    groups=sorted(sessions);models=['ExtraTrees','SVM','RandomForest','LogisticRegression'];sets={
        'original_60':[n for n in rows[0] if n.startswith(('window_median_','window_p90_minus_p10_','median_abs_frame_change_'))],
        'temporal_45':[n for n in rows[0] if n.startswith(('point_count_','centroid_','spread_'))],
        'combined_105':[n for n in rows[0] if n not in META]}
    # Check expected feature schemas and full class availability on both sides of every session fold.
    if tuple(map(len,sets.values()))!=(60,45,105):return blocked('Feature schemas do not match expected 60/45/105 columns.',f'Observed sizes: { {k:len(v) for k,v in sets.items()} }')
    y=np.asarray([r['label'] for r in rows]);g=np.asarray([r['session_id'] for r in rows]);rid=np.asarray([r['recording_id'] for r in rows])
    for held in groups:
        te=g==held;tr=~te
        if set(y[te])!=set(CLASSES) or set(y[tr])!=set(CLASSES):return blocked(f'Session fold {held} does not contain both classes on train and test sides.')
        if set(rid[te])&set(rid[tr]):return blocked('A recording ID appears across a session fold.')
    started=time.perf_counter();comp=[];per=[];impout=[]
    for rep,names in sets.items():
        X=np.asarray([[float(r[n]) for n in names] for r in rows]);preds={m:np.empty(len(y),object) for m in models};train_imp=defaultdict(list);train_perm=defaultdict(list);topcount=defaultdict(int)
        for fold_i,held in enumerate(groups):
            test=g==held;train=~test
            # Impurity ranking is descriptive, never used to select model inputs.
            et=ExtraTreesClassifier(n_estimators=100,class_weight='balanced',random_state=42);et.fit(X[train],y[train]);order=np.argsort(et.feature_importances_)[::-1]
            for j,n in enumerate(names):train_imp[n].append(float(et.feature_importances_[j]))
            for j in order[:10]:topcount[names[int(j)]]+=1
            inner=groups[(fold_i+1)%len(groups)]
            if inner==held:inner=groups[(fold_i+2)%len(groups)]
            iv=(g==inner);it=~(test|iv)
            pm=ExtraTreesClassifier(n_estimators=100,class_weight='balanced',random_state=42);pm.fit(X[it],y[it]);base=accuracy_score(y[iv],pm.predict(X[iv]));rng=np.random.default_rng(42+fold_i)
            for j,n in enumerate(names):
                drops=[]
                for _ in range(2):
                    xp=X[iv].copy();xp[:,j]=xp[rng.permutation(len(xp)),j];drops.append(float(base-accuracy_score(y[iv],pm.predict(xp))))
                train_perm[n].extend(drops)
            for modelname in models:
                m=make_model(modelname);m.fit(X[train],y[train]);preds[modelname][test]=m.predict(X[test])
        for n in names:impout.append({'feature_set':rep,'feature':n,'mean_outer_training_extra_trees_importance':float(np.mean(train_imp[n])),'sd_outer_training_extra_trees_importance':float(np.std(train_imp[n])),'top10_fold_count':topcount[n],'mean_inner_training_session_permutation_accuracy_drop':float(np.mean(train_perm[n])),'permutation_repeats_per_fold':2})
        for modelname in models:
            p=preds[modelname];pr,re,f1,sup=precision_recall_fscore_support(y,p,labels=CLASSES,average=None,zero_division=0);cm=confusion_matrix(y,p,labels=CLASSES).tolist();foldacc=[]
            for held in groups:
                ix=g==held;foldacc.append(float(accuracy_score(y[ix],p[ix])))
                pp,rr,ff,ss=precision_recall_fscore_support(y[ix],p[ix],labels=CLASSES,average=None,zero_division=0)
                per.append({'session_id':held,'feature_set':rep,'model':modelname,'windows':int(ix.sum()),'human_precision':float(pp[0]),'human_recall':float(rr[0]),'human_f1':float(ff[0]),'human_support':int(ss[0]),'dog_precision':float(pp[1]),'dog_recall':float(rr[1]),'dog_f1':float(ff[1]),'dog_support':int(ss[1]),'accuracy':foldacc[-1],'confusion_matrix_actual_Human_Dog':json.dumps(confusion_matrix(y[ix],p[ix],labels=CLASSES).tolist(),separators=(',',':'))})
            comp.append({'feature_set':rep,'model':modelname,'windows':len(y),'sessions':len(groups),'accuracy':float(accuracy_score(y,p)),'fold_accuracy_mean':float(np.mean(foldacc)),'fold_accuracy_sd':float(np.std(foldacc,ddof=1)),'human_precision':float(pr[0]),'human_recall':float(re[0]),'human_f1':float(f1[0]),'human_support':int(sup[0]),'dog_precision':float(pr[1]),'dog_recall':float(re[1]),'dog_f1':float(f1[1]),'dog_support':int(sup[1]),'confusion_matrix_actual_Human_Dog':json.dumps(cm,separators=(',',':'))})
    save(ROOT/'model_comparison.csv',comp);save(ROOT/'per_session_results.csv',per);save(ROOT/'feature_importance.csv',impout)
    status={'status':'completed','sessions':len(groups),'recordings':len(accepted),'windows':len(rows),'elapsed_seconds':time.perf_counter()-started,'historical_v5_reference':'Historical recording-held-out results are not combined with V6 data.'}
    (ROOT/'evaluation_status.json').write_text(json.dumps(status,indent=2)+'\n')
    report=['# V6 model evaluation report','','V6 evaluation completed with leave-one-session-out validation. Each fold holds out one complete session; both classes were checked in the held-out session and in the training sessions. Preprocessing is within SVM/Logistic Regression pipelines fit on training rows only. No feature selection or parameter tuning was performed. Per-session results are in `per_session_results.csv`; global pooled out-of-fold metrics and fold mean/SD are in `model_comparison.csv`. Feature importance was computed only on outer-training sessions, with permutation importance on an inner-held-out session from the outer training pool.','',f"Sessions: {len(groups)}; recordings: {len(accepted)}; windows: {len(rows)}. Wall elapsed for fitting/reporting: {status['elapsed_seconds']:.2f} seconds.",'','## Metrics','', '| Feature set | Model | Accuracy | Fold accuracy mean ± SD | Human P/R/F1 | Dog P/R/F1 | Confusion matrix |','|---|---|---:|---:|---|---|---|']
    for r in comp:report.append(f"| {r['feature_set']} | {r['model']} | {r['accuracy']:.4f} | {r['fold_accuracy_mean']:.4f} ± {r['fold_accuracy_sd']:.4f} | {r['human_precision']:.3f}/{r['human_recall']:.3f}/{r['human_f1']:.3f} | {r['dog_precision']:.3f}/{r['dog_recall']:.3f}/{r['dog_f1']:.3f} | `{r['confusion_matrix_actual_Human_Dog']}` |")
    report += ['', 'Historical V5 recording-held-out results are not pooled with V6. Session-held-out V6 values are the only new-session estimates. A session-held-out design still has finite-session uncertainty and does not prove performance in all environments.']
    (ROOT/'model_evaluation_report.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    print(json.dumps({'status':'completed','sessions':len(groups),'recordings':len(accepted),'windows':len(rows),'comparisons':len(comp)},indent=2))
if __name__=='__main__':main()
