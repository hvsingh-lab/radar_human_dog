#!/usr/bin/env python3
"""Evaluate measured temporal features with recording-held-out, fold-local selection."""
import csv,json,time,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import joblib
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix

ROOT=Path(__file__).resolve().parents[1];V2=ROOT.parent/'dataset_v2';SEED=42;CLASSES=['Human','Dog']
META={'recording_id','label','original_filename','first_frame_index','last_frame_index'}
def read(path):return list(csv.DictReader(path.open(encoding='utf8')))
def model(name):
    if name=='ExtraTrees':return ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=SEED)
    return make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf',class_weight='balanced'))
def save(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def conf(m,X,name):
    if name=='ExtraTrees':return np.max(m.predict_proba(X),axis=1),'max_tree_vote_probability'
    return np.abs(m.decision_function(X)),'absolute_uncalibrated_SVM_margin'

def main():
    wall_start=time.perf_counter()
    base=read(V2/'features.csv');temp=read(ROOT/'temporal_features.csv');combo=read(ROOT/'combined_features.csv')
    assert len(base)==len(temp)==len(combo)==97
    reps={'original_60':(base,[k for k in base[0] if k not in META]),'temporal_only':(temp,[k for k in temp[0] if k not in META]),'combined':(combo,[k for k in combo[0] if k not in META])}
    result_rows=[];fold_rows=[];prediction_rows=[];perrec=[];importance_rows=[];runtime=[]; selections={}
    model_names=('ExtraTrees','SVM')
    for rep,(rows,names) in reps.items():
        X=np.asarray([[float(r[n]) for n in names] for r in rows]);y=np.asarray([r['label'] for r in rows]);g=np.asarray([r['recording_id'] for r in rows]);
        assert list(g)==[r['recording_id'] for r in base] and list(y)==[r['label'] for r in base]
        groups=sorted(set(g)); fi={n:i for i,n in enumerate(names)}
        oof={(mode,m):np.empty(len(y),object) for mode in ('all','top30') for m in model_names}
        oconf={(mode,m):np.empty(len(y),float) for mode in ('all','top30') for m in model_names}
        selection_fit={}; top_features={}; fold_imp=defaultdict(list)
        for held in groups:
            te=g==held;tr=~te
            if set(g[tr])&set(g[te]):raise RuntimeError('recording leakage in fold')
            t0=time.perf_counter();ranker=model('ExtraTrees');ranker.fit(X[tr],y[tr]);select_s=time.perf_counter()-t0
            selection_fit[held]=select_s;order=np.argsort(ranker.feature_importances_)[::-1]
            top_features[held]=[names[int(i)] for i in order[:30]]
            for i,n in enumerate(names):fold_imp[n].append(float(ranker.feature_importances_[i]))
            for mode in ('all','top30'):
                ids=list(range(len(names))) if mode=='all' else [fi[n] for n in top_features[held]]
                for alg in model_names:
                    t1=time.perf_counter();m=model(alg);m.fit(X[tr][:,ids],y[tr]);fit_s=time.perf_counter()-t1
                    t2=time.perf_counter();p=m.predict(X[te][:,ids]);cv,ct=conf(m,X[te][:,ids],alg);pred_s=time.perf_counter()-t2
                    oof[(mode,alg)][te]=p;oconf[(mode,alg)][te]=cv
                    runtime.append({'representation':rep,'selection':mode,'model':alg,'held_out_recording':held,'training_windows':int(tr.sum()),'test_windows':int(te.sum()),'selector_fit_seconds':float(select_s if mode=='top30' else 0),'model_fit_seconds':float(fit_s),'prediction_seconds':float(pred_s),'total_measured_seconds':float((select_s if mode=='top30' else 0)+fit_s+pred_s)})
            selections[rep,held]=top_features[held]
        for n in names:
            vals=fold_imp[n]
            importance_rows.append({'representation':rep,'feature':n,'mean_training_fold_extra_trees_importance':float(np.mean(vals)),'sd_training_fold_extra_trees_importance':float(np.std(vals)),'top30_fold_count':sum(n in top_features[k] for k in groups)})
        for mode in ('all','top30'):
            for alg in model_names:
                p=oof[(mode,alg)];cv=oconf[(mode,alg)];pr,re,f1,sup=precision_recall_fscore_support(y,p,labels=CLASSES,average=None,zero_division=0);cm=confusion_matrix(y,p,labels=CLASSES).tolist()
                result_rows.append({'representation':rep,'selection':mode,'feature_count':len(names) if mode=='all' else 30,'model':alg,'accuracy':float(accuracy_score(y,p)),'human_precision':float(pr[0]),'human_recall':float(re[0]),'human_f1':float(f1[0]),'human_support':int(sup[0]),'dog_precision':float(pr[1]),'dog_recall':float(re[1]),'dog_f1':float(f1[1]),'dog_support':int(sup[1]),'confusion_matrix_actual_Human_Dog':json.dumps(cm,separators=(',',':'))})
                for held in groups:
                    ix=np.where(g==held)[0];correct=int(np.sum(p[ix]==y[ix]));perrec.append({'representation':rep,'selection':mode,'model':alg,'recording_id':held,'label':y[ix[0]],'windows':len(ix),'correct':correct,'accuracy':float(correct/len(ix)),'mean_confidence':float(np.mean(cv[ix])),'confidence_type':('max_tree_vote_probability' if alg=='ExtraTrees' else 'absolute_uncalibrated_SVM_margin')})
                    fold_rows.append({'representation':rep,'selection':mode,'model':alg,'recording_id':held,'label':y[ix[0]],'windows':len(ix),'correct':correct,'accuracy':float(correct/len(ix))})
                for i,r in enumerate(rows): prediction_rows.append({'representation':rep,'selection':mode,'model':alg,'recording_id':g[i],'filename':r['original_filename'],'window_start':r['first_frame_index'],'true_label':y[i],'predicted_label':p[i],'correct':bool(p[i]==y[i]),'confidence':float(cv[i]),'confidence_type':('max_tree_vote_probability' if alg=='ExtraTrees' else 'absolute_uncalibrated_SVM_margin')})
        # Save full-data experimental artifacts, distinct for every representation/selection/model.
        ROOT.joinpath('models').mkdir(exist_ok=True)
        for mode in ('all','top30'):
            ids=list(range(len(names))) if mode=='all' else [fi[n] for n in top_features[groups[0]]]
            # Full-data top-k is ranked on all available rows solely for this in-sample research artifact.
            if mode=='top30':
                full_rank=model('ExtraTrees');full_rank.fit(X,y);ids=np.argsort(full_rank.feature_importances_)[::-1][:30].tolist()
            for alg in model_names:
                m=model(alg);m.fit(X[:,ids],y)
                out={'model':m,'model_name':alg,'representation':rep,'selection':mode,'feature_names':[names[i] for i in ids],'window_frames':10,'training_scope':'all 97 existing windows; experimental artifact, not independent validation','environment':{'python':sys.version.split()[0],'numpy':np.__version__,'scikit_learn':sklearn.__version__}}
                joblib.dump(out,ROOT/'models'/f'{rep}_{mode}_{alg}.joblib')
    save(ROOT/'metrics.csv',result_rows);save(ROOT/'fold_results.csv',fold_rows);save(ROOT/'per_recording_results.csv',perrec);save(ROOT/'predictions.csv',prediction_rows);save(ROOT/'feature_importance.csv',importance_rows);save(ROOT/'runtime_results.csv',runtime)
    payload={'windows':97,'recordings':11,'representations':{k:len(v[1]) for k,v in reps.items()},'folds':'leave-one-recording-out; same 11 groups for all comparisons','selection':'top 30 Extra Trees ranks fitted on fold training windows only; shared with SVM','results':result_rows,'runtime_measured_cv_config_sum_seconds':float(sum(r['total_measured_seconds'] for r in runtime)),'runtime_wall_seconds_including_reports_and_model_artifacts':float(time.perf_counter()-wall_start)}
    (ROOT/'evaluation.json').write_text(json.dumps(payload,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'metrics':result_rows,'runtime_wall_seconds':payload['runtime_wall_seconds_including_reports_and_model_artifacts'],'models_saved':12},indent=2))
if __name__=='__main__': main()
