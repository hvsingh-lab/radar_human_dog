#!/usr/bin/env python3
"""Fixed-parameter, recording-held-out reliability/explainability audit."""
import csv,json,time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier,RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix

ROOT=Path(__file__).resolve().parent;V2=ROOT.parent/'dataset_v2';V4=ROOT.parent/'dataset_v4';SEED=42
CLASSES=['Human','Dog'];META={'recording_id','label','original_filename','first_frame_index','last_frame_index'}
def read(p):return list(csv.DictReader(p.open(encoding='utf8')))
def save(p,rows):
    if not rows:return
    with p.open('w',newline='',encoding='utf8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def make_model(name):
    if name=='ExtraTrees':return ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=SEED)
    if name=='RandomForest':return RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=SEED)
    if name=='SVM':return make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf',class_weight='balanced'))
    return make_pipeline(StandardScaler(),LogisticRegression(alpha=1,class_weight='balanced',max_iter=5000,random_state=SEED))
def confidence(m,x,model):
    if model in ('ExtraTrees','RandomForest'):return np.max(m.predict_proba(x),axis=1),'max_tree_vote_probability'
    if model=='SVM':return np.abs(m.decision_function(x)),'absolute_uncalibrated_SVM_margin'
    return np.max(m.predict_proba(x),axis=1),'max_class_probability'

def main():
    start=time.perf_counter();base=read(V2/'features.csv');temporal=read(V4/'temporal_features.csv');combined=read(V4/'combined_features.csv')
    assert len(base)==len(temporal)==len(combined)==97
    representations={'original_60':(base,[k for k in base[0] if k not in META]),'temporal_45':(temporal,[k for k in temporal[0] if k not in META]),'combined_105':(combined,[k for k in combined[0] if k not in META])}
    model_names=['ExtraTrees','SVM','RandomForest','LogisticRegression']
    metrics=[];folds_out=[];rec_out=[];pred_out=[];importance=[];correlations=[];rep_data={}
    # Full-data correlations are diagnostics only; they do not affect fitting or selection.
    for rep,(rows,names) in representations.items():
        if len(rows)!=97:raise ValueError('unexpected row count')
        X=np.asarray([[float(r[n]) for n in names] for r in rows]);y=np.asarray([r['label'] for r in rows]);g=np.asarray([r['recording_id'] for r in rows])
        if list(y)!=[r['label'] for r in base] or list(g)!=[r['recording_id'] for r in base]:raise ValueError('representation rows are not aligned')
        rep_data[rep]=(rows,names,X,y,g)
        corr=np.corrcoef(X,rowvar=False)
        for i in range(len(names)):
            for j in range(i+1,len(names)):
                if np.isfinite(corr[i,j]):correlations.append({'representation':rep,'feature_a':names[i],'feature_b':names[j],'correlation':float(corr[i,j]),'abs_correlation':float(abs(corr[i,j]))})
    for rep,(rows,names,X,y,g) in rep_data.items():
        groups=sorted(set(g));preds={m:np.empty(len(y),object) for m in model_names};confs={m:np.empty(len(y),float) for m in model_names}
        fold_feature_rank={};train_perm=defaultdict(list);impvals=defaultdict(list);top10count=defaultdict(int)
        for fold_number,held in enumerate(groups):
            test=g==held;train=~test;train_ids=sorted(set(g[train]));test_ids=set(g[test])
            if test_ids.intersection(train_ids):raise RuntimeError('recording leakage')
            # Feature importance and ranking are computed using only outer-fold training rows.
            diagnostic=ExtraTreesClassifier(n_estimators=100,class_weight='balanced',random_state=SEED)
            diagnostic.fit(X[train],y[train]);order=np.argsort(diagnostic.feature_importances_)[::-1]
            fold_feature_rank[held]=[names[int(i)] for i in order]
            for i,n in enumerate(names):impvals[n].append(float(diagnostic.feature_importances_[i]))
            # Nested diagnostic validation uses one different recording from the outer-training pool.
            inner_held=groups[(fold_number+1)%len(groups)]
            if inner_held==held:inner_held=groups[(fold_number+2)%len(groups)]
            inner_valid=(g==inner_held);inner_train=~(test|inner_valid)
            perm_model=ExtraTreesClassifier(n_estimators=100,class_weight='balanced',random_state=SEED)
            perm_model.fit(X[inner_train],y[inner_train]);inner_base=float(accuracy_score(y[inner_valid],perm_model.predict(X[inner_valid])))
            rng=np.random.default_rng(SEED+sum(map(ord,rep+held+inner_held)))
            for j,n in enumerate(names):
                drops=[]
                for _ in range(2):
                    xp=X[inner_valid].copy();xp[:,j]=xp[rng.permutation(len(xp)),j]
                    drops.append(inner_base-float(accuracy_score(y[inner_valid],perm_model.predict(xp))))
                train_perm[n].extend(drops)
            for n in fold_feature_rank[held][:10]:top10count[n]+=1
            for alg in model_names:
                mdl=make_model(alg);mdl.fit(X[train],y[train]);p=mdl.predict(X[test]);cf,ct=confidence(mdl,X[test],alg)
                preds[alg][test]=p;confs[alg][test]=cf
                foldidx=np.where(test)[0];correct=int(np.sum(p==y[test]));n=len(foldidx)
                folds_out.append({'representation':rep,'model':alg,'held_out_recording':held,'held_out_class':y[test][0],'train_recordings':'|'.join(train_ids),'train_recording_count':len(train_ids),'test_windows':n,'correct':correct,'incorrect':n-correct,'accuracy':correct/n,'no_recording_overlap':not bool(test_ids.intersection(train_ids))})
        for n in names:
            importance.append({'representation':rep,'feature':n,'mean_outer_training_extra_trees_impurity':float(np.mean(impvals[n])),'sd_outer_training_extra_trees_impurity':float(np.std(impvals[n])),'top10_outer_training_fold_count':top10count[n],'mean_inner_training_holdout_permutation_accuracy_drop':float(np.mean(train_perm[n])),'sd_inner_training_holdout_permutation_accuracy_drop':float(np.std(train_perm[n])),'permutation_repeats_per_fold':2})
        for alg in model_names:
            p=preds[alg];cf=confs[alg];pr,re,f1,sup=precision_recall_fscore_support(y,p,labels=CLASSES,average=None,zero_division=0);cm=confusion_matrix(y,p,labels=CLASSES).tolist()
            fa=np.asarray([next(r['accuracy'] for r in folds_out if r['representation']==rep and r['model']==alg and r['held_out_recording']==rid) for rid in groups])
            metrics.append({'representation':rep,'model':alg,'windows':len(y),'features':len(names),'accuracy':float(accuracy_score(y,p)),'fold_accuracy_mean':float(np.mean(fa)),'fold_accuracy_sd':float(np.std(fa,ddof=1)),'human_precision':float(pr[0]),'human_recall':float(re[0]),'human_f1':float(f1[0]),'human_support':int(sup[0]),'dog_precision':float(pr[1]),'dog_recall':float(re[1]),'dog_f1':float(f1[1]),'dog_support':int(sup[1]),'confusion_matrix_actual_Human_Dog':json.dumps(cm,separators=(',',':'))})
            for rid in groups:
                ix=np.where(g==rid)[0];actual=y[ix[0]];target=actual;tp=int(np.sum((p[ix]==target)&(y[ix]==target)));pred_target=int(np.sum(p[ix]==target));support=len(ix);recall=tp/support;precision=tp/pred_target if pred_target else ''
                f1target=(2*precision*recall/(precision+recall)) if precision!='' and precision+recall else 0.0
                top=fold_feature_rank[rid][:5];train=g!=rid;mask=y[train]==actual
                # Descriptive same-class feature shift, with top features selected on training rows only.
                shifts=[]
                for feat in top:
                    j=names.index(feat);vv=X[train][mask,j];sd=float(np.std(vv));delta=abs(float(np.mean(X[ix,j]))-float(np.mean(vv)))/(sd if sd>1e-12 else 1.0);shifts.append((feat,delta))
                rec_out.append({'representation':rep,'model':alg,'recording_id':rid,'actual_class':actual,'windows':support,'correct':tp,'incorrect':support-tp,'accuracy':tp/support,'target_class_precision':precision,'target_class_recall':recall,'target_class_f1':f1target,'mean_confidence':float(np.mean(cf[ix])),'confidence_type':('max_tree_vote_probability' if alg in ('ExtraTrees','RandomForest') else ('absolute_uncalibrated_SVM_margin' if alg=='SVM' else 'max_class_probability')),'top5_training_only_features':'|'.join(top),'same_class_top5_mean_abs_z_shift':float(np.mean([s for _,s in shifts])),'largest_top5_feature_shift':max(shifts,key=lambda z:z[1])[0]+'='+str(round(max(shifts,key=lambda z:z[1])[1],3))})
                for i in ix:pred_out.append({'representation':rep,'model':alg,'recording_id':rid,'window_start':rows[i]['first_frame_index'],'actual_class':y[i],'predicted_class':p[i],'correct':bool(p[i]==y[i]),'confidence':float(cf[i])})
    for row in metrics:
        rr=[x for x in rec_out if x['representation']==row['representation'] and x['model']==row['model']]
        for short,key in [('precision','target_class_precision'),('recall','target_class_recall'),('f1','target_class_f1')]:
            vals=np.asarray([float(x[key]) if x[key]!='' else 0.0 for x in rr])
            row[f'fold_target_{short}_mean']=float(np.mean(vals));row[f'fold_target_{short}_sd']=float(np.std(vals,ddof=1))
    save(ROOT/'model_comparison.csv',metrics);save(ROOT/'fold_results.csv',folds_out);save(ROOT/'per_recording_analysis.csv',rec_out);save(ROOT/'feature_importance.csv',importance);save(ROOT/'feature_correlation.csv',correlations);save(ROOT/'predictions.csv',pred_out)
    summary={'windows':97,'recordings':11,'class_recordings':{'Human':4,'Dog':7},'feature_counts':{r:len(d[1]) for r,d in rep_data.items()},'fold_design':'11-fold leave-one-recording-out; same recording folds in every representation/model','feature_selection':'none; all features in each defined representation are used. Impurity importance is fitted on outer-fold training rows only.','permutation_importance':'Extra Trees permutation importance evaluated on an inner-held-out recording selected only from each outer-training pool; two permutations per feature/fold. It never uses the outer held-out recording and is descriptive only.','elapsed_seconds':time.perf_counter()-start,'metrics':metrics}
    (ROOT/'evaluation.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
    print(json.dumps({'metrics':metrics,'elapsed_seconds':summary['elapsed_seconds'],'importance_rows':len(importance),'correlation_rows':len(correlations),'prediction_rows':len(pred_out)},indent=2))
if __name__=='__main__':main()
