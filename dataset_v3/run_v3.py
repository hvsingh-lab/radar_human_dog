#!/usr/bin/env python3
"""V3 analysis/evaluation over immutable Dataset V2 feature rows."""
import csv, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

ROOT=Path(__file__).resolve().parent
V2=ROOT.parent/'dataset_v2'
SEED=42
CLASSES=['Human','Dog']
META={'recording_id','label','original_filename','first_frame_index','last_frame_index'}

def read_data():
    rows=list(csv.DictReader((V2/'features.csv').open(encoding='utf8')))
    names=[k for k in rows[0] if k not in META]
    X=np.asarray([[float(r[k]) for k in names] for r in rows]); y=np.asarray([r['label'] for r in rows]); g=np.asarray([r['recording_id'] for r in rows])
    if X.shape!=(97,60) or set(y)!=set(CLASSES) or len(set(g))!=11: raise ValueError(f'Unexpected V2 shape/classes/groups: {X.shape}, {set(y)}, {len(set(g))}')
    return rows,names,X,y,g

def kind(name):
    s=name
    for p in ('window_median_','window_p90_minus_p10_','median_abs_frame_change_'):
        if s.startswith(p): s=s[len(p):]; break
    if s=='point_count': return 'point_count'
    if s.startswith(('x_','y_','z_')): return 'xyz'
    if s.startswith('range_'): return 'range'
    return 'other'

def make_model(name):
    if name=='ExtraTrees': return ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=SEED)
    return make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf',class_weight='balanced'))

def save_csv(path,rows,fields):
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def analyze(rows,names,X,y,g):
    folds=sorted(set(g)); imp=defaultdict(list); perm=defaultdict(list); picked=Counter(); picked10=Counter(); corr=[]
    # Descriptive full-dataset correlation only; it is not used by evaluation or selection.
    c=np.corrcoef(X,rowvar=False)
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            if np.isfinite(c[i,j]): corr.append({'feature_a':names[i],'feature_b':names[j],'correlation':float(c[i,j]),'abs_correlation':float(abs(c[i,j]))})
    save_csv(ROOT/'feature_correlation.csv',sorted(corr,key=lambda r:(-r['abs_correlation'],r['feature_a'],r['feature_b'])),['feature_a','feature_b','correlation','abs_correlation'])
    for held in folds:
        te=g==held;tr=~te
        model=make_model('ExtraTrees');model.fit(X[tr],y[tr])
        for n,v in zip(names,model.feature_importances_): imp[n].append(float(v))
        base=accuracy_score(y[te],model.predict(X[te]))
        rng=np.random.default_rng(SEED+sum(map(ord,held)))
        for j,n in enumerate(names):
            drops=[]
            for _ in range(3):
                xp=X[te].copy();xp[:,j]=xp[rng.permutation(len(xp)),j]
                drops.append(float(base-accuracy_score(y[te],model.predict(xp))))
            perm[n].extend(drops)
        order=np.argsort(model.feature_importances_)[::-1]
        for i in order[:30]: picked[names[int(i)]]+=1
        for i in order[:10]: picked10[names[int(i)]]+=1
    feat=[]
    for j,n in enumerate(names):
        feat.append({'feature':n,'group':kind(n),'variance':float(np.var(X[:,j])),'mean':float(np.mean(X[:,j])),
            'human_mean':float(np.mean(X[y=='Human',j])),'dog_mean':float(np.mean(X[y=='Dog',j])),
            'mean_fold_training_extra_trees_importance':float(np.mean(imp[n])),
            'sd_fold_training_extra_trees_importance':float(np.std(imp[n])),
            'mean_heldout_permutation_accuracy_drop':float(np.mean(perm[n])),
            'sd_heldout_permutation_accuracy_drop':float(np.std(perm[n])),
            'top10_training_fold_selection_count':picked10[n],
            'top30_training_fold_selection_count':picked[n]})
    feat.sort(key=lambda r:(-r['mean_fold_training_extra_trees_importance'],r['feature']))
    save_csv(ROOT/'feature_importance.csv',feat,list(feat[0]))
    near=[r for r in feat if r['variance']<1e-12]
    hi=[r for r in corr if r['abs_correlation']>=.95]
    top=feat[:15]
    groups=Counter(kind(n) for n in names)
    lines=['# V3 feature analysis','', 'Feature ranks and importances are descriptive summaries over the existing V2 windows. Fold-level Extra Trees importance is averaged across the 11 training folds. Permutation importance is the accuracy decrease after permuting one feature within each held-out recording (3 repeats per feature/fold); it is noisy because each held-out recording has only 6–10 windows and the repeat count is small. The held-out permutation values are for analysis only and are not used to select features. Top-k evaluation uses training-fold importance only.','',f'Rows: {len(rows)} windows, {len(names)} features, 11 recordings. Feature groups: '+', '.join(f'{k}={v}' for k,v in sorted(groups.items()))+'.','',f'Near-zero variance (variance < 1e-12): {len(near)} features.','',f'Highly correlated pairs (absolute Pearson correlation >= 0.95): {len(hi)}. Correlations are descriptive and use all 97 rows; this full-data diagnostic does not feed model selection. Pairs are in `feature_correlation.csv`.','', '## Highest mean fold-training Extra Trees importance','', '| Rank | Feature | Group | Mean importance | SD | Top-10 folds | Top-30 folds | Mean held-out permutation accuracy drop |','|---:|---|---|---:|---:|---:|---:|---:|']
    for i,r in enumerate(top,1): lines.append(f"| {i} | `{r['feature']}` | {r['group']} | {r['mean_fold_training_extra_trees_importance']:.5f} | {r['sd_fold_training_extra_trees_importance']:.5f} | {r['top10_training_fold_selection_count']}/11 | {r['top30_training_fold_selection_count']}/11 | {r['mean_heldout_permutation_accuracy_drop']:.5f} |")
    lines += ['', '## Redundancy and feature groups','', 'Many features are related by construction: p10, p90, and extent summarize the same coordinate axis; each frame summary has window-median, window-spread, and temporal-change variants. High correlation is therefore expected and importance can be shared among substitutes. Importance does not establish causal relevance. Point-count, coordinate-axis XYZ, and range-norm contributions are evaluated with fold-consistent ablations in `model_evaluation_report.md`. Range norm is itself computed from X/Y/Z, so the coordinate-axis ablation still retains range-derived spatial information. A low or negative held-out permutation score is not evidence that a feature is useless: test-fold sizes are small and correlated features can substitute for one another.','', 'Highest absolute-correlation pairs:']
    for r in sorted(hi,key=lambda x:-x['abs_correlation'])[:10]: lines.append(f"- `{r['feature_a']}` / `{r['feature_b']}`: r={r['correlation']:.4f}.")
    if near:
        lines += ['', 'Near-zero variance feature names: '+', '.join(f"`{r['feature']}`" for r in near)+'.']
    else: lines += ['', 'No feature met the near-zero variance threshold of 1e-12.']
    # Per-recording summaries are descriptive and never supplied to the classifier.
    perrec=[]
    for rid in sorted(set(g)):
        ix=np.where(g==rid)[0]
        for j,n in enumerate(names):
            v=X[ix,j]
            perrec.append({'recording_id':rid,'label':str(y[ix[0]]),'feature':n,'group':kind(n),'windows':len(ix),'mean':float(np.mean(v)),'sd':float(np.std(v)),'min':float(np.min(v)),'max':float(np.max(v))})
    save_csv(ROOT/'recording_feature_summary.csv',perrec,list(perrec[0]))
    lines += ['', 'Per-recording means, standard deviations, and ranges for all features are in `recording_feature_summary.csv`. These summaries expose within-class recording variation for inspection and are not model inputs.']
    (ROOT/'feature_analysis_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    return feat,hi,near

def evaluate(rows,names,X,y,g):
    folds=sorted(set(g)); feature_index={n:i for i,n in enumerate(names)}
    modes={'all_60':60,'top_30':30,'top_20':20,'top_10':10}
    all_preds=[]; selection_rows=[]; fold_rows=[]; model_results=[]
    # Cached fold training-only rankings are shared by both algorithms.
    selected_by_fold={}
    for held in folds:
        te=g==held;tr=~te
        ranker=make_model('ExtraTrees');ranker.fit(X[tr],y[tr]);order=np.argsort(ranker.feature_importances_)[::-1]
        selected_by_fold[held]={n:[names[i] for i in order[:n]] for n in (10,20,30,60)}
        for n in (10,20,30,60):
            for rank,i in enumerate(order[:n],1): selection_rows.append({'held_out_recording':held,'subset_size':n,'rank':rank,'feature':names[i]})
    experiment_modes={**modes,'ablate_point_count':None,'ablate_xyz':None,'ablate_range':None}
    for mode,size in experiment_modes.items():
        for alg in ('ExtraTrees','SVM'):
            pred=np.empty(len(y),object);conf=np.empty(len(y),float); fold_correct=[]
            for held in folds:
                te=g==held;tr=~te
                if size is not None:
                    selected=selected_by_fold[held][size]
                    ids=list(range(len(names))) if mode=='all_60' else [feature_index[n] for n in selected]
                else:
                    drop={'ablate_point_count':'point_count','ablate_xyz':'xyz','ablate_range':'range'}[mode]
                    ids=[i for i,n in enumerate(names) if kind(n)!=drop]
                model=make_model(alg);model.fit(X[tr][:,ids],y[tr]); p=model.predict(X[te][:,ids]);pred[te]=p
                if alg=='ExtraTrees': conf[te]=np.max(model.predict_proba(X[te][:,ids]),axis=1)
                else: conf[te]=np.abs(model.decision_function(X[te][:,ids]))
                fold_correct.append({'recording':held,'correct':int(np.sum(p==y[te])),'total':int(te.sum()),'accuracy':float(np.mean(p==y[te]))})
            pr,re,f1,sup=precision_recall_fscore_support(y,pred,labels=CLASSES,average=None,zero_division=0)
            cm=confusion_matrix(y,pred,labels=CLASSES).tolist()
            result={'experiment':mode,'model':alg,'n_features':len(ids),'accuracy':float(accuracy_score(y,pred)),
                'human_precision':float(pr[0]),'human_recall':float(re[0]),'human_f1':float(f1[0]),
                'dog_precision':float(pr[1]),'dog_recall':float(re[1]),'dog_f1':float(f1[1]),'confusion_matrix':json.dumps(cm,separators=(',',':'))}
            model_results.append(result)
            for f in fold_correct:
                fold_rows.append({'experiment':mode,'model':alg,**f})
            for i,r in enumerate(rows):
                all_preds.append({'experiment':mode,'model':alg,'recording_id':g[i],'filename':r['original_filename'],'window_start':r['first_frame_index'],'true_label':y[i],'predicted_label':pred[i],'correct':bool(pred[i]==y[i]),'confidence_value':float(conf[i]),'confidence_type':'max_probability' if alg=='ExtraTrees' else 'absolute_SVM_decision_margin_uncalibrated'})
    save_csv(ROOT/'subset_results.csv',model_results,list(model_results[0]))
    save_csv(ROOT/'fold_results.csv',fold_rows,list(fold_rows[0]))
    save_csv(ROOT/'predictions.csv',all_preds,list(all_preds[0]))
    save_csv(ROOT/'selected_features_by_fold.csv',selection_rows,['held_out_recording','subset_size','rank','feature'])
    return model_results,fold_rows,all_preds

def reports(rows,names,X,y,g,importance,high_corr,near,results,folds,preds):
    observed=defaultdict(list); stability=[]; bycfg=defaultdict(list)
    row_index={(r['recording_id'],int(r['first_frame_index'])):i for i,r in enumerate(rows)}
    for p in preds: bycfg[(p['experiment'],p['model'],p['recording_id'])].append(p)
    for key,pp in bycfg.items():
        pp=sorted(pp,key=lambda p:int(p['window_start'])); pairs=0; flips=0
        for a,b in zip(pp,pp[1:]):
            if int(b['window_start'])!=int(a['window_start'])+10: continue
            pairs+=1;flips+=int(a['predicted_label']!=b['predicted_label'])
            ia=row_index[(key[2],int(a['window_start']))]; ib=row_index[(key[2],int(b['window_start']))]
            for j,n in enumerate(names): observed[n].append(abs(X[ib,j]-X[ia,j]))
        stability.append({'experiment':key[0],'model':key[1],'recording_id':key[2],'adjacent_window_pairs':pairs,'prediction_flips':flips,'flip_rate':float(flips/pairs) if pairs else ''})
    changes=[]
    for n in names:
        v=observed[n]
        changes.append({'feature':n,'group':kind(n),'adjacent_window_pairs':len(v),'mean_absolute_change':float(np.mean(v)) if v else '', 'median_absolute_change':float(np.median(v)) if v else '', 'p90_absolute_change':float(np.quantile(v,.9)) if v else ''})
    save_csv(ROOT/'observed_window_change_summary.csv',changes,list(changes[0]))
    save_csv(ROOT/'prediction_stability.csv',stability,list(stability[0]))
    # Feature group ablations and individual-recording variation are from identical held-out folds.
    md=['# V3 model evaluation','', 'All rows come from the immutable V2 `features.csv`. Evaluation uses the same 11 leave-one-recording-out folds for each experiment and model. Each held-out recording is absent from training. For Top 30/20/10, Extra Trees feature ranking is fitted only to the other 10 training recordings in that fold; that fold-specific selection is shared by Extra Trees and SVM. No held-out labels or feature values enter selection. The all-60 condition uses all features.','', '## Subset comparison','', '| Feature set | Model | Features | Accuracy | Human P/R/F1 | Dog P/R/F1 | Confusion matrix (actual rows Human, Dog) |','|---|---|---:|---:|---|---|---|']
    for r in results[:8]: md.append(f"| {r['experiment']} | {r['model']} | {r['n_features']} | {r['accuracy']:.4f} | {r['human_precision']:.3f}/{r['human_recall']:.3f}/{r['human_f1']:.3f} | {r['dog_precision']:.3f}/{r['dog_recall']:.3f}/{r['dog_f1']:.3f} | `{r['confusion_matrix']}` |")
    md += ['', 'Top-k features are selected independently per fold, so a “Top 10” model does not necessarily use one globally fixed set of 10 features. The exact selections are in `selected_features_by_fold.csv`.','', '## Feature-group ablations','', 'These use identical folds and training-only fold feature selection is not involved: the named group is removed from the 60-feature set before fitting. They indicate reliance on feature groups within this dataset, not causal effects.','', '| Ablation | Model | Features kept | Accuracy | Confusion matrix |','|---|---|---:|---:|---|']
    for r in results[8:]: md.append(f"| {r['experiment']} | {r['model']} | {r['n_features']} | {r['accuracy']:.4f} | `{r['confusion_matrix']}` |")
    md += ['', '## Recording-level variation and errors','', 'Each fold contains a single class because every recording has one label; its accuracy is therefore that recording’s class-specific correct fraction, not a balanced per-recording score. Full fold outcomes are in `fold_results.csv`. Window predictions and confidence values are in `predictions.csv`. Extra Trees confidence is its maximum tree-vote probability; the SVM value is the absolute decision margin and is explicitly uncalibrated. These confidence values should not be compared numerically across model types.','', 'Misclassified windows by experiment/model:']
    err=Counter((p['experiment'],p['model']) for p in preds if p['correct']=='False' or p['correct'] is False)
    for key,n in sorted(err.items()):
        bad=[p for p in preds if (p['experiment'],p['model'])==key and not (p['correct']=='True' or p['correct'] is True)]
        md.append(f"- {key[0]} / {key[1]}: {n}; "+('; '.join(f"{p['recording_id']} window {p['window_start']} ({p['true_label']}→{p['predicted_label']})" for p in bad) if bad else 'none')+'.')
    md += ['', '## Interpretation limits','', 'The V2 sessions remain confounded with class: the Human recordings come from one session and Dog recordings from another. These are recording-held-out, not session-held-out scores. The 97 windows are correlated observations from 11 files, and there are only two class-specific session groups. Strong results, stable ranks, or low error counts do not establish generalization to unseen sessions or establish animal-class-specific features.']
    (ROOT/'model_evaluation_report.md').write_text('\n'.join(md)+'\n',encoding='utf8')
    # Empirical robustness summary from actual windows only; no synthetic perturbation.
    recsummary=[]
    for rid in sorted(set(g)):
        ix=np.where(g==rid)[0]; first=rows[ix[0]]
        count=np.asarray([float(rows[i]['window_median_point_count']) for i in ix])
        recsummary.append((rid,first['label'],len(ix),float(np.median(count)),float(np.min(count)),float(np.max(count))))
    mrows=list(csv.DictReader((V2/'metadata.csv').open(encoding='utf8')))
    qc=Counter()
    for rr in mrows:
        if rr['frame_valid']!='True': qc[rr['rejection_reason']]+=1
    robustness=['# V3 robustness analysis','', 'Robustness checks use only real V2 windows and fold predictions; no point clouds or feature rows were synthetically perturbed.','', '## Variation across held-out recordings','', 'See fold results for each subset/model and per-window details in predictions. For each selected model setting, recording-level accuracy is based on 6–10 windows from a single held-out class. This small denominator makes per-recording fractions coarse and unstable. Top-k selection may change from fold to fold; inspect `selected_features_by_fold.csv`.','', '| Recording | Class | Accepted windows | Median window point count | Min | Max |','|---|---|---:|---:|---:|---:|']
    for a in recsummary: robustness.append(f'| {a[0]} | {a[1]} | {a[2]} | {a[3]:.2f} | {a[4]:.2f} | {a[5]:.2f} |')
    dsummary=defaultdict(list)
    for r in changes: dsummary[r['group']].append(r['median_absolute_change'])
    change_text='; '.join(f"{group}: median across features of median adjacent-window absolute changes = {np.median(vals):.4g}" for group,vals in sorted(dsummary.items()) if vals)
    robustness += ['', '## Empty clouds and missingness','', f"V2 frame metadata contains {sum(1 for r in mrows if r['frame_valid']=='True')} valid frames and {sum(1 for r in mrows if r['frame_valid']!='True')} flagged frames. Empty clouds are reported in V2 `rejected_frames.csv`; windows touching an empty cloud are omitted, as are windows crossing frame-number/timestamp discontinuities. V3 metrics are conditional on accepted windows. There is no prediction or accuracy estimate for a window with an empty cloud, and the existing recordings do not support a controlled missingness experiment. This changes coverage and may change the evaluated window mix.",'', '## Sensitivity to point-count and spatial measurements','', 'The point-count and coordinate-axis XYZ/range-norm feature-group ablations in `model_evaluation_report.md` compare held-out performance when each group is unavailable. Range norm is derived from XYZ, so coordinate-axis ablation retains a spatial distance signal. `observed_window_change_summary.csv` quantifies absolute feature changes between consecutive accepted windows from the same recording; these are naturally observed changes, not controlled small perturbations. Across observed adjacent windows, '+change_text+'. `prediction_stability.csv` reports whether predictions changed between adjacent accepted windows. These files indicate how real within-recording variation aligns with predictions in this small sample, but do not prove tolerance to a particular measurement error. No point additions/removals, coordinate shifts, or jitter were applied because there is no validated sensor-noise model.','', '## Dependence on individual recordings','', 'Fold-level outcomes and all error windows are listed in `fold_results.csv` and `predictions.csv`. High aggregate metrics can be dominated by recording-specific acquisition patterns. Because recordings are nested within two class-specific sessions, this experiment cannot distinguish stable class cues from session cues. No independent session is available for a robustness claim.']
    (ROOT/'robustness_report.md').write_text('\n'.join(robustness)+'\n',encoding='utf8')
    session=['# V3 session-bias investigation','', '## What the recording metadata permits','', 'The V2 inventory and reports identify four Human recordings from one session and seven Dog recordings from another. There is no session identifier that varies independently of label. Consequently, a statistical model of session versus class is not identifiable: session and class are perfectly confounded. Holding out a recording leaves other recordings from that same session in training.','', '## Recording-specific measurements','', 'See `feature_importance.csv` for each feature’s class means, fold-training importance, and held-out permutation contribution, and `feature_correlation.csv` for pairwise correlation. The per-recording point-count summaries in `robustness_report.md` show a marked observed difference: Human recording medians are generally higher than Dog recording medians. Those data may encode class, session, sensor placement, scene, configuration/acquisition conditions, or a mixture. Existing files do not separate these explanations. Spatial features also describe where points occur in the radar coordinate frame and can capture scene/setup differences as well as body shape or movement.','', '## Importance stability','', 'Importance CSV reports standard deviation across fold training fits and how often each feature fell in the training-only top 30. Permutation importance is aggregated from held-out recordings, but each fold has only 6–10 samples and correlated feature substitutes make importance unstable. Different top-k selections and differences between impurity and permutation rank should be read as uncertainty, not as proof of unique discriminative traits.','', '## Conclusion','', 'The experiments test whether features distinguish recordings under recording-level holdout within the two observed sessions. They cannot determine whether models identify Human/Dog traits rather than session-specific radar/environment patterns. The 100% V2 SVM result and any V3 result must not be described as demonstrated cross-session generalization. A future evaluation needs multiple sessions that each include both classes and a session-held-out design.']
    (ROOT/'session_bias_report.md').write_text('\n'.join(session)+'\n',encoding='utf8')

def main():
    rows,names,X,y,g=read_data()
    feat,high,near=analyze(rows,names,X,y,g)
    results,folds,preds=evaluate(rows,names,X,y,g)
    reports(rows,names,X,y,g,feat,high,near,results,folds,preds)
    print(json.dumps({'source':'dataset_v2/features.csv','windows':len(rows),'features':len(names),'recordings':len(set(g)),'evaluations':len(results),'all_outputs_under':str(ROOT)},indent=2))
if __name__=='__main__': main()
