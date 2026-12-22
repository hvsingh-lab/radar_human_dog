import json, pathlib, warnings
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score,balanced_accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report)
from feature_extractor import load_recording, extract_windows

ROOT=pathlib.Path(__file__).resolve().parent; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
files=[('human',p) for p in sorted((ROOT/'human').glob('*.json'))]+[('dog',p) for p in sorted((ROOT/'dog').rglob('*.json'))]
audit={'recordings':[],'class_balance':{},'field_semantics':{'xyz':'verified coordinate tuple prefix from xWR6843 OOB pointCloud','other_columns':'not used: column semantics not confirmed from included metadata'},'features_exclude':['timestamps','frame numbers','filenames','recording IDs']}
X=[]; y=[]; groups=[]
for label,p in files:
 obj=load_recording(p); fs=obj['data']; nums=[]; ts=[]; counts=[]; bad=0
 for f in fs:
  fd=f.get('frameData',{}); nums.append(fd.get('frameNum')); ts.append(f.get('timestamp')); counts.append(len(fd.get('pointCloud',[])))
  for row in fd.get('pointCloud',[]):
   if len(row)!=7 or not np.isfinite(np.asarray(row,dtype=float)).all(): bad+=1
 x=extract_windows(obj); X.extend(x); y.extend([label]*len(x)); groups.extend([str(p)]*len(x))
 intervals=[b-a for a,b in zip(ts,ts[1:]) if a is not None and b is not None]
 breaks=[i+1 for i,(a,b) in enumerate(zip(nums,nums[1:])) if a is None or b is None or b-a!=1]
 audit['recordings'].append({'path':str(p.relative_to(ROOT)),'class':label,'frames':len(fs),'empty_frames':sum(c==0 for c in counts),'point_counts':{'min':min(counts),'max':max(counts),'mean':float(np.mean(counts)),'median':float(np.median(counts)),'p10':float(np.quantile(counts,.1)),'p90':float(np.quantile(counts,.9))},'frame_discontinuities_after_index_1based':breaks,'timestamp_interval_ms':{'min':min(intervals),'median':float(np.median(intervals)),'max':max(intervals)},'invalid_points':bad,'windows':len(x),'device':obj.get('device'),'config':obj.get('cfg')})
audit['class_balance']={c:{'recordings':sum(r['class']==c for r in audit['recordings']),'frames':sum(r['frames'] for r in audit['recordings'] if r['class']==c),'windows':sum(r['windows'] for r in audit['recordings'] if r['class']==c)} for c in ('human','dog')}
cfgs={str(r['config']) for r in audit['recordings']}
audit['configuration_consistency']={'unique_configurations':len(cfgs),'consistent':len(cfgs)==1}
json.dump(audit,open(ROOT/'dataset_audit.json','w'),indent=2)
with open(OUT/'dataset_audit.md','w') as f:
 f.write('# Dataset audit\n\n11 recordings, 100 frames each. All configurations are embedded in `cfg`; compare in JSON. Windows are 10 frames, skip discontinuities and gaps >100 ms. No recording metadata is a feature.\n\n')
 f.write('| Recording | Class | Frames | Empty | Points min/median/max | Discontinuities | Windows |\n|---|---|---:|---:|---|---|---:|\n')
 for r in audit['recordings']: f.write(f"| {r['path']} | {r['class']} | {r['frames']} | {r['empty_frames']} | {r['point_counts']['min']}/{r['point_counts']['median']:.1f}/{r['point_counts']['max']} | {r['frame_discontinuities_after_index_1based']} | {r['windows']} |\n")
 f.write('\nClass balance by recording: 4 human, 7 dog. Each file appears to represent one shared class session; this test cannot establish unseen-session generalization.\n')

# Chronological split within each recording: first 60% windows train, last 30% test; middle 10% gap.
X=np.asarray(X); y=np.asarray(y); groups=np.asarray(groups)
train=[]; test=[]
for g in np.unique(groups):
 idx=np.where(groups==g)[0]; n=len(idx); train.extend(idx[:int(.6*n)]); test.extend(idx[int(.7*n):])
models={'RandomForest':RandomForestClassifier(n_estimators=300,class_weight='balanced',random_state=42),'ExtraTrees':ExtraTreesClassifier(n_estimators=300,class_weight='balanced',random_state=42),'SVM':make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf',class_weight='balanced',probability=True,random_state=42)),'HistGradientBoosting':HistGradientBoostingClassifier(random_state=42)}
scores={}; best=None
for name,m in models.items():
 m.fit(X[train],y[train]); pred=m.predict(X[test]); ba=balanced_accuracy_score(y[test],pred); mf=f1_score(y[test],pred,average='macro'); scores[name]={'accuracy':accuracy_score(y[test],pred),'balanced_accuracy':ba,'precision_macro':precision_score(y[test],pred,average='macro',zero_division=0),'recall_macro':recall_score(y[test],pred,average='macro',zero_division=0),'macro_f1':mf,'confusion_matrix':confusion_matrix(y[test],pred,labels=['human','dog']).tolist(),'classification_report':classification_report(y[test],pred,labels=['human','dog'],zero_division=0,output_dict=True)}
 if best is None or (ba,mf)>best[0]: best=((ba,mf),name,m)
cm=confusion_matrix(y[test],best[2].predict(X[test]),labels=['human','dog'])
fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['human','dog'],yticklabels=['human','dog'],xlabel='Predicted',ylabel='Actual',title=f'Confusion matrix: {best[1]}')
for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha='center',va='center')
fig.tight_layout(); fig.savefig(OUT/'confusion_matrix.png',dpi=150); plt.close(fig)
joblib.dump({'model':best[2],'classes':list(best[2].classes_),'window':10,'gap_ms':100.0,'feature_names':list(range(X.shape[1])),'selection':best[1]},ROOT/'human_dog_model.joblib')
json.dump({'metrics':scores,'selected_model':best[1],'test_windows':len(test),'train_windows':len(train),'gap':'middle 10% per recording','caveat':'within-session only; not independent-session validation'},open(OUT/'evaluation.json','w'),indent=2)
print(json.dumps({'scores':{k:{a:b for a,b in v.items() if a!='classification_report'} for k,v in scores.items()},'selected':best[1],'train':len(train),'test':len(test)},indent=2))
