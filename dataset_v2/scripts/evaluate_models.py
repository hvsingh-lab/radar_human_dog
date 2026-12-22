#!/usr/bin/env python3
"""Leave-one-recording-out Extra Trees/SVM analysis; no model artifact is saved."""
import csv,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,confusion_matrix

ROOT=Path(__file__).resolve().parents[1]
def main():
    with (ROOT/"features.csv").open(encoding="utf-8") as f: rows=list(csv.DictReader(f))
    names=[k for k in rows[0] if k not in {"recording_id","label","original_filename","first_frame_index","last_frame_index"}]
    X=np.asarray([[float(r[k]) for k in names] for r in rows]); y=np.asarray([r["label"] for r in rows]); g=np.asarray([r["recording_id"] for r in rows])
    preds={"ExtraTrees":np.empty(len(y),object),"SVM":np.empty(len(y),object)}
    classes=["Human","Dog"]
    for held in sorted(set(g)):
        te=np.where(g==held)[0]; tr=np.where(g!=held)[0]
        assert not set(g[tr]) & set(g[te])
        if len(set(y[tr]))<2: raise RuntimeError(f"Training fold lacks a class for {held}")
        models={"ExtraTrees":ExtraTreesClassifier(n_estimators=300,class_weight="balanced",random_state=42),"SVM":make_pipeline(StandardScaler(),SVC(C=1,kernel="rbf",class_weight="balanced"))}
        for name,m in models.items(): m.fit(X[tr],y[tr]);preds[name][te]=m.predict(X[te])
    out={"evaluation":"leave-one-recording-out cross-validation (fold groups are whole recordings)","recordings":len(set(g)),"windows":len(y),"features":len(names),"classes":classes,"session_limitation":"All Human recordings and Dog recordings originate from different sessions. Class is confounded with session, so these scores do not establish cross-session or class generalization.","metrics":{}}
    for name,p in preds.items():
        pr,re,f1,sup=precision_recall_fscore_support(y,p,labels=classes,zero_division=0)
        out["metrics"][name]={"accuracy":float(accuracy_score(y,p)),"per_class":{c:{"precision":float(pr[i]),"recall":float(re[i]),"f1":float(f1[i]),"support":int(sup[i])} for i,c in enumerate(classes)},"confusion_matrix_actual_rows_predicted_columns":confusion_matrix(y,p,labels=classes).tolist()}
    (ROOT/"model_evaluation.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(out,indent=2))
if __name__=="__main__":main()
