import argparse, json
import joblib
from feature_extractor import load_recording, extract_windows

def main():
 p=argparse.ArgumentParser(); p.add_argument('recording'); a=p.parse_args()
 bundle=joblib.load('human_dog_model.joblib'); X=extract_windows(load_recording(a.recording),bundle['window'],bundle['gap_ms'])
 if not len(X): raise SystemExit('No valid windows found (check frame continuity and timestamps).')
 probs=bundle['model'].predict_proba(X).mean(axis=0); cls=bundle['classes'][int(probs.argmax())]
 confidence=float(probs.max()); interp='higher model score' if confidence>=.7 else 'uncertain model score'
 print(json.dumps({'predicted_class':cls,'human_probability':float(probs[list(bundle['classes']).index('human')]),'dog_probability':float(probs[list(bundle['classes']).index('dog')]),'confidence_interpretation':interp,'note':'Probabilities are model scores, not guaranteed certainty.'},indent=2))
if __name__=='__main__': main()
