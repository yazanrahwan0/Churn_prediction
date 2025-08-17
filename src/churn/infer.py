import joblib, pandas as pd

def predict_one(model_path: str, payload: dict) -> dict:
    pipe = joblib.load(model_path)
    X = pd.DataFrame([payload])
    proba = pipe.predict_proba(X)[0,1]
    pred = int(proba >= 0.5)
    return {"proba": float(proba), "pred": pred}
