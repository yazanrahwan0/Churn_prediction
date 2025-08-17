import argparse, os, joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

RANDOM_STATE = 42

def build_pipeline(num_cols, cat_cols, model="rf"):
    numeric = Pipeline(steps=[("scaler", StandardScaler(with_mean=False))])
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    pre = ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, cat_cols)])
    if model == "logreg":
        clf = LogisticRegression(max_iter=200, class_weight="balanced", random_state=RANDOM_STATE)
    else:
        clf = RandomForestClassifier(n_estimators=300, n_jobs=-1, class_weight="balanced", random_state=RANDOM_STATE)
    return Pipeline([("pre", pre), ("clf", clf)])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/sample_churn.csv")
    parser.add_argument("--model", type=str, choices=["rf", "logreg"], default="rf")
    parser.add_argument("--out", type=str, default="artifacts/model.joblib")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    y = df["churn"]
    X = df.drop(columns=["churn"])
    num_cols = X.select_dtypes(include=["int64","float64","int32","float32"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object","category","bool"]).columns.tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    pipe = build_pipeline(num_cols, cat_cols, model=args.model)
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:,1]
    auc = roc_auc_score(y_te, proba)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(pipe, args.out)
    print(f"Saved {args.out}  |  Test ROC AUC: {auc:.4f}")

if __name__ == "__main__":
    main()
