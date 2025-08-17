from src.churn.data_gen import make_synthetic_churn
from src.churn.infer import predict_one
from src.churn.train import main as train_main
import sys, pathlib

def test_generate_train_predict(tmp_path: pathlib.Path):
    df = make_synthetic_churn(n=200)
    p = tmp_path / "tmp.csv"
    df.to_csv(p, index=False)
    sys.argv = ["", "--data", str(p), "--model", "logreg", "--out", str(tmp_path / "m.joblib")]
    train_main()
    row = df.drop(columns=["churn"]).iloc[0].to_dict()
    res = predict_one(str(tmp_path / "m.joblib"), row)
    assert "proba" in res and "pred" in res
