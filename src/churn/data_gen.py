import argparse
import numpy as np
import pandas as pd

RANDOM_STATE = 42

def make_synthetic_churn(n=5000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    tenure = rng.integers(0, 72, size=n)
    monthly_charges = rng.normal(65, 30, size=n).clip(5, 200)
    total_charges = (tenure * monthly_charges + rng.normal(0, 100, size=n)).clip(0)
    contract = rng.choice(["Month-to-month","One year","Two year"], size=n, p=[0.6,0.25,0.15])
    payment_method = rng.choice(["Electronic check","Mailed check","Bank transfer","Credit card"], size=n)
    internet_service = rng.choice(["DSL","Fiber optic","No"], size=n, p=[0.45,0.45,0.10])
    senior = rng.choice([0,1], size=n, p=[0.85,0.15])
    gender = rng.choice(["Male","Female"], size=n)
    partner = rng.choice([0,1], size=n, p=[0.55,0.45])
    dependents = rng.choice([0,1], size=n, p=[0.7,0.3])
    phone_service = rng.choice([0,1], size=n, p=[0.9,0.1])
    multiple_lines = np.where(phone_service==1, rng.choice(["No","Yes"], size=n), "No phone service")

    z = (
        1.2*(contract=="Month-to-month") - 0.6*(contract=="Two year")
        + 0.5*(internet_service=="Fiber optic")
        + 0.015*(monthly_charges-65) - 0.02*tenure
        + 0.4*(payment_method=="Electronic check")
        + 0.3*(senior==1) - 0.2*partner
    )
    prob = 1/(1+np.exp(-z))
    churn = (rng.random(n) < prob).astype(int)

    df_syn = pd.DataFrame({
        "tenure": tenure,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges.round(2),
        "contract": contract,
        "payment_method": payment_method,
        "internet_service": internet_service,
        "senior": senior,
        "gender": gender,
        "partner": partner,
        "dependents": dependents,
        "phone_service": phone_service,
        "multiple_lines": multiple_lines,
        "churn": churn
    })
    return df_syn

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="data/sample_churn.csv")
    parser.add_argument("--rows", type=int, default=5000)
    args = parser.parse_args()
    df = make_synthetic_churn(n=args.rows)
    df.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with shape {df.shape}")

if __name__ == "__main__":
    main()
