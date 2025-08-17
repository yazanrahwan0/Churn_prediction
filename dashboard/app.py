
import os
import pandas as pd
import numpy as np
import joblib
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Churn Dashboard", page_icon="📊", layout="wide")

st.title("📊 Customer Churn Dashboard")
st.caption("Explore data, check model metrics, and run live predictions.")

# Paths
DATA_PATH = os.getenv("DATA_PATH", "data/sample_churn.csv")
MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")

# Sidebar
st.sidebar.header("Navigation")
page = st.sidebar.radio("Go to", ["Overview", "EDA", "Model", "Predict"], index=0)

@st.cache_data(show_spinner=False)
def load_data(path):
    if os.path.exists(path):
        df = pd.read_csv(path)
        return df
    return None

@st.cache_resource(show_spinner=False)
def load_model(path):
    if os.path.exists(path):
        return joblib.load(path)
    return None

df = load_data(DATA_PATH)
model = load_model(MODEL_PATH)

if page == "Overview":
    st.subheader("Project Structure")
    st.markdown("""
    - **Data**: `data/sample_churn.csv` (generate via `python -m src.churn.data_gen`)
    - **Model**: `artifacts/model.joblib` (train via `python -m src.churn.train`)
    - **API**: `uvicorn app.main:app --reload`
    - **Dashboard**: `streamlit run dashboard/app.py`
    """)
    st.info("Tip: If you just cloned the repo, run the data generator and training script first to enable EDA and predictions.")

    cols = st.columns(3)
    with cols[0]:
        st.metric("Data available", "Yes" if df is not None else "No")
    with cols[1]:
        st.metric("Model available", "Yes" if model is not None else "No")
    with cols[2]:
        rows = 0 if df is None else len(df)
        st.metric("Rows", rows)

elif page == "EDA":
    st.subheader("Exploratory Data Analysis")
    if df is None:
        st.warning(f"No dataset found at `{DATA_PATH}`. Generate it with: `python -m src.churn.data_gen`")
    else:
        st.write("Sample rows:")
        st.dataframe(df.head(20))
        # Target distribution
        if "churn" in df.columns:
            st.write("Target distribution")
            fig, ax = plt.subplots()
            df["churn"].value_counts().plot(kind="bar", ax=ax)
            ax.set_title("Churn counts")
            st.pyplot(fig)

        # Churn rate by contract
        if set(["contract","churn"]).issubset(df.columns):
            st.write("Churn rate by contract")
            rate = df.groupby("contract")["churn"].mean().sort_values()
            st.bar_chart(rate)

        # Monthly charges distribution
        if "monthly_charges" in df.columns:
            st.write("Monthly charges distribution")
            st.line_chart(df["monthly_charges"].sort_values(ignore_index=True))

elif page == "Model":
    st.subheader("Model Info & Metrics")
    if model is None:
        st.warning(f"No model found at `{MODEL_PATH}`. Train with: `python -m src.churn.train --data {DATA_PATH}`")
    else:
        st.success("Model loaded.")
        st.write(model)

        # If data exists, compute quick test metrics by holdout split like in train script
        if df is not None and "churn" in df.columns:
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import roc_auc_score, classification_report

            y = df["churn"]
            X = df.drop(columns=["churn"])
            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
            proba = model.predict_proba(X_te)[:,1]
            preds = (proba >= 0.5).astype(int)
            auc = roc_auc_score(y_te, proba)
            st.metric("ROC AUC (quick eval)", f"{auc:.3f}")
            st.text("Classification Report:")
            st.text(classification_report(y_te, preds))

elif page == "Predict":
    st.subheader("Live Prediction")
    if model is None:
        st.warning(f"No model found at `{MODEL_PATH}`. Train a model first.")
    else:
        # Build an input form based on expected schema
        with st.form("predict_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                tenure = st.number_input("tenure", min_value=0, max_value=120, value=12, step=1)
                monthly_charges = st.number_input("monthly_charges", min_value=0.0, value=75.2)
                total_charges = st.number_input("total_charges", min_value=0.0, value=850.0)
                senior = st.selectbox("senior", [0,1], index=0)
                phone_service = st.selectbox("phone_service", [0,1], index=1)
            with c2:
                contract = st.selectbox("contract", ["Month-to-month","One year","Two year"], index=0)
                payment_method = st.selectbox("payment_method", ["Electronic check","Mailed check","Bank transfer","Credit card"], index=0)
                internet_service = st.selectbox("internet_service", ["DSL","Fiber optic","No"], index=1)
                gender = st.selectbox("gender", ["Male","Female"], index=0)
            with c3:
                partner = st.selectbox("partner", [0,1], index=0)
                dependents = st.selectbox("dependents", [0,1], index=0)
                multiple_lines = st.selectbox("multiple_lines", ["No","Yes","No phone service"], index=0)

            submitted = st.form_submit_button("Predict churn")
        if submitted:
            row = {
                "tenure": int(tenure),
                "monthly_charges": float(monthly_charges),
                "total_charges": float(total_charges),
                "contract": contract,
                "payment_method": payment_method,
                "internet_service": internet_service,
                "senior": int(senior),
                "gender": gender,
                "partner": int(partner),
                "dependents": int(dependents),
                "phone_service": int(phone_service),
                "multiple_lines": multiple_lines
            }
            proba = model.predict_proba(pd.DataFrame([row]))[0,1]
            pred = int(proba >= 0.5)
            st.success(f"Churn probability: {proba:.3f} → Predicted label: {pred}")
            st.json(row)
