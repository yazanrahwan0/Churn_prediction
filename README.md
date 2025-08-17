# Customer Churn — End‑to‑End Project

A clean, reproducible template for a churn prediction project. Includes:
- `notebooks/01_churn_pipeline.ipynb` for EDA → preprocessing → baseline models
- `src/churn/` Python package with training & inference scripts
- `app/main.py` FastAPI service for online predictions
- Dockerfile to containerize the API
- Basic tests

## Quickstart

```bash
# 1️⃣ Activate the virtual environment
python3 -m venv .venv && source .venv/bin/activate

# 2️⃣ Install dependencies
pip install -r requirements.txt

# 3️⃣ (First time only) Generate data & train the model
python -m src.churn.data_gen --out data/sample_churn.csv
python -m src.churn.train --data data/sample_churn.csv

# 4️⃣ Start the API in one terminal window
uvicorn app.main:app --reload

# 5️⃣ In a second terminal window, start the dashboard
streamlit run dashboard/app.py
```

### Example request body
```json
{
  "tenure": 12,
  "monthly_charges": 75.2,
  "total_charges": 850.0,
  "contract": "Month-to-month",
  "payment_method": "Electronic check",
  "internet_service": "Fiber optic",
  "senior": 0,
  "gender": "Male",
  "partner": 0,
  "dependents": 0,
  "phone_service": 1,
  "multiple_lines": "No"
}
```

### Notebook
Open `notebooks/01_churn_pipeline.ipynb` and run top‑to‑bottom. If `data/churn.csv` is missing, the notebook can generate synthetic data automatically.

### Docker (API only)
```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```


## Dashboard (Streamlit)
```bash
# Make sure you trained a model first (see Quickstart above)
streamlit run dashboard/app.py
```
Open the shown local URL in your browser. Use the **Predict** tab for live predictions.
