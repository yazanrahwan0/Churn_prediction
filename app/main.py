from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal
import os
from src.churn.infer import predict_one

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")

class ChurnRow(BaseModel):
    tenure: int = Field(..., ge=0)
    monthly_charges: float
    total_charges: float
    contract: Literal["Month-to-month","One year","Two year"]
    payment_method: Literal["Electronic check","Mailed check","Bank transfer","Credit card"]
    internet_service: Literal["DSL","Fiber optic","No"]
    senior: int = Field(..., ge=0, le=1)
    gender: Literal["Male","Female"]
    partner: int = Field(..., ge=0, le=1)
    dependents: int = Field(..., ge=0, le=1)
    phone_service: int = Field(..., ge=0, le=1)
    multiple_lines: Literal["No","Yes","No phone service"]

app = FastAPI(title="Churn Prediction API")

@app.get("/health")
def health():
    return {"status": "ok", "model_path": MODEL_PATH}

@app.post("/predict")
def predict(row: ChurnRow):
    out = predict_one(MODEL_PATH, row.dict())
    return out
