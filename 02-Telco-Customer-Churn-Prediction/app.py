from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

app = FastAPI(title="Telco Customer Churn API")

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
STATIC_DIR = BASE_DIR / "static"

# Chargement du pipeline entraîné
model = joblib.load(MODEL_PATH)

# Montage des fichiers statiques
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


# Schéma de validation des données client
class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


@app.get("/")
def serve_home():
    # Affichage de l'interface web
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
def predict_churn(customer: CustomerData):
    # Transformation en DataFrame pour le Pipeline
    input_df = pd.DataFrame([customer.model_dump()])
    proba = float(model.predict_proba(input_df)[0][1])
    pred = int(model.predict(input_df)[0])

    return {
        "churn_prediction": pred,
        "churn_probability": round(proba * 100, 2),
        "label": "Yes" if pred == 1 else "No",
    }
