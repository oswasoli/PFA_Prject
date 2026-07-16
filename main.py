from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from xgboost import XGBClassifier
import pandas as pd
import joblib

# --- Chargement du modèle et des artefacts au démarrage ---
model = XGBClassifier()
model.load_model("models/churn_model.json")

scaler = joblib.load("models/scaler.pkl")
model_columns = joblib.load("models/model_columns.pkl")

app = FastAPI(title="Churn Prediction API", version="1.0")

# --- Schéma des données attendues en entrée ---
class ClientData(BaseModel):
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
def root():
    return {"message": "Churn Prediction API - Tunisie Telecom"}


@app.post("/predict")
def predict_churn(client: ClientData):
    try:
        # 1. Convertir l'input en DataFrame
        input_dict = client.dict()
        df_input = pd.DataFrame([input_dict])

        # 2. One-hot encoding (même logique que l'entraînement)
        df_encoded = pd.get_dummies(df_input)

        # 3. Aligner les colonnes avec celles du modèle (colonnes manquantes = 0)
        df_encoded = df_encoded.reindex(columns=model_columns, fill_value=0)

        # 4. Normaliser les colonnes numériques (même scaler qu'à l'entraînement)
        num_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
        df_encoded[num_features] = scaler.transform(df_encoded[num_features])

        # 5. Prédiction
        proba = model.predict_proba(df_encoded)[0][1]
        prediction = int(model.predict(df_encoded)[0])

        return {
            "churn_prediction": prediction,          # 0 = reste, 1 = churn
            "churn_probability": round(float(proba), 4),
            "risk_level": "Élevé" if proba > 0.7 else "Moyen" if proba > 0.4 else "Faible"
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))