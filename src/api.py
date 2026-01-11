from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd, joblib, os

ART = "final_artifacts"
pre = joblib.load(os.path.join(ART, "preprocess.pkl"))
model = joblib.load(os.path.join(ART, "model.pkl"))

# Raw input columns expected BEFORE feature engineering
class Patient(BaseModel):
    age: str
    time_in_hospital: int
    n_lab_procedures: int
    n_procedures: int
    n_medications: int
    n_outpatient: int
    n_inpatient: int
    n_emergency: int
    medical_specialty: str
    diag_1: str
    diag_2: str
    diag_3: str
    glucose_test: str
    A1Ctest: str
    change: str
    diabetes_med: str

app = FastAPI(title="Readmission Predictor")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(p: Patient, threshold: float = 0.50):
    df = pd.DataFrame([p.dict()])

    # --- feature engineering (must match training pipeline) ---
    df["poly_medication_flag"] = (df["n_medications"] >= 20).astype(int)

    bins = [0, 3, 7, 14, 100]
    labels = ["0-3", "4-7", "8-14", "15+"]
    df["los_bin"] = pd.cut(df["time_in_hospital"], bins=bins, labels=labels, include_lowest=True)

    # ---- transform + predict ----
    X = pre.transform(df)
    prob = float(model.predict_proba(X)[:, 1][0])
    label = int(prob >= threshold)

    return {
        "score": prob,
        "label_t": label,
        "threshold": threshold
    }
