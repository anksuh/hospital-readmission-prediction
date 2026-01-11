# train.py — champion LR: train → metrics → export artifacts
import os, json, numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             roc_auc_score, confusion_matrix)
import joblib

ART = Path("../final_artifacts"); FIG = ART / "figs"
ART.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)

# ---- 1) Load data
DF = pd.read_csv("../data/raw/hospital_readmissions.csv")  # ensure this file is in project root

# ---- 2) Target mapping (supports yes/no or <30/>30/no)
y_raw = DF["readmitted"].astype(str).str.strip().str.lower()
if {"yes", "no"}.issubset(set(y_raw.unique())):
    y = y_raw.map({"yes": 1, "no": 0}).astype(int)
elif {"<30", ">30", "no"}.issubset(set(y_raw.unique())):
    y = y_raw.map({"<30": 1, ">30": 0, "no": 0}).astype(int)
else:
    y = (pd.to_numeric(y_raw, errors="coerce").fillna(0) > 0).astype(int)

X = DF.drop(columns=["readmitted"]).copy()

# ---- 3) Minimal, consistent prep
for col in ["medical_specialty", "diag_2", "diag_3"]:
    if col in X.columns:
        X[col] = X[col].fillna("Unknown")

if "n_lab_procedures" in X.columns:
    q99 = float(X["n_lab_procedures"].quantile(0.99))
    X.loc[X["n_lab_procedures"] > q99, "n_lab_procedures"] = q99

for c in ["n_outpatient", "n_inpatient", "n_emergency"]:
    if c not in X.columns:
        X[c] = 0

if "n_medications" in X.columns:
    X["poly_medication_flag"] = (X["n_medications"] >= 20).astype(int)

if "time_in_hospital" in X.columns:
    bins = [0, 3, 7, 14, 100]; labels = ["0-3", "4-7", "8-14", "15+"]
    X["los_bin"] = pd.cut(X["time_in_hospital"], bins=bins, labels=labels, include_lowest=True)

drop_like = [c for c in X.columns if c.lower() in {"encounter_id", "patient_nbr", "medical_record_id"}]
if drop_like:
    X = X.drop(columns=drop_like)

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()

# scikit-learn 1.7.2 supports sparse_output
ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
pre = ColumnTransformer(
    transformers=[
        ("cat", ohe, cat_cols),
        ("num", StandardScaler(), num_cols),
    ],
    remainder="drop"
)

# ---- 4) Fit transforms + train/test split
X_mat = pre.fit_transform(X)
ohe_names = pre.named_transformers_["cat"].get_feature_names_out(cat_cols).tolist() if cat_cols else []
final_cols = ohe_names + num_cols

X_train, X_test, y_train, y_test = train_test_split(
    X_mat, y, test_size=0.20, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=300, class_weight="balanced", solver="lbfgs")
model.fit(X_train, y_train)

# ---- 5) Metrics
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    "precision": float(precision_score(y_test, y_pred, zero_division=0)),
    "roc_auc": float(roc_auc_score(y_test, y_prob)),
    "n_test": int(len(y_test)),
    "pos_rate_test": float(np.mean(y_test))
}
pd.DataFrame([metrics]).to_csv(ART / "metrics_holdout.csv", index=False)

# ---- 6) Confusion matrix figure
cm = confusion_matrix(y_test, y_pred)
plt.figure()
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix – Logistic Regression (t=0.50)")
plt.xlabel("Predicted"); plt.ylabel("Actual")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, str(cm[i, j]), ha="center", va="center")
plt.tight_layout()
plt.savefig(FIG / "confusion_matrix.png", dpi=150)
plt.close()

# ---- 7) Export artifacts
joblib.dump(pre, ART / "preprocess.pkl")
joblib.dump(model, ART / "model.pkl")
json.dump(final_cols, open(ART / "feature_list.json", "w"))
open(ART / "model_card.md", "w").write(
    f"""# Model Card (Champion: Logistic Regression)
Holdout (t=0.50): Acc {metrics['accuracy']:.4f} | Recall {metrics['recall']:.4f} | Precision {metrics['precision']:.4f} | ROC-AUC {metrics['roc_auc']:.4f}
Features: {len(final_cols)} total (OHE + scaled numerics). class_weight=balanced, solver=lbfgs. Split random_state=42.
Threshold policy: start t*=0.50; precision floor 0.55; governance per Phase 6.2.
"""
)

print("Artifacts written to:", str(ART.resolve()))
print("Metrics:", metrics)

