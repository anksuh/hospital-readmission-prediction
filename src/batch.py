import argparse, pandas as pd, joblib, json, numpy as np, os

ART = "final_artifacts"
pre = joblib.load(os.path.join(ART, "preprocess.pkl"))
model = joblib.load(os.path.join(ART, "model.pkl"))

def main(inp, out, threshold):
    df = pd.read_csv(inp)
    # --- feature engineering to match training pipeline ---
    # 1) poly_medication_flag
    if "n_medications" in df.columns:
        df["poly_medication_flag"] = (df["n_medications"] >= 20).astype(int)

    # 2) los_bin
    if "time_in_hospital" in df.columns:
        bins = [0, 3, 7, 14, 100]
        labels = ["0-3", "4-7", "8-14", "15+"]
        df["los_bin"] = pd.cut(df["time_in_hospital"], bins=bins, labels=labels, include_lowest=True)

    # fill any missing required engineered columns if needed
    for col in ["poly_medication_flag", "los_bin"]:
        if col not in df.columns:
            df[col] = 0
    X = pre.transform(df)
    prob = model.predict_proba(X)[:, 1]
    label = (prob >= threshold).astype(int)

    out_df = df.copy()
    out_df["score"] = prob
    out_df["label_t"] = label

    out_df.to_csv(out, index=False)
    print(f"Wrote {out}  rows={len(out_df)}  threshold={threshold:.2f}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--threshold", type=float, default=0.50)
    args = ap.parse_args()
    main(args.inp, args.out, args.threshold)
