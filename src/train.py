from pathlib import Path

import joblib
import pandas as pd
from xgboost import XGBClassifier


ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"


def train():
    df = pd.read_excel(ROOT / "Telco_customer_churn.xlsx")
    drop_cols = [
        "CustomerID", "Count", "Country", "State", "City", "Zip Code",
        "Lat Long", "Latitude", "Longitude", "Churn Reason", "Churn Category",
        "Churn Value", "Churn Score", "CLTV",
    ]
    df = df.drop(columns=drop_cols, errors="ignore")
    df = df.rename(columns={"Churn Label": "Churn"})

    # Map dataset feature names to the names accepted by the prediction API.
    api_names = {
        "Senior Citizen": "SeniorCitizen",
        "Tenure Months": "Tenure",
        "Multiple Lines": "MultipleLines",
        "Internet Service": "InternetService",
        "Online Security": "OnlineSecurity",
        "Online Backup": "OnlineBackup",
        "Device Protection": "DeviceProtection",
        "Tech Support": "TechSupport",
        "Streaming TV": "StreamingTV",
        "Streaming Movies": "StreamingMovies",
        "Paperless Billing": "PaperlessBilling",
        "Payment Method": "PaymentMethod",
        "Monthly Charges": "MonthlyCharges",
        "Total Charges": "TotalCharges",
    }
    df = df.rename(columns=api_names)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["HighRisk"] = (
        (df["Contract"] == "Month-to-month") & (df["MonthlyCharges"] > 70)
    ).astype(int)
    df["TenureGroup"] = pd.cut(
        df["Tenure"],
        bins=[0, 12, 24, 36, 48, 60, 72],
        labels=["0-1yr", "1-2yr", "2-3yr", "3-4yr", "4-5yr", "5-6yr"],
    )
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    df = df.dropna(subset=["TotalCharges", "Churn"])

    y = df.pop("Churn").astype(int)
    X = pd.get_dummies(df, drop_first=True)
    negative, positive = (y == 0).sum(), (y == 1).sum()
    model = XGBClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        scale_pos_weight=negative / positive,
        random_state=42,
        eval_metric="logloss",
        n_jobs=2,
    )
    model.fit(X, y)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(X.columns.tolist(), MODEL_DIR / "features.pkl")
    joblib.dump(model, MODEL_DIR / "xgb_model.pkl")
    print(f"Trained on {len(X)} rows with {X.shape[1]} features.")


if __name__ == "__main__":
    train()
