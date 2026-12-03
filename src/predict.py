import joblib
import pandas as pd
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
model = joblib.load(MODEL_DIR / "xgb_model.pkl")
features = joblib.load(MODEL_DIR / "features.pkl")

THRESHOLD = 0.4

def predict(input_dict):   # ✅ EXACT NAME
    customer = dict(input_dict)

    # Accept the README's API names and add the engineered fields used at training.
    if "HighRisk" not in customer:
        customer["HighRisk"] = int(
            customer.get("Contract") == "Month-to-month"
            and float(customer.get("MonthlyCharges", 0)) > 70
        )
    tenure = float(customer.get("Tenure", customer.get("Tenure Months", 0)))
    customer["TenureGroup"] = pd.cut(
        [tenure],
        bins=[0, 12, 24, 36, 48, 60, 72],
        labels=["0-1yr", "1-2yr", "2-3yr", "3-4yr", "4-5yr", "5-6yr"],
    )[0]

    df = pd.DataFrame([customer])

    df = pd.get_dummies(df, drop_first=True)

    df = df.reindex(columns=features, fill_value=0)

    prob = model.predict_proba(df)[:,1][0]

    prediction = int(prob > THRESHOLD)

    return {
        "churn_probability": float(prob),
        "prediction": prediction
    }
