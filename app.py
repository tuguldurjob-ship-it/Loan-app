import sys
import types
import warnings
import numpy as np
import joblib
from flask import Flask, render_template, request, jsonify

warnings.filterwarnings("ignore")

# Patch needed to load the pkl (dtype reference quirk in saved model)
_fake = types.ModuleType("GradientBoostingClassifier")
_fake.dtype = np.dtype
sys.modules["GradientBoostingClassifier"] = _fake

MODEL_PATH = "loan_scoring_model.pkl"
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
scaler = bundle["scaler"]
le_employment = bundle["label_encoder_employment"]
le_decision = bundle["label_encoder_decision"]

EMPLOYMENT_TYPES = list(le_employment.classes_)

app = Flask(__name__)


def compute_score(monthly_income: float, employment_years: float,
                  requested_amount: float, employment_type: str) -> dict:
    emp_encoded = le_employment.transform([employment_type])[0]
    amount_to_income = requested_amount / monthly_income
    annual_dti = (requested_amount / 12) / monthly_income
    log_income = np.log1p(monthly_income)
    log_amount = np.log1p(requested_amount)

    X = np.array([[monthly_income, employment_years, requested_amount,
                   amount_to_income, annual_dti, log_income, log_amount, emp_encoded]])
    X_scaled = scaler.transform(X)

    proba = model.predict_proba(X_scaled)[0]
    # classes_ order: approved, manual_review, rejected
    approved_prob = float(proba[0])
    score = int(approved_prob * 1000)
    score = max(0, min(1000, score))

    if score >= 700:
        decision = "approved"
        decision_mn = "Зөвшөөрөх"
        color = "green"
    elif score >= 450:
        decision = "manual_review"
        decision_mn = "Гар шалгалт"
        color = "yellow"
    else:
        decision = "rejected"
        decision_mn = "Татгалзах"
        color = "red"

    return {
        "score": score,
        "decision": decision,
        "decision_mn": decision_mn,
        "color": color,
        "prob_approved": round(approved_prob * 100, 1),
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", employment_types=EMPLOYMENT_TYPES)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        monthly_income = float(request.form["monthly_income"])
        employment_years = float(request.form["employment_years"])
        requested_amount = float(request.form["requested_amount"])
        employment_type = request.form["employment_type"]

        if monthly_income <= 0 or requested_amount <= 0 or employment_years < 0:
            return jsonify({"error": "Утгуудыг зөв оруулна уу."}), 400
        if employment_type not in EMPLOYMENT_TYPES:
            return jsonify({"error": "Ажил эрхлэлтийн төрөл буруу байна."}), 400

        result = compute_score(monthly_income, employment_years, requested_amount, employment_type)
        return jsonify(result)
    except (ValueError, KeyError) as e:
        return jsonify({"error": f"Оролтын алдаа: {e}"}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5001)
