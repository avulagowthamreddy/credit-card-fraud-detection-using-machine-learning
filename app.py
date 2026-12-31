# ==========================================
# CREDIT CARD FRAUD DETECTION WEB APP
# ==========================================

from flask import Flask, render_template, request
import pandas as pd
import joblib
from datetime import datetime

app = Flask(__name__)

# -------------------------------
# Load trained model and files
# -------------------------------
model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")


# -------------------------------
# Home Page
# -------------------------------
@app.route("/")
def home():
    return render_template("home.html")


# -------------------------------
# Prediction Input Page
# -------------------------------
@app.route("/predict")
def predict():
    return render_template("index.html")


# -------------------------------
# Prediction Logic
# -------------------------------
@app.route("/result", methods=["POST"])
def result():

    # Get form values
    amount = float(request.form["amount"])
    merchant = request.form["merchant"]
    location = request.form["location"]
    time = request.form["time"]

    # Convert datetime
    t = datetime.strptime(time, "%Y-%m-%dT%H:%M")

    hour = t.hour
    day = t.day

    # Base input dataframe
    input_data = pd.DataFrame({
        "Transaction Amount": [amount],
        "Hour": [hour],
        "Day": [day]
    })

    # Encode Merchant
    merchant_col = "Merchant Type_" + merchant
    if merchant_col in columns:
        input_data[merchant_col] = 1

    # Encode Location
    location_col = "Location_" + location
    if location_col in columns:
        input_data[location_col] = 1

    # Fill missing columns
    for col in columns:
        if col not in input_data.columns:
            input_data[col] = 0

    # Arrange columns same as training
    input_data = input_data[columns]

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Fraud probability
    prob = model.predict_proba(input_scaled)[0][1]
    prob_percent = round(prob * 100, 2)

    # Prediction
    if prob > 0.5:
        prediction = "Fraud Transaction"
    else:
        prediction = "Legitimate Transaction"

    # Risk level logic
    if prediction == "Fraud Transaction":
        if prob_percent > 70:
            risk = "High Risk"
        else:
            risk = "Medium Risk"
    else:
        if prob_percent < 30:
            risk = "Low Risk"
        else:
            risk = "Medium Risk"

    return render_template(
        "result.html",
        prediction=prediction,
        probability=prob_percent,
        risk=risk
    )


# -------------------------------
# Run Flask App
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)