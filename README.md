# Credit Card Fraud Detection Web App

A Flask web app that scores a single card transaction and returns a verdict: **Fraud Transaction** or **Legitimate Transaction**.

Enter the transaction amount, merchant type, location and timestamp; the app builds the same feature vector the model was trained on and returns a prediction.

![Input form](screenshots/input-form.png)
![Fraud result](screenshots/result-fraud.png)

## What it does

- `/` - landing page
- `/predict` - transaction entry form (amount, merchant type, location, date and time)
- `/result` - POST endpoint that scores the transaction and renders the verdict

The app derives `Hour` and `Day` from the submitted timestamp, one-hot encodes the merchant type and the location, adds the transaction amount, and passes the vector through the saved scaler into the RandomForest. The result page shows the verdict, the fraud probability as a percentage, and the risk band (High / Medium / Low) that the route derives from that probability.

## How the model was built

- **Model:** `RandomForestClassifier` with 150 trees, saved as `model.pkl`
- **Features (11):** transaction amount, hour of day, day of month, one-hot merchant type, one-hot location
- **Preprocessing:** `StandardScaler` fitted on the training features and saved as `scaler.pkl`; the exact training column order is saved as `columns.pkl` so the app rebuilds the vector in the same order
- **Training data:** `data/credit_card_fraud.csv` - 1,000 transactions with amount, merchant type, location, timestamp and an `Is Fraud` label (59 of the 1,000 are fraud)

The saved artifacts are loaded at startup and are the ones used by the running app.

## Project structure

```
app.py                    Flask routes and prediction logic
model.pkl                 trained RandomForestClassifier
scaler.pkl                fitted StandardScaler
columns.pkl               training column order
templates/home.html       landing page
templates/index.html      transaction form
templates/result.html     prediction result page
data/credit_card_fraud.csv  labelled transaction dataset
screenshots/              screenshots of the running app
```

## Run it

```bash
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 and click **Start Prediction**.

## Sample runs

| Amount | Merchant | Location | Time | Result | Probability | Risk |
|---|---|---|---|---|---|---|
| 120.50 | Grocery | Houston | 2025-06-12 14:30 | Legitimate Transaction | 16.67% | Low Risk |
| 4800.00 | Grocery | Phoenix | 2025-06-15 02:10 | Fraud Transaction | 72.0% | High Risk |

Both were submitted through the running app in a browser, and the screenshots above are those two runs.
