import os
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AML transaction screening", page_icon="🔍")

MODEL_DIR = Path(os.environ.get("AML_MODEL_DIR", Path(__file__).parent / "models"))
CURRENCIES = ["UK pounds", "Euro", "US dollar", "Dirham", "Indian rupee", "Albanian lek", "Swiss franc",
              "Pakistani rupee", "Naira", "Yen", "Mexican Peso", "Turkish lira", "Moroccan dirham"]
COUNTRIES = ["UK", "UAE", "USA", "Albania", "Austria", "France", "Germany", "India", "Italy", "Japan",
             "Mexico", "Morocco", "Netherlands", "Nigeria", "Pakistan", "Spain", "Switzerland", "Turkey"]
PAYMENT_TYPES = ["Credit card", "Debit card", "Cheque", "ACH", "Cross-border", "Cash Withdrawal", "Cash Deposit"]


@st.cache_resource
def load_models():
    from tensorflow.keras.models import load_model
    return (joblib.load(MODEL_DIR / "AML_best_model.pkl"),
            load_model(MODEL_DIR / "AML.keras"),
            joblib.load(MODEL_DIR / "preprocessor.pkl"))


st.title("AML transaction screening")
st.write("Check a transaction with two models: a logistic regression and a deep neural network.")

needed = ["AML_best_model.pkl", "AML.keras", "preprocessor.pkl"]
if not all((MODEL_DIR / f).exists() for f in needed):
    st.error("Trained models not found in the `models/` folder.")
    st.write("Run `python train.py` once (it downloads the dataset from Kaggle), "
             "or run the notebook, which saves the same files.")
    st.stop()

ml, ann, prep = load_models()

a, b = st.columns(2)
amount = a.number_input("Amount", 0.0, 15_000_000.0, 5000.0, step=100.0)
payment_type = b.selectbox("Payment type", PAYMENT_TYPES)
sender_loc = a.selectbox("Sender bank location", COUNTRIES)
receiver_loc = b.selectbox("Receiver bank location", COUNTRIES)
pay_cur = a.selectbox("Payment currency", CURRENCIES)
rec_cur = b.selectbox("Received currency", CURRENCIES)
threshold = st.slider("Alert threshold", 0.05, 0.95, 0.5, 0.05)

row = pd.DataFrame([{
    "Amount": amount, "Payment_currency": pay_cur, "Received_currency": rec_cur,
    "Sender_bank_location": sender_loc, "Receiver_bank_location": receiver_loc,
    "Payment_type": payment_type,
}])
p_ml = float(ml.predict_proba(row)[0, 1])
p_ann = float(ann.predict(prep.transform(row), verbose=0).ravel()[0])

c1, c2 = st.columns(2)
for col, name, p in [(c1, "Logistic regression", p_ml), (c2, "Neural network", p_ann)]:
    col.metric(name, "SUSPICIOUS" if p >= threshold else "Legitimate", f"score {p:.2f}", delta_color="off")
    col.progress(min(p, 1.0))

st.caption("Scores are not calibrated probabilities, because the models were trained on rebalanced data. "
           "The dataset is synthetic, so this is a learning project and not a compliance tool.")
