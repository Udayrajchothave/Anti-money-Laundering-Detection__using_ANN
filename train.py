"""Rebuild the two saved models from the notebook (best settings already chosen there).

Usage:
    python train.py                       # uses SAML-D.csv if present, else downloads from Kaggle
    python train.py --data path/to.csv    # use a specific copy of the dataset
"""
import argparse
import os
from collections import Counter
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils import shuffle

CATEGORICAL = ["Payment_currency", "Received_currency", "Sender_bank_location",
               "Receiver_bank_location", "Payment_type"]
NUMERIC = ["Amount"]
TARGET = "Is_laundering"
KAGGLE_DATASET = "berkanoztas/synthetic-transaction-monitoring-dataset-aml"


def find_csv(path):
    if path:
        return path
    if os.path.exists("SAML-D.csv"):
        return "SAML-D.csv"
    import kagglehub
    return os.path.join(kagglehub.dataset_download(KAGGLE_DATASET), "SAML-D.csv")


def make_preprocessor():
    return ColumnTransformer([
        ("cat_transformer", Pipeline([("OHE", OneHotEncoder(dtype="int", handle_unknown="ignore"))]), CATEGORICAL),
        ("numerical_transformer", Pipeline([("Scaling", StandardScaler())]), NUMERIC),
    ])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    # Only the columns we need, so the 9.5-million-row file stays light on memory
    df = pd.read_csv(find_csv(args.data), usecols=NUMERIC + CATEGORICAL + [TARGET])
    df = df.sample(n=min(100_000, len(df)), random_state=23)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=23)
    print("Train:", Counter(y_train), "Test:", Counter(y_test))
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    # 1) Tuned Logistic Regression (best GridSearchCV result in the notebook)
    ml = Pipeline([
        ("Preprocessing", make_preprocessor()),
        ("SMOTE", SMOTE(random_state=23)),
        ("Model", LogisticRegression(C=0.01, solver="liblinear", max_iter=1000, random_state=23)),
    ])
    ml.fit(X_train, y_train)
    print("\nLogistic Regression")
    print(classification_report(y_test, ml.predict(X_test), target_names=["Legitimate", "Suspicious"], zero_division=0))
    print("ROC-AUC:", round(roc_auc_score(y_test, ml.predict_proba(X_test)[:, 1]), 4))
    joblib.dump(ml, out / "AML_best_model.pkl")

    # 2) Tuned ANN (best Optuna trial in the notebook)
    from tensorflow.keras.layers import Dense, Dropout, Input
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    prep = make_preprocessor()
    Xs, ys = Pipeline([("Preprocessing", prep), ("SMOTE", SMOTE(random_state=23))]).fit_resample(X_train, y_train)
    Xs, ys = shuffle(Xs, ys, random_state=23)
    ann = Sequential([Input(shape=(Xs.shape[1],))])
    for _ in range(3):
        ann.add(Dense(21, activation="sigmoid"))
        ann.add(Dropout(0.2059))
    ann.add(Dense(1, activation="sigmoid"))
    ann.compile(optimizer=Adam(learning_rate=0.0947), loss="binary_crossentropy", metrics=["accuracy"])
    ann.fit(Xs, ys, epochs=20, batch_size=128, validation_split=0.2, verbose=2)
    prob = ann.predict(prep.transform(X_test), verbose=0).ravel()
    print("\nANN ROC-AUC:", round(roc_auc_score(y_test, prob), 4))
    ann.save(out / "AML.keras")
    joblib.dump(prep, out / "preprocessor.pkl")
    print("\nSaved models to", out.resolve())


if __name__ == "__main__":
    main()
