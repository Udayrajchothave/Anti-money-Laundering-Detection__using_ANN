# Intelligent anti-money-laundering detection system

A machine learning project that screens bank transactions as legitimate or suspicious, with a Streamlit app that scores a transaction using two models side by side: a logistic regression and a deep neural network.

<!-- To show the app itself, run it, take a screenshot, save it as docs/app-screenshot.png and uncomment the next line:
![The app](docs/app-screenshot.png)
-->

## The problem

Rule-based AML systems raise many false alerts and miss unusual patterns. This project asks whether a model trained on past transactions can do better.

The data is the synthetic [SAML-D](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml) dataset: 9.5 million transactions, of which only about 0.1% are laundering. That imbalance shapes everything below.

![Class imbalance](docs/class_imbalance.png)

## Approach

1. Keep six transaction features: amount, payment and received currency, sender and receiver bank country, and payment type.
2. Sample 100,000 transactions and make a stratified 80/20 train/test split.
3. Scale the amount, one-hot encode the categories, and balance the training data with SMOTE inside the pipeline, so the test set stays real.
4. Compare five machine learning models, then tune the best one with GridSearchCV.
5. Train a baseline neural network and tune a second one with Optuna.
6. Judge every model on recall, precision, F1, ROC-AUC and PR-AUC, because accuracy is misleading when 99.9% of transactions are legitimate.

## Results

| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| **Tuned logistic regression** | **0.52** | **0.005** | **0.010** | **0.762** |
| Logistic regression | 0.30 | 0.004 | 0.008 | 0.697 |
| Gradient boosting | 0.13 | 0.001 | 0.003 | 0.667 |
| Tuned neural network | 0.17 | 0.002 | 0.004 | 0.612 |
| Decision tree | 0.35 | 0.002 | 0.004 | 0.577 |
| Baseline neural network | 0.26 | 0.002 | 0.005 | 0.572 |
| Random forest | 0.35 | 0.002 | 0.004 | 0.538 |
| KNN | 0.26 | 0.002 | 0.004 | 0.519 |

![Model comparison](docs/model_comparison.png)

The tuned logistic regression is the best model on every headline metric, and the deep neural network did not beat it.

### Confusion matrices

![Logistic regression](docs/confusion_matrix_logreg.png)
![Neural network](docs/confusion_matrix_dnn.png)

### What drives the logistic regression

![Top features](docs/top_features.png)

## What these results mean

These models find some signal but are far from usable alerting.

- **Precision is about 0.5%.** The best model catches about half of the suspicious transactions but raises roughly 200 false alerts for every real one.
- **The test set is tiny.** It holds 20,000 transactions of which only 23 are suspicious, so a single transaction moves recall by more than 4 points. Treat the ranking of models as indicative.
- **The features are thin.** Amount, currency, country and payment type say little about laundering. Laundering shows up in behaviour over time, such as many small deposits from one account, and the account columns were dropped.

Ideas that would likely help: features built per account (transaction counts, totals, number of distinct counterparties), training on more than 100,000 rows, and tuning on PR-AUC.

## Run the app

    pip install -r requirements.txt
    python train.py          # one-time: rebuilds the models in models/
    streamlit run app.py

`train.py` uses the best settings found in the notebook, and downloads the dataset from Kaggle if `SAML-D.csv` is not in the folder (a Kaggle account may be needed). Running the notebook instead saves the same three files into `models/`.

To open the notebook, run `pip install -r requirements-notebook.txt`.

## Project structure

    app.py                                              Streamlit interface
    train.py                                            Rebuilds the saved models
    Intelligent_Anti_Money_Laundering_Detection_System.ipynb   Full analysis
    models/                                             Saved models (created by train.py)
    docs/                                               Charts used in this README

## Deploy

On Streamlit Community Cloud, commit the files in `models/` and choose `app.py` as the main file. The saved models only load with the same scikit-learn version that created them, so pin your local versions in `requirements.txt` (check with `pip freeze`).

## Limitations

The data is synthetic, the alert scores are not calibrated probabilities (the models were trained on rebalanced data), and this is a learning project, not a compliance tool.
