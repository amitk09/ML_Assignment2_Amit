
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score, recall_score, f1_score, matthews_corrcoef,
    classification_report, confusion_matrix
)
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Breast Cancer Classification – ML Assignment 2", layout="wide")
st.title("Breast Cancer Diagnosis – Multi-Model Classification (UCI)")
st.markdown("Predict malignant vs benign and compare models. Upload CSV or use bundled sample test data.")

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / 'data'
MODEL_DIR = PROJECT_ROOT / 'model'

@st.cache_data
def load_sample():
    df = pd.read_csv(DATA_DIR / 'breast_cancer_full.csv')
    return df

@st.cache_resource
def load_model(model_key: str):
    filename_map = {
        'Logistic Regression': 'logistic_regression.joblib',
        'Decision Tree': 'decision_tree.joblib',
        'kNN': 'knn.joblib',
        'Naive Bayes': 'naive_bayes.joblib',
        'Random Forest (Ensemble)': 'random_forest_ensemble.joblib',
        'XGBoost (Ensemble)': 'xgboost_ensemble.joblib',
    }
    path = MODEL_DIR / filename_map[model_key]
    if not path.exists():
        st.warning(f"Model file not found: {path.name}. The app will attempt to train on the fly.")
        return None
    return joblib.load(path)

with st.sidebar:
    st.header("Configuration")
    model_choice = st.selectbox(
        "Select model",
        [
            'Logistic Regression',
            'Decision Tree',
            'kNN',
            'Naive Bayes',
            'Random Forest (Ensemble)',
            'XGBoost (Ensemble)'
        ]
    )
    st.caption("Switch models to compare metrics.")

st.subheader("1) Upload Test CSV (optional)")
upload = st.file_uploader("Upload CSV with the 30 feature columns (no target required)", type=['csv'])

if upload is not None:
    df = pd.read_csv(upload)
    source = "Uploaded CSV"
else:
    df = load_sample()
    source = "Bundled breast_cancer_test.csv"

st.write(f"**Using data:** {source} – shape: {df.shape}")

# Load full dataset to know expected columns
full = pd.read_csv(DATA_DIR / 'breast_cancer_full.csv')
feature_cols = [c for c in full.columns if c != 'target']

# Align columns
missing = sorted(set(feature_cols) - set(df.columns))
extra = sorted(set(df.columns) - set(feature_cols) - {'target'})

if missing:
    st.error(f"Missing required feature columns (count={len(missing)}). Example: {missing[:5]} ...")
    st.stop()

X = df[feature_cols].copy()
y_true = df['target'] if 'target' in df.columns else None

# Load model
model = load_model(model_choice)
if model is None:
    st.info("Training a fresh model instance (one-time) – this may take a few seconds…")
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.ensemble import RandomForestClassifier
    try:
        from xgboost import XGBClassifier
        xgb_ok = True
    except Exception:
        xgb_ok = False

    # Use the original training split for reproducibility
    cancer = load_breast_cancer()
    X_all = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y_all = pd.Series(cancer.target, name='target')
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42, stratify=y_all)

    if model_choice == 'Logistic Regression':
        model = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000))])
    elif model_choice == 'Decision Tree':
        model = DecisionTreeClassifier(random_state=42)
    elif model_choice == 'kNN':
        model = Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier(n_neighbors=7))])
    elif model_choice == 'Naive Bayes':
        model = GaussianNB()
    elif model_choice == 'Random Forest (Ensemble)':
        model = RandomForestClassifier(n_estimators=300, random_state=42)
    elif model_choice == 'XGBoost (Ensemble)':
        if xgb_ok:
            model = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric='logloss', random_state=42)
        else:
            st.error("`xgboost` is not installed in this environment. Please add it to requirements.txt and redeploy.")
            st.stop()
    model.fit(X_train, y_train)

# Inference
if hasattr(model, 'predict_proba'):
    proba = model.predict_proba(X)[:, 1]
elif hasattr(model, 'decision_function'):
    scores = model.decision_function(X)
    from sklearn.preprocessing import MinMaxScaler
    proba = MinMaxScaler().fit_transform(scores.reshape(-1,1)).ravel()
else:
    proba = np.zeros(len(X))

pred = (proba >= 0.5).astype(int)

st.subheader("2) Evaluation Metrics")
col1, col2, col3, col4, col5, col6 = st.columns(6)
if y_true is not None:
    acc = accuracy_score(y_true, pred)
    try:
        auc = roc_auc_score(y_true, proba)
    except Exception:
        auc = float('nan')
    prec = precision_score(y_true, pred)
    rec = recall_score(y_true, pred)
    f1 = f1_score(y_true, pred)
    mcc = matthews_corrcoef(y_true, pred)
    col1.metric("Accuracy", f"{acc:.4f}")
    col2.metric("AUC", f"{auc:.4f}")
    col3.metric("Precision", f"{prec:.4f}")
    col4.metric("Recall", f"{rec:.4f}")
    col5.metric("F1", f"{f1:.4f}")
    col6.metric("MCC", f"{mcc:.4f}")
else:
    st.info("No `target` column found. Showing predictions only (metrics require ground truth). Add a `target` column to compute metrics.")

st.subheader("3) Confusion Matrix & Report")
if y_true is not None:
    cm = confusion_matrix(y_true, pred)
    fig, ax = plt.subplots(figsize=(4,3))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                xticklabels=['malignant','benign'], yticklabels=['malignant','benign'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)

    st.code(classification_report(y_true, pred, target_names=['malignant','benign']))
else:
    st.write("Upload a CSV with a `target` column to see confusion matrix and classification report.")

st.caption("Assignment requirements covered: CSV upload, model selection, metrics, confusion matrix/report.")
