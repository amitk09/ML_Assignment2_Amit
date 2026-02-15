"""
Train and save all 6 models for the Breast Cancer (Diagnostic) dataset.
Run this once on BITS Virtual Lab to regenerate joblib files under model/.
"""

import pandas as pd
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
import joblib

try:
    from xgboost import XGBClassifier
    xgb_ok = True
except Exception:
    xgb_ok = False

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'model'
MODEL_DIR.mkdir(exist_ok=True)

cancer = load_breast_cancer()
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = pd.Series(cancer.target, name='target')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    'logistic_regression.joblib': Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=1000))]),
    'decision_tree.joblib': DecisionTreeClassifier(random_state=42),
    'knn.joblib': Pipeline([('scaler', StandardScaler()), ('clf', KNeighborsClassifier(n_neighbors=7))]),
    'naive_bayes.joblib': GaussianNB(),
    'random_forest_ensemble.joblib': RandomForestClassifier(n_estimators=300, random_state=42),
}
if xgb_ok:
    models['xgboost_ensemble.joblib'] = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9, eval_metric='logloss', random_state=42)

for fname, model in models.items():
    print(f"Training {fname}…")
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_DIR / fname)
    print(f"Saved -> {MODEL_DIR / fname}")

print("All models trained and saved.")
