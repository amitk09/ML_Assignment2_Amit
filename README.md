
# Breast Cancer Diagnosis – Multi-Model Classification (UCI)

> **Course:** M.Tech (AIML/DSE) – Machine Learning Assignment 2  
> **Student:** *Amit Kumar*  
> **Dataset:** UCI Breast Cancer Wisconsin (Diagnostic) – 569 instances, 30 features, binary labels (`malignant`, `benign`)

## 1) Problem Statement
Build and compare multiple classification models to predict whether a tumor is **malignant** or **benign** using diagnostic features computed from digitized images of fine-needle aspirates of breast masses. Develop an interactive **Streamlit** app to demonstrate model performance and deploy it on **Streamlit Community Cloud**.

## 2) Dataset Description (UCI)
- **Source:** UCI Machine Learning Repository – *Breast Cancer Wisconsin (Diagnostic)* (original dataset by W. H. Wolberg et al.).  
- **Instances:** 569  
- **Features:** 30 real-valued features per instance (e.g., radius_mean, texture_mean, perimeter_worst, etc.) computed from cell nuclei images.  
- **Target:** Binary – `0 = malignant`, `1 = benign` (scikit-learn encoding).  
- **License:** Publicly available for research/educational use.  
- **Files in this repo:** `data/breast_cancer_full.csv` contains the full dataset (features + target).

> **Note:** In the app you can also upload a CSV containing the same 30 feature columns to evaluate on your own test set.

## 3) Models Used & Evaluation Metrics
We trained the **same dataset split** across the following 6 models and reported metrics on the **held-out test set (20%)**.

### Comparison Table

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| kNN | 0.9737 | 0.9884 | 0.9600 | 1.0000 | 0.9796 | 0.9442 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest (Ensemble) | 0.9474 | 0.9937 | 0.9583 | 0.9583 | 0.9583 | 0.8869 |
| XGBoost (Ensemble) | 0.9561 | 0.9947 | 0.9467 | 0.9861 | 0.9660 | 0.9058 |


### Observations on Model Performance
| ML Model Name | Observation about model performance |
|---|---|
| Logistic Regression | Top F1 on this split; strong balance of precision & recall. AUC ~1.0 indicates excellent separability. |
| Decision Tree | High interpretability; prone to overfitting without pruning. Lowest F1 on this split; could benefit from tuning and/or class-weighting. |
| kNN | AUC ~1.0 indicates excellent separability. Sensitive to feature scaling; used StandardScaler in a Pipeline. |
| Naive Bayes | AUC ~1.0 indicates excellent separability. Fast baseline; assumes feature independence; competitive on this dataset. |
| Random Forest (Ensemble) | AUC ~1.0 indicates excellent separability. Ensemble reduces variance; robust performance with minimal tuning. |
| XGBoost (Ensemble) | AUC ~1.0 indicates excellent separability. Gradient-boosted trees often excel with tabular data; tuned shallow depth to avoid overfitting. |


## 4) Project Structure
```
ML_Assignment_2_Project/
├─ app.py
├─ requirements.txt
├─ README.md
├─ metrics.csv
├─ data/
│  ├─ breast_cancer_full.csv
│  └─ sample_test.csv
├─ model/
│  ├─ logistic_regression.joblib
│  ├─ decision_tree.joblib
│  ├─ knn.joblib
│  ├─ naive_bayes.joblib
│  ├─ random_forest_ensemble.joblib
│  └─ xgboost_ensemble.joblib  (if xgboost available)
└─ reports/
   ├─ <per-model>_report.txt
   └─ <per-model>_confusion_matrix.csv
```

## 5) How to Run Locally (BITS Virtual Lab recommended)
```bash
# 1) Create and activate a fresh Python 3.10+ environment
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Launch Streamlit app (uses pre-trained models or trains on the fly when needed)
streamlit run app.py
```

## 6) Streamlit App – Features Checklist
- **CSV Upload (test data)** – limited to test set on free tier.
- **Model Selection Dropdown** – choose among all 6 models.
- **Evaluation Metrics** – Accuracy, AUC, Precision, Recall, F1, MCC.
- **Confusion Matrix & Classification Report** – rendered in the UI.

## 7) Deploy on Streamlit Community Cloud
1. Push this repo to GitHub (public).
2. Go to https://streamlit.io/cloud → **New app**.
3. Select your GitHub repo, branch = `main`, and **app.py** as the entrypoint.
4. Click **Deploy**. First build may take a few minutes.

> **Post-deploy:** Copy your **Live App URL** and paste it into the submission PDF (template provided below). Also paste your **GitHub Repo URL**.

## 8) Notes on Reproducibility
- A fixed `random_state=42` is used where applicable.
- Standardization is applied within pipelines for models sensitive to scale (LogReg, kNN).
- For XGBoost, ensure `xgboost` installs successfully on Streamlit Cloud. If not, bump the Python version to 3.10+ in the Cloud settings and rebuild.

## 9) Acknowledgments
- UCI Machine Learning Repository – Breast Cancer Wisconsin (Diagnostic) dataset.
- scikit-learn implementation & dataset loader (`sklearn.datasets.load_breast_cancer`).

