# 📞 Telco Customer Churn Prediction

End-to-end **Classification** project predicting whether a telecom customer will churn (`Churn = Yes` / `No`) using **scikit-learn (`ColumnTransformer` + `Pipeline`)**, **FastAPI**, and a custom web interface.

## 📊 Dataset & EDA Summary

- **Dataset size:** `7,043` customer records across `21` features (`customerID` dropped prior to modeling; `Churn` mapped to binary target `Yes = 1`, `No = 0`).
- **Missing values:** `TotalCharges` converted to numeric (`errors="coerce"`), exposing `11` missing values handled cleanly inside the preprocessing pipeline.
- **Class imbalance:** `No` represents `5,174` customers (`73.46%`) vs. `Yes` for `1,869` customers (`26.54%`). Evaluation therefore prioritizes **Recall**, **F1-Score**, and **ROC-AUC** on the churn class over accuracy alone.
- **Key findings:**
  - `Month-to-month` contracts have the highest churn rate (`~42.71%`), compared to `One year` (`~11.27%`) and `Two year` (`~2.83%`).
  - Shorter tenure and higher monthly charges are associated with higher churn risk.

### Visuals

![Customer Churn Distribution](./images/churn_distribution.png)
![Churn by Contract Type and Internet Service](./images/churn_by_categories.png)
![Numeric Distributions vs Churn](./images/numeric_distributions.png)
![Confusion Matrix - Logistic Regression](./images/confusion_matrix.png)

## 🛠️ Pipeline & MLOps Architecture

- **Numeric pipeline:** `SimpleImputer(strategy="median")` followed by `StandardScaler()`.
- **Categorical pipeline:** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="ignore")`.
- **Training & serialization:** Reproducible training script in `train.py` with stratified train/test split (`stratify=y`) and `class_weight="balanced"`, saving the full `Pipeline` to `models/churn_model.joblib`.
- **Serving:** `FastAPI` backend (`app.py`) exposing `/predict` and serving the web UI (`static/index.html`) locally (`localhost`).

## 🤖 Model Evaluation Results

| Model | Accuracy | Precision (Churn) | Recall (Churn) | F1-Score (Churn) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.7381 | 0.5043 | 0.7834 | 0.6136 | 0.8413 |
| KNN | 0.7651 | 0.5556 | 0.5749 | 0.5650 | 0.8052 |
| SVM | 0.7438 | 0.5115 | 0.7727 | 0.6155 | 0.8211 |

## 📁 Project Structure

02-Telco-Customer-Churn-Prediction/
├── data/
│   └── telco_churn.csv
├── images/
│   ├── churn_distribution.png
│   ├── churn_by_categories.png
│   ├── numeric_distributions.png
│   └── confusion_matrix.png
├── models/
│   └── churn_model.joblib
├── static/
│   └── index.html
├── app.py
├── train.py
├── eda.ipynb
├── model.ipynb
├── requirements.txt
└── Readme.md

## 🚀 Local Usage & Next Steps

Run locally from `02-Telco-Customer-Churn-Prediction`:

```bash
python train.py
python -m uvicorn app:app --reload