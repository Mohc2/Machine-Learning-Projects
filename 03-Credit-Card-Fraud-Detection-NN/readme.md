# Credit Card Fraud Detection — PyTorch & Flask Web App

An end-to-end Deep Learning application that detects fraudulent credit card transactions in real time. Built with **PyTorch** for neural network modeling, **Scikit-Learn** for feature scaling, and **Flask** for serving both an interactive dark-mode web dashboard and a RESTful inference API.

---

## Key Features

- **Modular ML Pipeline:** Clean separation between model definition (`network.py`), training (`train.py`), threshold optimization (`evaluate.py`), and production inference (`app.py`).
- **Imbalanced Classification Handling:** Optimized decision threshold tuned specifically for Precision-Recall trade-offs rather than naive `0.50` cutoffs.
- **Interactive Web Inspector:** Dark-mode frontend (`HTML/CSS/JS`) with one-click preset loaders (**Sample Normal**, **Sample High-Risk**, **Reset Zeros**), dynamic status visuals, fraud probability score, and live JSON response viewer.
- **REST API Ready:** Dedicated `/health` and `/predict` endpoints for seamless integration with external services.

---

## Model Architecture & Performance

The classifier (`FraudNN`) is a Multi-Layer Perceptron (MLP) trained on standardized 30-dimensional transaction features (`Time`, `V1`–`V28`, `Amount`):

```text
Input (30) ─▶ Linear(30, 64) ─▶ ReLU ─▶ Linear(64, 32) ─▶ ReLU ─▶ Linear(32, 1) ─▶ Sigmoid

## Evaluation Metrics (Test Set)

| Metric | Score | Why It Matters |
| :--- | :---: | :--- |
| **PR-AUC** | **0.857** | Primary metric for heavily imbalanced fraud datasets |
| **Recall** | **84.7%** | Captures the vast majority of actual fraudulent transactions |
| **F1-Score** | **0.802** | Balances fraud detection sensitivity with false-alarm control |
 
## Project structure

03-Credit-Card-Fraud-Detection-NN/
├── app.py                  # Flask server (Web UI + /health & /predict API)
├── models/
│   ├── fraud_nn.pt         # Saved PyTorch weights, input_dim & optimal threshold
│   └── scaler.joblib       # Fitted StandardScaler artifact
├── train_model/
│   ├── network.py          # FraudNN architecture & inference helpers
│   ├── train.py            # Training loop, early stopping & artifact export
│   └── evaluate.py         # Validation threshold tuning & test metrics
├── templates/
│   └── index.html          # Dark-mode transaction inspector UI
├── static/
│   ├── normal.png          # Verified transaction visual indicator
│   └── fraud.png           # Fraud alert visual indicator
└── requirements.txt