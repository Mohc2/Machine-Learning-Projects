from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from train_model.network import FraudNN, evaluate_loader

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
MODELS_DIR = BASE_DIR / "models"


def run_evaluation():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Class"])
    y = df["Class"].values

    # Même découpage qu'à l'entraînement
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    _, X_val, _, y_val = train_test_split(
        X_tv, y_tv, test_size=0.15, random_state=42, stratify=y_tv
    )

    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(scaler.transform(X_val), dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32).unsqueeze(1),
        ),
        batch_size=1024,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(
            torch.tensor(scaler.transform(X_test), dtype=torch.float32),
            torch.tensor(y_test, dtype=torch.float32).unsqueeze(1),
        ),
        batch_size=1024,
        shuffle=False,
    )

    ckpt = torch.load(MODELS_DIR / "fraud_nn.pt", map_location=device)
    model = FraudNN(ckpt["input_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    criterion = nn.BCEWithLogitsLoss()

    # Recherche du meilleur seuil sur Validation
    _, y_val_true, y_val_prob, _ = evaluate_loader(model, val_loader, criterion, device)
    best_th, best_f1 = 0.5, -1.0
    for th in np.linspace(0.1, 0.9, 81):
        score = f1_score(y_val_true, (y_val_prob >= th).astype(int), zero_division=0)
        if score > best_f1:
            best_f1, best_th = score, float(th)

    # Évaluation finale sur Test avec le seuil optimal
    test_m, y_test_true, _, y_test_pred = evaluate_loader(
        model, test_loader, criterion, device, threshold=best_th
    )
    print(
        f"Best Val Threshold: {best_th:.2f} | Val F1: {best_f1:.3f} | Test F1:"
        f" {test_m['f1']:.3f}"
    )
    print(
        f"Precision: {test_m['precision']:.3f} | Recall: {test_m['recall']:.3f} |"
        f" PR-AUC: {test_m['pr_auc']:.3f} | ROC-AUC:"
        f" {test_m['roc_auc']:.3f}\n"
    )
    print(classification_report(y_test_true, y_test_pred, digits=3))


if __name__ == "__main__":
    run_evaluation()
