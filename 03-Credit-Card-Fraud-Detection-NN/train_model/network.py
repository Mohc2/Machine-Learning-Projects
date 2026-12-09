import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn


class FraudNN(nn.Module):
    """Réseau de neurones pour la classification binaire de fraude."""

    def __init__(self, in_features: int):
        super().__init__()
        # Couches cachées avec ReLU et sortie brute (logit)
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def evaluate_loader(model, loader, criterion, device, threshold: float = 0.5):
    """Évalue le modèle sur un DataLoader et retourne métriques et prédictions."""
    model.eval()
    total_loss = 0.0
    probs_list, targets_list = [], []

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            logits = model(X_batch)
            total_loss += criterion(logits, y_batch).item() * X_batch.size(0)
            probs_list.append(torch.sigmoid(logits).cpu().numpy())
            targets_list.append(y_batch.cpu().numpy())

    y_prob = np.vstack(probs_list).ravel()
    y_true = np.vstack(targets_list).ravel().astype(int)
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "loss": total_loss / len(loader.dataset),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }
    return metrics, y_true, y_prob, y_pred
