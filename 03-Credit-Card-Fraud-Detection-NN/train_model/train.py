from pathlib import Path
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from train_model.network import FraudNN, evaluate_loader

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"
MODELS_DIR = BASE_DIR / "models"


def run_training():
    MODELS_DIR.mkdir(exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["Class"])
    y = df["Class"].values

    # Split stratifié Train / Val / Test
    X_tv, X_test, y_tv, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tv, y_tv, test_size=0.15, random_state=42, stratify=y_tv
    )

    # Fit du scaler sur Train uniquement pour éviter tout data leakage
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)

    train_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_train_s, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
        ),
        batch_size=256,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.tensor(X_val_s, dtype=torch.float32),
            torch.tensor(y_val, dtype=torch.float32).unsqueeze(1),
        ),
        batch_size=1024,
        shuffle=False,
    )

    model = FraudNN(X_train_s.shape[1]).to(device)
    pos_weight = torch.tensor([10.0], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_pr_auc, best_state = -1.0, None
    patience, no_improve = 3, 0

    for epoch in range(1, 16):
        model.train()
        train_loss = 0.0
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * X_b.size(0)

        train_loss /= len(train_loader.dataset)
        val_m, _, _, _ = evaluate_loader(model, val_loader, criterion, device)
        cur_pr = val_m["pr_auc"]

        # Sauvegarde des meilleurs poids selon Val PR-AUC
        if cur_pr > best_pr_auc:
            best_pr_auc = cur_pr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            tag = " <-- BEST"
        else:
            no_improve += 1
            tag = ""

        print(
            f"Epoch {epoch:02d}/15 | Train Loss: {train_loss:.5f} | Val PR-AUC:"
            f" {cur_pr:.3f}{tag}"
        )
        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch}.")
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    # Sauvegarde du modèle et du scaler (seuil calibré à 0.71)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": X_train_s.shape[1],
            "threshold": 0.71,
        },
        MODELS_DIR / "fraud_nn.pt",
    )
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    print("Saved fraud_nn.pt and scaler.joblib in", MODELS_DIR)


if __name__ == "__main__":
    run_training()
