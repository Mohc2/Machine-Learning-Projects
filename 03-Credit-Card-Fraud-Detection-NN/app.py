from pathlib import Path
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
import torch
import torch.nn as nn

FEATURE_COLUMNS = [
    "Time",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
    "V7",
    "V8",
    "V9",
    "V10",
    "V11",
    "V12",
    "V13",
    "V14",
    "V15",
    "V16",
    "V17",
    "V18",
    "V19",
    "V20",
    "V21",
    "V22",
    "V23",
    "V24",
    "V25",
    "V26",
    "V27",
    "V28",
    "Amount",
]


class FraudNN(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

checkpoint = torch.load(MODELS_DIR / "fraud_nn.pt", map_location=DEVICE)
INPUT_DIM = int(checkpoint.get("input_dim", len(FEATURE_COLUMNS)))
THRESHOLD = float(checkpoint.get("threshold", 0.71))

model = FraudNN(INPUT_DIM).to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

scaler = joblib.load(MODELS_DIR / "scaler.joblib")

app = Flask(__name__)


def run_prediction(payload: dict) -> dict:
    missing = [col for col in FEATURE_COLUMNS if col not in payload]
    if missing:
        raise ValueError(f"Missing features: {missing}")

    x_raw = np.array(
        [[float(payload[col]) for col in FEATURE_COLUMNS]], dtype=np.float32
    )
    x_scaled = scaler.transform(x_raw)
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        logit = model(x_tensor)
        prob = float(torch.sigmoid(logit).item())

    is_fraud = int(prob >= THRESHOLD)
    return {
        "fraud_probability": round(prob, 6),
        "threshold": THRESHOLD,
        "is_fraud": is_fraud,
        "prediction": "Fraud" if is_fraud == 1 else "Normal",
    }


@app.get("/")
def home():
    return render_template(
        "index.html",
        feature_columns=FEATURE_COLUMNS,
        threshold=THRESHOLD,
    )


@app.get("/health")
def health():
    return (
        jsonify(
            {
                "status": "ok",
                "device": str(DEVICE),
                "threshold": THRESHOLD,
            }
        ),
        200,
    )


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Body must be a valid JSON object"}), 400

    try:
        return jsonify(run_prediction(data)), 200
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
