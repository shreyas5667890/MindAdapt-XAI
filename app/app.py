from pathlib import Path
import torch
import torch.nn as nn
from flask import Flask, jsonify, render_template, request
from transformers import AutoModel, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "multitask" / "roberta" / "final"
STATE_FILE = MODEL_PATH / "multitask_training_state.pt"

MAX_LENGTH = 512
DSM5_THRESHOLD = 0.50

DETECTION_LABELS = ["Non-depressed", "Depressed"]
SEVERITY_LABELS = ["minimum", "mild", "moderate", "severe"]
DSM5_LABELS = [
    "DEPRESSED_MOOD", "ANHEDONIA", "APPETITE_CHANGE",
    "SLEEP_ISSUES", "PSYCHOMOTOR", "FATIGUE",
    "WORTHLESSNESS", "COGNITIVE_ISSUES", "SUICIDAL_THOUGHTS",
]


class MultiTaskModel(nn.Module):
    def __init__(self, encoder, hidden_size):
        super().__init__()
        self.encoder = encoder
        self.depression_head = nn.Linear(hidden_size, 2)
        self.severity_head = nn.Linear(hidden_size, 4)
        self.dsm5_head = nn.Linear(hidden_size, 9)

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)

        return {
            "depression": self.depression_head(pooled),
            "severity": self.severity_head(pooled),
            "dsm5": self.dsm5_head(pooled),
        }


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model directory not found: {MODEL_PATH}")

if not STATE_FILE.exists():
    raise FileNotFoundError(
        f"Expected training state not found: {STATE_FILE}\n"
        "Check the filename inside models/multitask/roberta/final."
    )

print("=" * 70)
print("MindAdapt-XAI Flask Application")
print("=" * 70)
print(f"Model path: {MODEL_PATH}")
print(f"Device: {DEVICE}")

tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH))
encoder = AutoModel.from_pretrained(str(MODEL_PATH))

checkpoint = torch.load(STATE_FILE, map_location="cpu")

model = MultiTaskModel(
    encoder=encoder,
    hidden_size=encoder.config.hidden_size,
)

model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.to(DEVICE)
model.eval()

print("✓ Shared RoBERTa multi-task model loaded")


app = Flask(__name__)


def predict_text(text):
    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    input_ids = encoded["input_ids"].to(DEVICE)
    attention_mask = encoded["attention_mask"].to(DEVICE)

    with torch.no_grad():
        outputs = model(input_ids, attention_mask)

    detection_probs = torch.softmax(outputs["depression"], dim=-1)[0]
    detection_id = int(detection_probs.argmax().item())

    severity_probs = torch.softmax(outputs["severity"], dim=-1)[0]
    severity_id = int(severity_probs.argmax().item())

    dsm5_probs = torch.sigmoid(outputs["dsm5"])[0]

    return {
        "detection": {
            "label": DETECTION_LABELS[detection_id],
            "confidence": round(float(detection_probs[detection_id]), 4),
            "probabilities": {
                label: round(float(probability), 4)
                for label, probability in zip(
                    DETECTION_LABELS,
                    detection_probs.tolist(),
                )
            },
        },
        "severity": {
            "label": SEVERITY_LABELS[severity_id],
            "confidence": round(float(severity_probs[severity_id]), 4),
            "probabilities": {
                label: round(float(probability), 4)
                for label, probability in zip(
                    SEVERITY_LABELS,
                    severity_probs.tolist(),
                )
            },
        },
        "dsm5": [
            {
                "label": label,
                "probability": round(float(probability), 4),
                "present": bool(probability >= DSM5_THRESHOLD),
            }
            for label, probability in zip(
                DSM5_LABELS,
                dsm5_probs.tolist(),
            )
        ],
        "device": str(DEVICE),
    }


@app.route("/")
def index():
    return render_template(
        "index.html",
        model_name="RoBERTa",
        model_type="Shared Multi-Task",
    )


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()

    if not text:
        return jsonify({"error": "Please enter some text."}), 400

    if len(text) > 20000:
        return jsonify(
            {"error": "Text is too long. Please enter a shorter text."}
        ), 400

    try:
        return jsonify(predict_text(text))
    except Exception as exc:
        return jsonify({"error": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
