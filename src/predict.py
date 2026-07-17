"""CLI inference with confidence scores.

  python src/predict.py "ang ganda ng product pero late dumating" "great value!"

Applies the same normalizer used at training time and temperature-scaled
softmax confidences (temperature.json, fitted on the validation set).
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from normalize import normalize

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["negative", "neutral", "positive"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("texts", nargs="+")
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "final"))
    args = ap.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).eval()
    temp_file = Path(args.model_dir) / "temperature.json"
    temp = json.loads(temp_file.read_text())["temperature"] if temp_file.exists() else 1.0

    normed = [normalize(t) for t in args.texts]
    with torch.no_grad():
        enc = tokenizer(normed, truncation=True, max_length=128, padding=True,
                        return_tensors="pt")
        probs = torch.softmax(model(**enc).logits / temp, dim=1)

    for text, p in zip(args.texts, probs):
        conf, pred = p.max(dim=0)
        dist = ", ".join(f"{l} {v:.3f}" for l, v in zip(LABELS, p.tolist()))
        print(f"{LABELS[pred]:<9} conf={conf:.3f}  [{dist}]  <- {text}")


if __name__ == "__main__":
    main()
