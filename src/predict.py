"""Classify a single SMS message after training the model."""
from __future__ import annotations

import argparse
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()
parser.add_argument("message", help="SMS message to classify")
args = parser.parse_args()

model = joblib.load(ROOT / "models" / "sms_spam_model.joblib")
prediction = int(model.predict([args.message])[0])
print("spam" if prediction else "ham")
