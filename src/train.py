"""Train and evaluate an SMS spam classifier."""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]


def clean_text(value: str) -> str:
    text = value.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s£$€]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    data = pd.read_csv(ROOT / "data" / "spam.csv", encoding="iso-8859-1")
    data = data[["v1", "v2"]].rename(columns={"v1": "label", "v2": "text"})
    data["target"] = data["label"].map({"ham": 0, "spam": 1})
    data["clean_text"] = data["text"].astype(str).map(clean_text)

    x_train, x_test, y_train, y_test = train_test_split(
        data["clean_text"], data["target"], test_size=0.20,
        random_state=42, stratify=data["target"]
    )
    model = Pipeline([
        ("vectorizer", CountVectorizer(ngram_range=(1, 2))),
        ("classifier", SVC()),
    ])
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    matrix = confusion_matrix(y_test, predictions)
    report = classification_report(y_test, predictions, output_dict=True)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "spam_precision": float(report["1"]["precision"]),
        "spam_recall": float(report["1"]["recall"]),
        "spam_f1": float(report["1"]["f1-score"]),
        "confusion_matrix": matrix.tolist(),
    }

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    joblib.dump(model, ROOT / "models" / "sms_spam_model.joblib")

    plt.figure(figsize=(5, 4))
    plt.imshow(matrix)
    plt.xticks([0, 1], ["Ham", "Spam"])
    plt.yticks([0, 1], ["Ham", "Spam"])
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion matrix")
    for row in range(2):
        for col in range(2):
            plt.text(col, row, str(matrix[row, col]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(ROOT / "results" / "confusion_matrix.png", dpi=160)
    plt.close()
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
