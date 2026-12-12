"""Evaluate the trained CNN on the held-out test set.

Run after training:
    python evaluate.py

Produces (all numbers come from real predictions on the test split):
    outputs/metrics.json           -- accuracy, precision, recall, F1
    outputs/confusion_matrix.png   -- confusion matrix figure
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

import config
import data_utils
from model import build_model


def main() -> None:
    if not os.path.isfile(config.MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {config.MODEL_PATH}. "
            "Run `python train.py` first."
        )

    class_names = data_utils.load_class_names()
    df = data_utils.build_dataframe(data_utils.load_labels_dataframe())
    _, _, test_ds, counts = data_utils.make_datasets(df, class_names)

    model = build_model(num_classes=len(class_names))
    model.load_weights(config.MODEL_PATH)

    y_true = np.concatenate([y.numpy() for _, y in test_ds])
    y_prob = model.predict(test_ds)
    y_pred = np.argmax(y_prob, axis=1)

    metrics = {
        "n_test_images": counts["test"],
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }

    print("\n=== Real evaluation on held-out test set ===")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}" if isinstance(value, float) else
              f"{key}: {value}")

    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    with open(config.METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(config.CONFUSION_MATRIX_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved metrics to {config.METRICS_PATH}")
    print(f"Saved confusion matrix to {config.CONFUSION_MATRIX_PATH}")


if __name__ == "__main__":
    main()
