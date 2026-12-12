"""Train the CNN on the real brain MRI dataset.

Run:
    1. python download_data.py   (once)
    2. python train.py

Saves:
    models/brain_tumor_cnn.keras   -- trained model
    models/class_names.json        -- class index mapping
    outputs/training_history.json  -- per-epoch metrics (real values)
"""

import json
import os

import tensorflow as tf

import config
import data_utils
from model import build_model


def main() -> None:
    df = data_utils.build_dataframe(data_utils.load_labels_dataframe())
    class_names = data_utils.get_class_names(df)
    if len(class_names) != config.NUM_CLASSES:
        raise ValueError(
            f"Expected {config.NUM_CLASSES} classes, found: {class_names}"
        )
    data_utils.save_class_names(class_names)

    train_ds, val_ds, test_ds, counts = data_utils.make_datasets(
        df, class_names
    )

    print(f"Class mapping: {dict(enumerate(class_names))}")
    print(
        f"Split sizes -> train: {counts['train']}, "
        f"validation: {counts['validation']}, test: {counts['test']}"
    )

    model = build_model(num_classes=len(class_names))
    model.summary()

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)

    callbacks = [
        # NOTE: these callbacks read real validation metrics, they do not
        # alter or fabricate any reported numbers.
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=6, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=config.MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS,
        callbacks=callbacks,
    )

    test_loss, test_acc = model.evaluate(test_ds)
    print(f"\nReal test accuracy: {test_acc:.4f} (loss {test_loss:.4f})")

    with open(config.TRAINING_HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "class_names": class_names,
                "split_counts": counts,
                "test_loss": float(test_loss),
                "test_accuracy": float(test_acc),
                "history": {
                    key: [float(v) for v in values]
                    for key, values in history.history.items()
                },
            },
            f,
            indent=2,
        )

    print(f"Model saved to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
