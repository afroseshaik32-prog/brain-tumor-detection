"""CNN architecture for brain tumor classification.

The network is a classic sequential CNN built from the requested block types:

  [Input 224x224x3]
  -> Conv2D(32, 3x3) + ReLU       -- learns edges and simple textures
  -> MaxPooling2D(2x2)            -- halves the spatial size
  -> Conv2D(64, 3x3) + ReLU       -- learns shapes and structures
  -> MaxPooling2D(2x2)
  -> Conv2D(128, 3x3) + ReLU      -- learns larger tumor-like regions
  -> MaxPooling2D(2x2)
  -> Conv2D(256, 3x3) + ReLU      -- learns high-level patterns
  -> MaxPooling2D(2x2)
  -> Flatten                      -- 2D feature maps -> 1D vector
  -> Dense(256) + ReLU, Dropout   -- classification head
  -> Dense(128) + ReLU, Dropout
  -> Dense(NUM_CLASSES, softmax)  -- class probabilities

Only standard TensorFlow/Keras layers are used; no pretrained weights are
involved, so all reported metrics come purely from training this model on
the real dataset.
"""

from typing import List

import tensorflow as tf
from tensorflow.keras import layers, models, optimizers

import config


def build_model(num_classes: int = config.NUM_CLASSES) -> tf.keras.Model:
    """Create the CNN described in the module docstring."""
    model = models.Sequential(
        [
            layers.Input(shape=(config.IMG_SIZE, config.IMG_SIZE,
                                config.IMG_CHANNELS)),
            # --- Block 1 ---
            layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            # --- Block 2 ---
            layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            # --- Block 3 ---
            layers.Conv2D(128, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            # --- Block 4 ---
            layers.Conv2D(256, (3, 3), padding="same", activation="relu"),
            layers.MaxPooling2D((2, 2)),
            # --- Classification head ---
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            layers.Dense(128, activation="relu"),
            layers.Dropout(0.3),
            layers.Dense(num_classes, activation="softmax"),
        ],
        name="brain_tumor_cnn",
    )
    model.compile(
        optimizer=optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def class_distribution_summary(counts: dict, class_names: List[str]) -> str:
    lines = []
    for split, total in counts.items():
        lines.append(f"  {split}: {total} images")
    return "\n".join(lines)
