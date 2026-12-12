
"""Image loading, preprocessing and dataset utilities."""

import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

import config


# Supported image formats
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")


def load_image_for_prediction(path: str) -> np.ndarray:
    """Preprocess one MRI image for prediction."""
    img_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(
        img_bytes,
        channels=config.IMG_CHANNELS,
        expand_animations=False
    )
    image = tf.image.resize(
        image, [config.IMG_SIZE, config.IMG_SIZE]
    )
    image = tf.cast(image, tf.float32) / 255.0
    return image.numpy()


def preprocess_array(array: np.ndarray) -> np.ndarray:
    """Preprocess an already-decoded image."""
    image = tf.convert_to_tensor(array)
    image = tf.image.resize(
        image, [config.IMG_SIZE, config.IMG_SIZE]
    )
    image = tf.cast(image, tf.float32) / 255.0
    return image.numpy()


def load_labels_dataframe() -> pd.DataFrame:
    """Read MRI images and their labels from category folders."""

    records = []

    for split in ["training", "testing"]:

        split_dir = os.path.join(config.DATASET_DIR, split)

        if not os.path.isdir(split_dir):
            raise FileNotFoundError(
                f"Dataset folder not found: {split_dir}"
            )

        for class_name in sorted(os.listdir(split_dir)):

            class_dir = os.path.join(split_dir, class_name)

            if not os.path.isdir(class_dir):
                continue

            for filename in os.listdir(class_dir):

                if filename.lower().endswith(IMAGE_EXTENSIONS):

                    filepath = os.path.join(class_dir, filename)

                    records.append({
                        "filename": filename,
                        "label": class_name,
                        "filepath": filepath,
                        "split": split
                    })

    if not records:
        raise ValueError(
            "No MRI images found. Check your dataset folders."
        )

    df = pd.DataFrame(records)

    print(f"Total MRI images found: {len(df)}")
    print("\nImages per class:")
    print(df.groupby(["split", "label"]).size())

    return df


def build_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate image paths."""
    df = df.copy()

    df = df[
        df["filepath"].apply(os.path.isfile)
    ].reset_index(drop=True)

    if df.empty:
        raise ValueError("No valid MRI image files found.")

    return df


def get_class_names(df: pd.DataFrame) -> List[str]:
    """Get sorted class names."""
    return sorted(df["label"].unique().tolist())


def save_class_names(class_names: List[str]) -> None:
    os.makedirs(config.MODELS_DIR, exist_ok=True)

    with open(config.CLASS_NAMES_PATH, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)


def load_class_names() -> List[str]:
    if not os.path.isfile(config.CLASS_NAMES_PATH):
        raise FileNotFoundError(
            "Class names not found. Train the model first."
        )

    with open(config.CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def make_datasets(
    df: pd.DataFrame,
    class_names: List[str],
) -> Tuple[tf.data.Dataset, tf.data.Dataset,
           tf.data.Dataset, Dict[str, int]]:

    from sklearn.model_selection import train_test_split

    label_to_index = {
        name: i for i, name in enumerate(class_names)
    }

    # Use the original training and testing folders separately.
    original_train = df[df["split"] == "training"].copy()
    test_df = df[df["split"] == "testing"].copy()

    if original_train.empty or test_df.empty:
        raise ValueError(
            "Training or testing images are missing."
        )

    # Divide training images into training and validation sets.
    train_df, val_df = train_test_split(
        original_train,
        test_size=config.VALIDATION_SPLIT,
        stratify=original_train["label"],
        random_state=config.RANDOM_SEED
    )

    def dataset_from(
        data: pd.DataFrame,
        shuffle: bool
    ) -> tf.data.Dataset:

        labels = data["label"].map(
            label_to_index
        ).to_numpy()

        ds = tf.data.Dataset.from_tensor_slices(
            (data["filepath"].tolist(), labels)
        )

        if shuffle:
            ds = ds.shuffle(
                buffer_size=len(data),
                seed=config.RANDOM_SEED
            )

        def load_and_preprocess(path, label):

            image = tf.io.decode_image(
                tf.io.read_file(path),
                channels=config.IMG_CHANNELS,
                expand_animations=False
            )

            image = tf.ensure_shape(
                image,
                (None, None, config.IMG_CHANNELS)
            )

            image = tf.image.resize(
                image,
                [config.IMG_SIZE, config.IMG_SIZE]
            )

            image = tf.cast(image, tf.float32) / 255.0

            return image, label

        ds = ds.map(
            load_and_preprocess,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        return ds.batch(
            config.BATCH_SIZE
        ).prefetch(tf.data.AUTOTUNE)

    train_ds = dataset_from(train_df, shuffle=True)
    val_ds = dataset_from(val_df, shuffle=False)
    test_ds = dataset_from(test_df, shuffle=False)

    counts = {
        "train": len(train_df),
        "validation": len(val_df),
        "test": len(test_df)
    }

    return train_ds, val_ds, test_ds, counts
