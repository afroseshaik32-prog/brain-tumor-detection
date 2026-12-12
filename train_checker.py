import random, tarfile
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers
from PIL import Image

root = Path(__file__).parent
out = root / "checker_data"
not_mri, mri = out / "0_not_mri", out / "1_mri"
not_mri.mkdir(parents=True, exist_ok=True)
mri.mkdir(parents=True, exist_ok=True)

def save(files, folder, gray_half=False):
    for i, f in enumerate(files):
        img = Image.open(f).convert("RGB")
        if gray_half and i % 2 == 0:
            img = img.convert("L").convert("RGB")
        img.resize((128, 128)).save(folder / f"auto_{i}.jpg")

# MRI images from your dataset
train_dir = root / "data" / "raw" / "Brain Tumor MRI Dataset" / "Training"
mri_files = [f for f in train_dir.rglob("*") if f.suffix.lower() in (".jpg", ".jpeg", ".png")]
save(random.sample(mri_files, min(1500, len(mri_files))), mri)

# Non-MRI photos (downloads about 220 MB)
tgz = tf.keras.utils.get_file("flower_photos.tgz",
    "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz")
with tarfile.open(tgz) as t:
    t.extractall(root / "downloads")
photos = list((root / "downloads").rglob("*.jpg"))
save(random.sample(photos, 1500), not_mri, gray_half=True)

args = dict(label_mode="binary", image_size=(128, 128), batch_size=32,
            validation_split=0.2, seed=42)
train = tf.keras.utils.image_dataset_from_directory(out, subset="training", **args)
val = tf.keras.utils.image_dataset_from_directory(out, subset="validation", **args)

checker = tf.keras.Sequential([
    layers.Input((128, 128, 3)),
    layers.Rescaling(1./255),
    layers.Conv2D(16, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(32, 3, activation="relu"), layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"), layers.MaxPooling2D(),
    layers.GlobalAveragePooling2D(),
    layers.Dense(1, activation="sigmoid")
])
checker.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
checker.fit(train, validation_data=val, epochs=10)
checker.save(root / "mri_checker.keras")
print("Saved mri_checker.keras")