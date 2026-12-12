"""Download the genuine Kaggle brain MRI dataset.

Requires a free Kaggle account and API key:
  1. Create an account at https://www.kaggle.com
  2. Go to Settings -> API -> "Create New Token"
  3. Place the downloaded kaggle.json in ~/.kaggle/kaggle.json
     (or set the KAGGLE_USERNAME / KAGGLE_KEY environment variables)

Run:
    python download_data.py
"""

import os
import shutil
import sys

import config


def main() -> None:
    images_dir = os.path.join(config.DATASET_DIR, "images")
    labels_path = os.path.join(config.DATASET_DIR, "label.csv")
    if os.path.isdir(images_dir) and os.path.isfile(labels_path):
        print("Dataset already present, skipping download.")
        return

    try:
        import kagglehub  # provided by the `kagglehub` package
    except ImportError:
        sys.exit(
            "kagglehub is not installed. Run: pip install kagglehub"
        )

    print(
        "Downloading the Kaggle brain MRI dataset "
        f"({config.KAGGLE_DATASET})..."
    )
    download_dir = kagglehub.dataset_download(config.KAGGLE_DATASET)
    print(f"Downloaded to: {download_dir}")

    os.makedirs(config.DATASET_DIR, exist_ok=True)
    for entry in os.listdir(download_dir):
        source = os.path.join(download_dir, entry)
        destination = os.path.join(config.DATASET_DIR, entry)
        if os.path.isdir(source):
            shutil.copytree(source, destination, dirs_exist_ok=True)
        else:
            shutil.copy2(source, destination)

    if not (os.path.isdir(images_dir) and os.path.isfile(labels_path)):
        sys.exit(
            "Download finished, but expected files are missing: "
            f"{images_dir} and {labels_path}"
        )
    print("Dataset ready.")


if __name__ == "__main__":
    main()
