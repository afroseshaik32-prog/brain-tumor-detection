"""Central configuration for the Brain Tumor Detection project."""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
DATASET_DIR = os.path.join(RAW_DATA_DIR, "Brain Tumor MRI Dataset")  # after unzip
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

# The trained model is created by train.py. The Streamlit app loads this file
# and refuses to run if it does not exist (no simulated predictions, ever).
MODEL_PATH = os.path.join(MODELS_DIR, "brain_tumor_cnn.keras")
CLASS_NAMES_PATH = os.path.join(MODELS_DIR, "class_names.json")
TRAINING_HISTORY_PATH = os.path.join(OUTPUTS_DIR, "training_history.json")
CONFUSION_MATRIX_PATH = os.path.join(OUTPUTS_DIR, "confusion_matrix.png")
METRICS_PATH = os.path.join(OUTPUTS_DIR, "metrics.json")

# Kaggle dataset used for training (genuine, publicly available MRI scans):
# https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
KAGGLE_DATASET = "masoudnickparvar/brain-tumor-mri-dataset"
KAGGLE_ZIP_NAME = "brain-tumor-mri-dataset.zip"

# ---------------------------------------------------------------------------
# Image / model parameters
# ---------------------------------------------------------------------------
IMG_SIZE = 224          # all images resized to IMG_SIZE x IMG_SIZE
IMG_CHANNELS = 3        # grayscale MRI scans are converted to 3 channels
NUM_CLASSES = 4
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.15
TEST_SPLIT = 0.15
RANDOM_SEED = 42

# Class order is determined from the dataset folder names at load time and
# saved to class_names.json so the web app uses the exact same mapping.
