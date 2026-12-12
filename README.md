# Brain Tumor Detection with a CNN (TensorFlow/Keras + Streamlit)

This project trains a Convolutional Neural Network (CNN) from scratch on a
genuine, publicly available brain MRI dataset and serves it behind a modern
Streamlit web interface.

> **Important disclaimer**
> The web app's output is a machine-learning prediction, **not a medical
> diagnosis**. It is for educational purposes only and must never be used
> for clinical decisions. Every prediction in the app is labeled as such.

---

## What the project does

1. Downloads a real brain MRI dataset (Kaggle: *Brain Tumor MRI Dataset*,
   ~7,000 T1-weighted contrast-enhanced MRI scans).
2. Preprocesses each image: decode to RGB, resize to 224x224, normalize
   pixel values from [0, 255] to [0, 1].
3. Trains a 4-block CNN (no pretrained weights - all metrics come from this
   model's real training).
4. Evaluates on a held-out test set: accuracy, precision, recall, F1-score
   and a confusion matrix (all computed with scikit-learn from real
   predictions).
5. Runs a Streamlit app where you upload a brain MRI image and see the
   trained model's predicted class, confidence and full class-probability
   distribution.

Classes: `glioma`, `meningioma`, `notumor`, `pituitary`.

---

## Project structure and purpose of each file

| File | Purpose |
|---|---|
| `config.py` | Central settings: paths, image size, batch size, epochs, split ratios, Kaggle dataset id. |
| `download_data.py` | Downloads the genuine Kaggle MRI dataset via `kagglehub` into `data/raw/`. |
| `data_utils.py` | Image preprocessing (resize + normalization), label loading, and creation of train/validation/test `tf.data` pipelines. |
| `model.py` | The CNN architecture and its compilation (optimizer, loss, metrics). |
| `train.py` | Trains the CNN on the dataset, saves the best model, class mapping and real training history. |
| `evaluate.py` | Evaluates on the held-out test set: accuracy, precision, recall, F1, confusion matrix (saved to `outputs/`). |
| `app.py` | Streamlit web interface: MRI upload, real CNN inference, prediction + confidence. |
| `requirements.txt` | Python dependencies. |

Files created by running the project:

- `models/brain_tumor_cnn.keras` - the trained model (created by `train.py`)
- `models/class_names.json` - class index mapping
- `outputs/training_history.json` - per-epoch loss/accuracy (real values)
- `outputs/metrics.json`, `outputs/confusion_matrix.png` - test-set results

---

## The CNN architecture

All layers are standard Keras layers; the model is trained from scratch.

```
Input (224 x 224 x 3)
├─ Conv2D(32, 3x3, ReLU)  -> MaxPooling2D(2x2)
├─ Conv2D(64, 3x3, ReLU)  -> MaxPooling2D(2x2)
├─ Conv2D(128, 3x3, ReLU) -> MaxPooling2D(2x2)
├─ Conv2D(256, 3x3, ReLU) -> MaxPooling2D(2x2)
├─ Flatten
├─ Dense(256, ReLU) -> Dropout(0.5)
├─ Dense(128, ReLU) -> Dropout(0.3)
└─ Dense(4, Softmax)      # class probabilities
```

- **Conv2D + ReLU**: learn spatial patterns, from edges to tumor-like
  regions; ReLU adds non-linearity.
- **MaxPooling2D**: halves each spatial dimension, keeping the strongest
  activations and making the model more robust to small shifts.
- **Flatten**: converts the final 2D feature maps into a 1D vector.
- **Dense + Dropout**: classification head; dropout reduces overfitting.
- **Softmax output**: probability for each of the 4 classes.

The dataset is split 70% train / 15% validation / 15% test (stratified, so
every class is proportionally represented). The reported test metrics are
computed once on the unseen test split.

---

## How to run locally

Prerequisites: Python 3.10-3.12 and a free Kaggle account.

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set up the Kaggle API (for the real dataset)

1. Create / sign in at https://www.kaggle.com
2. Go to Settings -> API -> **Create New Token** (downloads `kaggle.json`)
3. Place it at `~/.kaggle/kaggle.json` (Linux/macOS) or
   `C:\Users\<you>\.kaggle\kaggle.json` (Windows)

Then download and unpack the dataset:

```bash
python download_data.py
```

### 3. Train the CNN (real training, no fake metrics)

```bash
python train.py
```

This prints real per-epoch progress, saves the best model to
`models/brain_tumor_cnn.keras` and stores the real training history.

### 4. Evaluate (accuracy, precision, recall, F1, confusion matrix)

```bash
python evaluate.py
```

Real test metrics are printed and saved to `outputs/`.

### 5. Run the web app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser, upload a brain MRI image and
the app will show the trained model's prediction, confidence score and
class probabilities.

---

## Honesty about results

- The dataset is genuine (public Kaggle brain MRI scans) - no synthetic
  images.
- All metrics (accuracy, precision, recall, F1, confusion matrix, training
  curves) are computed from the model's real predictions - nothing is
  hard-coded or simulated.
- The web app refuses to run without a trained model file and never fakes a
  prediction; inference always runs the saved CNN.
- Model predictions are clearly separated from medical diagnoses throughout
  the interface.
