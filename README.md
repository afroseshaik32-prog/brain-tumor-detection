# Brain Tumor Detection using CNN

A web app built with TensorFlow/Keras and Streamlit that classifies brain MRI images and rejects images that are not brain MRIs.

> **Disclaimer:** This is an educational project, not a medical diagnosis tool.

## Features
- Classifies MRI images as **Glioma, Meningioma, Pituitary** or **No Tumor**
- A second CNN checks that the upload is a brain MRI
- Shows prediction confidence and class probabilities

## Results (1,600 test images)

| Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|
| 89.6% | 90.3% | 89.6% | 89.4% |

Precision, recall and F1 are macro averages.

![Confusion matrix](outputs/confusion_matrix.png)

## How it works
1. The user uploads an image.
2. The MRI checker rejects it if it is not a brain MRI.
3. The tumor CNN predicts the class and shows the confidence.

## Tech stack
Python, TensorFlow/Keras, Streamlit, NumPy, Pandas

**Dataset:** Brain Tumor MRI Dataset (Kaggle)

## How to run
Install [Git LFS](https://git-lfs.com) first, then:

```bash
git lfs install
git clone https://github.com/afroseshaik32-prog/brain-tumor-detection.git
cd brain-tumor-detection
pip install -r requirements.txt
streamlit run app.py
```
Developed during my internship at Blackbucks Education Pvt Ltd.
## Author
Shaik Afrose, B.Tech CSE (Data Science), Annamacharya University
