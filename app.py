import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import config
import data_utils


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Brain Tumor Detection AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #071426, #101f38, #142b48);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

.hero {
    background: linear-gradient(120deg, #172f50, #263f68);
    padding: 35px;
    border-radius: 20px;
    border: 1px solid #38577e;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
}

.hero p {
    color: #c5d7ee;
    font-size: 17px;
}

.section-title {
    color: #75d5ff;
    font-size: 23px;
    font-weight: 700;
    margin-top: 25px;
    margin-bottom: 15px;
}

.info-card {
    background: #172b46;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #304c6d;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #80d8ff;
    font-size: 17px;
}

.info-card p {
    color: #d1deed;
}

.result-card {
    background: linear-gradient(135deg, #173c59, #174c62);
    padding: 25px;
    border-radius: 18px;
    border: 1px solid #3a819a;
}

.result-card h2 {
    color: #8ce5ff;
    font-size: 28px;
}

.result-card p {
    color: white;
    font-size: 18px;
}

.upload-card {
    background: #142943;
    padding: 20px;
    border-radius: 18px;
    border: 1px solid #38577e;
}

div[data-testid="stMetric"] {
    background: #172e4a;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #304c6d;
}

div[data-testid="stMetricValue"] {
    color: #70d6ff;
}

div[data-testid="stMetricLabel"] {
    color: #d0e0f0;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD TRAINED CNN MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner="Loading trained CNN model...")
def load_model():

    if not os.path.isfile(config.MODEL_PATH):
        return None

    from tensorflow.keras import models as keras_models

    return keras_models.load_model(config.MODEL_PATH)


model = load_model()

if model is None:

    st.error("Trained CNN model not found. Please train the model first.")

    st.stop()


class_names = data_utils.load_class_names()

@st.cache_resource(show_spinner="Loading MRI checker...")
def load_checker():
    path = Path(__file__).parent / "mri_checker.keras"
    if not path.is_file():
        return None
    from tensorflow.keras import models as keras_models
    return keras_models.load_model(path)


checker = load_checker()

if checker is None:
    st.error("mri_checker.keras not found. Run python train_checker.py first.")
    st.stop()


# --------------------------------------------------
# LOAD EVALUATION METRICS
# --------------------------------------------------

metrics_path = Path(config.METRICS_PATH)

metrics = None

if metrics_path.exists():

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

# --------------------------------------------------
# PREMIUM SIDEBAR
# --------------------------------------------------

with st.sidebar:

    # Branding
    st.markdown("""
    <div style="
        text-align:center;
        padding:20px 10px;
        background:linear-gradient(135deg,#173c59,#245b78);
        border-radius:18px;
        margin-bottom:22px;
        border:1px solid #477d9c;
    ">
        <div style="font-size:42px;">🧠</div>
        <h2 style="color:white;margin:5px 0;">
            Brain AI
        </h2>
        <p style="color:#bdeaff;font-size:12px;">
            INTELLIGENT MRI CLASSIFICATION
        </p>
        <span style="
            background:#145c50;
            color:#a5ffe0;
            padding:5px 12px;
            border-radius:20px;
            font-size:11px;
        ">
            ● MODEL LOADED
        </span>
    </div>
    """, unsafe_allow_html=True)

    # Navigation-style section labels
    st.markdown("""
    <p style="color:#75d5ff;font-size:13px;font-weight:bold;">
        📊 MODEL PERFORMANCE
    </p>
    """, unsafe_allow_html=True)

    if metrics:

        st.metric(
            label="🎯 Test Accuracy",
            value=f"{metrics['accuracy']:.2%}"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Precision",
                f"{metrics['precision_macro']:.2%}"
            )

        with col2:
            st.metric(
                "Recall",
                f"{metrics['recall_macro']:.2%}"
            )

        st.metric(
            "F1 Score",
            f"{metrics['f1_macro']:.2%}"
        )

        st.caption(
            f"Evaluated on {metrics['n_test_images']} unseen test images."
        )

    else:
        st.info("Evaluation metrics unavailable.")

    st.divider()

    # Model details
    st.markdown("""
    <p style="color:#75d5ff;font-size:13px;font-weight:bold;">
        ⚙️ MODEL DETAILS
    </p>
    """, unsafe_allow_html=True)

    details = [
        ("Architecture", "Convolutional Neural Network"),
        ("Framework", "TensorFlow / Keras"),
        ("Learning", "Deep Learning"),
        ("Training", "From Scratch"),
        ("Pretrained Weights", "Not Used")
    ]

    for label, value in details:

        st.markdown(f"""
        <div style="
            background:#172e46;
            padding:10px 12px;
            border-radius:9px;
            margin-bottom:7px;
            border-left:3px solid #45b9e8;
        ">
            <div style="color:#8eabc5;font-size:11px;">
                {label}
            </div>
            <div style="
                color:white;
                font-size:13px;
                font-weight:600;
            ">
                {value}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Dataset classes
    st.markdown("""
    <p style="color:#75d5ff;font-size:13px;font-weight:bold;">
        🧬 CLASSIFICATION CATEGORIES
    </p>
    """, unsafe_allow_html=True)

    categories = [
        ("🔴", "Glioma"),
        ("🟣", "Meningioma"),
        ("🟢", "No Tumor"),
        ("🔵", "Pituitary")
    ]

    for icon, category in categories:

        st.markdown(f"""
        <div style="
            background:#172e46;
            padding:10px;
            border-radius:9px;
            margin-bottom:7px;
            color:#e6f4ff;
            font-size:14px;
        ">
            {icon} &nbsp; {category}
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    # Dataset information
    st.markdown("""
    <p style="color:#75d5ff;font-size:13px;font-weight:bold;">
        📁 DATASET INFORMATION
    </p>

    <div style="
        background:#172e46;
        padding:13px;
        border-radius:12px;
        color:#d6e7f5;
        font-size:13px;
    ">
        <b style="color:white;">Brain Tumor MRI Dataset</b>
        <br><br>
        Public Kaggle dataset
        <br>
        Four classification categories
        <br>
        MRI image classification
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # Disclaimer
    st.markdown("""
    <div style="
        background:#392c27;
        border:1px solid #8d6044;
        padding:13px;
        border-radius:12px;
    ">
        <p style="color:#ffc58e;font-weight:bold;">
            ⚠️ Medical Disclaimer
        </p>
        <p style="
            color:#f1d9c6;
            font-size:12px;
            line-height:1.5;
        ">
            This application is an educational AI demonstration.
            Predictions are not medical diagnoses.
            Always consult qualified medical professionals.
        </p>
    </div>

    <p style="
        text-align:center;
        color:#7893aa;
        font-size:11px;
        margin-top:20px;
    ">
        BRAIN AI · CNN PROJECT
        <br>
        Built with TensorFlow & Streamlit
    </p>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">

<h1>🧠 Brain Tumor Detection AI</h1>

<p>
An intelligent MRI image classification system
powered by Deep Learning and Convolutional Neural Networks.
</p>

<p>
Analyze MRI images across four trained categories:
Glioma, Meningioma, No Tumor and Pituitary.
</p>

</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PERFORMANCE DASHBOARD
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📊 Model Performance Dashboard</div>',
    unsafe_allow_html=True
)

if metrics:

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Accuracy",
            f"{metrics['accuracy']:.2%}"
        )

    with c2:
        st.metric(
            "Precision",
            f"{metrics['precision_macro']:.2%}"
        )

    with c3:
        st.metric(
            "Recall",
            f"{metrics['recall_macro']:.2%}"
        )

    with c4:
        st.metric(
            "F1 Score",
            f"{metrics['f1_macro']:.2%}"
        )

else:

    st.info("Run python evaluate.py to generate model metrics.")


# --------------------------------------------------
# MRI IMAGE UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📤 Upload Brain MRI Image</div>',
    unsafe_allow_html=True
)

st.markdown("""
<div class="upload-card">

<p style="color:#b9d5ef;">
Upload a brain MRI image to get a CNN-based classification result.
</p>

</div>
""", unsafe_allow_html=True)


uploaded = st.file_uploader(
    "Choose an MRI image",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"]
)


# --------------------------------------------------
# IMAGE PROCESSING AND PREDICTION
# --------------------------------------------------

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")
    small = np.array(image.resize((128, 128)), dtype="float32")
    mri_score = checker.predict(np.expand_dims(small, 0), verbose=0)[0][0]

    if mri_score < 0.5:
        st.image(image, width=300)
        st.error("Invalid image. Please upload a brain MRI scan.")
        st.stop()

    st.markdown(
        '<div class="section-title">🔍 MRI Analysis Results</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1, 1])

    with col1:

        st.markdown("### Uploaded MRI Image")

        st.image(
            image,
            caption="Your uploaded brain MRI",
            use_container_width=True
        )

    with col2:

        st.markdown("### CNN Prediction")

        array = np.asarray(image)

        processed = data_utils.preprocess_array(array)

        batch = np.expand_dims(processed, axis=0)

        with st.spinner("CNN is analyzing the MRI image..."):

            probabilities = model.predict(
                batch,
                verbose=0
            )[0]

        predicted_index = int(np.argmax(probabilities))

        predicted_class = class_names[predicted_index]

        confidence = float(probabilities[predicted_index])

        st.markdown(f"""
        <div class="result-card">

        <h2>{predicted_class.upper()}</h2>

        <p>Prediction confidence: {confidence:.2%}</p>

        </div>
        """, unsafe_allow_html=True)

        st.progress(confidence)

        st.caption(
            "This is the model's confidence score, "
            "not a medical probability."
        )

    # ----------------------------------------------
    # PROBABILITY CHART
    # ----------------------------------------------

    st.markdown(
        '<div class="section-title">📈 Class Probability Analysis</div>',
        unsafe_allow_html=True
    )

    prob_df = pd.DataFrame({
        "Tumor Category": class_names,
        "Probability": probabilities
    })

    st.bar_chart(
        prob_df.set_index("Tumor Category")
    )

    st.table(
        pd.DataFrame({
            "Class": class_names,
            "Probability": [
                f"{p:.2%}" for p in probabilities
            ]
        })
    )


# --------------------------------------------------
# ABOUT PROJECT
# --------------------------------------------------

st.markdown("---")

st.markdown(
    '<div class="section-title">💡 About This Project</div>',
    unsafe_allow_html=True
)

a, b = st.columns(2)

with a:

    st.markdown("""
    <div class="info-card">

    <h3>Deep Learning Model</h3>

    <p>
    This project uses a Convolutional Neural Network
    trained from scratch using TensorFlow and Keras.
    </p>

    </div>
    """, unsafe_allow_html=True)

with b:

    st.markdown("""
    <div class="info-card">

    <h3>Image Classification</h3>

    <p>
    The model classifies MRI images into four categories
    using learned image patterns and features.
    </p>

    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# MEDICAL DISCLAIMER
# --------------------------------------------------

st.markdown("---")

st.warning(
    """
    ⚠️ MEDICAL DISCLAIMER

    This application is an educational machine-learning
    demonstration. Its predictions are not medical diagnoses.
    The model may make mistakes. Always consult a qualified
    radiologist or physician for medical decisions.
    """
)


st.markdown(
    """
    <center>
    <p style="color:#8daac7;">
    Brain Tumor Detection | CNN | TensorFlow | Streamlit
    </p>
    </center>
    """,
    unsafe_allow_html=True
)