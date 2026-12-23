"""
app.py
-------
AI-Based Fruit Ripeness Detection System - Streamlit Dashboard
Final-year B.Tech project.

Run locally:
    streamlit run app.py
"""

import os
import time
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from PIL import Image

from predict import RipenessPredictor, FRUIT_TYPES, RIPENESS_LEVELS
from utils.preprocessing import read_image_from_bytes, draw_prediction_overlay, InvalidImageError
from utils.history_manager import add_record, get_history, clear_history, get_summary_stats
from utils.report_generator import generate_pdf_report

# --------------------------------------------------------------------------
# Page config & theme
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Fruit Ripeness Detection System",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded",
)

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

def inject_theme_css(theme: str):
    if theme == "Dark":
        bg, fg, card = "#0e1117", "#f5f5f5", "#1c1f26"
    else:
        bg, fg, card = "#ffffff", "#111111", "#f7f9f7"
    st.markdown(f"""
        <style>
        .stApp {{ background-color: {bg}; color: {fg}; }}
        div[data-testid="stMetric"] {{
            background-color: {card};
            border-radius: 12px;
            padding: 12px;
            border: 1px solid rgba(120,120,120,0.2);
        }}
        .rip-card {{
            background-color: {card};
            border-radius: 14px;
            padding: 18px 22px;
            border: 1px solid rgba(120,120,120,0.2);
            margin-bottom: 10px;
        }}
        </style>
    """, unsafe_allow_html=True)

inject_theme_css(st.session_state.theme)

# --------------------------------------------------------------------------
# Cached model loader
# --------------------------------------------------------------------------
@st.cache_resource
def load_predictor():
    return RipenessPredictor()

predictor = load_predictor()

# --------------------------------------------------------------------------
# Sidebar navigation
# --------------------------------------------------------------------------
st.sidebar.title("🍇 Ripeness Detection")
st.session_state.theme = st.sidebar.radio("Appearance", ["Light", "Dark"],
                                           index=0 if st.session_state.theme == "Light" else 1)
inject_theme_css(st.session_state.theme)

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "📊 Dataset Information", "🧠 Model Training Summary",
     "🖼️ Image Prediction", "📷 Webcam Prediction", "🕘 Prediction History",
     "📈 Performance Metrics", "ℹ️ About Project"],
)

if not predictor.is_ready():
    st.sidebar.warning(
        "⚠️ No trained model found at models/fruit_ripeness_model.h5. "
        "Running in **demo mode** with simulated predictions. "
        "Run `python train_model.py` after populating the dataset/ folder."
    )

# --------------------------------------------------------------------------
# HOME
# --------------------------------------------------------------------------
if page == "🏠 Home":
    st.title("🍎 AI-Based Fruit Ripeness Detection System")
    st.markdown("### Detect fruit type and ripeness stage instantly using Deep Learning")

    col1, col2, col3, col4 = st.columns(4)
    stats = get_summary_stats()
    col1.metric("Total Predictions", stats["total"])
    col2.metric("Fruit Types Supported", len(FRUIT_TYPES))
    col3.metric("Ripeness Stages", len(RIPENESS_LEVELS))
    col4.metric("Avg. Confidence", f"{stats['avg_confidence']}%")

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("How it works")
        st.markdown("""
        1. Upload a fruit image or capture one via webcam
        2. The system detects the **fruit type** (Banana, Mango, Apple, Orange, Tomato)
        3. A deep learning model predicts the **ripeness stage** (Unripe, Ripe, Overripe)
        4. View confidence scores, save to history, and download a PDF report
        """)
    with c2:
        st.subheader("Supported Fruits")
        st.write(", ".join(FRUIT_TYPES))
        st.subheader("Ripeness Stages")
        st.write(", ".join(RIPENESS_LEVELS))

    st.markdown("---")
    st.info("Use the sidebar to navigate to **Image Prediction** or **Webcam Prediction** to get started.")

# --------------------------------------------------------------------------
# DATASET INFORMATION
# --------------------------------------------------------------------------
elif page == "📊 Dataset Information":
    st.title("📊 Dataset Information")
    st.markdown("""
    The model is trained on a labelled image dataset organised as:

    ```
    dataset/
      train/<Fruit>/<Ripeness>/*.jpg
      validation/<Fruit>/<Ripeness>/*.jpg
      test/<Fruit>/<Ripeness>/*.jpg
    ```
    Each `<Fruit>` folder (Banana, Mango, Apple, Orange, Tomato) contains
    three ripeness sub-folders: **Unripe**, **Ripe**, **Overripe**.
    """)

    rows = []
    dataset_root = "dataset"
    for split in ["train", "validation", "test"]:
        split_path = os.path.join(dataset_root, split)
        if not os.path.isdir(split_path):
            continue
        for fruit in FRUIT_TYPES:
            for ripeness in RIPENESS_LEVELS:
                folder = os.path.join(split_path, fruit, ripeness)
                count = len(os.listdir(folder)) if os.path.isdir(folder) else 0
                rows.append({"Split": split, "Fruit": fruit, "Ripeness": ripeness, "Images": count})

    df = pd.DataFrame(rows)
    total_images = df["Images"].sum() if not df.empty else 0

    st.metric("Total Images Currently in dataset/", int(total_images))
    if total_images == 0:
        st.warning("The dataset/ folders are currently empty. Add images following the structure above, "
                    "then run train_model.py to train the model.")
    else:
        st.dataframe(df, use_container_width=True)
        pivot = df.pivot_table(index="Fruit", columns="Split", values="Images", aggfunc="sum", fill_value=0)
        st.bar_chart(pivot)

    st.markdown("""
    **Recommended split ratio:** 70% train / 15% validation / 15% test
    **Recommended minimum images per class:** 200+ for reasonable accuracy, 500+ for best results
    """)

# --------------------------------------------------------------------------
# MODEL TRAINING SUMMARY
# --------------------------------------------------------------------------
elif page == "🧠 Model Training Summary":
    st.title("🧠 Model Training Summary")

    st.markdown("""
    - **Backbone:** MobileNetV2 / EfficientNetB0 (Transfer Learning, ImageNet weights)
    - **Input size:** 224 × 224 × 3
    - **Head:** GlobalAveragePooling → Dense(256, ReLU) → Dropout(0.4) → Dense(128, ReLU) → Dropout(0.3) → Dense(N, Softmax)
    - **Training strategy:** Stage 1 - frozen backbone (feature extraction); Stage 2 - fine-tune top 30 layers
    - **Optimizer:** Adam (1e-3 → 1e-5 during fine-tuning)
    - **Regularization:** Dropout + data augmentation + EarlyStopping (patience=5) + ReduceLROnPlateau
    """)

    curves_path = "reports/training_curves.png"
    if os.path.exists(curves_path):
        st.image(curves_path, caption="Training / Validation Accuracy & Loss", use_column_width=True)
    else:
        st.info("Training curves will appear here after running `python train_model.py`.")

    class_idx_path = "models/class_indices.json"
    if os.path.exists(class_idx_path):
        with open(class_idx_path) as f:
            class_map = json.load(f)
        st.subheader("Learned Classes")
        st.json(class_map)

# --------------------------------------------------------------------------
# IMAGE PREDICTION
# --------------------------------------------------------------------------
elif page == "🖼️ Image Prediction":
    st.title("🖼️ Image Prediction")
    uploaded_file = st.file_uploader("Upload a fruit image (JPG / PNG)", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            image_array = read_image_from_bytes(uploaded_file.read())
        except InvalidImageError as e:
            st.error(str(e))
            image_array = None

        if image_array is not None:
            st.image(image_array, caption="Uploaded Image", use_column_width=True)

            if st.button("🔍 Predict Ripeness", type="primary"):
                with st.spinner("Analyzing image..."):
                    time.sleep(0.6)  # smoother perceived loading animation
                    try:
                        result = predictor.predict(image_array)
                    except InvalidImageError as e:
                        st.error(str(e))
                        result = None

                if result:
                    overlay = draw_prediction_overlay(image_array, result["fruit"],
                                                        result["ripeness"], result["confidence"])
                    st.image(overlay, caption="Prediction Result", use_column_width=True)

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Fruit", result["fruit"])
                    c2.metric("Ripeness", result["ripeness"])
                    c3.metric("Confidence", f"{result['confidence']:.2f}%")

                    probs_df = pd.DataFrame(
                        sorted(result["class_probs"].items(), key=lambda x: -x[1])[:5],
                        columns=["Class", "Confidence (%)"],
                    )
                    st.bar_chart(probs_df.set_index("Class"))

                    # Save uploaded image + add to history
                    os.makedirs("reports/saved_images", exist_ok=True)
                    img_path = f"reports/saved_images/{int(time.time())}.jpg"
                    Image.fromarray(image_array).save(img_path)
                    add_record(result["fruit"], result["ripeness"], result["confidence"],
                               image_path=img_path, source="upload")

                    pdf_path = generate_pdf_report(result["fruit"], result["ripeness"],
                                                    result["confidence"], image_path=img_path)
                    with open(pdf_path, "rb") as f:
                        st.download_button("📄 Download PDF Report", f, file_name=os.path.basename(pdf_path),
                                            mime="application/pdf")

# --------------------------------------------------------------------------
# WEBCAM PREDICTION
# --------------------------------------------------------------------------
elif page == "📷 Webcam Prediction":
    st.title("📷 Webcam Prediction")
    st.caption("Capture a photo using your device camera for instant ripeness prediction.")

    camera_image = st.camera_input("Take a picture of the fruit")

    if camera_image is not None:
        try:
            image_array = read_image_from_bytes(camera_image.getvalue())
        except InvalidImageError as e:
            st.error(str(e))
            image_array = None

        if image_array is not None:
            with st.spinner("Analyzing captured image..."):
                time.sleep(0.6)
                try:
                    result = predictor.predict(image_array)
                except InvalidImageError as e:
                    st.error(str(e))
                    result = None

            if result:
                overlay = draw_prediction_overlay(image_array, result["fruit"],
                                                    result["ripeness"], result["confidence"])
                st.image(overlay, caption="Prediction Result", use_column_width=True)

                c1, c2, c3 = st.columns(3)
                c1.metric("Fruit", result["fruit"])
                c2.metric("Ripeness", result["ripeness"])
                c3.metric("Confidence", f"{result['confidence']:.2f}%")

                os.makedirs("reports/saved_images", exist_ok=True)
                img_path = f"reports/saved_images/webcam_{int(time.time())}.jpg"
                Image.fromarray(image_array).save(img_path)
                add_record(result["fruit"], result["ripeness"], result["confidence"],
                           image_path=img_path, source="webcam")

                pdf_path = generate_pdf_report(result["fruit"], result["ripeness"],
                                                result["confidence"], image_path=img_path)
                with open(pdf_path, "rb") as f:
                    st.download_button("📄 Download PDF Report", f, file_name=os.path.basename(pdf_path),
                                        mime="application/pdf")

# --------------------------------------------------------------------------
# PREDICTION HISTORY
# --------------------------------------------------------------------------
elif page == "🕘 Prediction History":
    st.title("🕘 Prediction History")
    df = get_history()

    if df.empty:
        st.info("No predictions recorded yet. Try Image Prediction or Webcam Prediction first.")
    else:
        c1, c2 = st.columns(2)
        fruit_filter = c1.multiselect("Filter by Fruit", sorted(df["fruit"].unique()))
        ripeness_filter = c2.multiselect("Filter by Ripeness", sorted(df["ripeness"].unique()))

        filtered = df.copy()
        if fruit_filter:
            filtered = filtered[filtered["fruit"].isin(fruit_filter)]
        if ripeness_filter:
            filtered = filtered[filtered["ripeness"].isin(ripeness_filter)]

        st.dataframe(filtered.sort_values("id", ascending=False), use_container_width=True)

        colA, colB = st.columns(2)
        with colA:
            st.subheader("Predictions by Fruit")
            st.bar_chart(filtered["fruit"].value_counts())
        with colB:
            st.subheader("Predictions by Ripeness")
            st.bar_chart(filtered["ripeness"].value_counts())

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Download History as CSV", csv_bytes, "prediction_history.csv", "text/csv")

        if st.button("🗑️ Clear All History"):
            clear_history()
            st.success("History cleared.")
            st.rerun()

# --------------------------------------------------------------------------
# PERFORMANCE METRICS
# --------------------------------------------------------------------------
elif page == "📈 Performance Metrics":
    st.title("📈 Model Performance Metrics")

    report_path = "reports/classification_report.json"
    cm_path = "reports/confusion_matrix.png"

    if os.path.exists(report_path):
        with open(report_path) as f:
            report = json.load(f)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{report['accuracy']*100:.2f}%")
        c2.metric("Precision", f"{report['weighted avg']['precision']*100:.2f}%")
        c3.metric("Recall", f"{report['weighted avg']['recall']*100:.2f}%")
        c4.metric("F1-Score", f"{report['weighted avg']['f1-score']*100:.2f}%")

        st.subheader("Per-Class Report")
        per_class = {k: v for k, v in report.items() if isinstance(v, dict) and "precision" in v}
        st.dataframe(pd.DataFrame(per_class).T, use_container_width=True)
    else:
        st.info("Run `python train_model.py` to generate evaluation metrics.")

    if os.path.exists(cm_path):
        st.subheader("Confusion Matrix")
        st.image(cm_path, use_column_width=True)

# --------------------------------------------------------------------------
# ABOUT
# --------------------------------------------------------------------------
elif page == "ℹ️ About Project":
    st.title("ℹ️ About This Project")
    st.markdown("""
    **Project Title:** AI-Based Fruit Ripeness Detection System Using Deep Learning

    **Objective:** Detect fruit type and ripeness stage (Unripe / Ripe / Overripe)
    from an image using computer vision and transfer learning, with a
    Streamlit-based interactive dashboard.

    **Tech Stack:** Python, TensorFlow/Keras, OpenCV, Streamlit, Pandas,
    NumPy, Scikit-learn, Matplotlib, Pillow, FPDF

    **Core ML Approach:** Transfer learning on MobileNetV2 / EfficientNetB0,
    fine-tuned on a custom fruit-ripeness dataset with data augmentation,
    early stopping, and learning-rate scheduling.

    **Author:** Final-Year B.Tech Student
    **Submission:** Final-Year Project (B.Tech Computer Science / IT)
    """)
