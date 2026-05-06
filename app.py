"""
Streamlit UI for Hyperspectral Image Classification
====================================================
A modern, attractive interface for training and inference
with the Hybrid 3D-CNN + SVM model.
"""

import streamlit as st
import numpy as np
import os
import sys
import time
import json
import tempfile
import plotly.graph_objects as go
import plotly.express as px
import matplotlib.pyplot as plt
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import download_dataset, load_custom_dataset, DATASET_CONFIG
from src.preprocessing import preprocess_pipeline
from src.model import HybridCNN3D_SVM
from src.train import train_full_pipeline
from src.inference import load_trained_model, classify_hsi
from src.visualization import (
    plot_classification_map,
    plot_confusion_matrix,
    plot_training_history,
    plot_per_class_accuracy,
    plot_spectral_signature,
    plot_pca_variance,
    create_comparison_figure,
    HSI_COLORS,
)

# ═══════════════════════════════════════════════════════════════
# PAGE CONFIG & CUSTOM CSS
# ═══════════════════════════════════════════════════════════════

st.set_page_config(
    page_title="HSI Classification | 3D-CNN + SVM",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.08);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #a0aec0;
        font-size: 1.05rem;
        margin: 0;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, #1a1a2e, #16213e);
        padding: 1.5rem;
        border-radius: 14px;
        text-align: center;
        border: 1px solid rgba(255, 255, 255, 0.06);
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
        transition: transform 0.2s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
    }
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }
    .metric-label {
        color: #8892b0;
        font-size: 0.9rem;
        margin-top: 0.3rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Section headers */
    .section-header {
        background: linear-gradient(90deg, rgba(102, 126, 234, 0.15), transparent);
        padding: 0.8rem 1.2rem;
        border-left: 4px solid #667eea;
        border-radius: 0 8px 8px 0;
        margin: 1.5rem 0 1rem 0;
        font-weight: 600;
        color: #e2e8f0;
        font-size: 1.15rem;
    }

    /* Info boxes */
    .info-box {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        border: 1px solid rgba(102, 126, 234, 0.2);
        margin: 1rem 0;
        color: #cbd5e1;
    }

    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 0.3rem 1rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .status-ready {
        background: rgba(72, 187, 120, 0.15);
        color: #48bb78;
        border: 1px solid rgba(72, 187, 120, 0.3);
    }
    .status-training {
        background: rgba(237, 137, 54, 0.15);
        color: #ed8936;
        border: 1px solid rgba(237, 137, 54, 0.3);
    }
    .status-error {
        background: rgba(245, 101, 101, 0.15);
        color: #f56565;
        border: 1px solid rgba(245, 101, 101, 0.3);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29, #1a1a3e);
    }
    section[data-testid="stSidebar"] .stMarkdown h1,
    section[data-testid="stSidebar"] .stMarkdown h2,
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #e2e8f0;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        padding: 0.6rem 2rem;
        transition: all 0.3s ease;
    }

    /* Progress bar color */
    .stProgress > div > div {
        background: linear-gradient(90deg, #667eea, #764ba2);
    }

    /* Divider */
    .gradient-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
        margin: 1rem 0;
        border: none;
    }

    /* Footer */
    .footer {
        text-align: center;
        padding: 1.5rem;
        color: #4a5568;
        font-size: 0.85rem;
        border-top: 1px solid rgba(255, 255, 255, 0.05);
        margin-top: 3rem;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# SESSION STATE INITIALIZATION
# ═══════════════════════════════════════════════════════════════

if "model" not in st.session_state:
    st.session_state.model = None
if "results" not in st.session_state:
    st.session_state.results = None
if "preprocessed" not in st.session_state:
    st.session_state.preprocessed = None
if "dataset_config" not in st.session_state:
    st.session_state.dataset_config = None
if "training_complete" not in st.session_state:
    st.session_state.training_complete = False
if "model_dir" not in st.session_state:
    st.session_state.model_dir = None
if "inference_result" not in st.session_state:
    st.session_state.inference_result = None


# ═══════════════════════════════════════════════════════════════
# HEADER
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>🛰️ Hyperspectral Image Classification</h1>
    <p>Hybrid Deep Learning Model — 3D Convolutional Neural Network + Support Vector Machine</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## ⚙️ Control Panel")
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "🧠 Train Model", "🔬 Classify Image", "📊 Results Analysis"],
        index=0,
    )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # Model status
    st.markdown("### 📡 Model Status")
    if st.session_state.training_complete:
        st.markdown(
            '<span class="status-badge status-ready">● Model Ready</span>',
            unsafe_allow_html=True,
        )
        if st.session_state.results:
            oa = st.session_state.results.get("overall_accuracy", 0)
            st.metric("Overall Accuracy", f"{oa:.2f}%")
    else:
        # Check for saved models
        saved_models_exist = False
        if os.path.exists("saved_models"):
            for name in os.listdir("saved_models"):
                model_path = os.path.join("saved_models", name, "model_metadata.pkl")
                if os.path.exists(model_path):
                    saved_models_exist = True
                    break

        if saved_models_exist:
            st.markdown(
                '<span class="status-badge status-ready">● Saved Model Found</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<span class="status-badge status-error">● No Model Trained</span>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # Quick info
    st.markdown("### 📋 About")
    st.markdown("""
    <div class="info-box">
        <strong>Architecture:</strong><br>
        • 3D-CNN for spatial-spectral feature extraction<br>
        • SVM for robust classification<br><br>
        <strong>Supported Datasets:</strong><br>
        • Indian Pines<br>
        • Pavia University<br>
        • Salinas Valley<br><br>
        <strong>Input:</strong> .mat / .npy files
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        Final Year Major Project<br>
        Hybrid 3D-CNN + SVM for HSI
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ═══════════════════════════════════════════════════════════════

if page == "🏠 Dashboard":
    st.markdown('<div class="section-header">📌 Project Overview</div>',
                unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">3D-CNN</div>
            <div class="metric-label">Feature Extractor</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">SVM</div>
            <div class="metric-label">Classifier</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-value">Hybrid</div>
            <div class="metric-label">Architecture</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # Architecture diagram
    st.markdown('<div class="section-header">🏗️ Model Architecture</div>',
                unsafe_allow_html=True)

    arch_fig = go.Figure()

    # Nodes
    nodes_x = [0.5, 2, 3.5, 5, 6.5, 8, 9.5, 11]
    nodes_y = [0.5] * 8
    labels = [
        "HSI Input\n(H×W×B)", "PCA\nReduction", "3D Patch\nExtraction",
        "Conv3D\nBlock 1", "Conv3D\nBlock 2", "Conv3D\nBlock 3",
        "Feature\nVector (128)", "SVM\nClassifier"
    ]
    colors = [
        "#4363d8", "#42d4f4", "#3cb44b", "#f58231",
        "#f58231", "#f58231", "#e6194b", "#911eb4"
    ]

    for i, (x, label, color) in enumerate(zip(nodes_x, labels, colors)):
        arch_fig.add_trace(go.Scatter(
            x=[x], y=[0.5], mode="markers+text",
            marker=dict(size=55, color=color, line=dict(width=2, color="white")),
            text=label, textposition="bottom center",
            textfont=dict(size=10, color="white"),
            showlegend=False,
            hoverinfo="text",
            hovertext=label.replace("\n", " "),
        ))

    # Arrows
    for i in range(len(nodes_x) - 1):
        arch_fig.add_annotation(
            x=nodes_x[i + 1] - 0.3, y=0.5,
            ax=nodes_x[i] + 0.3, ay=0.5,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=3, arrowsize=1.5, arrowwidth=2,
            arrowcolor="#667eea",
        )

    arch_fig.update_layout(
        xaxis=dict(visible=False, range=[-0.5, 12]),
        yaxis=dict(visible=False, range=[-0.5, 1.5]),
        template="plotly_dark",
        height=250,
        margin=dict(l=20, r=20, t=20, b=80),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(arch_fig, use_container_width=True)

    # Dataset info
    st.markdown('<div class="section-header">📦 Available Datasets</div>',
                unsafe_allow_html=True)

    for name, config in DATASET_CONFIG.items():
        with st.expander(f"📂 {name}  —  {config['num_classes']} classes"):
            st.markdown(f"**Classes:** {config['num_classes']}")
            class_str = ", ".join(config["class_names"])
            st.markdown(f"**Class Names:** {class_str}")

    # How it works
    st.markdown('<div class="section-header">🔄 How It Works</div>',
                unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    steps = [
        ("1️⃣", "Load & Preprocess", "Download HSI dataset, normalize, apply PCA for dimensionality reduction"),
        ("2️⃣", "Extract 3D Patches", "Extract spatial-spectral patches around each labeled pixel"),
        ("3️⃣", "Train Hybrid Model", "Pre-train 3D-CNN, extract features, train SVM on deep features"),
        ("4️⃣", "Classify & Analyze", "Use trained model to classify new HSI data with detailed analysis"),
    ]
    for col, (icon, title, desc) in zip([col1, col2, col3, col4], steps):
        with col:
            st.markdown(f"""
            <div class="metric-card" style="min-height: 160px;">
                <div style="font-size: 2rem;">{icon}</div>
                <div style="color: #e2e8f0; font-weight: 600; margin: 0.5rem 0;">{title}</div>
                <div style="color: #8892b0; font-size: 0.85rem;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════
# PAGE: TRAIN MODEL
# ═══════════════════════════════════════════════════════════════

elif page == "🧠 Train Model":
    st.markdown('<div class="section-header">🧠 Train Hybrid 3D-CNN + SVM Model</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 📦 Dataset Configuration")
        dataset_name = st.selectbox(
            "Select Dataset",
            list(DATASET_CONFIG.keys()),
            help="Choose a standard HSI benchmark dataset",
        )

        dinfo = DATASET_CONFIG[dataset_name]
        st.info(f"📊 **{dataset_name}** — {dinfo['num_classes']} classes")

        test_size = st.slider(
            "Test Split Ratio", 0.1, 0.5, 0.2, 0.05,
            help="Fraction of data used for testing",
        )

    with col2:
        st.markdown("#### 🔧 Model Hyperparameters")

        n_components = st.slider(
            "PCA Components", 5, 60, 15, 5,
            help="Number of principal components for spectral reduction",
        )
        patch_size = st.select_slider(
            "Patch Size", options=[7, 9, 11, 15, 19, 25], value=11,
            help="Spatial window size for 3D patches (must be odd)",
        )
        cnn_epochs = st.slider(
            "CNN Training Epochs", 10, 200, 50, 10,
            help="Number of epochs for CNN pre-training",
        )
        batch_size = st.select_slider(
            "Batch Size", options=[32, 64, 128, 256, 512], value=128,
        )
        learning_rate = st.select_slider(
            "Learning Rate",
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
            value=0.001,
        )

    st.markdown("#### 🔷 SVM Configuration")
    svm_col1, svm_col2 = st.columns(2)
    with svm_col1:
        svm_kernel = st.selectbox("SVM Kernel", ["rbf", "linear", "poly"], index=0)
    with svm_col2:
        svm_C = st.select_slider(
            "SVM Regularization (C)",
            options=[0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0],
            value=100.0,
        )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # Train button
    if st.button("🚀 Start Training", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()
        log_container = st.container()

        def update_progress(message, percent):
            progress_bar.progress(min(percent / 100, 1.0))
            status_text.markdown(
                f'<span class="status-badge status-training">⏳ {message}</span>',
                unsafe_allow_html=True,
            )

        try:
            with st.spinner("Training in progress..."):
                result = train_full_pipeline(
                    dataset_name=dataset_name,
                    n_components=n_components,
                    patch_size=patch_size,
                    test_size=test_size,
                    cnn_epochs=cnn_epochs,
                    batch_size=batch_size,
                    learning_rate=learning_rate,
                    svm_kernel=svm_kernel,
                    svm_C=svm_C,
                    callback=update_progress,
                )

            # Store in session
            st.session_state.model = result["model"]
            st.session_state.results = result["results"]
            st.session_state.preprocessed = result["preprocessed"]
            st.session_state.dataset_config = result["dataset_config"]
            st.session_state.training_complete = True
            st.session_state.model_dir = result["save_dir"]

            progress_bar.progress(1.0)
            status_text.markdown(
                '<span class="status-badge status-ready">✅ Training Complete!</span>',
                unsafe_allow_html=True,
            )

            # Show quick results
            st.balloons()

            res = result["results"]
            rcol1, rcol2, rcol3, rcol4 = st.columns(4)

            with rcol1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{res['overall_accuracy']:.1f}%</div>
                    <div class="metric-label">Overall Accuracy</div>
                </div>
                """, unsafe_allow_html=True)

            with rcol2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{res['average_accuracy']:.1f}%</div>
                    <div class="metric-label">Average Accuracy</div>
                </div>
                """, unsafe_allow_html=True)

            with rcol3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{res['kappa']:.4f}</div>
                    <div class="metric-label">Kappa Coefficient</div>
                </div>
                """, unsafe_allow_html=True)

            with rcol4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{result['training_time']:.0f}s</div>
                    <div class="metric-label">Training Time</div>
                </div>
                """, unsafe_allow_html=True)

            st.success(f"Model saved to: `{result['save_dir']}`")

        except Exception as e:
            progress_bar.empty()
            status_text.markdown(
                f'<span class="status-badge status-error">❌ Error: {e}</span>',
                unsafe_allow_html=True,
            )
            st.error(f"Training failed: {e}")
            raise

    # Load existing model
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    st.markdown("#### 📂 Or Load a Saved Model")

    if os.path.exists("saved_models"):
        saved_dirs = []
        for name in os.listdir("saved_models"):
            path = os.path.join("saved_models", name)
            if os.path.isdir(path) and os.path.exists(
                os.path.join(path, "model_metadata.pkl")
            ):
                saved_dirs.append(name)

        if saved_dirs:
            selected_model = st.selectbox("Select Saved Model", saved_dirs)
            if st.button("📥 Load Model", use_container_width=True):
                model_path = os.path.join("saved_models", selected_model)
                try:
                    model, config, scaler, pca_model = load_trained_model(model_path)
                    st.session_state.model = model
                    st.session_state.model_dir = model_path
                    st.session_state.training_complete = True

                    config_path = os.path.join(model_path, "preprocess_config.json")
                    with open(config_path) as f:
                        pconfig = json.load(f)
                    st.session_state.dataset_config = {
                        "class_names": pconfig.get("class_names", []),
                        "num_classes": pconfig["num_classes"],
                    }

                    st.success(f"Model loaded from `{model_path}`")
                    st.rerun()
                except Exception as e:
                    st.error(f"Failed to load model: {e}")
        else:
            st.info("No saved models found. Train a model first.")
    else:
        st.info("No saved models found. Train a model first.")


# ═══════════════════════════════════════════════════════════════
# PAGE: CLASSIFY IMAGE
# ═══════════════════════════════════════════════════════════════

elif page == "🔬 Classify Image":
    st.markdown('<div class="section-header">🔬 Classify Unknown Hyperspectral Image</div>',
                unsafe_allow_html=True)

    if not st.session_state.training_complete:
        st.warning("⚠️ Please train or load a model first from the 'Train Model' page.")
    else:
        st.markdown("""
        <div class="info-box">
            Upload a hyperspectral image file (<strong>.mat</strong> or <strong>.npy</strong>)
            to classify it using the trained hybrid 3D-CNN + SVM model.
            The image should have the format: <strong>Height × Width × Spectral Bands</strong>.
        </div>
        """, unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            "Upload Hyperspectral Image (.mat or .npy)",
            type=["mat", "npy"],
            help="Upload a 3D hyperspectral image cube",
        )

        if uploaded_file is not None:
            # Save uploaded file to temp location
            suffix = os.path.splitext(uploaded_file.name)[1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            try:
                data = load_custom_dataset(tmp_path)
                st.success(f"✅ Loaded: **{uploaded_file.name}** — Shape: {data.shape}")

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.metric("Height", data.shape[0])
                with c2:
                    st.metric("Width", data.shape[1])
                with c3:
                    st.metric("Spectral Bands", data.shape[2])

                # Show RGB composite
                st.markdown("#### 🖼️ False Color Composite")
                if data.shape[2] >= 3:
                    band_indices = [
                        min(data.shape[2] - 1, data.shape[2] // 4),
                        min(data.shape[2] - 1, data.shape[2] // 2),
                        min(data.shape[2] - 1, 3 * data.shape[2] // 4),
                    ]
                    rgb = data[:, :, band_indices]
                    rgb = (rgb - rgb.min()) / (rgb.max() - rgb.min() + 1e-8)

                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.imshow(rgb)
                    ax.set_title("False Color Composite (RGB)", fontsize=14)
                    ax.axis("off")
                    st.pyplot(fig)
                    plt.close(fig)

                # Classify button
                if st.button("🔍 Classify Image", type="primary",
                             use_container_width=True):
                    progress_bar = st.progress(0)
                    status_text = st.empty()

                    def classify_callback(msg, pct):
                        progress_bar.progress(min(pct / 100, 1.0))
                        status_text.text(msg)

                    model_dir = st.session_state.model_dir

                    try:
                        model, config, scaler, pca_model = load_trained_model(
                            model_dir
                        )

                        result = classify_hsi(
                            data, model, config, scaler, pca_model,
                            callback=classify_callback,
                        )

                        st.session_state.inference_result = result
                        progress_bar.progress(1.0)
                        status_text.text("Classification complete!")

                        # Show results
                        st.markdown('<div class="section-header">🗺️ Classification Result</div>',
                                    unsafe_allow_html=True)

                        class_names = result["class_names"]
                        cls_map = result["classification_map"]

                        fig = plot_classification_map(
                            cls_map, class_names,
                            title=f"Classification Map — {uploaded_file.name}"
                        )
                        st.pyplot(fig)
                        plt.close(fig)

                        # Class distribution
                        st.markdown("#### 📊 Class Distribution")
                        unique, counts = np.unique(cls_map, return_counts=True)
                        dist_fig = go.Figure(data=[
                            go.Pie(
                                labels=[class_names[u] if u < len(class_names)
                                        else f"Class {u}" for u in unique],
                                values=counts,
                                hole=0.4,
                                marker=dict(colors=HSI_COLORS[:len(unique)]),
                                textinfo="label+percent",
                                textfont=dict(size=11),
                            )
                        ])
                        dist_fig.update_layout(
                            title="Predicted Class Distribution",
                            template="plotly_dark",
                            height=450,
                        )
                        st.plotly_chart(dist_fig, use_container_width=True)

                        # Confidence map
                        st.markdown("#### 🎯 Prediction Confidence Map")
                        prob_map = result["probability_map"]
                        confidence = prob_map.max(axis=2)

                        conf_fig = go.Figure(data=go.Heatmap(
                            z=confidence,
                            colorscale="Viridis",
                            colorbar=dict(title="Confidence"),
                        ))
                        conf_fig.update_layout(
                            title="Pixel-wise Classification Confidence",
                            template="plotly_dark",
                            height=500,
                            yaxis=dict(scaleanchor="x", constrain="domain"),
                        )
                        st.plotly_chart(conf_fig, use_container_width=True)

                    except Exception as e:
                        st.error(f"Classification failed: {e}")
                        raise

            except Exception as e:
                st.error(f"Error loading file: {e}")
            finally:
                # Clean up temp file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        # Demo with known dataset
        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
        st.markdown("#### 🧪 Or Test with a Benchmark Dataset")
        demo_dataset = st.selectbox(
            "Select Demo Dataset",
            list(DATASET_CONFIG.keys()),
            key="demo_dataset",
        )

        if st.button("🧪 Run Demo Classification", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()

            def demo_callback(msg, pct):
                progress_bar.progress(min(pct / 100, 1.0))
                status_text.text(msg)

            try:
                demo_callback("Loading dataset...", 5)
                data, gt, dconfig = download_dataset(demo_dataset)

                model_dir = st.session_state.model_dir
                model, config, scaler, pca_model = load_trained_model(model_dir)

                result = classify_hsi(
                    data, model, config, scaler, pca_model,
                    callback=demo_callback,
                )

                # Show side-by-side comparison
                st.markdown('<div class="section-header">🗺️ Classification vs Ground Truth</div>',
                            unsafe_allow_html=True)

                fig = create_comparison_figure(
                    gt, result["classification_map"],
                    class_names=dconfig.get("class_names"),
                )
                st.pyplot(fig)
                plt.close(fig)

            except Exception as e:
                st.error(f"Demo classification failed: {e}")


# ═══════════════════════════════════════════════════════════════
# PAGE: RESULTS ANALYSIS
# ═══════════════════════════════════════════════════════════════

elif page == "📊 Results Analysis":
    st.markdown('<div class="section-header">📊 Detailed Results & Analysis</div>',
                unsafe_allow_html=True)

    if not st.session_state.training_complete or st.session_state.results is None:
        st.warning("⚠️ Please train a model first to see results.")
    else:
        results = st.session_state.results
        model = st.session_state.model
        preprocessed = st.session_state.preprocessed
        dataset_config = st.session_state.dataset_config

        # Key metrics
        st.markdown("#### 🏆 Performance Metrics")
        m1, m2, m3, m4 = st.columns(4)

        with m1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{results['overall_accuracy']:.2f}%</div>
                <div class="metric-label">Overall Accuracy (OA)</div>
            </div>
            """, unsafe_allow_html=True)

        with m2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{results['average_accuracy']:.2f}%</div>
                <div class="metric-label">Average Accuracy (AA)</div>
            </div>
            """, unsafe_allow_html=True)

        with m3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{results['kappa']:.4f}</div>
                <div class="metric-label">Cohen's Kappa (κ)</div>
            </div>
            """, unsafe_allow_html=True)

        with m4:
            n_classes = len(np.unique(results['predictions']))
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{n_classes}</div>
                <div class="metric-label">Classes Detected</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

        # Tabs for analysis
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📈 Training Curves", "📊 Per-Class Accuracy",
            "🔥 Confusion Matrix", "🌈 Spectral Analysis",
            "📑 Classification Report"
        ])

        with tab1:
            if model and model.training_history.get("train_loss"):
                fig = plot_training_history(model.training_history)
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Training history not available for loaded models.")

        with tab2:
            class_names = dataset_config.get("class_names",
                                              results.get("class_names", []))
            fig = plot_per_class_accuracy(
                results["per_class_accuracy"],
                class_names=class_names,
            )
            st.plotly_chart(fig, use_container_width=True)

        with tab3:
            class_names = dataset_config.get("class_names",
                                              results.get("class_names", []))
            fig = plot_confusion_matrix(
                results["confusion_matrix"],
                class_names=class_names,
            )
            st.pyplot(fig)
            plt.close(fig)

        with tab4:
            if preprocessed and "pca_data" in preprocessed:
                # PCA variance plot
                st.markdown("##### PCA Explained Variance")
                fig_pca = plot_pca_variance(preprocessed["explained_variance"])
                st.plotly_chart(fig_pca, use_container_width=True)

            st.info("Upload raw HSI data to view spectral signatures.")

        with tab5:
            st.markdown("##### Full Classification Report")
            st.code(results["classification_report"], language="text")

        # Ground truth vs Prediction comparison
        if preprocessed and "ground_truth" in preprocessed:
            st.markdown('<div class="section-header">🗺️ Ground Truth vs Prediction Map</div>',
                        unsafe_allow_html=True)

            gt = preprocessed["ground_truth"]
            preds = results["predictions"]
            y_test = preprocessed["y_test"]

            gt_col, pred_col = st.columns(2)

            with gt_col:
                fig_gt = plot_classification_map(
                    gt,
                    class_names=dataset_config.get("class_names"),
                    title="Ground Truth Map",
                )
                st.pyplot(fig_gt)
                plt.close(fig_gt)

            with pred_col:
                # Reconstruct prediction map from test results
                st.markdown("##### Test Set Predictions")
                st.markdown(f"""
                <div class="info-box">
                    Test samples: <strong>{len(preds)}</strong><br>
                    Correctly classified: <strong>{(preds == y_test).sum()}</strong> / {len(y_test)}<br>
                    Misclassified: <strong>{(preds != y_test).sum()}</strong>
                </div>
                """, unsafe_allow_html=True)

                # Error distribution
                errors_per_class = []
                class_names = dataset_config.get("class_names", [])
                for cls in range(len(class_names)):
                    mask = y_test == cls
                    if mask.sum() > 0:
                        cls_errors = (preds[mask] != y_test[mask]).sum()
                        errors_per_class.append(cls_errors)
                    else:
                        errors_per_class.append(0)

                if errors_per_class and class_names:
                    err_fig = go.Figure(data=[
                        go.Bar(
                            x=class_names[:len(errors_per_class)],
                            y=errors_per_class,
                            marker_color="#f56565",
                            text=errors_per_class,
                            textposition="auto",
                        )
                    ])
                    err_fig.update_layout(
                        title="Misclassifications per Class",
                        xaxis_title="Class",
                        yaxis_title="Number of Errors",
                        template="plotly_dark",
                        height=400,
                    )
                    err_fig.update_xaxes(tickangle=-45)
                    st.plotly_chart(err_fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════

st.markdown("""
<div class="footer">
    <strong>Hyperspectral Image Classification</strong> — Hybrid 3D-CNN + SVM<br>
    Final Year Major Project | Deep Learning for Remote Sensing<br>
    Built with PyTorch, scikit-learn & Streamlit
</div>
""", unsafe_allow_html=True)
