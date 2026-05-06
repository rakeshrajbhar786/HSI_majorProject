"""
Visualization Utilities
=======================
Generates publication-quality plots for HSI classification results.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from matplotlib.colors import ListedColormap
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# Color palette for classification maps
HSI_COLORS = [
    "#e6194b", "#3cb44b", "#ffe119", "#4363d8", "#f58231",
    "#911eb4", "#42d4f4", "#f032e6", "#bfef45", "#fabed4",
    "#469990", "#dcbeff", "#9A6324", "#fffac8", "#800000",
    "#aaffc3", "#808000", "#ffd8b1", "#000075", "#a9a9a9",
]


def get_colormap(n_classes: int) -> ListedColormap:
    """Create a colormap for the given number of classes."""
    colors = HSI_COLORS[:n_classes]
    return ListedColormap(colors)


def plot_classification_map(classification_map: np.ndarray,
                            class_names: list = None,
                            title: str = "Classification Map") -> plt.Figure:
    """Generate a classification map figure."""
    n_classes = len(np.unique(classification_map))
    cmap = get_colormap(n_classes)

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    im = ax.imshow(classification_map, cmap=cmap, interpolation="nearest")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    ax.axis("off")

    if class_names:
        unique_classes = np.unique(classification_map)
        patches = [
            mpatches.Patch(color=HSI_COLORS[i % len(HSI_COLORS)], label=class_names[i])
            for i in unique_classes if i < len(class_names)
        ]
        ax.legend(handles=patches, bbox_to_anchor=(1.05, 1), loc="upper left",
                  fontsize=8, framealpha=0.9)

    fig.tight_layout()
    return fig


def plot_ground_truth(ground_truth: np.ndarray,
                      class_names: list = None,
                      title: str = "Ground Truth") -> plt.Figure:
    """Generate ground truth visualization."""
    return plot_classification_map(ground_truth, class_names, title)


def plot_confusion_matrix(cm: np.ndarray, class_names: list = None,
                          title: str = "Confusion Matrix") -> plt.Figure:
    """Generate confusion matrix heatmap."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 10))

    if class_names is None:
        class_names = [f"C{i}" for i in range(len(cm))]

    # Normalize
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    sns.heatmap(
        cm_norm, annot=True, fmt=".1f", cmap="YlOrRd",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cbar_kws={"label": "Accuracy (%)"},
        linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=16, fontweight="bold", pad=15)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    plt.setp(ax.get_yticklabels(), rotation=0, fontsize=9)

    fig.tight_layout()
    return fig


def plot_training_history(history: dict) -> plt.Figure:
    """Plot training loss and accuracy curves."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    ax1.plot(epochs, history["train_loss"], "b-", linewidth=2, label="Train Loss")
    if history.get("val_loss"):
        ax1.plot(epochs, history["val_loss"], "r--", linewidth=2, label="Val Loss")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training Loss", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], "b-", linewidth=2, label="Train Acc")
    if history.get("val_acc"):
        ax2.plot(epochs, history["val_acc"], "r--", linewidth=2, label="Val Acc")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Training Accuracy", fontsize=14, fontweight="bold")
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig


def plot_per_class_accuracy(per_class_acc: np.ndarray,
                            class_names: list = None) -> go.Figure:
    """Create interactive per-class accuracy bar chart with Plotly."""
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(per_class_acc))]

    colors = HSI_COLORS[:len(per_class_acc)]

    fig = go.Figure(data=[
        go.Bar(
            x=class_names,
            y=per_class_acc,
            marker_color=colors,
            text=[f"{acc:.1f}%" for acc in per_class_acc],
            textposition="auto",
            hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.2f}%<extra></extra>",
        )
    ])

    fig.update_layout(
        title=dict(text="Per-Class Classification Accuracy", font=dict(size=18)),
        xaxis_title="Class",
        yaxis_title="Accuracy (%)",
        yaxis=dict(range=[0, 105]),
        template="plotly_dark",
        height=450,
        margin=dict(b=100),
    )
    fig.update_xaxes(tickangle=-45)

    return fig


def plot_spectral_signature(data: np.ndarray, ground_truth: np.ndarray,
                            class_names: list = None,
                            max_classes: int = 8) -> go.Figure:
    """Plot mean spectral signatures for each class."""
    unique_classes = np.unique(ground_truth)
    unique_classes = unique_classes[unique_classes > 0][:max_classes]

    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(unique_classes) + 1)]

    fig = go.Figure()

    for cls in unique_classes:
        mask = ground_truth == cls
        mean_spectrum = data[mask].mean(axis=0)
        name = class_names[cls - 1] if cls <= len(class_names) else f"Class {cls}"

        fig.add_trace(go.Scatter(
            y=mean_spectrum,
            mode="lines",
            name=name,
            line=dict(width=2),
            hovertemplate="Band: %{x}<br>Reflectance: %{y:.4f}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text="Mean Spectral Signatures by Class", font=dict(size=18)),
        xaxis_title="Spectral Band",
        yaxis_title="Reflectance",
        template="plotly_dark",
        height=450,
        legend=dict(font=dict(size=10)),
    )

    return fig


def plot_pca_variance(explained_variance: np.ndarray) -> go.Figure:
    """Plot PCA explained variance ratio."""
    cumulative = np.cumsum(explained_variance) * 100
    individual = explained_variance * 100

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=list(range(1, len(individual) + 1)),
            y=individual,
            name="Individual",
            marker_color="#4363d8",
            opacity=0.7,
        ),
        secondary_y=False,
    )

    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(cumulative) + 1)),
            y=cumulative,
            name="Cumulative",
            line=dict(color="#e6194b", width=3),
            mode="lines+markers",
        ),
        secondary_y=True,
    )

    fig.update_layout(
        title=dict(text="PCA Explained Variance", font=dict(size=18)),
        xaxis_title="Principal Component",
        template="plotly_dark",
        height=400,
    )
    fig.update_yaxes(title_text="Individual Variance (%)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Variance (%)", secondary_y=True)

    return fig


def create_comparison_figure(ground_truth: np.ndarray,
                             classification_map: np.ndarray,
                             class_names: list = None) -> plt.Figure:
    """Side-by-side comparison of GT and classification."""
    n_classes = max(len(np.unique(ground_truth)), len(np.unique(classification_map)))
    cmap = get_colormap(n_classes)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    ax1.imshow(ground_truth, cmap=cmap, interpolation="nearest")
    ax1.set_title("Ground Truth", fontsize=14, fontweight="bold")
    ax1.axis("off")

    ax2.imshow(classification_map, cmap=cmap, interpolation="nearest")
    ax2.set_title("Predicted Classification", fontsize=14, fontweight="bold")
    ax2.axis("off")

    if class_names:
        unique_classes = np.unique(ground_truth)
        patches = [
            mpatches.Patch(color=HSI_COLORS[i % len(HSI_COLORS)], label=class_names[i])
            for i in unique_classes if i < len(class_names)
        ]
        fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=9,
                   bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout()
    return fig
