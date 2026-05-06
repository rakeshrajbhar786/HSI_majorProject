"""
Inference Pipeline
==================
Handles classification of unknown/new hyperspectral images
using the trained hybrid 3D-CNN + SVM model.
"""

import os
import json
import numpy as np
import joblib
from scipy.io import loadmat

from src.model import HybridCNN3D_SVM
from src.preprocessing import normalize_data, pad_with_zeros


def load_trained_model(model_dir: str) -> tuple:
    """
    Load a trained hybrid model and its preprocessing config.

    Args:
        model_dir: Path to saved model directory

    Returns:
        (model, config, scaler, pca_model)
    """
    config_path = os.path.join(model_dir, "preprocess_config.json")
    with open(config_path, "r") as f:
        config = json.load(f)

    model = HybridCNN3D_SVM(
        in_channels=config["n_components"],
        n_classes=config["num_classes"],
        patch_size=config["patch_size"],
    )
    model.load_model(model_dir)

    scaler = joblib.load(os.path.join(model_dir, "scaler.pkl"))
    pca_model = joblib.load(os.path.join(model_dir, "pca_model.pkl"))

    return model, config, scaler, pca_model


def classify_hsi(data: np.ndarray, model: HybridCNN3D_SVM,
                 config: dict, scaler, pca_model,
                 batch_size: int = 256,
                 callback=None) -> dict:
    """
    Classify an entire hyperspectral image.

    Args:
        data: HSI data (H x W x Bands)
        model: Trained hybrid model
        config: Preprocessing config
        scaler: Fitted scaler
        pca_model: Fitted PCA model
        batch_size: Batch size for inference
        callback: Progress callback

    Returns:
        dict with classification_map, probability_map, class_names
    """
    h, w, bands = data.shape
    patch_size = config["patch_size"]
    margin = patch_size // 2

    if callback:
        callback("Normalizing data...", 10)

    # Normalize using the same scaler
    data_2d = data.reshape(-1, bands)
    data_norm = scaler.transform(data_2d).reshape(h, w, bands)

    if callback:
        callback("Applying PCA...", 20)

    # Apply PCA
    data_2d_norm = data_norm.reshape(-1, bands)
    data_pca = pca_model.transform(data_2d_norm)
    n_components = data_pca.shape[1]
    data_pca = data_pca.reshape(h, w, n_components)

    if callback:
        callback("Extracting patches...", 30)

    # Pad data
    padded_data = pad_with_zeros(data_pca, margin)

    # Create patches for every pixel
    total_pixels = h * w
    classification_map = np.zeros((h, w), dtype=np.int64)
    probability_map = np.zeros((h, w, config["num_classes"]), dtype=np.float32)

    patches_batch = []
    coords_batch = []

    for i in range(h):
        for j in range(w):
            patch = padded_data[i:i + patch_size, j:j + patch_size, :]
            patches_batch.append(patch)
            coords_batch.append((i, j))

            if len(patches_batch) >= batch_size:
                _process_batch(
                    patches_batch, coords_batch, model,
                    classification_map, probability_map,
                )
                patches_batch = []
                coords_batch = []

                if callback:
                    processed = i * w + j + 1
                    progress = 30 + int(65 * processed / total_pixels)
                    callback(
                        f"Classifying... {processed}/{total_pixels} pixels",
                        min(progress, 95),
                    )

    # Process remaining patches
    if patches_batch:
        _process_batch(
            patches_batch, coords_batch, model,
            classification_map, probability_map,
        )

    if callback:
        callback("Classification complete!", 100)

    class_names = config.get("class_names", [
        f"Class {i}" for i in range(config["num_classes"])
    ])

    return {
        "classification_map": classification_map,
        "probability_map": probability_map,
        "class_names": class_names,
        "num_classes": config["num_classes"],
        "image_shape": (h, w),
    }


def _process_batch(patches_batch, coords_batch, model,
                   classification_map, probability_map):
    """Process a batch of patches and update maps."""
    patches_arr = np.array(patches_batch, dtype=np.float32)
    preds = model.predict(patches_arr)
    probs = model.predict_proba(patches_arr)

    for idx, (i, j) in enumerate(coords_batch):
        classification_map[i, j] = preds[idx]
        probability_map[i, j] = probs[idx]


def classify_from_file(file_path: str, model_dir: str,
                       callback=None) -> dict:
    """
    Classify an HSI from a file using a saved model.

    Args:
        file_path: Path to .mat or .npy file
        model_dir: Path to saved model directory
        callback: Progress callback

    Returns:
        Classification results dict
    """
    from src.dataset import load_custom_dataset

    if callback:
        callback("Loading model...", 5)
    model, config, scaler, pca_model = load_trained_model(model_dir)

    if callback:
        callback("Loading data...", 10)
    data = load_custom_dataset(file_path)
    print(f"  Loaded data shape: {data.shape}")

    return classify_hsi(data, model, config, scaler, pca_model,
                       callback=callback)
