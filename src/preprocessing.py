"""
Data Preprocessing Pipeline for Hyperspectral Images
=====================================================
Includes: Normalization, PCA dimensionality reduction,
patch extraction, and train/test splitting.
"""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split


def normalize_data(data: np.ndarray, method: str = "standard") -> np.ndarray:
    """
    Normalize hyperspectral data.

    Args:
        data: Input HSI data (H x W x Bands)
        method: 'standard' (zero mean, unit variance) or 'minmax' (0-1 range)

    Returns:
        Normalized data (H x W x Bands)
    """
    h, w, bands = data.shape
    data_2d = data.reshape(-1, bands)

    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    data_normalized = scaler.fit_transform(data_2d)
    return data_normalized.reshape(h, w, bands), scaler


def apply_pca(data: np.ndarray, n_components: int = 30,
              whiten: bool = False) -> tuple:
    """
    Apply PCA for dimensionality reduction on spectral bands.

    Args:
        data: Input HSI data (H x W x Bands)
        n_components: Number of principal components to keep
        whiten: Whether to whiten the components

    Returns:
        (reduced_data, pca_model, explained_variance_ratio)
    """
    h, w, bands = data.shape
    data_2d = data.reshape(-1, bands)

    n_components = min(n_components, bands, data_2d.shape[0])

    pca = PCA(n_components=n_components, whiten=whiten)
    data_reduced = pca.fit_transform(data_2d)
    data_reduced = data_reduced.reshape(h, w, n_components)

    explained_var = np.sum(pca.explained_variance_ratio_) * 100
    print(f"  [PCA] Reduced {bands} bands -> {n_components} components")
    print(f"  [PCA] Explained variance: {explained_var:.2f}%")

    return data_reduced, pca, pca.explained_variance_ratio_


def pad_with_zeros(data: np.ndarray, margin: int) -> np.ndarray:
    """Pad data with zeros on spatial dimensions."""
    return np.pad(
        data,
        ((margin, margin), (margin, margin), (0, 0)),
        mode="constant",
        constant_values=0,
    )


def extract_patches(data: np.ndarray, ground_truth: np.ndarray,
                    patch_size: int = 25, remove_zero_labels: bool = True):
    """
    Extract 3D patches around each labeled pixel.

    Args:
        data: HSI data (H x W x Bands)
        ground_truth: Ground truth labels (H x W)
        patch_size: Size of spatial patch (must be odd)
        remove_zero_labels: Whether to remove background (label 0) pixels

    Returns:
        (patches, labels) - patches shape: (N, patch_size, patch_size, Bands)
    """
    margin = patch_size // 2
    padded_data = pad_with_zeros(data, margin)

    h, w = ground_truth.shape

    # Vectorized extraction: find all labeled pixel coordinates at once
    if remove_zero_labels:
        rows, cols = np.where(ground_truth > 0)
    else:
        rows, cols = np.where(np.ones_like(ground_truth, dtype=bool))

    labels = ground_truth[rows, cols].astype(np.int64)

    # Pre-allocate array instead of appending to list
    n_samples = len(rows)
    bands = padded_data.shape[2]
    patches = np.empty((n_samples, patch_size, patch_size, bands), dtype=np.float32)

    for idx in range(n_samples):
        i, j = rows[idx], cols[idx]
        patches[idx] = padded_data[i:i + patch_size, j:j + patch_size, :]

    if remove_zero_labels:
        labels = labels - 1  # Convert to 0-indexed

    print(f"  [Patches] Extracted {len(patches)} patches of size "
          f"{patch_size}x{patch_size}x{data.shape[2]}")

    return patches, labels


def create_train_test_split(patches: np.ndarray, labels: np.ndarray,
                            test_size: float = 0.2,
                            random_state: int = 42,
                            stratify: bool = True):
    """
    Split data into training and testing sets.

    Args:
        patches: Patch data (N, H, W, Bands)
        labels: Labels (N,)
        test_size: Fraction of data for testing
        random_state: Random seed for reproducibility
        stratify: Whether to maintain class distribution

    Returns:
        (X_train, X_test, y_train, y_test)
    """
    stratify_labels = labels if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        patches, labels,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_labels,
    )

    print(f"  [Split] Training samples: {len(X_train)}")
    print(f"  [Split] Testing samples: {len(X_test)}")
    print(f"  [Split] Number of classes: {len(np.unique(labels))}")

    return X_train, X_test, y_train, y_test


def preprocess_pipeline(data: np.ndarray, ground_truth: np.ndarray,
                        n_components: int = 30, patch_size: int = 25,
                        test_size: float = 0.2, normalize: str = "standard"):
    """
    Full preprocessing pipeline.

    Args:
        data: Raw HSI data (H x W x Bands)
        ground_truth: Ground truth labels (H x W)
        n_components: Number of PCA components
        patch_size: Spatial patch size
        test_size: Test split ratio
        normalize: Normalization method

    Returns:
        dict with all preprocessed data and metadata
    """
    print("\n" + "=" * 60)
    print("  PREPROCESSING PIPELINE")
    print("=" * 60)

    # Step 1: Normalize
    print("\n  Step 1: Normalizing data...")
    data_norm, scaler = normalize_data(data, method=normalize)

    # Step 2: PCA
    print("\n  Step 2: Applying PCA...")
    data_pca, pca_model, explained_var = apply_pca(
        data_norm, n_components=n_components
    )

    # Step 3: Extract patches
    print("\n  Step 3: Extracting patches...")
    patches, labels = extract_patches(
        data_pca, ground_truth, patch_size=patch_size
    )

    # Step 4: Train/test split
    print("\n  Step 4: Creating train/test split...")
    X_train, X_test, y_train, y_test = create_train_test_split(
        patches, labels, test_size=test_size
    )

    print("\n" + "=" * 60)
    print("  PREPROCESSING COMPLETE")
    print("=" * 60 + "\n")

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "scaler": scaler,
        "pca_model": pca_model,
        "explained_variance": explained_var,
        "n_components": n_components,
        "patch_size": patch_size,
        "num_classes": len(np.unique(labels)),
        "data_shape": data.shape,
        "pca_data": data_pca,
        "ground_truth": ground_truth,
    }
