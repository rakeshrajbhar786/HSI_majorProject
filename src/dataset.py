"""
Dataset Downloader and Loader for Hyperspectral Image Datasets
==============================================================
Supports: Indian Pines, Pavia University, Salinas Valley
Auto-downloads from standard academic sources.
"""

import os
import ssl
import urllib.request
import numpy as np
from scipy.io import loadmat

DATASET_CONFIG = {
    "Indian Pines": {
        "data_url": "https://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
        "gt_url": "https://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat",
        "data_key": "indian_pines_corrected",
        "gt_key": "indian_pines_gt",
        "num_classes": 16,
        "class_names": [
            "Alfalfa", "Corn-notill", "Corn-mintill", "Corn",
            "Grass-pasture", "Grass-trees", "Grass-pasture-mowed",
            "Hay-windrowed", "Oats", "Soybean-notill", "Soybean-mintill",
            "Soybean-clean", "Wheat", "Woods",
            "Buildings-Grass-Trees-Drives", "Stone-Steel-Towers"
        ],
    },
    "Pavia University": {
        "data_url": "https://www.ehu.eus/ccwintco/uploads/e/ee/PaviaU.mat",
        "gt_url": "https://www.ehu.eus/ccwintco/uploads/5/50/PaviaU_gt.mat",
        "data_key": "paviaU",
        "gt_key": "paviaU_gt",
        "num_classes": 9,
        "class_names": [
            "Asphalt", "Meadows", "Gravel", "Trees", "Painted metal sheets",
            "Bare Soil", "Bitumen", "Self-Blocking Bricks", "Shadows"
        ],
    },
    "Salinas": {
        "data_url": "https://www.ehu.eus/ccwintco/uploads/a/a3/Salinas_corrected.mat",
        "gt_url": "https://www.ehu.eus/ccwintco/uploads/f/fa/Salinas_gt.mat",
        "data_key": "salinas_corrected",
        "gt_key": "salinas_gt",
        "num_classes": 16,
        "class_names": [
            "Brocoli_green_weeds_1", "Brocoli_green_weeds_2", "Fallow",
            "Fallow_rough_plow", "Fallow_smooth", "Stubble", "Celery",
            "Grapes_untrained", "Soil_vinyard_develop",
            "Corn_senesced_green_weeds", "Lettuce_romaine_4wk",
            "Lettuce_romaine_5wk", "Lettuce_romaine_6wk",
            "Lettuce_romaine_7wk", "Vinyard_untrained",
            "Vinyard_vertical_trellis"
        ],
    },
}


def _download_file(url: str, save_path: str, desc: str = "") -> None:
    """Download file with progress reporting and retry logic."""
    # Re-download if file is suspiciously small (likely truncated/corrupt)
    if os.path.exists(save_path) and os.path.getsize(save_path) > 100:
        print(f"  [✓] {desc} already exists ({os.path.getsize(save_path):,} bytes), skipping.")
        return
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"  [↓] Downloading {desc}...")

    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            ssl_ctx = ssl.create_default_context()
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE
            req = urllib.request.Request(url)
            with urllib.request.urlopen(req, context=ssl_ctx, timeout=120) as response:
                # Read in chunks to handle IncompleteRead
                chunks = []
                while True:
                    try:
                        chunk = response.read(1024 * 1024)  # 1 MB chunks
                        if not chunk:
                            break
                        chunks.append(chunk)
                    except urllib.error.URLError:
                        break
                data = b"".join(chunks)

            if len(data) < 100:
                raise RuntimeError(f"Downloaded file too small ({len(data)} bytes)")

            with open(save_path, "wb") as out_file:
                out_file.write(data)
            print(f"  [✓] Downloaded {desc} ({len(data):,} bytes)")
            return

        except Exception as e:
            print(f"  [!] Attempt {attempt}/{max_retries} failed: {e}")
            if os.path.exists(save_path):
                os.remove(save_path)
            if attempt == max_retries:
                raise RuntimeError(
                    f"Failed to download {desc} from {url} after {max_retries} attempts. "
                    f"Please download manually and place at {save_path}.\nError: {e}"
                )


def download_dataset(dataset_name: str, data_dir: str = "data") -> tuple:
    """
    Download and load a hyperspectral dataset.

    Args:
        dataset_name: One of 'Indian Pines', 'Pavia University', 'Salinas'
        data_dir: Directory to store downloaded files

    Returns:
        (data, ground_truth, config) tuple
    """
    if dataset_name not in DATASET_CONFIG:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. "
            f"Available: {list(DATASET_CONFIG.keys())}"
        )

    config = DATASET_CONFIG[dataset_name]
    safe_name = dataset_name.replace(" ", "_")
    dataset_dir = os.path.join(data_dir, safe_name)

    # Use original filenames from the URLs so manually placed files are found
    data_filename = config["data_url"].rsplit("/", 1)[-1]
    gt_filename = config["gt_url"].rsplit("/", 1)[-1]
    data_path = os.path.join(dataset_dir, data_filename)
    gt_path = os.path.join(dataset_dir, gt_filename)

    print(f"\n{'='*60}")
    print(f"  Loading Dataset: {dataset_name}")
    print(f"{'='*60}")

    _download_file(config["data_url"], data_path, f"{dataset_name} data")
    _download_file(config["gt_url"], gt_path, f"{dataset_name} ground truth")

    print(f"  [*] Loading .mat files...")
    data_mat = loadmat(data_path)
    gt_mat = loadmat(gt_path)

    data = data_mat[config["data_key"]].astype(np.float32)
    ground_truth = gt_mat[config["gt_key"]].astype(np.int64)

    print(f"  [✓] Data shape: {data.shape}")
    print(f"  [✓] Ground truth shape: {ground_truth.shape}")
    print(f"  [✓] Number of classes: {config['num_classes']}")
    print(f"  [✓] Spectral bands: {data.shape[2]}")
    print(f"{'='*60}\n")

    return data, ground_truth, config


def load_custom_dataset(file_path: str) -> np.ndarray:
    """
    Load a custom hyperspectral dataset from .mat or .npy file.

    Args:
        file_path: Path to the .mat or .npy file

    Returns:
        Hyperspectral data array (H x W x Bands)
    """
    ext = os.path.splitext(file_path)[1].lower()

    if ext == ".mat":
        mat_data = loadmat(file_path)
        # Find the largest array in the .mat file (likely the HSI data)
        data_key = None
        max_size = 0
        for key in mat_data:
            if not key.startswith("__"):
                arr = mat_data[key]
                if hasattr(arr, "size") and arr.size > max_size:
                    max_size = arr.size
                    data_key = key
        if data_key is None:
            raise ValueError("No valid data found in .mat file")
        data = mat_data[data_key].astype(np.float32)

    elif ext == ".npy":
        data = np.load(file_path).astype(np.float32)

    else:
        raise ValueError(f"Unsupported file format: {ext}. Use .mat or .npy")

    if data.ndim != 3:
        raise ValueError(
            f"Expected 3D array (H x W x Bands), got {data.ndim}D with shape {data.shape}"
        )

    return data


def get_dataset_info(dataset_name: str) -> dict:
    """Get metadata about a dataset without loading it."""
    if dataset_name not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    return DATASET_CONFIG[dataset_name].copy()


def list_available_datasets() -> list:
    """List all available datasets."""
    return list(DATASET_CONFIG.keys())
