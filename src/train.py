"""
Training Pipeline
=================
Orchestrates the full training process: data loading, preprocessing,
CNN pre-training, feature extraction, and SVM training.
"""

import os
import sys
import json
import time
import numpy as np
import joblib

from src.dataset import download_dataset
from src.preprocessing import preprocess_pipeline
from src.model import HybridCNN3D_SVM


def train_full_pipeline(dataset_name: str = "Indian Pines",
                        n_components: int = 15,
                        patch_size: int = 11,
                        test_size: float = 0.2,
                        cnn_epochs: int = 50,
                        batch_size: int = 128,
                        learning_rate: float = 0.001,
                        svm_kernel: str = "rbf",
                        svm_C: float = 100.0,
                        save_dir: str = "saved_models",
                        data_dir: str = "data",
                        callback=None):
    """
    Run the complete training pipeline.

    Args:
        dataset_name: Name of the HSI dataset
        n_components: Number of PCA components
        patch_size: Spatial patch size for 3D-CNN
        test_size: Test set ratio
        cnn_epochs: Number of CNN pre-training epochs
        batch_size: Training batch size
        learning_rate: Learning rate for CNN
        svm_kernel: SVM kernel type
        svm_C: SVM regularization parameter
        save_dir: Directory to save trained models
        data_dir: Directory for dataset storage
        callback: Optional progress callback

    Returns:
        dict with model, results, and metadata
    """
    start_time = time.time()

    # ==========================
    # Step 1: Load Dataset
    # ==========================
    if callback:
        callback("Loading dataset...", 5)
    data, ground_truth, dataset_config = download_dataset(dataset_name, data_dir)

    # ==========================
    # Step 2: Preprocess
    # ==========================
    if callback:
        callback("Preprocessing data...", 15)
    preprocessed = preprocess_pipeline(
        data, ground_truth,
        n_components=n_components,
        patch_size=patch_size,
        test_size=test_size,
    )

    X_train = preprocessed["X_train"]
    X_test = preprocessed["X_test"]
    y_train = preprocessed["y_train"]
    y_test = preprocessed["y_test"]
    num_classes = preprocessed["num_classes"]

    # Use some training data as validation
    val_size = int(0.15 * len(X_train))
    X_val = X_train[:val_size]
    y_val = y_train[:val_size]
    X_train_actual = X_train[val_size:]
    y_train_actual = y_train[val_size:]

    # ==========================
    # Step 3: Build Model
    # ==========================
    if callback:
        callback("Building model...", 25)

    model = HybridCNN3D_SVM(
        in_channels=n_components,
        n_classes=num_classes,
        patch_size=patch_size,
        svm_kernel=svm_kernel,
        svm_C=svm_C,
    )

    print(f"\n  Device: {model.device}")
    total_params = sum(p.numel() for p in model.cnn.parameters())
    print(f"  CNN Parameters: {total_params:,}")

    # ==========================
    # Step 4: Pre-train CNN
    # ==========================
    def cnn_callback(epoch, metrics):
        if callback:
            progress = 25 + int(55 * (epoch + 1) / cnn_epochs)
            callback(
                f"Training CNN... Epoch {epoch+1}/{cnn_epochs} "
                f"Acc: {metrics['train_acc']:.1f}%",
                min(progress, 80),
            )

    model.pretrain_cnn(
        X_train_actual, y_train_actual,
        X_val=X_val, y_val=y_val,
        epochs=cnn_epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        callback=cnn_callback,
    )

    # ==========================
    # Step 5: Train SVM
    # ==========================
    if callback:
        callback("Training SVM on CNN features...", 85)

    model.train_svm(X_train, y_train)

    # ==========================
    # Step 6: Evaluate
    # ==========================
    if callback:
        callback("Evaluating model...", 90)

    results = model.evaluate(
        X_test, y_test,
        class_names=dataset_config.get("class_names"),
    )

    # ==========================
    # Step 7: Save Model
    # ==========================
    if callback:
        callback("Saving model...", 95)

    dataset_save_dir = os.path.join(save_dir, dataset_name.replace(" ", "_"))
    model.save_model(dataset_save_dir)

    # Save preprocessing config
    preprocess_config = {
        "dataset_name": dataset_name,
        "n_components": n_components,
        "patch_size": patch_size,
        "num_classes": num_classes,
        "class_names": dataset_config.get("class_names", []),
        "data_shape": list(data.shape),
    }
    config_path = os.path.join(dataset_save_dir, "preprocess_config.json")
    with open(config_path, "w") as f:
        json.dump(preprocess_config, f, indent=2)

    # Save scaler and PCA
    joblib.dump(preprocessed["scaler"],
                os.path.join(dataset_save_dir, "scaler.pkl"))
    joblib.dump(preprocessed["pca_model"],
                os.path.join(dataset_save_dir, "pca_model.pkl"))

    elapsed = time.time() - start_time
    print(f"\n  Total training time: {elapsed:.1f}s")

    if callback:
        callback("Training complete!", 100)

    return {
        "model": model,
        "results": results,
        "preprocessed": preprocessed,
        "dataset_config": dataset_config,
        "training_time": elapsed,
        "save_dir": dataset_save_dir,
    }


if __name__ == "__main__":
    result = train_full_pipeline(
        dataset_name="Indian Pines",
        n_components=30,
        patch_size=25,
        cnn_epochs=100,
        batch_size=64,
    )

    print(f"\nOverall Accuracy: {result['results']['overall_accuracy']:.2f}%")
    print(f"Average Accuracy: {result['results']['average_accuracy']:.2f}%")
    print(f"Kappa: {result['results']['kappa']:.4f}")
