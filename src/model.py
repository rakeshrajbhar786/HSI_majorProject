"""
Hybrid 3D-CNN + SVM Model for Hyperspectral Image Classification
================================================================
Architecture:
  - 3D-CNN: Extracts joint spatial-spectral features from HSI patches
  - SVM: Uses extracted deep features for robust classification

The 3D-CNN acts as a learned feature extractor, and SVM provides
superior generalization especially with limited training samples.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, cohen_kappa_score
)
import joblib
import os


class CNN3D_FeatureExtractor(nn.Module):
    """
    3D Convolutional Neural Network for spatial-spectral feature extraction.

    Architecture:
        Input -> Conv3D(8) -> BN -> ReLU -> Conv3D(16) -> BN -> ReLU ->
        Conv3D(32) -> BN -> ReLU -> Conv3D(64) -> BN -> ReLU ->
        AdaptiveAvgPool3D -> Flatten -> FC(256) -> ReLU -> Dropout ->
        FC(128) -> Feature Vector

    Also includes a classification head for pre-training.
    """

    def __init__(self, in_channels: int, n_classes: int, patch_size: int = 11):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            # Block 1: spatial-spectral conv
            nn.Conv3d(1, 16, kernel_size=(3, 3, 3), padding=(1, 0, 0)),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),

            # Block 2: deeper spectral + spatial
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=(1, 0, 0)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),

            # Block 3: spectral-only conv to compress bands
            nn.Conv3d(32, 64, kernel_size=(3, 1, 1), padding=0),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),

            # Global pooling — collapses all spatial & spectral dims
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )

        self.fc_features = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        # Classification head for pre-training
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(128, n_classes),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                nn.init.constant_(m.bias, 0)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 128-dim feature vector from input patch."""
        # x shape: (batch, 1, bands, patch_size, patch_size)
        x = self.feature_extractor(x)
        x = x.view(x.size(0), -1)
        x = self.fc_features(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with classification (for pre-training)."""
        features = self.extract_features(x)
        out = self.classifier(features)
        return out


class HybridCNN3D_SVM:
    """
    Hybrid model combining 3D-CNN feature extraction with SVM classification.

    Workflow:
        1. Pre-train 3D-CNN with classification head
        2. Extract features using trained 3D-CNN (without classification head)
        3. Train SVM on extracted features
        4. For inference: extract features with CNN, classify with SVM
    """

    def __init__(self, in_channels: int, n_classes: int, patch_size: int = 11,
                 svm_kernel: str = "rbf", svm_C: float = 100.0,
                 svm_gamma: str = "scale", device: str = None):
        self.n_classes = n_classes
        self.patch_size = patch_size
        self.in_channels = in_channels

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # 3D-CNN Feature Extractor
        self.cnn = CNN3D_FeatureExtractor(
            in_channels=in_channels,
            n_classes=n_classes,
            patch_size=patch_size,
        ).to(self.device)

        # SVM Classifier — probability computed only at inference time
        self.svm = SVC(
            kernel=svm_kernel,
            C=svm_C,
            gamma=svm_gamma,
            decision_function_shape="ovr",
            cache_size=2000,
        )
        self._svm_params = dict(
            kernel=svm_kernel, C=svm_C, gamma=svm_gamma,
        )

        self.is_cnn_trained = False
        self.is_svm_trained = False
        self.training_history = {"train_loss": [], "train_acc": [],
                                  "val_loss": [], "val_acc": []}

    def _prepare_input(self, patches: np.ndarray) -> torch.Tensor:
        """Convert patches (N, H, W, Bands) to model input (N, 1, Bands, H, W)."""
        # Rearrange: (N, H, W, B) -> (N, 1, B, H, W)
        x = np.transpose(patches, (0, 3, 1, 2))
        x = x[:, np.newaxis, :, :, :]  # Add channel dim
        return torch.FloatTensor(x)

    def pretrain_cnn(self, X_train: np.ndarray, y_train: np.ndarray,
                     X_val: np.ndarray = None, y_val: np.ndarray = None,
                     epochs: int = 100, batch_size: int = 64,
                     learning_rate: float = 0.001, weight_decay: float = 1e-4,
                     patience: int = 15, callback=None):
        """
        Pre-train the 3D-CNN with classification head.

        Args:
            X_train: Training patches (N, H, W, Bands)
            y_train: Training labels (N,)
            X_val: Validation patches
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            weight_decay: L2 regularization
            patience: Early stopping patience
            callback: Optional callback function(epoch, metrics_dict)
        """
        print("\n" + "=" * 60)
        print("  PHASE 1: Pre-training 3D-CNN")
        print("=" * 60)

        self.cnn.train()
        optimizer = torch.optim.Adam(
            self.cnn.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5,
        )
        criterion = nn.CrossEntropyLoss()

        X_train_tensor = self._prepare_input(X_train)
        y_train_tensor = torch.LongTensor(y_train)

        if X_val is not None:
            X_val_tensor = self._prepare_input(X_val)
            y_val_tensor = torch.LongTensor(y_val)

        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        n_samples = len(X_train_tensor)
        n_batches = (n_samples + batch_size - 1) // batch_size

        self.training_history = {"train_loss": [], "train_acc": [],
                                  "val_loss": [], "val_acc": []}

        for epoch in range(epochs):
            self.cnn.train()
            epoch_loss = 0.0
            correct = 0
            total = 0

            # Shuffle data
            indices = np.random.permutation(n_samples)

            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n_samples)
                batch_indices = indices[start:end]

                batch_x = X_train_tensor[batch_indices].to(self.device)
                batch_y = y_train_tensor[batch_indices].to(self.device)

                optimizer.zero_grad()
                outputs = self.cnn(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.cnn.parameters(), max_norm=1.0)
                optimizer.step()

                epoch_loss += loss.item() * len(batch_indices)
                _, predicted = outputs.max(1)
                total += len(batch_indices)
                correct += predicted.eq(batch_y).sum().item()

            train_loss = epoch_loss / total
            train_acc = 100.0 * correct / total
            self.training_history["train_loss"].append(train_loss)
            self.training_history["train_acc"].append(train_acc)

            # Validation
            val_loss = 0.0
            val_acc = 0.0
            if X_val is not None:
                self.cnn.eval()
                with torch.no_grad():
                    val_outputs = []
                    val_losses = []
                    for i in range(0, len(X_val_tensor), batch_size):
                        vx = X_val_tensor[i:i+batch_size].to(self.device)
                        vy = y_val_tensor[i:i+batch_size].to(self.device)
                        vo = self.cnn(vx)
                        vl = criterion(vo, vy)
                        val_losses.append(vl.item() * len(vx))
                        val_outputs.append((vo, vy))

                    val_loss = sum(val_losses) / len(X_val_tensor)
                    val_correct = sum(
                        o.max(1)[1].eq(y).sum().item()
                        for o, y in val_outputs
                    )
                    val_acc = 100.0 * val_correct / len(X_val_tensor)

                self.training_history["val_loss"].append(val_loss)
                self.training_history["val_acc"].append(val_acc)
                scheduler.step(val_loss)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = {
                        k: v.clone() for k, v in self.cnn.state_dict().items()
                    }
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    print(f"  [!] Early stopping at epoch {epoch + 1}")
                    break

            if (epoch + 1) % 5 == 0 or epoch == 0:
                msg = (f"  Epoch [{epoch+1:3d}/{epochs}] "
                       f"Loss: {train_loss:.4f} Acc: {train_acc:.2f}%")
                if X_val is not None:
                    msg += f" | Val Loss: {val_loss:.4f} Val Acc: {val_acc:.2f}%"
                print(msg)

            if callback:
                callback(epoch, {
                    "train_loss": train_loss, "train_acc": train_acc,
                    "val_loss": val_loss, "val_acc": val_acc,
                    "epoch": epoch + 1, "total_epochs": epochs,
                })

        # Restore best model
        if best_model_state is not None:
            self.cnn.load_state_dict(best_model_state)

        self.is_cnn_trained = True
        print(f"  [✓] CNN pre-training complete. Best val loss: {best_val_loss:.4f}")

    def extract_features(self, patches: np.ndarray,
                         batch_size: int = 256) -> np.ndarray:
        """
        Extract features from patches using the trained 3D-CNN.

        Args:
            patches: Input patches (N, H, W, Bands)
            batch_size: Batch size for inference

        Returns:
            Feature vectors (N, 128)
        """
        self.cnn.eval()
        X_tensor = self._prepare_input(patches)
        features = []

        with torch.no_grad():
            for i in range(0, len(X_tensor), batch_size):
                batch = X_tensor[i:i + batch_size].to(self.device)
                feat = self.cnn.extract_features(batch)
                features.append(feat.cpu().numpy())

        return np.concatenate(features, axis=0)

    def train_svm(self, X_train: np.ndarray, y_train: np.ndarray,
                  callback=None):
        """
        Train SVM on features extracted by the 3D-CNN.

        Args:
            X_train: Training patches (N, H, W, Bands)
            y_train: Training labels (N,)
            callback: Optional callback
        """
        print("\n" + "=" * 60)
        print("  PHASE 2: Training SVM on CNN Features")
        print("=" * 60)

        print("  [*] Extracting features from training data...")
        train_features = self.extract_features(X_train)
        print(f"  [✓] Feature shape: {train_features.shape}")

        print("  [*] Training SVM classifier...")
        if callback:
            callback(-1, {"status": "Training SVM..."})

        self.svm.fit(train_features, y_train)
        self.is_svm_trained = True

        train_pred = self.svm.predict(train_features)
        train_acc = accuracy_score(y_train, train_pred) * 100
        print(f"  [✓] SVM training accuracy: {train_acc:.2f}%")

        if callback:
            callback(-1, {"status": "SVM training complete",
                         "train_acc": train_acc})

    def predict(self, patches: np.ndarray, batch_size: int = 256) -> np.ndarray:
        """Predict labels for input patches using CNN features + SVM."""
        features = self.extract_features(patches, batch_size)
        return self.svm.predict(features)

    def predict_proba(self, patches: np.ndarray,
                      batch_size: int = 256) -> np.ndarray:
        """Predict class probabilities using decision function scores."""
        features = self.extract_features(patches, batch_size)
        # Use decision_function + softmax approximation (much faster than probability=True)
        decision = self.svm.decision_function(features)
        if decision.ndim == 1:
            # Binary case
            probs = 1.0 / (1.0 + np.exp(-decision))
            return np.column_stack([1 - probs, probs])
        # Multi-class: apply softmax to decision values
        exp_d = np.exp(decision - decision.max(axis=1, keepdims=True))
        return exp_d / exp_d.sum(axis=1, keepdims=True)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                 class_names: list = None) -> dict:
        """
        Evaluate the hybrid model on test data.

        Returns:
            dict with OA, AA, kappa, per-class accuracy, confusion matrix, report
        """
        print("\n" + "=" * 60)
        print("  MODEL EVALUATION")
        print("=" * 60)

        predictions = self.predict(X_test)
        probabilities = self.predict_proba(X_test)

        oa = accuracy_score(y_test, predictions) * 100
        kappa = cohen_kappa_score(y_test, predictions)
        cm = confusion_matrix(y_test, predictions)

        # Per-class accuracy
        per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
        aa = np.mean(per_class_acc)

        if class_names is None:
            class_names = [f"Class {i}" for i in range(self.n_classes)]

        report = classification_report(
            y_test, predictions,
            target_names=class_names[:len(np.unique(y_test))],
            digits=4,
        )

        print(f"\n  Overall Accuracy (OA):  {oa:.2f}%")
        print(f"  Average Accuracy (AA):  {aa:.2f}%")
        print(f"  Kappa Coefficient:      {kappa:.4f}")
        print(f"\n{report}")

        return {
            "overall_accuracy": oa,
            "average_accuracy": aa,
            "kappa": kappa,
            "confusion_matrix": cm,
            "per_class_accuracy": per_class_acc,
            "predictions": predictions,
            "probabilities": probabilities,
            "classification_report": report,
            "class_names": class_names,
        }

    def save_model(self, save_dir: str = "saved_models"):
        """Save both CNN and SVM models."""
        os.makedirs(save_dir, exist_ok=True)

        cnn_path = os.path.join(save_dir, "cnn_feature_extractor.pth")
        svm_path = os.path.join(save_dir, "svm_classifier.pkl")
        meta_path = os.path.join(save_dir, "model_metadata.pkl")

        torch.save(self.cnn.state_dict(), cnn_path)
        joblib.dump(self.svm, svm_path)
        joblib.dump({
            "n_classes": self.n_classes,
            "patch_size": self.patch_size,
            "in_channels": self.in_channels,
            "training_history": self.training_history,
            "is_cnn_trained": self.is_cnn_trained,
            "is_svm_trained": self.is_svm_trained,
        }, meta_path)

        print(f"  [✓] Model saved to {save_dir}/")
        return save_dir

    def load_model(self, save_dir: str = "saved_models"):
        """Load both CNN and SVM models."""
        cnn_path = os.path.join(save_dir, "cnn_feature_extractor.pth")
        svm_path = os.path.join(save_dir, "svm_classifier.pkl")
        meta_path = os.path.join(save_dir, "model_metadata.pkl")

        meta = joblib.load(meta_path)
        self.n_classes = meta["n_classes"]
        self.patch_size = meta["patch_size"]
        self.in_channels = meta["in_channels"]
        self.training_history = meta["training_history"]
        self.is_cnn_trained = meta["is_cnn_trained"]
        self.is_svm_trained = meta["is_svm_trained"]

        self.cnn = CNN3D_FeatureExtractor(
            in_channels=self.in_channels,
            n_classes=self.n_classes,
            patch_size=self.patch_size,
        ).to(self.device)
        self.cnn.load_state_dict(
            torch.load(cnn_path, map_location=self.device, weights_only=True)
        )
        self.cnn.eval()

        self.svm = joblib.load(svm_path)
        print(f"  [✓] Model loaded from {save_dir}/")
