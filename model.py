"""Model factory. PyTorch CNN is preferred for invariant handwriting recognition;
TensorFlow and scikit-learn MLP remain supported fallbacks.
"""
import os
import numpy as np


def torch_available():
    try:
        import torch  # noqa
        return True
    except Exception:
        return False


def tensorflow_available():
    try:
        import tensorflow as tf  # noqa
        from tensorflow import keras  # noqa
        return True
    except Exception:
        return False


if torch_available():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DigitCNNNet(nn.Module):
        """Compact 2D Convolutional Neural Network for 28x28 handwritten digits."""
        def __init__(self):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Dropout2d(0.15),

                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
                nn.Dropout2d(0.20),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(64 * 7 * 7, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.30),
                nn.Linear(128, 10),
            )

        def forward(self, x):
            return self.classifier(self.features(x))

    class DigitCNNClassifier:
        """Sklearn-compatible wrapper around DigitCNNNet with optional TTA."""
        def __init__(self, net=None):
            self.net = net if net is not None else DigitCNNNet()
            self.n_features_in_ = 784

        def _to_tensor(self, x):
            arr = np.asarray(x, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr.reshape(-1, 1, 28, 28)
            elif arr.ndim == 3:
                arr = arr.reshape(-1, 1, 28, 28)
            return torch.from_numpy(arr)

        def _tta_variants(self, tensor_batch):
            """Generate slight rotation/shift variants for robust single-digit inference."""
            variants = [tensor_batch]
            for angle_deg in (-8.0, 8.0):
                rad = angle_deg * np.pi / 180.0
                c, s = np.cos(rad), np.sin(rad)
                theta = torch.tensor([[[c, -s, 0.0], [s, c, 0.0]]], dtype=torch.float32)
                theta = theta.repeat(tensor_batch.size(0), 1, 1)
                grid = F.affine_grid(theta, tensor_batch.size(), align_corners=False)
                variants.append(F.grid_sample(tensor_batch, grid, align_corners=False))
            return variants

        def predict_proba(self, x, use_tta=None):
            self.net.eval()
            t = self._to_tensor(x)
            if use_tta is None:
                use_tta = (t.size(0) <= 16)

            probs_list = []
            batch_size = 512
            with torch.no_grad():
                for i in range(0, t.size(0), batch_size):
                    batch = t[i:i + batch_size]
                    if use_tta:
                        variants = self._tta_variants(batch)
                        logits = sum(self.net(v) for v in variants) / len(variants)
                    else:
                        logits = self.net(batch)
                    probs_list.append(F.softmax(logits, dim=1).cpu().numpy())
            return np.vstack(probs_list)

        def predict(self, x):
            return self.predict_proba(x).argmax(axis=1)


def build_model():
    if torch_available():
        return DigitCNNClassifier()
    if tensorflow_available():
        from tensorflow import keras
        return keras.Sequential([
            keras.layers.Input(shape=(784,)),
            keras.layers.Dense(128, activation='relu'),
            keras.layers.Dense(64, activation='relu'),
            keras.layers.Dense(10, activation='softmax')])
    from sklearn.neural_network import MLPClassifier
    return MLPClassifier(hidden_layer_sizes=(128, 64), activation='relu', solver='adam',
                         batch_size=128, max_iter=25, random_state=42, verbose=False,
                         early_stopping=False)


def save_model(model, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    if torch_available() and hasattr(model, 'net'):
        pt_path = os.path.splitext(path)[0] + '.pt'
        torch.save({'state_dict': model.net.state_dict()}, pt_path)
    elif tensorflow_available() and hasattr(model, 'save'):
        model.save(path)
    else:
        import joblib
        joblib_path = os.path.splitext(path)[0] + '.joblib'
        joblib.dump(model, joblib_path)


def load_model(path):
    base = os.path.splitext(path)[0]
    pt_path = base + '.pt'
    keras_path = base + '.keras'
    joblib_path = base + '.joblib'

    if torch_available() and os.path.exists(pt_path):
        ckpt = torch.load(pt_path, map_location='cpu', weights_only=True)
        clf = DigitCNNClassifier()
        clf.net.load_state_dict(ckpt['state_dict'])
        clf.net.eval()
        return clf

    if tensorflow_available() and os.path.exists(keras_path):
        try:
            from tensorflow import keras
            return keras.models.load_model(keras_path)
        except Exception:
            pass

    if os.path.exists(joblib_path):
        import joblib
        return joblib.load(joblib_path)

    raise FileNotFoundError(f"No trained model found for base path '{base}' (.pt/.keras/.joblib)")
