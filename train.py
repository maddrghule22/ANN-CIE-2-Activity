import json, os, random, urllib.request
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from model import build_model, save_model, torch_available, tensorflow_available
from preprocessing import preprocess_array

SEED = 42
np.random.seed(SEED)
random.seed(SEED)
OUT = 'outputs'
os.makedirs(OUT, exist_ok=True)
os.makedirs('models', exist_ok=True)


def _augment_batch_torch(xb):
    """Apply realistic handwriting augmentations on-the-fly to a (B, 1, 28, 28) tensor:
    - Random rotation (+/- 22 deg)
    - Random slant/shear (+/- 17 deg)
    - Random scale (0.82x to 1.15x)
    - Random translation (+/- 12%)
    - Random stroke thickness (dilation / erosion) and contrast jitter
    """
    import torch
    import torch.nn.functional as F

    B = xb.size(0)
    angles = (torch.rand(B) * 44.0 - 22.0) * (np.pi / 180.0)
    shears = (torch.rand(B) * 34.0 - 17.0) * (np.pi / 180.0)
    scales = torch.rand(B) * 0.33 + 0.82
    tx = torch.rand(B) * 0.24 - 0.12
    ty = torch.rand(B) * 0.24 - 0.12

    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    tan_s = torch.tan(shears)

    # Inverse affine matrix (2x3) for grid_sample: Scale * Rotation * Shear + Translation
    m00 = (cos_a / scales)
    m01 = (-sin_a + cos_a * tan_s) / scales
    m10 = (sin_a / scales)
    m11 = (cos_a + sin_a * tan_s) / scales

    theta = torch.zeros((B, 2, 3), dtype=xb.dtype, device=xb.device)
    theta[:, 0, 0] = m00
    theta[:, 0, 1] = m01
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = m10
    theta[:, 1, 1] = m11
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    aug = F.grid_sample(xb, grid, mode='bilinear', padding_mode='zeros', align_corners=False)

    # Random stroke dilation (thicker marker) on 20% of samples
    dilate_mask = torch.rand(B) < 0.20
    if dilate_mask.any():
        aug[dilate_mask] = F.max_pool2d(aug[dilate_mask], kernel_size=3, stride=1, padding=1)

    # Random stroke erosion (thinner ballpoint pen) on 12% of samples
    erode_mask = (~dilate_mask) & (torch.rand(B) < 0.12)
    if erode_mask.any():
        aug[erode_mask] = -F.max_pool2d(-aug[erode_mask], kernel_size=3, stride=1, padding=1)

    # Slight contrast jitter
    contrast = torch.rand(B, 1, 1, 1) * 0.30 + 0.80
    aug = torch.clamp(aug * contrast, 0.0, 1.0)
    return aug


def _load_mnist():
    mnist_path = 'datasets/mnist.npz'
    os.makedirs('datasets', exist_ok=True)
    if not os.path.exists(mnist_path):
        print('Downloading MNIST dataset...')
        urllib.request.urlretrieve(
            'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',
            mnist_path
        )
    with np.load(mnist_path) as data:
        return (data['x_train'], data['y_train']), (data['x_test'], data['y_test'])


def main():
    (xtr_raw, ytr), (xte_raw, yte) = _load_mnist()
    xtr = preprocess_array(xtr_raw)
    xte = preprocess_array(xte_raw)

    print(f'Training on {len(xtr)} samples, testing on {len(xte)} samples...')
    m = build_model()
    history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}

    if torch_available() and hasattr(m, 'net'):
        import torch
        import torch.nn as nn
        from torch.utils.data import TensorDataset, DataLoader

        torch.manual_seed(SEED)
        backend = 'PyTorch Augmented CNN on MNIST (28x28, 784 features)'

        # 90/10 train/val split
        n_val = int(0.1 * len(xtr))
        perm = np.random.permutation(len(xtr))
        val_idx, tr_idx = perm[:n_val], perm[n_val:]

        x_tr_t = torch.from_numpy(xtr[tr_idx].reshape(-1, 1, 28, 28))
        y_tr_t = torch.from_numpy(ytr[tr_idx].astype(np.int64))
        x_val_t = torch.from_numpy(xtr[val_idx].reshape(-1, 1, 28, 28))
        y_val_t = torch.from_numpy(ytr[val_idx].astype(np.int64))

        train_loader = DataLoader(TensorDataset(x_tr_t, y_tr_t), batch_size=128, shuffle=True)
        val_loader = DataLoader(TensorDataset(x_val_t, y_val_t), batch_size=256, shuffle=False)

        epochs = 10
        optimizer = torch.optim.AdamW(m.net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        best_state = None

        for ep in range(1, epochs + 1):
            m.net.train()
            tr_loss, tr_correct, tr_total = 0.0, 0, 0
            for xb, yb in train_loader:
                xb_aug = _augment_batch_torch(xb)
                optimizer.zero_grad()
                logits = m.net(xb_aug)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                tr_loss += float(loss.item()) * xb.size(0)
                tr_correct += int((logits.argmax(1) == yb).sum().item())
                tr_total += xb.size(0)

            scheduler.step()

            m.net.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    logits = m.net(xb)
                    loss = criterion(logits, yb)
                    val_loss += float(loss.item()) * xb.size(0)
                    val_correct += int((logits.argmax(1) == yb).sum().item())
                    val_total += xb.size(0)

            ep_tr_loss = tr_loss / tr_total
            ep_tr_acc = tr_correct / tr_total
            ep_val_loss = val_loss / val_total
            ep_val_acc = val_correct / val_total

            history['loss'].append(ep_tr_loss)
            history['accuracy'].append(ep_tr_acc)
            history['val_loss'].append(ep_val_loss)
            history['val_accuracy'].append(ep_val_acc)

            if ep_val_acc >= best_val_acc:
                best_val_acc = ep_val_acc
                best_state = {k: v.clone() for k, v in m.net.state_dict().items()}

            print(f'Epoch {ep:02d}/{epochs} | loss: {ep_tr_loss:.4f} | acc: {ep_tr_acc:.4f} | val_acc: {ep_val_acc:.4f}', flush=True)

        if best_state is not None:
            m.net.load_state_dict(best_state)
        probs = m.predict_proba(xte, use_tta=False)
        arch_name = 'Conv(32x2)-Pool-Conv(64x2)-Pool-Dense(128)-Dense(10) CNN'

    elif tensorflow_available():
        backend = 'TensorFlow/Keras MNIST (28x28)'
        m.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        h = m.fit(xtr, ytr, validation_split=0.1, epochs=10, batch_size=64, verbose=1)
        history = {k: [float(v) for v in z] for k, z in h.history.items()}
        probs = m.predict(xte, verbose=0)
        arch_name = '128-64-10 MLP'
    else:
        backend = 'scikit-learn MLP on MNIST (28x28, 784 features)'
        m.fit(xtr, ytr)
        probs = m.predict_proba(xte)
        history = {
            'loss': [float(v) for v in getattr(m, 'loss_curve_', [])],
            'accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
        arch_name = '128-64-10 MLP'

    pred = probs.argmax(1)
    acc = float(accuracy_score(yte, pred))
    cm = confusion_matrix(yte, pred)

    np.savetxt(os.path.join(OUT, 'confusion_matrix.csv'), cm, fmt='%d', delimiter=',')

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Blues')
    fig.colorbar(im, ax=ax)
    ax.set_title('Confusion Matrix (MNIST Test Set)')
    ax.set_xlabel('Predicted Digit')
    ax.set_ylabel('Actual Digit')
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'confusion_matrix.png'), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    if history.get('accuracy'):
        ax.plot(history['accuracy'], label='Train Accuracy')
        ax.plot(history['val_accuracy'], label='Validation Accuracy')
        ax.set_ylabel('Accuracy')
    else:
        ax.plot(history['loss'], label='Training Loss', color='#1f77b4')
        ax.set_ylabel('Loss (Cross-Entropy)')
    ax.set_xlabel('Epoch / Iteration')
    ax.set_title('Training Convergence Curve')
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'training_curve.png'), dpi=150)
    plt.close(fig)

    with open(os.path.join(OUT, 'classification_report.txt'), 'w') as f:
        f.write(classification_report(yte, pred))

    results = {
        'backend': backend,
        'train_samples': len(xtr),
        'test_samples': len(xte),
        'test_accuracy': acc,
        'architecture': arch_name,
        'history': history,
        'classification_report': classification_report(yte, pred, output_dict=True)
    }
    with open(os.path.join(OUT, 'training_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    save_model(m, 'models/digit_recognition.pt')
    print(json.dumps({'backend': backend, 'test_accuracy': acc, 'saved_model': 'models/digit_recognition.pt'}, indent=2))


if __name__ == '__main__':
    main()
