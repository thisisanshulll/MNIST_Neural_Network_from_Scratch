"""
train.py — Training Logic for MLP on MNIST

Steps:
  1. Load & normalize MNIST
  2. Train with Gradient Descent
  3. Train with Adam Optimizer
  4. Compare results & save the better model
"""

import numpy as np
from sklearn.datasets import fetch_openml
from model import MLP, AdamOptimizer, cross_entropy_loss


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def one_hot(y, num_classes=10):
    """Convert integer labels to one-hot encoded matrix."""
    n = len(y)
    oh = np.zeros((n, num_classes))
    oh[np.arange(n), y.astype(int)] = 1
    return oh


def load_mnist():
    """
    Load MNIST from sklearn (downloads once, cached after).
    Returns normalized X (float32) and integer labels y.
    """
    print("Loading MNIST dataset (may take a moment on first run)...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = mnist.data.astype(np.float32)
    y = mnist.target.astype(np.int32)

    # Normalize pixel values from [0, 255] → [0, 1]
    X /= 255.0

    # Train / test split (MNIST standard: 60k train, 10k test)
    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]

    print(f"Dataset loaded — Train: {X_train.shape}, Test: {X_test.shape}\n")
    return X_train, y_train, X_test, y_test


def get_batches(X, y, batch_size):
    """Yield (X_batch, y_batch) tuples in shuffled order."""
    n = X.shape[0]
    indices = np.random.permutation(n)          # shuffle every epoch
    for start in range(0, n, batch_size):
        idx = indices[start:start + batch_size]
        yield X[idx], y[idx]


def augment_batch(X_batch):
    """
    Light augmentation to improve robustness on hand-drawn digits:
    random shifts and mild Gaussian noise.
    """
    n = X_batch.shape[0]
    imgs = X_batch.reshape(n, 28, 28).copy()
    augmented = np.empty_like(imgs)

    for i in range(n):
        img = imgs[i]
        dx = np.random.randint(-2, 3)
        dy = np.random.randint(-2, 3)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(img, M, (28, 28), borderValue=0.0)
        noise = np.random.normal(0.0, 0.02, shifted.shape).astype(np.float32)
        augmented[i] = np.clip(shifted + noise, 0.0, 1.0)

    return augmented.reshape(n, 784)


def per_class_accuracy(model, X, y, num_classes=10):
    """Return per-class accuracy array for fairness diagnostics."""
    preds = model.predict(X)
    accs = np.zeros(num_classes, dtype=np.float32)
    for c in range(num_classes):
        mask = (y == c)
        if np.any(mask):
            accs[c] = np.mean(preds[mask] == y[mask])
    return accs


# ─────────────────────────────────────────────
#  Training Loop
# ─────────────────────────────────────────────

def train(model, X_train, y_train, X_test, y_test,
          optimizer="gd", epochs=10, batch_size=64, lr=0.01):
    """
    Mini-batch training loop.

    Args:
        model      : MLP instance
        optimizer  : "gd" for Gradient Descent | "adam" for Adam
        epochs     : number of full passes over the dataset
        batch_size : samples per mini-batch
        lr         : learning rate (used only for GD; Adam uses its own)

    Returns:
        history dict with lists of loss and accuracy per epoch
    """
    adam = AdamOptimizer(lr=0.001) if optimizer == "adam" else None

    history = {"loss": [], "val_acc": []}

    label = "Adam" if optimizer == "adam" else "GD  "

    print(f"{'-'*55}")
    print(f"  Training with: {label.strip()}  |  Epochs: {epochs}  |  Batch: {batch_size}")
    print(f"{'-'*55}")
    print(f"  {'Epoch':>5}  {'Loss':>10}  {'Train Acc':>10}  {'Test Acc':>10}")
    print(f"{'-'*55}")

    for epoch in range(1, epochs + 1):
        epoch_losses = []

        # ── Mini-batch loop ──
        for X_batch, y_batch in get_batches(X_train, y_train, batch_size):
            X_batch = augment_batch(X_batch)
            y_oh = one_hot(y_batch)             # one-hot labels for loss & backprop

            # Forward pass → compute predictions
            probs = model.forward(X_batch)

            # Compute loss for this batch
            loss = cross_entropy_loss(probs, y_oh)
            epoch_losses.append(loss)

            # Backward pass → compute gradients
            grads = model.backward(y_oh)

            # Update weights
            if optimizer == "adam":
                adam.update(model, grads)
            else:
                model.update_gd(grads, lr=lr)

        # ── Epoch metrics ──
        avg_loss = np.mean(epoch_losses)
        train_acc = model.accuracy(X_train, y_train) * 100
        test_acc  = model.accuracy(X_test,  y_test)  * 100

        history["loss"].append(avg_loss)
        history["val_acc"].append(test_acc)

        print(f"  {epoch:>5}  {avg_loss:>10.4f}  {train_acc:>9.2f}%  {test_acc:>9.2f}%")

    print(f"{'-'*55}\n")
    return history


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import cv2

    np.random.seed(42)

    # Load data
    X_train, y_train, X_test, y_test = load_mnist()

    EPOCHS     = 10
    BATCH_SIZE = 64

    # ── 1. Train with Gradient Descent ──────────────────
    print("\nOPTIMIZER: Gradient Descent\n")
    model_gd = MLP()
    history_gd = train(model_gd, X_train, y_train, X_test, y_test,
                       optimizer="gd", epochs=EPOCHS, batch_size=BATCH_SIZE, lr=0.01)

    final_acc_gd = history_gd["val_acc"][-1]

    # ── 2. Train with Adam ───────────────────────────────
    print("\nOPTIMIZER: Adam\n")
    model_adam = MLP()
    history_adam = train(model_adam, X_train, y_train, X_test, y_test,
                         optimizer="adam", epochs=EPOCHS, batch_size=BATCH_SIZE)

    final_acc_adam = history_adam["val_acc"][-1]

    # ── 3. Comparison Summary ────────────────────────────
    print("\n" + "=" * 55)
    print("  OPTIMIZER COMPARISON (Test Accuracy)")
    print("=" * 55)
    print(f"  {'Epoch':>5}  {'GD Acc':>10}  {'Adam Acc':>10}")
    print("-" * 55)
    for i, (gd, ad) in enumerate(zip(history_gd["val_acc"], history_adam["val_acc"]), 1):
        print(f"  {i:>5}  {gd:>9.2f}%  {ad:>9.2f}%")
    print("=" * 55)
    print(f"\n  GD   final test accuracy: {final_acc_gd:.2f}%")
    print(f"  Adam final test accuracy: {final_acc_adam:.2f}%")

    winner = "Adam" if final_acc_adam >= final_acc_gd else "GD"
    print(f"\n  Winner: {winner}\n")

    # Fairness diagnostic: check class-level parity and report spread.
    best_model = model_adam if final_acc_adam >= final_acc_gd else model_gd
    cls_acc = per_class_accuracy(best_model, X_test, y_test)
    cls_acc_pct = cls_acc * 100
    print("  Per-class test accuracy (%):")
    print("  " + "  ".join([f"{i}:{a:5.2f}" for i, a in enumerate(cls_acc_pct)]))
    print(f"  Macro average: {cls_acc_pct.mean():.2f}%")
    print(f"  Worst class : {cls_acc_pct.min():.2f}%")
    print(f"  Gap (max-min): {cls_acc_pct.max() - cls_acc_pct.min():.2f}%\n")

    # ── 4. Save the better model ─────────────────────────
    best_model.save("mnist_weights.pkl")
    print("  Model saved as 'mnist_weights.pkl' — ready for Streamlit app.\n")
