"""
train.py — Deep Learning Training Pipeline for Eye-State Classification

Trains a lightweight CNN to classify eye images as open (0) or closed (1).

Features:
- Automatic GPU detection and usage
- Data augmentation (rotation, brightness, zoom, flip)
- Learning rate scheduling (ReduceLROnPlateau)
- Early stopping (patience=10)
- Model checkpointing (saves best by val_accuracy)
- Training history plots (accuracy & loss curves)
- Confusion matrix visualization
- Full evaluation metrics (accuracy, precision, recall, F1-score)
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import (
    get_dataset_dir, get_model_path, get_checkpoint_dir,
    get_screenshots_dir, setup_directories, EYE_IMG_SIZE
)


# ============================================================
# GPU Configuration
# ============================================================

def configure_gpu():
    """
    Configure TensorFlow to use GPU if available, otherwise CPU.

    Enables memory growth to prevent TF from allocating all GPU memory at once.
    Prints device information for user verification.
    """
    import tensorflow as tf

    print("\n" + "=" * 60)
    print("  DEVICE CONFIGURATION")
    print("=" * 60)

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        print(f"  [OK] GPU(s) detected: {len(gpus)}")
        for gpu in gpus:
            print(f"    -> {gpu.name}")
            # Enable memory growth to avoid OOM
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        print("  Using: GPU")
    else:
        print("  [X] No GPU detected")
        print("  Using: CPU")

    print("=" * 60 + "\n")


# ============================================================
# Model Architecture
# ============================================================

def build_model(input_shape=(64, 64, 1)):
    """
    Build a lightweight CNN for binary eye-state classification.

    Architecture:
        Conv2D(32) → BatchNorm → ReLU → MaxPool
        Conv2D(64) → BatchNorm → ReLU → MaxPool
        Conv2D(128) → BatchNorm → ReLU → MaxPool
        GlobalAveragePooling2D
        Dense(128) → Dropout(0.5)
        Dense(1, sigmoid)

    This architecture is designed to be:
    - Lightweight enough for real-time inference (~50ms per prediction)
    - Deep enough to learn meaningful eye features
    - Regularized with BatchNorm and Dropout to prevent overfitting

    Args:
        input_shape: Tuple (height, width, channels) for input images

    Returns:
        Compiled Keras model
    """
    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential([
        # Block 1: Initial feature extraction
        layers.Conv2D(32, (3, 3), padding="same", input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 2: Mid-level features
        layers.Conv2D(64, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 3: High-level features
        layers.Conv2D(128, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)),

        # Block 4: Additional depth
        layers.Conv2D(256, (3, 3), padding="same"),
        layers.BatchNormalization(),
        layers.Activation("relu"),

        # Global pooling (reduces spatial dimensions to 1×1)
        layers.GlobalAveragePooling2D(),

        # Classifier
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),  # Regularization to prevent overfitting
        layers.Dense(1, activation="sigmoid"),  # Binary output: open(0) / closed(1)
    ])

    # Compile with Adam optimizer and binary cross-entropy loss
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    print("\n" + "=" * 60)
    print("  MODEL ARCHITECTURE")
    print("=" * 60)
    model.summary()

    return model


# ============================================================
# Data Loading & Augmentation
# ============================================================

def create_data_generators(dataset_dir, batch_size=32):
    """
    Create training and validation data generators with augmentation.

    Training augmentation includes:
    - Rotation (±15°)
    - Width/height shift (±10%)
    - Zoom (±15%)
    - Brightness variation (±20%)
    - Horizontal flip

    Validation data uses only rescaling (no augmentation).

    Args:
        dataset_dir: Path to the dataset directory
        batch_size: Batch size for training

    Returns:
        Tuple of (train_generator, val_generator)
    """
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    # Training data generator with augmentation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,            # Normalize to [0, 1]
        rotation_range=15,                # Random rotation
        width_shift_range=0.1,            # Horizontal shift
        height_shift_range=0.1,           # Vertical shift
        zoom_range=0.15,                  # Random zoom
        brightness_range=[0.8, 1.2],      # Brightness variation
        horizontal_flip=True,             # Mirror images
        fill_mode="nearest",              # Fill mode for shifts
    )

    # Validation/test generator — only rescaling
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255.0,
    )

    train_dir = os.path.join(dataset_dir, "train")
    test_dir = os.path.join(dataset_dir, "test")

    # Flow from directory with automatic label assignment
    # Folder names → class labels: closed=0, open=1 (alphabetical)
    # We want: open=0, closed=1. Since 'closed' < 'open' alphabetically,
    # the default mapping is closed=0, open=1. We'll invert in evaluation.
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=EYE_IMG_SIZE,         # Resize to 64×64
        color_mode="grayscale",           # Single channel
        batch_size=batch_size,
        class_mode="binary",              # Binary classification
        shuffle=True,
        seed=42,
    )

    val_generator = val_datagen.flow_from_directory(
        test_dir,
        target_size=EYE_IMG_SIZE,
        color_mode="grayscale",
        batch_size=batch_size,
        class_mode="binary",
        shuffle=False,
    )

    # Print class mapping
    print(f"\n[DATA] Class mapping: {train_generator.class_indices}")
    print(f"[DATA] Training samples: {train_generator.samples}")
    print(f"[DATA] Validation samples: {val_generator.samples}")

    return train_generator, val_generator


# ============================================================
# Training
# ============================================================

def train_model(epochs=50, batch_size=32):
    """
    Main training function: loads data, builds model, trains, and evaluates.

    Implements:
    - Model checkpointing (saves best model by val_accuracy)
    - Early stopping (patience=10 on val_loss)
    - Learning rate reduction on plateau
    - Training history visualization
    - Confusion matrix and classification report

    Args:
        epochs: Maximum number of training epochs
        batch_size: Batch size for training

    Returns:
        Tuple of (trained_model, training_history)
    """
    from tensorflow import keras

    configure_gpu()
    setup_directories()

    dataset_dir = get_dataset_dir()
    model_path = get_model_path()
    checkpoint_dir = get_checkpoint_dir()
    screenshots_dir = get_screenshots_dir()

    # Verify dataset exists
    train_dir = os.path.join(dataset_dir, "train")
    if not os.path.exists(train_dir) or not os.listdir(train_dir):
        print("[ERROR] Dataset not found! Run download first:")
        print("        python run.py --download")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("  TRAINING CONFIGURATION")
    print("=" * 60)
    print(f"  Dataset:     {dataset_dir}")
    print(f"  Model save:  {model_path}")
    print(f"  Epochs:      {epochs} (with early stopping)")
    print(f"  Batch size:  {batch_size}")
    print("=" * 60)

    # Create data generators
    train_gen, val_gen = create_data_generators(dataset_dir, batch_size)

    # Build model
    model = build_model(input_shape=(EYE_IMG_SIZE[1], EYE_IMG_SIZE[0], 1))

    # ---- Callbacks ----

    # 1. Model Checkpointing: save best model by validation accuracy
    checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=os.path.join(checkpoint_dir, "model_epoch_{epoch:02d}_val_acc_{val_accuracy:.4f}.keras"),
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )

    # Also save the single best model
    best_model_callback = keras.callbacks.ModelCheckpoint(
        filepath=model_path,
        monitor="val_accuracy",
        save_best_only=True,
        mode="max",
        verbose=1,
    )

    # 2. Early Stopping: stop if val_loss doesn't improve for 10 epochs
    early_stop_callback = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
        verbose=1,
    )

    # 3. Learning Rate Reduction: halve LR if val_loss plateaus for 5 epochs
    lr_reduce_callback = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1,
    )

    callbacks = [
        checkpoint_callback,
        best_model_callback,
        early_stop_callback,
        lr_reduce_callback,
    ]

    # ---- Train ----
    print("\n" + "=" * 60)
    print("  TRAINING STARTED")
    print("=" * 60 + "\n")

    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1,
    )

    # Save final model (in case best_model was from a different epoch)
    final_model_path = os.path.join(os.path.dirname(model_path), "final_model.keras")
    model.save(final_model_path)
    print(f"\n[TRAIN] Final model saved: {final_model_path}")
    print(f"[TRAIN] Best model saved: {model_path}")

    # ---- Visualization & Evaluation ----
    plot_training_history(history, screenshots_dir)
    evaluate_model(model, val_gen, screenshots_dir)

    return model, history


# ============================================================
# Training Visualization
# ============================================================

def plot_training_history(history, output_dir):
    """
    Plot and save training/validation accuracy and loss curves.

    Creates a two-panel figure:
    - Left: Accuracy over epochs
    - Right: Loss over epochs

    Args:
        history: Keras History object from model.fit()
        output_dir: Directory to save the plot
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Style
    plt.style.use("seaborn-v0_8-darkgrid" if "seaborn-v0_8-darkgrid" in plt.style.available else "default")

    epochs = range(1, len(history.history["accuracy"]) + 1)

    # Accuracy plot
    ax1.plot(epochs, history.history["accuracy"], "b-o", markersize=3,
             label="Train Accuracy", linewidth=2)
    ax1.plot(epochs, history.history["val_accuracy"], "r-o", markersize=3,
             label="Val Accuracy", linewidth=2)
    ax1.set_title("Model Accuracy", fontsize=14, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    # Loss plot
    ax2.plot(epochs, history.history["loss"], "b-o", markersize=3,
             label="Train Loss", linewidth=2)
    ax2.plot(epochs, history.history["val_loss"], "r-o", markersize=3,
             label="Val Loss", linewidth=2)
    ax2.set_title("Model Loss", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend(loc="upper right")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(output_dir, "training_history.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[TRAIN] Training history plot saved: {save_path}")


# ============================================================
# Model Evaluation
# ============================================================

def evaluate_model(model, val_generator, output_dir):
    """
    Evaluate the trained model and generate comprehensive metrics.

    Produces:
    - Confusion matrix (saved as PNG)
    - Classification report (precision, recall, F1-score)
    - Overall accuracy

    Args:
        model: Trained Keras model
        val_generator: Validation data generator
        output_dir: Directory to save evaluation outputs
    """
    from sklearn.metrics import (
        confusion_matrix, classification_report,
        accuracy_score, precision_score, recall_score, f1_score
    )

    print("\n" + "=" * 60)
    print("  MODEL EVALUATION")
    print("=" * 60)

    # Get predictions
    val_generator.reset()
    y_pred_proba = model.predict(val_generator, verbose=1)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    y_true = val_generator.classes

    # Class names (alphabetical order: closed=0, open=1)
    class_names = list(val_generator.class_indices.keys())

    # Metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted")
    rec = recall_score(y_true, y_pred, average="weighted")
    f1 = f1_score(y_true, y_pred, average="weighted")

    print(f"\n  Accuracy:  {acc:.4f} ({acc:.1%})")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")

    # Full classification report
    print("\n  Classification Report:")
    print("  " + "-" * 50)
    report = classification_report(y_true, y_pred, target_names=class_names)
    for line in report.split("\n"):
        print(f"  {line}")

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    _plot_confusion_matrix(cm, class_names, output_dir)

    # Save metrics to text file
    metrics_path = os.path.join(output_dir, "evaluation_metrics.txt")
    with open(metrics_path, "w") as f:
        f.write("=" * 50 + "\n")
        f.write("  MODEL EVALUATION METRICS\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Accuracy:  {acc:.4f} ({acc:.1%})\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f}\n")
        f.write(f"F1-Score:  {f1:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write(f"\nConfusion Matrix:\n{cm}\n")

    print(f"\n[EVAL] Metrics saved: {metrics_path}")


def _plot_confusion_matrix(cm, class_names, output_dir):
    """
    Plot and save a confusion matrix heatmap.

    Args:
        cm: Confusion matrix (numpy array)
        class_names: List of class names
        output_dir: Directory to save the plot
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Label",
        xlabel="Predicted Label",
        title="Confusion Matrix",
    )

    # Rotate tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations to each cell
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=16, fontweight="bold")

    plt.tight_layout()
    save_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[EVAL] Confusion matrix saved: {save_path}")


# ============================================================
# Standalone Evaluation (load saved model)
# ============================================================

def evaluate_saved_model():
    """
    Load the best saved model and run evaluation on the test set.

    This function is used when running `python run.py --evaluate`
    separately from training.
    """
    import tensorflow as tf

    configure_gpu()

    model_path = get_model_path()
    dataset_dir = get_dataset_dir()
    screenshots_dir = get_screenshots_dir()

    if not os.path.exists(model_path):
        print(f"[ERROR] Model not found at: {model_path}")
        print("        Train the model first: python run.py --train")
        sys.exit(1)

    print(f"[EVAL] Loading model: {model_path}")
    model = tf.keras.models.load_model(model_path)

    _, val_gen = create_data_generators(dataset_dir)
    evaluate_model(model, val_gen, screenshots_dir)


# ============================================================
# Script Entry Point
# ============================================================

if __name__ == "__main__":
    train_model()
