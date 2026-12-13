import os
import csv
import time
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ---------------- Configuration ----------------
SEED = 42
EPOCHS = 25
BATCH_SIZE = 64
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
tf.keras.utils.set_random_seed(SEED)


# ---------------- Download/load dataset safely ----------------
def load_dataset(max_attempts=5):
    cache = Path.home() / ".keras" / "datasets"
    archive = cache / "cifar-10-python.tar.gz"
    extracted = cache / "cifar-10-batches-py"
    cache.mkdir(parents=True, exist_ok=True)

    for attempt in range(1, max_attempts + 1):
        try:
            print(f"CIFAR-10 download/load attempt {attempt}/{max_attempts}")
            result = tf.keras.datasets.cifar10.load_data()
            print("Dataset loaded successfully.")
            return result
        except Exception as exc:
            print("Dataset download failed:", exc)
            # Remove an incomplete download so the next attempt starts cleanly.
            try:
                if archive.exists():
                    archive.unlink()
                if extracted.exists():
                    shutil.rmtree(extracted)
            except OSError as cleanup_error:
                print("Cache cleanup warning:", cleanup_error)

            if attempt == max_attempts:
                raise RuntimeError(
                    "CIFAR-10 could not be downloaded. Check your internet "
                    "connection or try another network, then run again."
                ) from exc
            delay = min(attempt * 10, 60)
            print(f"Retrying in {delay} seconds...")
            time.sleep(delay)


# ---------------- Build CNN ----------------
def build_model():
    augmentation = models.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.08),
        layers.RandomZoom(0.10),
    ], name="data_augmentation")

    inputs = layers.Input(shape=(32, 32, 3))
    x = augmentation(inputs)

    # Convolutional layer 1 + activation + pooling
    x = layers.Conv2D(32, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)

    # Convolutional layer 2 + activation + pooling
    x = layers.Conv2D(64, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)

    # Convolutional layer 3 + activation + pooling
    x = layers.Conv2D(128, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(2)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.40)(x)
    outputs = layers.Dense(10, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="cifar10_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_plots(history):
    epochs = range(1, len(history.history["accuracy"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["accuracy"], label="Training accuracy")
    plt.plot(epochs, history.history["val_accuracy"], label="Validation accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "accuracy_plot.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history.history["loss"], label="Training loss")
    plt.plot(epochs, history.history["val_loss"], label="Validation loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_plot.png", dpi=150)
    plt.close()


def main():
    print("\n[1/6] Loading CIFAR-10...")
    (x_all, y_all), (x_test, y_test) = load_dataset()
    y_all = y_all.reshape(-1)
    y_test = y_test.reshape(-1)

    x_all = x_all.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Reproducible 90% train / 10% validation split.
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(x_all))
    split = int(0.9 * len(indices))
    train_idx, val_idx = indices[:split], indices[split:]
    x_train, y_train = x_all[train_idx], y_all[train_idx]
    x_val, y_val = x_all[val_idx], y_all[val_idx]

    print(f"Training images: {len(x_train)}")
    print(f"Validation images: {len(x_val)}")
    print(f"Test images: {len(x_test)}")

    print("\n[2/6] Building CNN...")
    model = build_model()
    model.summary()

    print("\n[3/6] Training CNN...")
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            min_delta=0.001,
            restore_best_weights=True,
            start_from_epoch=10,  # Do not stop before 10 completed epochs.
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=1,
    )

    with (OUTPUT_DIR / "training_history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "accuracy", "val_accuracy", "loss", "val_loss"])
        for i in range(len(history.history["loss"])):
            writer.writerow([
                i + 1,
                history.history["accuracy"][i],
                history.history["val_accuracy"][i],
                history.history["loss"][i],
                history.history["val_loss"][i],
            ])

    print("\n[4/6] Evaluating model...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=1)
    predictions = model.predict(x_test, batch_size=BATCH_SIZE, verbose=1)
    y_pred = np.argmax(predictions, axis=1)

    report = classification_report(
        y_test, y_pred,
        labels=list(range(10)),
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )
    with (OUTPUT_DIR / "classification_report.txt").open(
        "w", encoding="utf-8"
    ) as file:
        file.write("CNN IMAGE CLASSIFICATION - CIFAR-10\n")
        file.write(f"Test loss: {test_loss:.4f}\n")
        file.write(f"Test accuracy: {test_accuracy * 100:.2f}%\n\n")
        file.write(report)

    print("\nClassification report:\n")
    print(report)
    print(f"Test accuracy: {test_accuracy * 100:.2f}%")

    print("\n[5/6] Saving confusion matrix and graphs...")
    cm = confusion_matrix(y_test, y_pred, labels=list(range(10)))
    disp = ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES)
    fig, ax = plt.subplots(figsize=(11, 9))
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False)
    ax.set_title("CNN Confusion Matrix - CIFAR-10")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    save_plots(history)

    print("\n[6/6] Saving trained model...")
    model.save(OUTPUT_DIR / "cnn_model.keras")

    print("\nPROJECT COMPLETED SUCCESSFULLY!")
    print("All model, report, CSV and graph files are in the outputs folder.")


if __name__ == "__main__":
    main()
