import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow.keras import layers, models

DATA_DIR = "kp_dataset"
TARGET_FRAMES = 90
FEATS = 126

EPOCHS = 200
BATCH_SIZE = 16
TEST_SIZE = 0.2
RANDOM_STATE = 42


def norm_name(s: str) -> str:
    return str(s).strip().lower()


def fix_len(arr, frames=TARGET_FRAMES):
    T = arr.shape[0]
    if T > frames:
        return arr[:frames]
    if T < frames:
        pad = np.zeros((frames - T, arr.shape[1]), dtype=arr.dtype)
        return np.vstack([arr, pad])
    return arr


def load_sample(fp):
    try:
        arr = np.load(fp)
    except Exception:
        return None

    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        return None

    if arr.shape[0] == FEATS and arr.shape[1] != FEATS:
        arr = arr.T

    if arr.shape[1] != FEATS:
        return None

    arr = fix_len(arr, TARGET_FRAMES)

    if arr.shape != (TARGET_FRAMES, FEATS):
        return None

    return arr.astype(np.float32)


def load_dataset(data_dir=DATA_DIR):
    X, y = [], []
    bad = 0

    labels = sorted([
        d for d in os.listdir(data_dir)
        if os.path.isdir(os.path.join(data_dir, d)) and not d.startswith("_")
    ])

    for label in labels:
        folder = os.path.join(data_dir, label)
        files = sorted(glob.glob(os.path.join(folder, "*.npy")))

        for fp in files:
            arr = load_sample(fp)
            if arr is None:
                bad += 1
                continue
            X.append(arr)
            y.append(norm_name(label))

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    return X, y, labels, bad


def build_model(num_classes):
    model = models.Sequential([
        layers.Input(shape=(TARGET_FRAMES, FEATS)),
        layers.Masking(mask_value=0.0),

        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),

        layers.LSTM(64),
        layers.Dropout(0.3),

        layers.Dense(64, activation="relu"),
        layers.Dropout(0.2),

        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


def plot_training_history(history):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Accuracy during training")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.show()

    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.title("Loss during training")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()


def show_prediction_results(model, X_test, y_test, le, n=10):
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    print("\n=== Sample Predictions ===")
    n = min(n, len(X_test))
    for i in range(n):
        true_label = le.inverse_transform([y_test[i]])[0]
        pred_label = le.inverse_transform([y_pred[i]])[0]
        confidence = np.max(y_pred_probs[i]) * 100
        print(f"Sample {i+1}: True = {true_label} | Pred = {pred_label} | Confidence = {confidence:.2f}%")

    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xticks(range(len(le.classes_)), le.classes_, rotation=90)
    plt.yticks(range(len(le.classes_)), le.classes_)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.show()


def main():
    if not os.path.isdir(DATA_DIR):
        raise SystemExit(f"Dataset folder not found: {DATA_DIR}. Check the folder name or path.")

    X, y_labels, labels_raw, bad = load_dataset(DATA_DIR)

    if len(X) == 0:
        raise SystemExit("No valid samples were found. Check that your .npy files exist inside the class folders.")

    print("Loaded valid samples:", X.shape[0])
    print("Skipped bad files:", bad)
    print("Input shape:", X.shape[1:])
    print("Number of classes:", len(labels_raw))
    print("Labels:", [norm_name(x) for x in labels_raw])

    le = LabelEncoder()
    y = le.fit_transform(y_labels)

    label_map = {int(i): str(lbl) for i, lbl in enumerate(le.classes_)}
    with open("label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, ensure_ascii=False, indent=2)
    print("Saved label_map.json")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    print("Train:", X_train.shape[0], "| Test:", X_test.shape[0])

    model = build_model(num_classes=len(le.classes_))
    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            "model_best.h5",
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            patience=8,
            restore_best_weights=True,
            monitor="val_accuracy",
            mode="max",
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            patience=4,
            factor=0.5,
            monitor="val_loss",
            verbose=1
        )
    ]

    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        shuffle=True,
        verbose=1
    )

    plot_training_history(history)

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {acc * 100:.2f}% | loss: {loss:.4f}")

    show_prediction_results(model, X_test, y_test, le, n=10)

    model.save("model.h5")
    print("Saved model.h5 + model_best.h5")


if __name__ == "__main__":
    main()