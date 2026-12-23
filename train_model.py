"""
train_model.py
----------------
Trains the Fruit Ripeness Detection model using Transfer Learning
(MobileNetV2 by default, EfficientNetB0 optional) on a labelled
fruit-ripeness image dataset.

Expected dataset layout:

    dataset/
        train/<Fruit>/<Ripeness>/*.jpg
        validation/<Fruit>/<Ripeness>/*.jpg
        test/<Fruit>/<Ripeness>/*.jpg

Because ripeness detection is fruit-specific (an "unripe banana" and an
"unripe mango" look nothing alike), the model is trained as a single
multi-class classifier over the *combined* label "Fruit_Ripeness"
(e.g. "Banana_Unripe", "Mango_Ripe", ...). predict.py then splits this
combined label back into (fruit, ripeness) for display.

Usage:
    python train_model.py --backbone mobilenetv2 --epochs 30
"""

import os
import argparse
import json
import shutil
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2, EfficientNetB0
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mnv2_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as effnet_preprocess
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATASET_DIR = "dataset"
MODELS_DIR = "models"
REPORTS_DIR = "reports"


def build_flat_class_dataset(split_dir: str) -> str:
    """
    Streamlit's ImageDataGenerator needs one folder-per-class. Our raw dataset
    is nested as Fruit/Ripeness, so we build a flattened, symlinked view:
    dataset/_flat_train/Banana_Unripe/*.jpg, etc. This keeps the original
    nested dataset untouched (useful for extension to per-fruit models later).
    """
    flat_dir = split_dir.rstrip("/") + "_flat"
    if os.path.exists(flat_dir):
        shutil.rmtree(flat_dir)
    os.makedirs(flat_dir, exist_ok=True)

    for fruit in sorted(os.listdir(split_dir)):
        fruit_path = os.path.join(split_dir, fruit)
        if not os.path.isdir(fruit_path):
            continue
        for ripeness in sorted(os.listdir(fruit_path)):
            ripeness_path = os.path.join(fruit_path, ripeness)
            if not os.path.isdir(ripeness_path):
                continue
            class_name = f"{fruit}_{ripeness}"
            class_flat_path = os.path.join(flat_dir, class_name)
            os.makedirs(class_flat_path, exist_ok=True)
            for fname in os.listdir(ripeness_path):
                src = os.path.join(ripeness_path, fname)
                dst = os.path.join(class_flat_path, fname)
                if not os.path.exists(dst):
                    try:
                        os.symlink(os.path.abspath(src), dst)
                    except OSError:
                        shutil.copy(src, dst)
    return flat_dir


def get_generators(backbone: str):
    preprocess_fn = mnv2_preprocess if backbone == "mobilenetv2" else effnet_preprocess

    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_fn,
        rotation_range=25,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.1,
        zoom_range=0.2,
        brightness_range=[0.75, 1.25],
        horizontal_flip=True,
        fill_mode="nearest",
    )
    eval_datagen = ImageDataGenerator(preprocessing_function=preprocess_fn)

    train_flat = build_flat_class_dataset(os.path.join(DATASET_DIR, "train"))
    val_flat = build_flat_class_dataset(os.path.join(DATASET_DIR, "validation"))
    test_flat = build_flat_class_dataset(os.path.join(DATASET_DIR, "test"))

    train_gen = train_datagen.flow_from_directory(
        train_flat, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical", shuffle=True)
    val_gen = eval_datagen.flow_from_directory(
        val_flat, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False)
    test_gen = eval_datagen.flow_from_directory(
        test_flat, target_size=IMG_SIZE, batch_size=BATCH_SIZE, class_mode="categorical", shuffle=False)

    return train_gen, val_gen, test_gen


def build_model(num_classes: int, backbone: str = "mobilenetv2", fine_tune_at: int = None):
    inputs = Input(shape=(224, 224, 3))

    if backbone == "efficientnetb0":
        base = EfficientNetB0(include_top=False, weights="imagenet", input_tensor=inputs)
    else:
        base = MobileNetV2(include_top=False, weights="imagenet", input_tensor=inputs)

    base.trainable = False  # Stage 1: freeze backbone (feature extraction)

    x = GlobalAveragePooling2D()(base.output)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model, base


def unfreeze_for_finetuning(model, base, num_layers_to_unfreeze: int = 30):
    """Stage 2: unfreeze the top N layers of the backbone for fine-tuning."""
    base.trainable = True
    for layer in base.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def plot_training_curves(history, fine_tune_history=None, out_path="reports/training_curves.png"):
    acc = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    if fine_tune_history:
        acc += fine_tune_history.history["accuracy"]
        val_acc += fine_tune_history.history["val_accuracy"]
        loss += fine_tune_history.history["loss"]
        val_loss += fine_tune_history.history["val_loss"]

    epochs_range = range(len(acc))
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.legend(loc="lower right")
    plt.title("Accuracy")

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.legend(loc="upper right")
    plt.title("Loss")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def evaluate_and_save_metrics(model, test_gen, class_names, out_dir=REPORTS_DIR):
    os.makedirs(out_dir, exist_ok=True)
    test_gen.reset()
    y_pred_probs = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = test_gen.classes

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    with open(os.path.join(out_dir, "classification_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(max(8, len(class_names) * 0.6), max(6, len(class_names) * 0.5)))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.xticks(rotation=90)
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    plt.close()

    print("\n=== Test Set Performance ===")
    print(f"Accuracy : {report['accuracy']:.4f}")
    print(f"Precision (weighted): {report['weighted avg']['precision']:.4f}")
    print(f"Recall (weighted)   : {report['weighted avg']['recall']:.4f}")
    print(f"F1-score (weighted) : {report['weighted avg']['f1-score']:.4f}")
    return report


def main():
    parser = argparse.ArgumentParser(description="Train Fruit Ripeness Detection model")
    parser.add_argument("--backbone", choices=["mobilenetv2", "efficientnetb0"], default="mobilenetv2")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--fine_tune_epochs", type=int, default=10)
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print(f"Building data generators using backbone preprocessing: {args.backbone}")
    train_gen, val_gen, test_gen = get_generators(args.backbone)
    class_names = list(train_gen.class_indices.keys())
    num_classes = len(class_names)
    print(f"Detected {num_classes} combined Fruit_Ripeness classes: {class_names}")

    with open(os.path.join(MODELS_DIR, "class_indices.json"), "w") as f:
        json.dump(train_gen.class_indices, f, indent=2)

    model, base = build_model(num_classes, backbone=args.backbone)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7),
        ModelCheckpoint(os.path.join(MODELS_DIR, "fruit_ripeness_model.h5"),
                         monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    print("\n=== Stage 1: Feature extraction (frozen backbone) ===")
    history = model.fit(train_gen, validation_data=val_gen, epochs=args.epochs, callbacks=callbacks)

    print("\n=== Stage 2: Fine-tuning (unfreezing top backbone layers) ===")
    model = unfreeze_for_finetuning(model, base, num_layers_to_unfreeze=30)
    fine_tune_history = model.fit(train_gen, validation_data=val_gen,
                                   epochs=args.fine_tune_epochs, callbacks=callbacks)

    # Ensure final best model is saved (ModelCheckpoint already tracks this)
    model.save(os.path.join(MODELS_DIR, "fruit_ripeness_model.h5"))
    print(f"\nModel saved to {os.path.join(MODELS_DIR, 'fruit_ripeness_model.h5')}")

    plot_training_curves(history, fine_tune_history)
    evaluate_and_save_metrics(model, test_gen, class_names)

    print("\nTraining complete. See reports/ for metrics, confusion matrix, and training curves.")


if __name__ == "__main__":
    main()
