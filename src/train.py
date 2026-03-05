import argparse
import os
from typing import Optional

import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

from preprocessing import load_dataset_from_directory
from model import build_cnn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Parkinson vs Healthy CNN.")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to training data directory.")
    parser.add_argument(
        "--val_dir",
        type=str,
        default=None,
        help="Optional path to validation data directory. "
             "If not provided, validation is split from train.",
    )
    parser.add_argument("--img_size", type=int, default=128, help="Image size (img_size x img_size).")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size.")
    parser.add_argument("--epochs", type=int, default=20, help="Number of epochs.")
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Use simple OpenCV-based augmentation (rotations, flips).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="models/parkinson_cnn.h5",
        help="Where to save the trained model.",
    )
    return parser.parse_args()


def main(
    data_dir: str,
    val_dir: Optional[str],
    img_size: int,
    batch_size: int,
    epochs: int,
    augment: bool,
    model_path: str,
) -> None:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    print(f"Loading training data from {data_dir} ...")
    X_train, y_train = load_dataset_from_directory(data_dir, img_size=(img_size, img_size), augment=augment)

    if val_dir:
        print(f"Loading validation data from {val_dir} ...")
        X_val, y_val = load_dataset_from_directory(val_dir, img_size=(img_size, img_size), augment=False)
    else:
        print("Splitting validation data from training set ...")
        # Manual stratified split without scikit-learn
        rng = np.random.default_rng(seed=42)
        indices = np.arange(len(y_train))
        # Shuffle indices
        rng.shuffle(indices)
        X_train = X_train[indices]
        y_train = y_train[indices]

        # Stratified split
        val_fraction = 0.2
        X_train_list = []
        y_train_list = []
        X_val_list = []
        y_val_list = []

        classes = np.unique(y_train)
        for c in classes:
            class_mask = y_train == c
            X_c = X_train[class_mask]
            y_c = y_train[class_mask]

            n_c = len(y_c)
            n_val_c = max(1, int(n_c * val_fraction))

            X_val_list.append(X_c[:n_val_c])
            y_val_list.append(y_c[:n_val_c])
            X_train_list.append(X_c[n_val_c:])
            y_train_list.append(y_c[n_val_c:])

        X_train = np.concatenate(X_train_list, axis=0)
        y_train = np.concatenate(y_train_list, axis=0)
        X_val = np.concatenate(X_val_list, axis=0)
        y_val = np.concatenate(y_val_list, axis=0)

    print(f"Train samples: {X_train.shape[0]}, Val samples: {X_val.shape[0]}")

    model = build_cnn(img_size=img_size)
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        shuffle=True,
    )

    # Save final model (best weights already in memory from EarlyStopping)
    model.save(model_path)
    print(f"Model saved to {model_path}")

    # Optional: print final metrics
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Final Validation Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")


if __name__ == "__main__":
    args = parse_args()
    main(
        data_dir=args.data_dir,
        val_dir=args.val_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        augment=args.augment,
        model_path=args.model_path,
    )

