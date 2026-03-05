import os
from typing import Tuple, List

import cv2
import numpy as np


def preprocess_image(
    image_path: str,
    img_size: Tuple[int, int] = (128, 128),
    apply_threshold: bool = True,
) -> np.ndarray:
    """
    Load and preprocess a single image using OpenCV.

    Steps:
    - Read image from disk.
    - Convert to grayscale.
    - Resize to img_size.
    - Optional: denoise + threshold.
    - Normalize to [0, 1].
    - Add channel dimension -> (H, W, 1).
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")

    img = cv2.resize(img, img_size, interpolation=cv2.INTER_AREA)

    # Denoise slightly
    img = cv2.GaussianBlur(img, (3, 3), 0)

    if apply_threshold:
        # Otsu's threshold to enhance strokes
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    img = img.astype("float32") / 255.0

    # Add channel dimension
    img = np.expand_dims(img, axis=-1)  # (H, W, 1)
    return img


def augment_image(img: np.ndarray) -> List[np.ndarray]:
    """
    Simple data augmentation: rotations and flips.
    img is expected to be (H, W, 1).
    """
    h, w, _ = img.shape
    center = (w // 2, h // 2)

    # Rotate by small angles
    angles = [-10, -5, 5, 10]
    augmented = []
    for angle in angles:
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            img.squeeze(-1), M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
        )
        rotated = np.expand_dims(rotated, axis=-1)
        augmented.append(rotated)

    # Horizontal flip
    flipped = cv2.flip(img.squeeze(-1), 1)
    flipped = np.expand_dims(flipped, axis=-1)
    augmented.append(flipped)

    return augmented


def load_dataset_from_directory(
    root_dir: str,
    img_size: Tuple[int, int] = (128, 128),
    augment: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load images from a directory structure:

    root_dir/
      parkinson/
      healthy/

    Returns:
    - X: (N, H, W, 1)
    - y: (N,) with 1 for parkinson, 0 for healthy
    """
    classes = ["healthy", "parkinson"]
    images: List[np.ndarray] = []
    labels: List[int] = []

    for label, cls in enumerate(classes):
        class_dir = os.path.join(root_dir, cls)
        if not os.path.isdir(class_dir):
            continue

        for fname in os.listdir(class_dir):
            fpath = os.path.join(class_dir, fname)
            if not os.path.isfile(fpath):
                continue
            if not fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                continue

            try:
                img = preprocess_image(fpath, img_size=img_size)
            except ValueError:
                continue

            images.append(img)
            labels.append(label)

            if augment:
                for aug_img in augment_image(img):
                    images.append(aug_img)
                    labels.append(label)

    if not images:
        raise ValueError(f"No images found in {root_dir}")

    X = np.stack(images, axis=0)
    y = np.array(labels, dtype=np.int32)
    return X, y

