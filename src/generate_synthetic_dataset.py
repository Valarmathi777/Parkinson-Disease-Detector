import os
import argparse
from typing import Tuple

import cv2
import numpy as np


def draw_spiral(
    img_size: int = 256,
    turns: float = 3.0,
    noise_level: float = 0.0,
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw a simple Archimedean spiral.
    For 'Parkinson-like' samples we add stronger radial/angular noise to simulate tremor.
    """
    img = np.ones((img_size, img_size), dtype=np.uint8) * 255
    center = (img_size // 2, img_size // 2)

    # Spiral in polar coordinates: r = a + b * theta
    a = 0.0
    b = img_size / (2 * np.pi * turns)

    num_points = 2000
    thetas = np.linspace(0, 2 * np.pi * turns, num_points)

    points = []
    for theta in thetas:
        r = a + b * theta

        # Add small perturbations to radius and angle
        if noise_level > 0:
            r += np.random.normal(scale=noise_level * 2.0)
            theta += np.random.normal(scale=noise_level * 0.03)

        x = int(center[0] + r * np.cos(theta))
        y = int(center[1] + r * np.sin(theta))
        points.append((x, y))

    # Draw lines between consecutive points
    for i in range(1, len(points)):
        cv2.line(img, points[i - 1], points[i], color=0, thickness=thickness)

    return img


def generate_class(
    out_dir: str,
    label: str,
    n_samples: int,
    img_size: int,
    base_turns: float,
    noise_level: float,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for i in range(n_samples):
        turns = base_turns + np.random.uniform(-0.3, 0.3)
        img = draw_spiral(
            img_size=img_size,
            turns=turns,
            noise_level=noise_level,
            thickness=2,
        )
        fname = os.path.join(out_dir, f"{label}_{i:04d}.png")
        cv2.imwrite(fname, img)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate synthetic spiral dataset (healthy vs Parkinson-like).")
    parser.add_argument("--out_dir", type=str, default="dataset", help="Output root directory.")
    parser.add_argument("--train_samples", type=int, default=200, help="Samples per class for training.")
    parser.add_argument("--val_samples", type=int, default=50, help="Samples per class for validation.")
    parser.add_argument("--img_size", type=int, default=256, help="Image size for generated spirals.")
    return parser.parse_args()


def main(out_dir: str, train_samples: int, val_samples: int, img_size: int) -> None:
    # Healthy: smoother spiral (low noise)
    # Parkinson-like: more tremor (higher noise)
    train_healthy_dir = os.path.join(out_dir, "train", "healthy")
    train_parkinson_dir = os.path.join(out_dir, "train", "parkinson")
    val_healthy_dir = os.path.join(out_dir, "val", "healthy")
    val_parkinson_dir = os.path.join(out_dir, "val", "parkinson")

    print("Generating training images ...")
    generate_class(
        out_dir=train_healthy_dir,
        label="healthy",
        n_samples=train_samples,
        img_size=img_size,
        base_turns=3.0,
        noise_level=0.3,
    )
    generate_class(
        out_dir=train_parkinson_dir,
        label="parkinson",
        n_samples=train_samples,
        img_size=img_size,
        base_turns=3.0,
        noise_level=1.0,
    )

    print("Generating validation images ...")
    generate_class(
        out_dir=val_healthy_dir,
        label="healthy",
        n_samples=val_samples,
        img_size=img_size,
        base_turns=3.0,
        noise_level=0.3,
    )
    generate_class(
        out_dir=val_parkinson_dir,
        label="parkinson",
        n_samples=val_samples,
        img_size=img_size,
        base_turns=3.0,
        noise_level=1.0,
    )

    print(f"Synthetic dataset created under '{out_dir}'")


if __name__ == "__main__":
    args = parse_args()
    main(
        out_dir=args.out_dir,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        img_size=args.img_size,
    )

