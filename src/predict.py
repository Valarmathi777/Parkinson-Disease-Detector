import argparse

import numpy as np
from tensorflow.keras.models import load_model

from preprocessing import preprocess_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict Parkinson vs Healthy from a handwriting image.")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model (.h5).")
    parser.add_argument("--image_path", type=str, required=True, help="Path to image to classify.")
    parser.add_argument("--img_size", type=int, default=128, help="Image size used during training.")
    return parser.parse_args()


def main(model_path: str, image_path: str, img_size: int) -> None:
    print(f"Loading model from {model_path} ...")
    model = load_model(model_path)

    print(f"Preprocessing image {image_path} ...")
    img = preprocess_image(image_path, img_size=(img_size, img_size))
    # Add batch dimension: (1, H, W, 1)
    img_batch = np.expand_dims(img, axis=0)

    prob = float(model.predict(img_batch, verbose=0)[0][0])
    label = "Parkinson Detected" if prob >= 0.5 else "Healthy"

    print(f"Prediction: {label}")
    print(f"Confidence (Parkinson probability): {prob:.4f}")


if __name__ == "__main__":
    args = parse_args()
    main(model_path=args.model_path, image_path=args.image_path, img_size=args.img_size)

