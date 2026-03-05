## Parkinson's Disease Detector from Handwritten Spirals

This project implements a simple end-to-end pipeline to detect Parkinson's disease indicators from a scanned handwriting image (e.g., spiral drawing or text) using **OpenCV** for preprocessing and a **CNN (TensorFlow/Keras)** for classification.

The flow matches your 5 steps:

- **Step 1 – Image Input**: User provides a handwriting image file (e.g., `.png`, `.jpg`).
- **Step 2 – Preprocessing (OpenCV)**: Grayscale, resize to 128×128, denoise, threshold (optional), normalize to \[0, 1\], and optionally augment.
- **Step 3 – CNN Model (TensorFlow/Keras)**: Convolution + pooling layers learn features like tremors and irregular strokes.
- **Step 4 – Training & Prediction (TensorFlow)**: Train on labeled data (`parkinson` vs `healthy`) and save the model.
- **Step 5 – Output**: A prediction script prints `Parkinson Detected` or `Healthy` for a given image.

### 1. Environment Setup

```bash
pip install -r requirements.txt
```

### 2. Dataset Structure

Prepare your dataset as image files organized in class folders:

```text
dataset/
  train/
    parkinson/
      img001.png
      img002.png
      ...
    healthy/
      img101.png
      img102.png
      ...
  val/
    parkinson/
      ...
    healthy/
      ...
```

- **`parkinson`**: images from patients with Parkinson's disease.
- **`healthy`**: images from healthy controls.

You can also use only `dataset/train` and let the script split into train/validation.

### 3. Training the CNN

Train the model on your dataset (update paths as needed):

```bash
python src/train.py --data_dir dataset/train --val_dir dataset/val --img_size 128 --batch_size 32 --epochs 20
```

This will:

- Load and preprocess images with OpenCV.
- Train a CNN classifier in TensorFlow/Keras.
- Save the model to `models/parkinson_cnn.h5`.

### 4. Predict on a New Image

Once trained, run inference on a single handwriting image:

```bash
python src/predict.py --model_path models/parkinson_cnn.h5 --image_path path/to/spiral_image.png
```

Example output:

```text
Prediction: Parkinson Detected
Confidence (Parkinson probability): 0.82
```

### 5. Files Overview

- `requirements.txt`: Python dependencies (OpenCV, TensorFlow, etc.).
- `src/preprocessing.py`: OpenCV-based preprocessing and augmentation utilities.
- `src/model.py`: CNN architecture definition using TensorFlow/Keras.
- `src/train.py`: Training loop for the CNN.
- `src/predict.py`: Loads a trained model and predicts on a single image.

### 6. Notes & Tips

- **Data size**: Deep models need enough data. With very small datasets, consider:
  - Heavy augmentation (rotations, flips, small translations).
  - Simpler models or transfer learning.
- **Evaluation**: Extend `train.py` to compute accuracy, ROC-AUC, confusion matrix, etc.
- **Regulatory note**: This is a **research/educational prototype** only, **not** a medical device. Do not use for clinical decisions.

