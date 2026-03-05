import os
from typing import Tuple

import numpy as np
from flask import Flask, render_template_string, request, redirect, url_for, flash
from tensorflow.keras.models import load_model

from src.preprocessing import preprocess_image


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
MODEL_PATH = os.path.join(BASE_DIR, "models", "parkinson_cnn.h5")

os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = "change-this-secret-key"  # needed for flash messages


def load_parkinson_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            f"Train the model first using train.py."
        )
    return load_model(MODEL_PATH)


MODEL = load_parkinson_model()
IMG_SIZE: int = 128


TEMPLATE = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <title>Parkinson Disease Detector</title>
    <style>
      body {
        font-family: Arial, sans-serif;
        background: #f5f7fb;
        margin: 0;
        padding: 0;
        display: flex;
        justify-content: center;
        align-items: center;
        min-height: 100vh;
      }
      .card {
        background: #ffffff;
        padding: 24px 32px;
        border-radius: 12px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.08);
        max-width: 480px;
        width: 100%;
      }
      h1 {
        margin-top: 0;
        font-size: 24px;
        text-align: center;
        color: #222;
      }
      p.description {
        text-align: center;
        color: #555;
        margin-bottom: 24px;
      }
      .file-input {
        width: 100%;
        margin-bottom: 16px;
      }
      input[type="file"] {
        width: 100%;
      }
      button {
        background: #2563eb;
        border: none;
        color: white;
        padding: 10px 16px;
        border-radius: 6px;
        cursor: pointer;
        font-size: 14px;
        width: 100%;
      }
      button:hover {
        background: #1d4ed8;
      }
      .result {
        margin-top: 20px;
        padding: 12px 16px;
        border-radius: 8px;
      }
      .result.positive {
        background: #fee2e2;
        color: #b91c1c;
      }
      .result.negative {
        background: #dcfce7;
        color: #166534;
      }
      .confidence {
        margin-top: 4px;
        font-size: 13px;
        color: #555;
      }
      .flash {
        margin-bottom: 12px;
        color: #b91c1c;
        font-size: 13px;
      }
    </style>
  </head>
  <body>
    <div class="card">
      <h1>Parkinson Disease Detector</h1>
      <p class="description">
        Upload a spiral or handwriting image. The model compares it with its learned
        patterns and predicts whether Parkinson's signs are present.
      </p>

      {% with messages = get_flashed_messages() %}
        {% if messages %}
          {% for msg in messages %}
            <div class="flash">{{ msg }}</div>
          {% endfor %}
        {% endif %}
      {% endwith %}

      <form method="post" enctype="multipart/form-data" action="{{ url_for('index') }}">
        <div class="file-input">
          <input type="file" name="image" accept="image/*" required>
        </div>
        <button type="submit">Analyze Image</button>
      </form>

      {% if prediction is not none %}
        <div class="result {% if is_parkinson %}positive{% else %}negative{% endif %}">
          <strong>{{ prediction }}</strong>
          <div class="confidence">
            Parkinson probability: {{ probability }}
          </div>
        </div>
      {% endif %}
    </div>
  </body>
</html>
"""


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability_str = None
    is_parkinson = False

    if request.method == "POST":
        file = request.files.get("image")
        if not file or file.filename == "":
            flash("Please select an image file.")
            return redirect(url_for("index"))

        # Save uploaded file temporarily
        filename = file.filename
        save_path = os.path.join(UPLOAD_DIR, filename)
        file.save(save_path)

        try:
            # Preprocess image using the same pipeline as training
            img = preprocess_image(save_path, img_size=(IMG_SIZE, IMG_SIZE))
            img_batch = np.expand_dims(img, axis=0)  # (1, H, W, 1)

            prob = float(MODEL.predict(img_batch, verbose=0)[0][0])
            is_parkinson = prob >= 0.5
            prediction = "Parkinson Detected" if is_parkinson else "Healthy"
            probability_str = f"{prob:.4f}"

        except Exception as e:
            flash(f"Error processing image: {e}")
        finally:
            # Clean up temporary file
            if os.path.exists(save_path):
                os.remove(save_path)

    return render_template_string(
        TEMPLATE,
        prediction=prediction,
        probability=probability_str,
        is_parkinson=is_parkinson,
    )


if __name__ == "__main__":
    # Run development server
    app.run(host="0.0.0.0", port=5000, debug=True)

