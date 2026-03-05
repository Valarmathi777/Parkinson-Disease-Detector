from typing import Tuple

from tensorflow.keras import layers, models, optimizers


def build_cnn(img_size: int = 128, learning_rate: float = 1e-3) -> models.Model:
    """
    Build a simple CNN for binary classification (Parkinson vs Healthy).

    Input shape: (img_size, img_size, 1)
    Output: probability of Parkinson (sigmoid).
    """
    input_shape: Tuple[int, int, int] = (img_size, img_size, 1)

    inputs = layers.Input(shape=input_shape)

    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="parkinson_cnn")

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model

