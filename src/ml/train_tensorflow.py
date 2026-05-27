"""TensorFlow/Keras neural network training entrypoint."""

from typing import Any

import numpy as np

from src.config.settings import settings
from src.ml.evaluation import classification_metrics, roc_curve_points
from src.ml.model_registry import register_model, save_preprocessor
from src.ml.preprocessing import TrainingData


def build_model(input_dim: int):
    """Build the requested TensorFlow binary classifier architecture."""

    from tensorflow import keras
    from tensorflow.keras import layers

    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(256, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(128, activation="relu"),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.2),
            layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def train_tensorflow(data: TrainingData, epochs: int = 20, batch_size: int = 1024) -> dict[str, Any]:
    """Train and evaluate the TensorFlow/Keras neural network."""

    from tensorflow import keras

    x_train = np.asarray(data.x_train).astype("float32")
    x_test = np.asarray(data.x_test).astype("float32")
    model_path = settings.models_dir / "tensorflow.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5),
        keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss", save_best_only=True),
    ]
    model = build_model(x_train.shape[1])
    model.fit(
        x_train,
        data.y_train,
        validation_split=0.2,
        epochs=epochs,
        batch_size=batch_size,
        class_weight=data.class_weight,
        callbacks=callbacks,
        verbose=0,
    )
    probabilities = model.predict(x_test, batch_size=batch_size, verbose=0).reshape(-1)
    metrics = classification_metrics(data.y_test, probabilities)
    preprocessor_path = save_preprocessor(data.preprocessor, "tensorflow")
    register_model(
        "tensorflow",
        "keras",
        model_path,
        {
            "metrics": metrics,
            "features": data.feature_columns,
            "label": data.label_column,
            "preprocessor_path": str(preprocessor_path),
        },
    )
    return {"metrics": metrics, "roc_curve": roc_curve_points(data.y_test, probabilities)}
