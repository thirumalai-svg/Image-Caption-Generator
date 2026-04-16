"""
model/model.py
--------------
CNN-LSTM Image Captioning Model Architecture

Architecture:
  - Image branch  : Dense(256) → Dropout → RepeatVector
  - Caption branch: Embedding → Dropout → LSTM(256) → Dropout
  - Merge         : Add → Dense(256) → Dense(vocab_size, softmax)
"""

import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input, Dense, LSTM, Embedding, Dropout,
    Add, RepeatVector, TimeDistributed
)


def build_caption_model(vocab_size: int, max_len: int, embed_dim: int = 256, units: int = 256):
    """
    Build and return the image captioning model.

    Args:
        vocab_size : Total vocabulary size (# unique tokens + 1)
        max_len    : Maximum caption sequence length
        embed_dim  : Embedding dimension
        units      : LSTM hidden units / Dense width

    Returns:
        Compiled Keras Model
    """

    # ── Image Feature Input ──────────────────────────────────────────────────
    # InceptionV3 outputs a 2048-d vector per image
    image_input = Input(shape=(2048,), name="image_input")
    img_x = Dense(units, activation="relu", name="image_dense")(image_input)
    img_x = Dropout(0.4, name="image_dropout")(img_x)
    img_x = RepeatVector(max_len, name="image_repeat")(img_x)  # (max_len, units)

    # ── Caption Sequence Input ────────────────────────────────────────────────
    caption_input = Input(shape=(max_len,), name="caption_input")
    cap_x = Embedding(vocab_size, embed_dim, mask_zero=True, name="caption_embedding")(caption_input)
    cap_x = Dropout(0.4, name="caption_dropout1")(cap_x)
    cap_x = LSTM(units, return_sequences=True, name="caption_lstm")(cap_x)
    cap_x = Dropout(0.4, name="caption_dropout2")(cap_x)

    # ── Merge Branches ────────────────────────────────────────────────────────
    merged = Add(name="merge")([img_x, cap_x])                      # element-wise addition
    merged = TimeDistributed(Dense(units, activation="relu"), name="merge_dense")(merged)

    # ── Output Layer ──────────────────────────────────────────────────────────
    output = TimeDistributed(
        Dense(vocab_size, activation="softmax"),
        name="output"
    )(merged)

    # ── Compile ───────────────────────────────────────────────────────────────
    model = Model(inputs=[image_input, caption_input], outputs=output, name="ImageCaptioner")
    model.compile(
        loss="categorical_crossentropy",
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        metrics=["accuracy"]
    )

    return model


def model_summary(vocab_size=8000, max_len=35):
    """Print model summary with example dimensions."""
    model = build_caption_model(vocab_size, max_len)
    model.summary()
    print(f"\n  Vocab size : {vocab_size}")
    print(f"  Max length : {max_len}")
    print(f"  Parameters : {model.count_params():,}")


if __name__ == "__main__":
    model_summary()
