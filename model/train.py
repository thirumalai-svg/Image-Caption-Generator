"""
model/train.py
--------------
Training pipeline for the Image Caption Generator.

Usage:
    python model/train.py

Loads preprocessed features, captions, tokenizer → trains CNN-LSTM model
with a data generator → saves best model checkpoint.
"""

import os
import sys
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.model import build_caption_model

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR  = os.path.join(BASE_DIR, "outputs")
FEATURES_DIR = os.path.join(BASE_DIR, "features")

# ─── Hyperparameters ──────────────────────────────────────────────────────────
EPOCHS     = 20
BATCH_SIZE = 64
EMBED_DIM  = 256
UNITS      = 256


# ─── Load Saved Artifacts ─────────────────────────────────────────────────────

def load_artifacts():
    print("[Loading] Tokenizer...")
    with open(os.path.join(OUTPUTS_DIR, "tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)

    print("[Loading] Metadata...")
    with open(os.path.join(OUTPUTS_DIR, "metadata.pkl"), "rb") as f:
        meta = pickle.load(f)

    print("[Loading] Captions...")
    with open(os.path.join(OUTPUTS_DIR, "captions.pkl"), "rb") as f:
        captions = pickle.load(f)

    print("[Loading] Splits...")
    with open(os.path.join(OUTPUTS_DIR, "splits.pkl"), "rb") as f:
        splits = pickle.load(f)

    print("[Loading] Image Features...")
    with open(os.path.join(FEATURES_DIR, "image_features.pkl"), "rb") as f:
        features = pickle.load(f)

    return tokenizer, meta, captions, splits, features


# ─── Data Generator ───────────────────────────────────────────────────────────

def data_generator(img_ids, captions, features, tokenizer, vocab_size, max_len, batch_size):
    """
    Yields batches of (image_features, partial_captions) → next_word (one-hot).
    Memory-efficient: processes one batch at a time.
    """
    img_batch, cap_batch, out_batch = [], [], []

    while True:
        for img_id in img_ids:
            if img_id not in features:
                continue
            feat = features[img_id]  # (2048,)

            for caption in captions.get(img_id, []):
                seq = tokenizer.texts_to_sequences([caption])[0]

                for i in range(1, len(seq)):
                    in_seq  = pad_sequences([seq[:i]], maxlen=max_len, padding="post")[0]
                    out_tok = seq[i]
                    out_vec = to_categorical([out_tok], num_classes=vocab_size)[0]

                    img_batch.append(feat)
                    cap_batch.append(in_seq)
                    out_batch.append(out_vec)

                    if len(img_batch) == batch_size:
                        yield (
                            [np.array(img_batch), np.array(cap_batch)],
                            np.array(out_batch).reshape(batch_size, 1, vocab_size)
                        )
                        img_batch, cap_batch, out_batch = [], [], []


def count_steps(img_ids, captions, max_len, batch_size):
    """Count total sequence pairs for steps_per_epoch."""
    total = 0
    for img_id in img_ids:
        for cap in captions.get(img_id, []):
            length = len(cap.split())
            total += max(0, length - 1)
    return max(1, total // batch_size)


# ─── Training ─────────────────────────────────────────────────────────────────

def train():
    print("\n" + "=" * 55)
    print("  Image Caption Generator — Training")
    print("=" * 55 + "\n")

    tokenizer, meta, captions, splits, features = load_artifacts()
    vocab_size = meta["vocab_size"]
    max_len    = meta["max_len"]
    train_ids  = splits["train"]
    val_ids    = splits["val"]

    print(f"\n  Vocab size : {vocab_size}")
    print(f"  Max length : {max_len}")
    print(f"  Train imgs : {len(train_ids)}")
    print(f"  Val imgs   : {len(val_ids)}\n")

    # Build model
    model = build_caption_model(vocab_size, max_len, EMBED_DIM, UNITS)
    model.summary()

    # Callbacks
    ckpt_path = os.path.join(OUTPUTS_DIR, "model_best.h5")
    callbacks = [
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1, min_lr=1e-6),
    ]

    # Generators
    train_gen = data_generator(train_ids, captions, features, tokenizer, vocab_size, max_len, BATCH_SIZE)
    val_gen   = data_generator(val_ids,   captions, features, tokenizer, vocab_size, max_len, BATCH_SIZE)
    train_steps = count_steps(train_ids, captions, max_len, BATCH_SIZE)
    val_steps   = count_steps(val_ids,   captions, max_len, BATCH_SIZE)

    print(f"\n  Steps/epoch (train): {train_steps}")
    print(f"  Steps/epoch (val)  : {val_steps}\n")

    # Train
    history = model.fit(
        train_gen,
        steps_per_epoch=train_steps,
        validation_data=val_gen,
        validation_steps=val_steps,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # Save final model
    final_path = os.path.join(OUTPUTS_DIR, "model_final.h5")
    model.save(final_path)
    print(f"\n[Saved] Final model → {final_path}")
    print(f"[Saved] Best model  → {ckpt_path}")
    print("\n✅ Training complete! Run model/evaluate.py next.\n")

    return history


if __name__ == "__main__":
    train()
