"""
data/preprocess.py
------------------
Preprocessing pipeline for the Flickr8k dataset:
  1. Load and clean captions
  2. Build vocabulary
  3. Extract image features using InceptionV3
  4. Save features and tokenizer for training
"""

import os
import re
import pickle
import string
from tqdm import tqdm

import numpy as np
from PIL import Image

import tensorflow as tf
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR      = os.path.join(BASE_DIR, "data", "flickr8k")
IMAGES_DIR    = os.path.join(DATA_DIR, "Images")
CAPTIONS_FILE = os.path.join(DATA_DIR, "captions.txt")
FEATURES_DIR  = os.path.join(BASE_DIR, "features")
OUTPUTS_DIR   = os.path.join(BASE_DIR, "outputs")

os.makedirs(FEATURES_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

IMAGE_SIZE = (299, 299)  # InceptionV3 input size


# ─── Caption Cleaning ─────────────────────────────────────────────────────────

def load_captions(filepath):
    """Load captions from Flickr8k captions.txt into a dict: {image_id: [captions]}"""
    captions = {}
    with open(filepath, "r") as f:
        lines = f.readlines()

    for line in lines[1:]:  # skip header row
        line = line.strip()
        if not line:
            continue
        parts = line.split(",", 1)
        if len(parts) != 2:
            continue
        image_name, caption = parts[0].strip(), parts[1].strip()
        image_id = image_name.split(".")[0]  # remove .jpg
        captions.setdefault(image_id, []).append(caption)

    print(f"[Captions] Loaded {len(captions)} unique images.")
    return captions


def clean_caption(caption):
    """Lowercase, remove punctuation, digits, short words."""
    caption = caption.lower()
    caption = re.sub(r"[^a-z\s]", "", caption)        # keep only letters
    caption = re.sub(r"\s+", " ", caption).strip()     # normalize whitespace
    tokens = [w for w in caption.split() if len(w) > 1]  # remove 1-char words
    caption = "startseq " + " ".join(tokens) + " endseq"
    return caption


def clean_all_captions(captions_dict):
    cleaned = {}
    for img_id, caps in captions_dict.items():
        cleaned[img_id] = [clean_caption(c) for c in caps]
    print(f"[Captions] Cleaned {sum(len(v) for v in cleaned.values())} captions.")
    return cleaned


# ─── Tokenizer ────────────────────────────────────────────────────────────────

def build_tokenizer(captions_dict):
    """Fit a Keras Tokenizer on all captions."""
    all_captions = [cap for caps in captions_dict.values() for cap in caps]
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(all_captions)
    vocab_size = len(tokenizer.word_index) + 1
    max_len = max(len(c.split()) for c in all_captions)
    print(f"[Tokenizer] Vocab size: {vocab_size} | Max caption length: {max_len}")
    return tokenizer, vocab_size, max_len


# ─── Feature Extraction ───────────────────────────────────────────────────────

def build_feature_extractor():
    """Load InceptionV3 without the top classification layer."""
    base_model = InceptionV3(weights="imagenet", include_top=False, pooling="avg")
    model = tf.keras.Model(inputs=base_model.input, outputs=base_model.output)
    print("[Model] InceptionV3 feature extractor loaded.")
    return model


def extract_features(images_dir, model):
    """Extract 2048-d feature vector for each image."""
    features = {}
    image_files = [f for f in os.listdir(images_dir) if f.endswith(".jpg")]

    print(f"[Features] Extracting features for {len(image_files)} images...")
    for img_file in tqdm(image_files):
        img_path = os.path.join(images_dir, img_file)
        try:
            img = Image.open(img_path).convert("RGB").resize(IMAGE_SIZE)
            img_array = np.array(img, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)
            feature = model.predict(img_array, verbose=0)
            img_id = img_file.split(".")[0]
            features[img_id] = feature[0]  # shape: (2048,)
        except Exception as e:
            print(f"  [WARN] Skipped {img_file}: {e}")

    print(f"[Features] Extracted features for {len(features)} images.")
    return features


# ─── Train / Test Split ───────────────────────────────────────────────────────

def split_data(captions_dict, train_ratio=0.8, val_ratio=0.1):
    img_ids = list(captions_dict.keys())
    np.random.seed(42)
    np.random.shuffle(img_ids)
    n = len(img_ids)
    train_end = int(n * train_ratio)
    val_end   = int(n * (train_ratio + val_ratio))
    return img_ids[:train_end], img_ids[train_end:val_end], img_ids[val_end:]


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 55)
    print("  Image Caption Generator — Preprocessing Pipeline")
    print("=" * 55 + "\n")

    # 1. Load & clean captions
    raw_captions   = load_captions(CAPTIONS_FILE)
    clean_captions = clean_all_captions(raw_captions)

    # 2. Build tokenizer
    tokenizer, vocab_size, max_len = build_tokenizer(clean_captions)

    # Save tokenizer
    tok_path = os.path.join(OUTPUTS_DIR, "tokenizer.pkl")
    with open(tok_path, "wb") as f:
        pickle.dump(tokenizer, f)
    print(f"[Saved] Tokenizer → {tok_path}")

    # Save metadata
    meta_path = os.path.join(OUTPUTS_DIR, "metadata.pkl")
    with open(meta_path, "wb") as f:
        pickle.dump({"vocab_size": vocab_size, "max_len": max_len}, f)
    print(f"[Saved] Metadata  → {meta_path}")

    # Save cleaned captions
    caps_path = os.path.join(OUTPUTS_DIR, "captions.pkl")
    with open(caps_path, "wb") as f:
        pickle.dump(clean_captions, f)
    print(f"[Saved] Captions  → {caps_path}")

    # 3. Split data
    train_ids, val_ids, test_ids = split_data(clean_captions)
    splits_path = os.path.join(OUTPUTS_DIR, "splits.pkl")
    with open(splits_path, "wb") as f:
        pickle.dump({"train": train_ids, "val": val_ids, "test": test_ids}, f)
    print(f"[Saved] Splits    → {splits_path}")
    print(f"        Train: {len(train_ids)} | Val: {len(val_ids)} | Test: {len(test_ids)}")

    # 4. Extract image features
    extractor = build_feature_extractor()
    features  = extract_features(IMAGES_DIR, extractor)

    feat_path = os.path.join(FEATURES_DIR, "image_features.pkl")
    with open(feat_path, "wb") as f:
        pickle.dump(features, f)
    print(f"[Saved] Features  → {feat_path}")

    print("\n✅ Preprocessing complete! Run model/train.py next.\n")


if __name__ == "__main__":
    main()
