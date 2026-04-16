"""
model/caption_generator.py
--------------------------
Inference module: Generate captions for new images using the trained model.

Supports two decoding strategies:
  1. Greedy Search  — Always picks the highest-probability next word
  2. Beam Search    — Considers top-k candidates at each step (better quality)
"""

import os
import sys
import pickle
import numpy as np
from PIL import Image

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.applications import InceptionV3
from tensorflow.keras.applications.inception_v3 import preprocess_input

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
IMAGE_SIZE  = (299, 299)

# ─── Globals (lazy loaded) ───────────────────────────────────────────────────
_caption_model    = None
_feature_extractor = None
_tokenizer        = None
_meta             = None
_idx_to_word      = None


def _load_resources():
    """Lazy-load model, tokenizer, and feature extractor on first call."""
    global _caption_model, _feature_extractor, _tokenizer, _meta, _idx_to_word

    if _caption_model is not None:
        return  # already loaded

    print("[CaptionGenerator] Loading resources...")

    # Tokenizer
    with open(os.path.join(OUTPUTS_DIR, "tokenizer.pkl"), "rb") as f:
        _tokenizer = pickle.load(f)
    _idx_to_word = {v: k for k, v in _tokenizer.word_index.items()}

    # Metadata
    with open(os.path.join(OUTPUTS_DIR, "metadata.pkl"), "rb") as f:
        _meta = pickle.load(f)

    # Caption model (prefer best checkpoint)
    model_path = os.path.join(OUTPUTS_DIR, "model_best.h5")
    if not os.path.exists(model_path):
        model_path = os.path.join(OUTPUTS_DIR, "model_final.h5")
    _caption_model = load_model(model_path)
    print(f"[CaptionGenerator] Loaded caption model: {model_path}")

    # Feature extractor
    base = InceptionV3(weights="imagenet", include_top=False, pooling="avg")
    _feature_extractor = tf.keras.Model(inputs=base.input, outputs=base.output)
    print("[CaptionGenerator] Loaded InceptionV3 feature extractor.")


# ─── Image → Feature Vector ───────────────────────────────────────────────────

def extract_image_feature(image_path_or_pil):
    """
    Extract 2048-d InceptionV3 feature from an image file path or PIL Image.
    """
    _load_resources()

    if isinstance(image_path_or_pil, str):
        img = Image.open(image_path_or_pil).convert("RGB")
    else:
        img = image_path_or_pil.convert("RGB")

    img = img.resize(IMAGE_SIZE)
    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    feature = _feature_extractor.predict(arr, verbose=0)
    return feature[0]  # (2048,)


# ─── Greedy Search ────────────────────────────────────────────────────────────

def greedy_caption(image_feature):
    """Generate a caption using greedy decoding."""
    _load_resources()
    max_len = _meta["max_len"]
    in_text = "startseq"

    for _ in range(max_len):
        seq  = _tokenizer.texts_to_sequences([in_text])[0]
        seq  = pad_sequences([seq], maxlen=max_len, padding="post")
        pred = _caption_model.predict(
            [np.expand_dims(image_feature, axis=0), seq], verbose=0
        )
        # pred shape: (1, max_len, vocab_size) → take last time step
        pred_idx = np.argmax(pred[0, len(seq[0]) - 1, :])
        word = _idx_to_word.get(pred_idx)

        if word is None or word == "endseq":
            break
        in_text += " " + word

    caption = in_text.replace("startseq", "").strip()
    return caption.capitalize()


# ─── Beam Search ─────────────────────────────────────────────────────────────

def beam_search_caption(image_feature, beam_width=3):
    """
    Generate a caption using beam search for higher quality.
    
    Args:
        image_feature : (2048,) numpy array
        beam_width    : Number of beams to keep at each step

    Returns:
        Best caption string
    """
    _load_resources()
    max_len = _meta["max_len"]
    img_feat = np.expand_dims(image_feature, axis=0)  # (1, 2048)

    # Each beam: (log_prob, [word_indices])
    start_seq = _tokenizer.texts_to_sequences(["startseq"])[0]
    beams = [(0.0, start_seq)]
    completed = []

    for _ in range(max_len):
        candidates = []

        for log_prob, seq in beams:
            if len(seq) > 1 and seq[-1] == _tokenizer.word_index.get("endseq", 0):
                completed.append((log_prob, seq))
                continue

            padded = pad_sequences([seq], maxlen=max_len, padding="post")
            pred = _caption_model.predict([img_feat, padded], verbose=0)
            step_idx = min(len(seq) - 1, max_len - 1)
            probs = pred[0, step_idx, :]  # (vocab_size,)

            top_k = np.argsort(probs)[-beam_width:]
            for idx in top_k:
                new_log_prob = log_prob + np.log(probs[idx] + 1e-10)
                candidates.append((new_log_prob, seq + [int(idx)]))

        if not candidates:
            break

        # Keep top beam_width beams
        candidates.sort(key=lambda x: x[0], reverse=True)
        beams = candidates[:beam_width]

    # Choose best completed or best beam
    all_results = completed + beams
    all_results.sort(key=lambda x: x[0], reverse=True)
    best_seq = all_results[0][1]

    # Decode
    words = []
    for idx in best_seq:
        word = _idx_to_word.get(idx)
        if word in (None, "startseq", "endseq"):
            if word == "endseq":
                break
            continue
        words.append(word)

    return " ".join(words).capitalize()


# ─── High-Level API ───────────────────────────────────────────────────────────

def generate_caption(image_path_or_pil, strategy="beam", beam_width=3):
    """
    Main entry point: generate a caption for an image.

    Args:
        image_path_or_pil : File path (str) or PIL Image
        strategy          : "greedy" or "beam"
        beam_width        : Beam width (used only if strategy="beam")

    Returns:
        caption (str)
    """
    feature = extract_image_feature(image_path_or_pil)

    if strategy == "beam":
        return beam_search_caption(feature, beam_width=beam_width)
    else:
        return greedy_caption(feature)


# ─── CLI Test ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python caption_generator.py <image_path>")
        sys.exit(1)

    img_path = sys.argv[1]
    print(f"\nGenerating caption for: {img_path}")
    cap = generate_caption(img_path, strategy="beam", beam_width=3)
    print(f"\n📸 Caption: {cap}\n")
