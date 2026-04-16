"""
model/evaluate.py
-----------------
Evaluate the trained model on the test set using BLEU scores.

BLEU (Bilingual Evaluation Understudy) measures the quality of
machine-generated text by comparing it against reference captions.

Usage:
    python model/evaluate.py
"""

import os
import sys
import pickle
import numpy as np
from tqdm import tqdm

import nltk
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

# Download required NLTK data
nltk.download("punkt", quiet=True)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.caption_generator import generate_caption, extract_image_feature, _load_resources

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUTS_DIR  = os.path.join(BASE_DIR, "outputs")
FEATURES_DIR = os.path.join(BASE_DIR, "features")
DATA_DIR     = os.path.join(BASE_DIR, "data", "flickr8k")
IMAGES_DIR   = os.path.join(DATA_DIR, "Images")


def load_eval_data():
    with open(os.path.join(OUTPUTS_DIR, "captions.pkl"), "rb") as f:
        captions = pickle.load(f)
    with open(os.path.join(OUTPUTS_DIR, "splits.pkl"), "rb") as f:
        splits = pickle.load(f)
    with open(os.path.join(FEATURES_DIR, "image_features.pkl"), "rb") as f:
        features = pickle.load(f)
    return captions, splits["test"], features


def clean_caption_for_bleu(caption):
    """Strip startseq/endseq and tokenize for BLEU comparison."""
    caption = caption.replace("startseq", "").replace("endseq", "").strip()
    return caption.lower().split()


def evaluate():
    print("\n" + "=" * 55)
    print("  Image Caption Generator — BLEU Evaluation")
    print("=" * 55 + "\n")

    _load_resources()
    captions, test_ids, features = load_eval_data()

    print(f"  Evaluating on {len(test_ids)} test images...\n")

    references_corpus = []   # list of list of reference token lists
    hypotheses_corpus = []   # list of hypothesis token lists

    smoothie = SmoothingFunction().method1

    for img_id in tqdm(test_ids, desc="Generating captions"):
        if img_id not in features:
            continue

        feat = features[img_id]

        # Generate predicted caption
        pred_caption = generate_caption(
            feat if not isinstance(feat, str) else feat,
            strategy="greedy"
        )
        # Pass feature directly
        from model.caption_generator import greedy_caption
        pred_caption = greedy_caption(feat)
        hyp = clean_caption_for_bleu(pred_caption)

        # Reference captions (all 5)
        refs = [clean_caption_for_bleu(c) for c in captions.get(img_id, [])]

        if not refs or not hyp:
            continue

        references_corpus.append(refs)
        hypotheses_corpus.append(hyp)

    # Compute BLEU scores
    bleu1 = corpus_bleu(references_corpus, hypotheses_corpus, weights=(1.0, 0, 0, 0))
    bleu2 = corpus_bleu(references_corpus, hypotheses_corpus, weights=(0.5, 0.5, 0, 0))
    bleu3 = corpus_bleu(references_corpus, hypotheses_corpus, weights=(0.33, 0.33, 0.33, 0))
    bleu4 = corpus_bleu(references_corpus, hypotheses_corpus, weights=(0.25, 0.25, 0.25, 0.25))

    print("\n" + "─" * 40)
    print(f"  BLEU-1 Score : {bleu1:.4f}  ({bleu1*100:.2f}%)")
    print(f"  BLEU-2 Score : {bleu2:.4f}  ({bleu2*100:.2f}%)")
    print(f"  BLEU-3 Score : {bleu3:.4f}  ({bleu3*100:.2f}%)")
    print(f"  BLEU-4 Score : {bleu4:.4f}  ({bleu4*100:.2f}%)")
    print("─" * 40)
    print(f"\n  Evaluated {len(hypotheses_corpus)} images.")
    print("\n✅ Evaluation complete!\n")

    # Sample outputs
    print("─" * 40)
    print("  SAMPLE PREDICTIONS")
    print("─" * 40)
    for img_id in test_ids[:5]:
        if img_id not in features:
            continue
        from model.caption_generator import greedy_caption
        feat = features[img_id]
        pred = greedy_caption(feat)
        refs = captions.get(img_id, [])
        print(f"\n  Image   : {img_id}")
        print(f"  Pred    : {pred}")
        print(f"  Ref [0] : {refs[0] if refs else 'N/A'}")

    return bleu1, bleu2, bleu3, bleu4


if __name__ == "__main__":
    evaluate()
