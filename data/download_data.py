"""
data/download_data.py
---------------------
Instructions and helper script to download the Flickr8k dataset.

The Flickr8k dataset requires a manual download from Kaggle.
This script verifies the downloaded files and sets up the data directory.

Steps:
1. Go to: https://www.kaggle.com/datasets/adityajn105/flickr8k
2. Download and extract the zip — you should get:
      Images/      (8,091 .jpg files)
      captions.txt (image-caption pairs)
3. Place them inside:  data/flickr8k/Images/  and  data/flickr8k/captions.txt
4. Run this script to verify.
"""

import os
import sys

DATA_DIR = os.path.join(os.path.dirname(__file__), "flickr8k")
IMAGES_DIR = os.path.join(DATA_DIR, "Images")
CAPTIONS_FILE = os.path.join(DATA_DIR, "captions.txt")


def verify_dataset():
    print("=" * 50)
    print("  Flickr8k Dataset Verification")
    print("=" * 50)

    # Check directories
    if not os.path.exists(IMAGES_DIR):
        print(f"[ERROR] Images directory not found: {IMAGES_DIR}")
        print("  → Create the folder and place all .jpg images inside.")
        sys.exit(1)

    # Count images
    images = [f for f in os.listdir(IMAGES_DIR) if f.endswith(".jpg")]
    print(f"[OK] Found {len(images)} images in {IMAGES_DIR}")

    if len(images) < 8000:
        print(f"[WARNING] Expected ~8091 images, found {len(images)}. Dataset may be incomplete.")

    # Check captions file
    if not os.path.exists(CAPTIONS_FILE):
        print(f"[ERROR] Captions file not found: {CAPTIONS_FILE}")
        print("  → Download captions.txt from Kaggle and place it in data/flickr8k/")
        sys.exit(1)

    with open(CAPTIONS_FILE, "r") as f:
        lines = f.readlines()

    print(f"[OK] Found {len(lines)} caption entries in {CAPTIONS_FILE}")
    print("\n[SAMPLE ENTRIES]")
    for line in lines[1:4]:  # skip header
        print(f"  {line.strip()}")

    print("\n✅ Dataset looks good! Run data/preprocess.py next.")


if __name__ == "__main__":
    verify_dataset()
