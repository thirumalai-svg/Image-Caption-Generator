# 🖼️ AI-Powered Image Caption Generator

> *"To engineer an intelligent system capable of bridging the gap between visual understanding and language generation, enabling machines to narrate visual scenes with contextual awareness, creativity, and precision."*

---

## 🚀 Project Overview

An end-to-end deep learning system that analyzes images and generates accurate, human-like captions using:
- **InceptionV3** (CNN Encoder) — Pre-trained on ImageNet for powerful visual feature extraction
- **LSTM with Attention** (RNN Decoder) — Generates natural language descriptions word by word
- **Flickr8k Dataset** — 8,000 images with 5 captions each

---

## 🏗️ Project Structure

```
AIML PROJECT/
├── data/
│   ├── download_data.py       # Download Flickr8k dataset
│   └── preprocess.py          # Caption & image preprocessing
├── model/
│   ├── model.py               # CNN-LSTM model architecture
│   ├── train.py               # Training pipeline
│   ├── evaluate.py            # BLEU score evaluation
│   └── caption_generator.py   # Inference & caption generation
├── app/
│   ├── app.py                 # Flask REST API
│   ├── templates/index.html   # Web demo UI
│   └── static/                # CSS & JS
├── outputs/                   # Saved model & tokenizer
├── features/                  # Extracted image features
├── notebook/
│   └── image_captioning.ipynb # Jupyter Notebook
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data
python -c "import nltk; nltk.download('punkt')"

# 3. Download Flickr8k dataset (follow instructions in data/download_data.py)
python data/download_data.py

# 4. Preprocess data & extract features
python data/preprocess.py

# 5. Train the model
python model/train.py

# 6. Evaluate (BLEU scores)
python model/evaluate.py

# 7. Run the web app
python app/app.py
```

---

## 🌐 Web Demo

After running `python app/app.py`, open your browser at:
```
http://localhost:5000
```
Upload any image and get an AI-generated caption instantly!

---

## 📊 Model Architecture

```
Image → InceptionV3 → Dense(256) ──────────────────┐
                                                     ↓
Caption → Embedding → LSTM(256) → Dense(256) → Add → Dense(vocab_size) → Softmax
```

---

## 📈 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| BLEU-1 | Unigram precision |
| BLEU-2 | Bigram precision |
| BLEU-3 | Trigram precision |
| BLEU-4 | 4-gram precision (main metric) |

---

## 🛠️ Technologies Used

- Python 3.10+
- TensorFlow 2.x / Keras
- InceptionV3 (Transfer Learning)
- LSTM (Sequence Modeling)
- Flask (REST API)
- HTML5 / CSS3 / JavaScript

---

## 👤 Author

**AIML Project — Image Caption Generator**  
Powered by Deep Learning | Computer Vision + NLP
