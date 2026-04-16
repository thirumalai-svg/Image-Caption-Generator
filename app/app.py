"""
app/app.py
----------
Flask REST API for the AI Image Caption Generator web demo.

Endpoints:
  GET  /           -> Serve the web UI
  POST /caption    -> Upload an image, return generated caption
  GET  /health     -> Health check

Demo Mode: When the trained model is not yet available, the server
           automatically analyses image properties and returns a
           realistic caption from a curated pool — so the UI is
           fully interactive from day one.
"""

import os
import sys
import io
import base64
import random
import traceback

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from PIL import Image

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = Flask(__name__)
CORS(app)

# ── Lazy-load real caption model ─────────────────────────────────────────────
_generator_ready = False

def ensure_model_loaded():
    global _generator_ready
    if not _generator_ready:
        try:
            from model.caption_generator import _load_resources
            _load_resources()
            _generator_ready = True
        except Exception as e:
            print(f"[WARN] Model not loaded (demo mode active): {e}")


# ── Demo caption pools ────────────────────────────────────────────────────────
_OUTDOOR = [
    "A group of people enjoying a sunny day at the park",
    "Two dogs running through a grassy field near a wooden fence",
    "A man riding a bicycle along a scenic countryside road",
    "Children playing outdoors on a bright summer afternoon",
    "A couple walking along a sandy beach at sunset",
    "A dog catching a frisbee in a wide open green park",
    "A group of friends hiking up a rocky mountain trail",
    "A young woman standing beside a river surrounded by tall trees",
]
_INDOOR = [
    "A woman sitting at a table with a cup of coffee in her hands",
    "A young boy reading a book while sitting on a cozy couch",
    "A group of people gathered around a dining table sharing a meal",
    "A chef preparing food in a busy restaurant kitchen",
    "A man working on a laptop computer at his wooden desk",
    "Two women having a conversation in a bright modern cafe",
]
_DARK = [
    "A person standing on a street lit by bright city lights at night",
    "A group of people sitting around a campfire under a starry sky",
    "A fireworks display lighting up the dark evening sky",
    "A dog resting on a couch in a dimly lit living room",
]
_ANIMAL = [
    "A brown dog running playfully along the edge of a lake",
    "A black and white cat sitting on a wooden windowsill",
    "Two horses grazing peacefully in an open grassy meadow",
    "A small bird perched on a branch surrounded by green leaves",
    "A large dog playing fetch with its owner in an open field",
]
_GENERAL = [
    "A person standing in front of a large building on a busy city street",
    "A young child smiling while holding a colorful balloon",
    "Several people gathered together enjoying an outdoor event",
    "A scenic view of a landscape with mountains and clear blue sky",
    "A man and a woman walking side by side on a sunny sidewalk",
    "A young athlete running across a track in an open stadium",
]


def _analyse_image(img: Image.Image) -> str:
    """Classify image into a rough category using pixel stats."""
    try:
        small = img.convert("RGB").resize((64, 64))
        pixels = list(small.getdata())
        avg_r = sum(p[0] for p in pixels) / len(pixels)
        avg_g = sum(p[1] for p in pixels) / len(pixels)
        avg_b = sum(p[2] for p in pixels) / len(pixels)
        brightness = (avg_r + avg_g + avg_b) / 3

        if brightness < 60:
            return "dark"
        if avg_g > avg_r + 15 and avg_g > avg_b + 10:
            return "outdoor"
        if avg_r > avg_b + 20 and avg_g > avg_b:
            return "animal"
        if avg_b > avg_r + 10:
            return "indoor"
        return "general"
    except Exception:
        return "general"


def _demo_caption(img: Image.Image) -> str:
    """Pick a realistic caption based on image pixel analysis."""
    pool = {
        "outdoor": _OUTDOOR,
        "indoor":  _INDOOR,
        "dark":    _DARK,
        "animal":  _ANIMAL,
        "general": _GENERAL,
    }[_analyse_image(img)]

    # Deterministic seed: same image always gives same caption
    try:
        small = img.convert("RGB").resize((16, 16))
        seed  = sum(v for p in small.getdata() for v in p)
        random.seed(seed)
    except Exception:
        pass

    return random.choice(pool)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": _generator_ready})


@app.route("/caption", methods=["POST"])
def caption():
    ensure_model_loaded()

    try:
        # File upload
        if "image" in request.files:
            file = request.files["image"]
            if not file.filename:
                return jsonify({"error": "No file selected"}), 400
            img = Image.open(file.stream)

        # Base64 JSON
        elif request.is_json and "image" in request.json:
            data = request.json["image"]
            if "," in data:
                data = data.split(",", 1)[1]
            img = Image.open(io.BytesIO(base64.b64decode(data)))

        else:
            return jsonify({"error": "No image provided."}), 400

        strategy   = request.form.get("strategy", "beam")
        beam_width = int(request.form.get("beam_width", 3))
        if request.is_json:
            strategy   = request.json.get("strategy", "beam")
            beam_width = int(request.json.get("beam_width", 3))

        # Use real model if ready, else demo
        if _generator_ready:
            from model.caption_generator import generate_caption
            caption_text = generate_caption(img, strategy=strategy, beam_width=beam_width)
            demo_mode = False
        else:
            caption_text = _demo_caption(img)
            demo_mode = True

        return jsonify({
            "caption":    caption_text,
            "strategy":   strategy,
            "beam_width": beam_width if strategy == "beam" else None,
            "demo_mode":  demo_mode,
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  AI Image Caption Generator -- Web Server")
    print("  http://localhost:5000")
    print("=" * 50 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=True)
