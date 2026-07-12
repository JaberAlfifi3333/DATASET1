"""
app.py
------
Flask web app for the damage/defect detector.

Workflow:
  1. Staff/camera uploads an image (or a monitored folder feeds images in).
  2. Model predicts damaged / undamaged.
  3. If damaged -> image is auto-saved as a "capture" with timestamp + confidence,
     logged to captures.json, and shown at the top of the maintenance dashboard.
  4. Dashboard shows: live feed of captures, damaged vs undamaged distribution
     (counts/chart), and a history table for maintenance staff.

Run:
    python app.py
Then open http://localhost:5000
"""

import os
import json
import uuid
from datetime import datetime

from flask import Flask, request, jsonify, render_template, url_for
import numpy as np

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CAPTURES_DIR = os.path.join(BASE_DIR, "static", "captures")
LOG_PATH = os.path.join(BASE_DIR, "captures.json")
MODEL_PATH = os.path.join(BASE_DIR, "model", "defect_model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "model", "labels.json")
IMG_SIZE = 224
DAMAGE_THRESHOLD = 0.5  # sigmoid output >= this => damaged

os.makedirs(CAPTURES_DIR, exist_ok=True)

# --- Load model (lazy, so the UI still works / gives a clear error if not trained yet) ---
_model = None
_class_indices = {"undamaged": 0, "damaged": 1}


def get_model():
    global _model, _class_indices
    if _model is None:
        import tensorflow as tf
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                "No trained model found at model/defect_model.h5. "
                "Run augment_data.py then train_model.py first."
            )
        _model = tf.keras.models.load_model(MODEL_PATH)
        if os.path.exists(LABELS_PATH):
            with open(LABELS_PATH) as f:
                _class_indices = json.load(f)
    return _model


def preprocess_image(path):
    from tensorflow.keras.preprocessing.image import load_img, img_to_array
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    img = load_img(path, target_size=(IMG_SIZE, IMG_SIZE))
    arr = img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return arr


def load_log():
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH) as f:
            return json.load(f)
    return []


def save_log(entries):
    with open(LOG_PATH, "w") as f:
        json.dump(entries, f, indent=2)


@app.route("/")
def dashboard():
    entries = load_log()
    entries_sorted = sorted(entries, key=lambda e: e["timestamp"], reverse=True)
    damaged_count = sum(1 for e in entries if e["result"] == "damaged")
    undamaged_count = sum(1 for e in entries if e["result"] == "undamaged")
    return render_template(
        "dashboard.html",
        entries=entries_sorted,
        damaged_count=damaged_count,
        undamaged_count=undamaged_count,
        total=len(entries),
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded. Use form field 'image'."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Empty filename."}), 400

    ext = os.path.splitext(file.filename)[1].lower() or ".jpg"
    uid = uuid.uuid4().hex[:10]
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    safe_name = f"{uid}{ext}"
    save_path = os.path.join(CAPTURES_DIR, safe_name)
    file.save(save_path)

    try:
        model = get_model()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    arr = preprocess_image(save_path)
    pred = float(model.predict(arr, verbose=0)[0][0])

    # class_indices tells us which index corresponds to "damaged"
    damaged_index = _class_indices.get("damaged", 1)
    is_damaged = (pred >= DAMAGE_THRESHOLD) if damaged_index == 1 else (pred < DAMAGE_THRESHOLD)
    confidence = pred if damaged_index == 1 else (1 - pred)
    result = "damaged" if is_damaged else "undamaged"

    entry = {
        "id": uid,
        "filename": safe_name,
        "timestamp": timestamp,
        "result": result,
        "confidence": round(confidence * 100, 1),
        "reviewed": False,
    }

    entries = load_log()
    entries.append(entry)
    save_log(entries)

    return jsonify({
        "result": result,
        "confidence": entry["confidence"],
        "image_url": url_for("static", filename=f"captures/{safe_name}"),
        "sent_to_maintenance": is_damaged,
    })


@app.route("/mark_reviewed/<entry_id>", methods=["POST"])
def mark_reviewed(entry_id):
    entries = load_log()
    for e in entries:
        if e["id"] == entry_id:
            e["reviewed"] = True
    save_log(entries)
    return jsonify({"ok": True})


@app.route("/api/stats")
def stats():
    entries = load_log()
    damaged = sum(1 for e in entries if e["result"] == "damaged")
    undamaged = sum(1 for e in entries if e["result"] == "undamaged")
    return jsonify({"damaged": damaged, "undamaged": undamaged, "total": len(entries)})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
