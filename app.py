import re
from capture_window import collect
import json
import base64
import logging
from collections import deque

import numpy as np
import cv2
import mediapipe as mp
from flask import Flask, request, jsonify, render_template
from tensorflow.keras.models import load_model

# =========================================================
# Logging
# =========================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# =========================================================
# Flask app
# =========================================================
app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)

# =========================================================
# Constants
# =========================================================
from asset_paths import resolve_assets
from pathlib import Path
MODEL_PATH, LABELS_PATH = resolve_assets(Path(__file__).resolve().parent)

SEQUENCE_LENGTH = 90
NUM_LANDMARKS = 21
NUM_COORDS = 3
FEATURES_PER_HAND = NUM_LANDMARKS * NUM_COORDS   # 63
TOTAL_FEATURES = FEATURES_PER_HAND * 2           # 126

# =========================================================
# Helpers
# =========================================================
def normalize_label(label: str) -> str:
    label = str(label).strip().lower()
    label = re.sub(r"\s+", "_", label)
    label = re.sub(r"[^\w]", "", label)
    return label

# =========================================================
# Load model
# =========================================================
model = None

try:
    logger.info("Loading model from %s ...", MODEL_PATH)
    model = load_model(MODEL_PATH, compile=False)
    logger.info("Model loaded successfully. Input shape: %s", model.input_shape)
except Exception as exc:
    logger.error("Failed to load model: %s", exc)

# =========================================================
# Load labels
# Supports:
# 1) list  -> ["salam", "shukran", ...]
# 2) dict  -> {"0": "salam", "1": "shukran", ...}
# =========================================================
labels_display = {}
labels_normalized = {}

try:
    logger.info("Loading labels from %s ...", LABELS_PATH)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        raw_labels = json.load(f)

    if isinstance(raw_labels, list):
        labels_display = {i: str(lbl) for i, lbl in enumerate(raw_labels)}
    elif isinstance(raw_labels, dict):
        labels_display = {int(k): str(v) for k, v in raw_labels.items()}
    else:
        raise ValueError("labels.json must be a list or dict")

    labels_display = dict(sorted(labels_display.items(), key=lambda x: x[0]))
    labels_normalized = {i: normalize_label(lbl) for i, lbl in labels_display.items()}

    logger.info("Labels loaded: %s", list(labels_display.values()))
except Exception as exc:
    logger.error("Failed to load labels: %s", exc)
    labels_display = {}
    labels_normalized = {}

# =========================================================
# MediaPipe Hands
# =========================================================
mp_hands = mp.solutions.hands
hands_model = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

logger.info("MediaPipe Hands initialized.")

# =========================================================
# Sequence buffer
# =========================================================
sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)

# =========================================================
# Landmark extraction
# =========================================================
def extract_landmarks(image_bgr: np.ndarray):
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    results = hands_model.process(image_rgb)

    left_hand = np.zeros(FEATURES_PER_HAND, dtype=np.float32)
    right_hand = np.zeros(FEATURES_PER_HAND, dtype=np.float32)

    landmarks_for_frontend = []

    if results.multi_hand_landmarks and results.multi_handedness:
        for hand_lms, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
            hand_label = handedness.classification[0].label  # "Left" or "Right"

            coords = []
            points = []

            for lm in hand_lms.landmark:
                coords.extend([lm.x, lm.y, lm.z])
                points.append({
                    "x": float(lm.x),
                    "y": float(lm.y),
                    "z": float(lm.z)
                })

            coords_arr = np.array(coords, dtype=np.float32)

            if hand_label == "Left":
                left_hand = coords_arr
            else:
                right_hand = coords_arr

            landmarks_for_frontend.append({
                "hand": hand_label,
                "points": points
            })

    feature_vector = np.concatenate([left_hand, right_hand], axis=0)
    return feature_vector, landmarks_for_frontend

# =========================================================
# Inference
# =========================================================
def run_inference(sequence):
    if model is None:
        return None, 0.0, []

    input_array = np.expand_dims(np.array(sequence, dtype=np.float32), axis=0)
    probs = model.predict(input_array, verbose=0)[0]

    predicted_index = int(np.argmax(probs))
    confidence = float(probs[predicted_index])

    return predicted_index, confidence, probs.tolist()

# =========================================================
# Routes
# =========================================================
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "num_labels": len(labels_display),
        "sequence_length": SEQUENCE_LENGTH,
        "features_per_frame": TOTAL_FEATURES
    })

@app.route("/api/labels", methods=["GET"])
def get_labels():
    return jsonify({
        "labels": [
            {
                "index": i,
                "display": labels_display.get(i, ""),
                "normalized": labels_normalized.get(i, "")
            }
            for i in sorted(labels_display.keys())
        ]
    })

@app.route("/api/predict", methods=["POST"])
def predict():
    global sequence_buffer

    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Invalid JSON body"}), 400

    if data.get("reset", False):
        sequence_buffer.clear()
        return jsonify({
            "prediction": None,
            "prediction_display": None,
            "confidence": 0.0,
            "buffer_size": 0,
            "ready": False,
            "landmarks": [],
            "all_probs": [],
            "error": None
        })

    frame_b64 = data.get("frame")
    if not frame_b64:
        return jsonify({"error": "Missing 'frame' field"}), 400

    try:
        if "," in frame_b64:
            frame_b64 = frame_b64.split(",", 1)[1]

        frame_bytes = base64.b64decode(frame_b64)
        np_arr = np.frombuffer(frame_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if image_bgr is None:
            raise ValueError("cv2.imdecode returned None")
    except Exception as exc:
        return jsonify({"error": f"Frame decode error: {exc}"}), 400

    try:
        feature_vector, landmarks = extract_landmarks(image_bgr)
    except Exception as exc:
        logger.error("Landmark extraction error: %s", exc)
        return jsonify({"error": f"Landmark extraction error: {exc}"}), 500

    try:
        buffer_size, batch = collect(sequence_buffer, feature_vector,
                                     data.get("capture_ms"), np.zeros(TOTAL_FEATURES, dtype=np.float32))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    ready = batch is not None

    prediction_norm = None
    prediction_display = None
    confidence = 0.0
    all_probs = []

    if ready and np.any(batch):
        try:
            predicted_index, confidence, all_probs = run_inference(batch)
            if predicted_index is not None:
                prediction_norm = labels_normalized.get(predicted_index, "")
                prediction_display = labels_display.get(predicted_index, "")
        except Exception as exc:
            logger.error("Inference error: %s", exc)
            return jsonify({"error": f"Inference error: {exc}"}), 500

    return jsonify({
        "prediction": prediction_norm,
        "prediction_display": prediction_display,
        "confidence": round(confidence, 4),
        "buffer_size": buffer_size,
        "ready": ready,
        "landmarks": landmarks,
        "all_probs": all_probs,
        "error": None
    })

# =========================================================
# Main
# =========================================================
if __name__ == "__main__":
    from isolated_server import install
    import sys
    install(sys.modules[__name__], lambda: mp_hands.Hands(
        static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5,
        min_tracking_confidence=0.5))
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)


