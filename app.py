"""Application web Flask pour la classification d'images (Base Wang).

Charge le modèle Keras entraîné (model_wang.keras) au démarrage et expose
une page minimaliste permettant d'importer une image et d'obtenir sa classe.

Lancement :
    /opt/homebrew/bin/python3.13 app.py
Puis ouvrir :
    http://127.0.0.1:5001
"""

import base64
import io
import json
import os
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from tensorflow import keras

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_wang.keras")
META_PATH = os.path.join(BASE_DIR, "model_meta.json")

DEFAULT_CLASSES = [
    "Afrique",
    "Plages",
    "Monuments",
    "Bus",
    "Dinosaures",
    "Éléphants",
    "Fleurs",
    "Chevaux",
    "Montagnes",
    "Plats",
]

app = Flask(__name__, template_folder=".", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 Mo max par upload

_model = None
_meta: dict[str, Any] = {"classes": DEFAULT_CLASSES, "input_size": [256, 256], "model_name": "Wang CNN"}


def load_artifacts() -> tuple[Any, dict[str, Any]]:
    """Charge une seule fois le modèle Keras et ses métadonnées."""
    global _model, _meta
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
            _meta = json.load(f)
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Modèle introuvable : {MODEL_PATH}. Exécutez d'abord le notebook projet2_wang.ipynb."
            )
        _model = keras.models.load_model(MODEL_PATH, compile=False)
    return _model, _meta


def classify_image_bytes(raw_bytes: bytes) -> dict[str, Any]:
    """Prétraitement et prédiction sur les octets bruts d'une image."""
    model, meta = load_artifacts()
    classes = meta["classes"]
    width, height = meta["input_size"]

    with Image.open(io.BytesIO(raw_bytes)) as img:
        img_rgb = ImageOps.exif_transpose(img).convert("RGB")
        img_resized = img_rgb.resize((width, height), Image.Resampling.BILINEAR)
        arr = np.asarray(img_resized, dtype=np.float32)

    probs = model.predict(arr[np.newaxis, ...], verbose=0)[0]
    sorted_idx = np.argsort(-probs)
    best_idx = int(sorted_idx[0])

    top3 = [
        {
            "class_id": int(i),
            "class_name": classes[int(i)],
            "confidence": round(float(probs[int(i)]) * 100.0, 2),
        }
        for i in sorted_idx[:3]
    ]
    return {
        "class_id": best_idx,
        "class_name": classes[best_idx],
        "confidence": round(float(probs[best_idx]) * 100.0, 2),
        "top3": top3,
        "model_name": meta.get("model_name", "Wang CNN"),
    }


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", result=None, error=None, preview_uri=None)


@app.route("/predict", methods=["POST"])
def predict_form():
    """Fallback HTML classique sans JavaScript."""
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return render_template("index.html", result=None, error="Veuillez sélectionner une image.", preview_uri=None), 400

    raw_bytes = uploaded.read()
    try:
        result = classify_image_bytes(raw_bytes)
        mime = uploaded.mimetype or "image/jpeg"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        preview_uri = f"data:{mime};base64,{b64}"
        return render_template("index.html", result=result, error=None, preview_uri=preview_uri)
    except Exception as exc:
        return render_template("index.html", result=None, error=f"Image invalide ou modèle indisponible : {exc}", preview_uri=None), 400


@app.route("/api/predict", methods=["POST"])
def predict_api():
    """Endpoint JSON utilisé par le formulaire asynchrone."""
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Veuillez sélectionner une image."}), 400

    raw_bytes = uploaded.read()
    try:
        result = classify_image_bytes(raw_bytes)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": f"Impossible de classifier cette image : {exc}"}), 400


if __name__ == "__main__":
    load_artifacts()
    print("Serveur prêt sur http://127.0.0.1:5001")
    app.run(host="127.0.0.1", port=5001, debug=False)
