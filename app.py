import os
import secrets
import json
from datetime import datetime
from pathlib import Path

from flask import Flask, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from image_caption_generator import (
    ARTIFACTS_DIR,
    BASE_DIR,
    artifact_paths,
    build_feature_extractor,
    generate_caption_for_image_path,
    load_trained_components,
)


UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MODEL_PATH = ARTIFACTS_DIR / "caption_model_full.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer_full.pkl"
META_PATH = ARTIFACTS_DIR / "metadata_full.pkl"
FULL_PATHS = artifact_paths()
EVALUATION_PATH = ARTIFACTS_DIR / "evaluation_full.json"
PREDICTION_HISTORY_PATH = ARTIFACTS_DIR / "prediction_history.json"
HISTORY_LIMIT = 8


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

model = None
tokenizer = None
metadata = None
feature_extractor = None


def decorate_caption(details):
    if not details:
        return None
    confidence = float(details.get("confidence", 0.0) or 0.0)
    return {
        **details,
        "caption": str(details.get("caption", "")).strip(),
        "confidence": confidence,
        "confidence_percent": confidence * 100.0,
        "confidence_label": f"{confidence * 100:.2f}%",
    }


def load_gallery_data():
    if not EVALUATION_PATH.exists():
        return {
            "metrics": None,
            "samples": [],
        }

    with EVALUATION_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)

    samples = []
    for sample in data.get("samples", []):
        samples.append(
            {
                "image_id": sample["image_id"],
                "image_url": url_for("dataset_image", filename=sample["image_id"]),
                "references": sample.get("references", []),
                "greedy": sample.get("greedy", ""),
                "beam": sample.get("beam", ""),
            }
        )

    metrics = {
        "evaluated_images": data.get("evaluated_images"),
        "greedy_bleu_1": data.get("greedy_bleu_1"),
        "greedy_bleu_4": data.get("greedy_bleu_4"),
        "beam_bleu_1": data.get("beam_bleu_1"),
        "beam_bleu_4": data.get("beam_bleu_4"),
    }
    return {
        "metrics": metrics,
        "samples": samples,
    }


def load_prediction_history():
    if not PREDICTION_HISTORY_PATH.exists():
        return []

    with PREDICTION_HISTORY_PATH.open("r", encoding="utf-8") as file:
        raw_items = json.load(file)

    history = []
    for item in raw_items[:HISTORY_LIMIT]:
        stored_name = item.get("stored_name")
        if not stored_name:
            continue
        image_path = UPLOADS_DIR / stored_name
        if not image_path.exists():
            continue
        history.append(
            {
                "original_filename": item.get("original_filename", stored_name),
                "image_url": url_for("static_upload", filename=stored_name),
                "timestamp": item.get("timestamp", ""),
                "greedy": {
                    "caption": item.get("greedy_caption", ""),
                    "confidence_label": f"{float(item.get('greedy_confidence', 0.0)) * 100:.2f}%",
                },
                "beam": {
                    "caption": item.get("beam_caption", ""),
                    "confidence_label": f"{float(item.get('beam_confidence', 0.0)) * 100:.2f}%",
                },
            }
        )
    return history


def append_prediction_history(original_filename, stored_name, greedy, beam):
    existing = []
    if PREDICTION_HISTORY_PATH.exists():
        with PREDICTION_HISTORY_PATH.open("r", encoding="utf-8") as file:
            existing = json.load(file)

    entry = {
        "original_filename": original_filename,
        "stored_name": stored_name,
        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "greedy_caption": greedy.get("caption", ""),
        "greedy_confidence": greedy.get("confidence", 0.0),
        "beam_caption": beam.get("caption", ""),
        "beam_confidence": beam.get("confidence", 0.0),
    }
    updated = [entry] + existing[:HISTORY_LIMIT - 1]
    PREDICTION_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PREDICTION_HISTORY_PATH.open("w", encoding="utf-8") as file:
        json.dump(updated, file, indent=2)


def allowed_file(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def ensure_model_loaded():
    global model, tokenizer, metadata, feature_extractor

    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists() or not META_PATH.exists():
        raise FileNotFoundError(
            "Full model artifacts are missing. Run full training first to create "
            "caption_model_full.keras, tokenizer_full.pkl, and metadata_full.pkl."
        )

    if model is None:
        model, tokenizer, metadata = load_trained_components(FULL_PATHS)
        feature_extractor = build_feature_extractor()


def generate_captions(image_path):
    ensure_model_loaded()
    captions = generate_caption_for_image_path(
        image_path,
        FULL_PATHS,
        beam_width=int(metadata.get("beam_width", 5)),
        min_words=int(metadata.get("min_words", 3)),
        feature_extractor=feature_extractor,
        repetition_penalty=1.35,
        model=model,
        tokenizer=tokenizer,
        metadata=metadata,
    )
    return {
        "greedy": decorate_caption(captions["greedy"]),
        "beam": decorate_caption(captions["beam"]),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    error = None
    image_url = None
    greedy = None
    beam = None
    filename = None
    gallery = load_gallery_data()
    history = load_prediction_history()

    if request.method == "POST":
        uploaded_file = request.files.get("image")
        if uploaded_file is None or uploaded_file.filename == "":
            error = "Choose an image file first."
        elif not allowed_file(uploaded_file.filename):
            error = "Use a JPG, JPEG, PNG, WEBP, or BMP image."
        else:
            safe_name = secure_filename(uploaded_file.filename)
            unique_name = f"{secrets.token_hex(8)}_{safe_name}"
            save_path = UPLOADS_DIR / unique_name
            uploaded_file.save(save_path)
            image_url = url_for("static_upload", filename=unique_name)
            filename = uploaded_file.filename

            try:
                captions = generate_captions(save_path)
                greedy = captions["greedy"]
                beam = captions["beam"]
                append_prediction_history(uploaded_file.filename, unique_name, greedy, beam)
                history = load_prediction_history()
            except Exception as exc:
                error = str(exc)

    return render_template(
        "index.html",
        error=error,
        image_url=image_url,
        filename=filename,
        greedy=greedy,
        beam=beam,
        metrics=gallery["metrics"],
        samples=gallery["samples"],
        history=history,
    )


@app.route("/uploads/<path:filename>")
def static_upload(filename):
    return send_from_directory(UPLOADS_DIR, filename)


@app.route("/dataset-images/<path:filename>")
def dataset_image(filename):
    return send_from_directory(BASE_DIR / "images", filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="127.0.0.1", port=port, debug=False)
