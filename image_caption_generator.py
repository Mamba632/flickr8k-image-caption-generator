import argparse
import json
import os
import pickle
import random
import re
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(__file__).resolve().parent / "artifacts" / ".matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from sklearn.model_selection import train_test_split
from tensorflow.keras.applications.inception_v3 import InceptionV3, preprocess_input
from tensorflow.keras.callbacks import EarlyStopping, LearningRateScheduler, ModelCheckpoint
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Embedding, Input, LSTM, add
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tqdm.auto import tqdm

try:
    import seaborn as sns
except ImportError:
    sns = None

tf.get_logger().setLevel("ERROR")
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"
CAPTIONS_PATH = BASE_DIR / "captions.txt"
ARTIFACTS_DIR = BASE_DIR / "artifacts"


def artifact_paths(limit_images=None):
    suffix = f"limit_{limit_images}" if limit_images else "full"
    return {
        "features": ARTIFACTS_DIR / f"image_features_{suffix}.pkl",
        "tokenizer": ARTIFACTS_DIR / f"tokenizer_{suffix}.pkl",
        "model": ARTIFACTS_DIR / f"caption_model_{suffix}.keras",
        "checkpoint": ARTIFACTS_DIR / f"caption_model_best_{suffix}.keras",
        "metadata": ARTIFACTS_DIR / f"metadata_{suffix}.pkl",
        "history": ARTIFACTS_DIR / f"history_{suffix}.json",
        "evaluation": ARTIFACTS_DIR / f"evaluation_{suffix}.json",
        "plot": ARTIFACTS_DIR / f"training_loss_{suffix}.png",
    }


def set_random_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_caption_table(captions_path=CAPTIONS_PATH):
    df = pd.read_csv(captions_path, sep="|")
    required = {"image_name", "caption_text"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns in captions file: {sorted(missing)}")

    df = df[["image_name", "caption_text"]].dropna()
    df["caption_text"] = df["caption_text"].map(clean_text)
    df = df[df["caption_text"].str.len() > 0].copy()
    df["caption"] = "start " + df["caption_text"] + " end"
    return df


def filter_existing_images(df, images_dir=IMAGES_DIR):
    if not images_dir.exists():
        raise FileNotFoundError(f"Images folder not found: {images_dir}")

    image_files = {path.name for path in images_dir.glob("*") if path.is_file()}
    if not image_files:
        raise ValueError(f"No image files found in: {images_dir}")

    filtered = df[df["image_name"].isin(image_files)].copy()
    missing_count = len(df) - len(filtered)
    if missing_count:
        print(f"Skipped {missing_count} captions whose image files were not found.")
    return filtered


def split_image_ids(image_ids, test_size=0.10, val_size=0.15, random_state=42):
    train_ids, temp_ids = train_test_split(
        image_ids,
        test_size=test_size + val_size,
        random_state=random_state,
    )
    relative_test_size = test_size / (test_size + val_size)
    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=relative_test_size,
        random_state=random_state,
    )
    return set(train_ids), set(val_ids), set(test_ids)


def summarize_artifacts(paths):
    for label, path in paths.items():
        status = "found" if path.exists() else "missing"
        print(f"{label}: {status} - {path}")


def make_caption_lines(df):
    return [
        f"{row.image_name}\t{row.caption}"
        for row in df.itertuples(index=False)
    ]


def build_tokenizer(train_captions):
    tokenizer = Tokenizer(oov_token="<unk>")
    tokenizer.fit_on_texts(train_captions)
    return tokenizer


def preprocess_image(image_path):
    img = load_img(image_path, target_size=(299, 299))
    img = img_to_array(img)
    return preprocess_input(img)


def build_feature_extractor():
    return InceptionV3(weights="imagenet", include_top=False, pooling="avg")


def extract_image_features(
    model,
    image_ids,
    images_dir=IMAGES_DIR,
    save_path=None,
    batch_size=32,
    save_every=256,
    force_rebuild=False,
):
    if batch_size < 1:
        raise ValueError("feature extraction batch_size must be at least 1.")

    features = {}
    if save_path is not None and save_path.exists() and not force_rebuild:
        features = load_pickle(save_path)

    pending_ids = [image_id for image_id in sorted(image_ids) if image_id not in features]
    if not pending_ids:
        print(f"Using existing features from {save_path}")
        return features

    progress = tqdm(total=len(image_ids), initial=len(features), desc="Extracting image features")
    processed_since_save = 0

    for start_idx in range(0, len(pending_ids), batch_size):
        batch_ids = pending_ids[start_idx:start_idx + batch_size]
        batch_images = []
        for image_id in batch_ids:
            image_path = images_dir / image_id
            batch_images.append(preprocess_image(image_path))

        batch_array = np.stack(batch_images, axis=0)
        batch_features = model.predict(batch_array, verbose=0)

        for image_id, feature in zip(batch_ids, batch_features):
            features[image_id] = feature.flatten()

        progress.update(len(batch_ids))
        processed_since_save += len(batch_ids)

        if save_path is not None and processed_since_save >= save_every:
            save_pickle(save_path, features)
            processed_since_save = 0

    progress.close()

    if save_path is not None:
        save_pickle(save_path, features)

    return features


def data_generator(captions, image_features, tokenizer, max_caption_length, vocab_size, batch_size):
    while True:
        shuffled = captions.copy()
        np.random.shuffle(shuffled)
        for start_idx in range(0, len(shuffled), batch_size):
            batch = shuffled[start_idx:start_idx + batch_size]
            x_images, x_captions, y_words = [], [], []

            for item in batch:
                image_id, caption_text = item.split("\t", 1)
                seq = tokenizer.texts_to_sequences([caption_text])[0]
                for i in range(1, len(seq)):
                    in_seq = pad_sequences([seq[:i]], maxlen=max_caption_length)[0]
                    x_images.append(image_features[image_id])
                    x_captions.append(in_seq)
                    y_words.append(seq[i])

            yield (
                np.array(x_images, dtype=np.float32),
                np.array(x_captions, dtype=np.int32),
            ), np.array(y_words, dtype=np.int32)


def build_caption_model(
    vocab_size,
    max_caption_length,
    cnn_output_dim=2048,
    embedding_dim=256,
    lstm_units=256,
    dense_units=256,
    dropout_rate=0.25,
    learning_rate=0.001,
):
    input_image = Input(shape=(cnn_output_dim,), name="features_input")
    image_branch = BatchNormalization()(input_image)
    image_branch = Dense(dense_units, activation="relu")(image_branch)
    image_branch = Dropout(dropout_rate)(image_branch)
    image_branch = BatchNormalization()(image_branch)

    input_caption = Input(shape=(max_caption_length,), name="sequence_input")
    caption_branch = Embedding(vocab_size, embedding_dim, mask_zero=True)(input_caption)
    caption_branch = Dropout(dropout_rate)(caption_branch)
    caption_branch = LSTM(lstm_units, dropout=dropout_rate)(caption_branch)

    decoder = add([image_branch, caption_branch])
    decoder = Dense(dense_units, activation="relu")(decoder)
    decoder = Dropout(dropout_rate)(decoder)
    output = Dense(vocab_size, activation="softmax", name="output_layer")(decoder)

    model = Model(inputs=[input_image, input_caption], outputs=output, name="image_captioning")
    model.compile(
        loss="sparse_categorical_crossentropy",
        optimizer=Adam(learning_rate=learning_rate, clipnorm=1.0),
    )
    return model


def train_model(
    train_captions,
    val_captions,
    train_features,
    val_features,
    tokenizer,
    epochs,
    batch_size,
    checkpoint_path,
    embedding_dim,
    lstm_units,
    dense_units,
    dropout_rate,
    learning_rate,
):
    if epochs < 1:
        raise ValueError("--epochs must be at least 1.")
    if batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if not train_captions:
        raise ValueError("No training captions available.")
    if not val_captions:
        raise ValueError("No validation captions available.")
    if not train_features:
        raise ValueError("No training image features available.")
    if not val_features:
        raise ValueError("No validation image features available.")

    vocab_size = len(tokenizer.word_index) + 1
    max_caption_length = max(len(caption.split()) for caption in train_captions)
    cnn_output_dim = len(next(iter(train_features.values())))

    model = build_caption_model(
        vocab_size,
        max_caption_length,
        cnn_output_dim,
        embedding_dim,
        lstm_units,
        dense_units,
        dropout_rate,
        learning_rate,
    )
    train_gen = data_generator(
        train_captions,
        train_features,
        tokenizer,
        max_caption_length,
        vocab_size,
        batch_size,
    )
    val_gen = data_generator(
        val_captions,
        val_features,
        tokenizer,
        max_caption_length,
        vocab_size,
        batch_size,
    )

    early_stopping = EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    checkpoint = ModelCheckpoint(
        filepath=checkpoint_path,
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    def lr_scheduler(epoch, learning_rate):
        return float(learning_rate * tf.math.exp(-0.2))

    history = model.fit(
        train_gen,
        steps_per_epoch=max(1, len(train_captions) // batch_size),
        validation_data=val_gen,
        validation_steps=max(1, len(val_captions) // batch_size),
        epochs=epochs,
        callbacks=[checkpoint, early_stopping, LearningRateScheduler(lr_scheduler)],
    )

    return model, history, max_caption_length, cnn_output_dim


def plot_history(history, plot_path):
    losses = history.history.get("loss", [])
    val_losses = history.history.get("val_loss", [])
    epochs = list(range(1, len(losses) + 1))

    if not losses:
        print("No training history was recorded, so no plot was saved.")
        return

    plt.figure(figsize=(12, 6), dpi=160)
    if sns is not None:
        sns.set_style("whitegrid")
    plt.plot(epochs, losses, marker="o", linewidth=2, label="train loss")
    if val_losses:
        plt.plot(epochs, val_losses, marker="o", linewidth=2, label="validation loss")
    if len(epochs) == 1:
        plt.xlim(0.5, 1.5)
        plt.annotate(
            f"train: {losses[0]:.4f}",
            xy=(1, losses[0]),
            xytext=(1.05, losses[0]),
        )
        if val_losses:
            plt.annotate(
                f"val: {val_losses[0]:.4f}",
                xy=(1, val_losses[0]),
                xytext=(1.05, val_losses[0]),
            )
    plt.xticks(epochs)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path)
    plt.close()
    print(f"Saved training plot to {plot_path}")


def save_history(history, history_path):
    history_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        key: [float(value) for value in values]
        for key, values in history.history.items()
    }
    with history_path.open("w", encoding="utf-8") as file:
        json.dump(serialized, file, indent=2)
    print(f"Saved training history to {history_path}")


def blocked_token_ids(tokenizer):
    return {
        token_id
        for word, token_id in tokenizer.word_index.items()
        if word in {"start", "<unk>"}
    }


def apply_repetition_penalty(prediction, sequence_ids, penalty=1.35):
    adjusted = prediction.copy()
    if penalty <= 1.0:
        return adjusted
    counts = defaultdict(int)
    for token_id in sequence_ids:
        if token_id < len(adjusted):
            counts[token_id] += 1
    for token_id, count in counts.items():
        adjusted[token_id] = adjusted[token_id] / (penalty ** count)
    return adjusted


def has_repeated_ngram(sequence_ids, candidate_id, ngram_size=3):
    if ngram_size < 2:
        return False
    trial = sequence_ids + [candidate_id]
    if len(trial) < ngram_size:
        return False
    new_ngram = tuple(trial[-ngram_size:])
    seen = {
        tuple(trial[index:index + ngram_size])
        for index in range(0, len(trial) - ngram_size)
    }
    return new_ngram in seen


def normalized_beam_score(log_probability, sequence_length, alpha=0.7):
    length = max(sequence_length, 1)
    return log_probability / (length ** alpha)


def sanitize_prediction(
    prediction,
    sequence_ids,
    min_words,
    end_id,
    blocked_ids,
    repetition_penalty,
):
    adjusted = apply_repetition_penalty(prediction, sequence_ids, repetition_penalty)
    for token_id in blocked_ids:
        adjusted[token_id] = 0.0
    if end_id is not None and max(0, len(sequence_ids) - 1) < min_words:
        adjusted[end_id] = 0.0
    if len(sequence_ids) > 1:
        last_token = sequence_ids[-1]
        adjusted[last_token] = 0.0
    return adjusted


def greedy_caption(
    model,
    image_features,
    tokenizer,
    max_caption_length,
    cnn_output_dim,
    min_words=3,
    repetition_penalty=1.35,
    return_details=False,
):
    in_text = "start"
    generated_words = []
    generated_probabilities = []
    blocked_ids = blocked_token_ids(tokenizer)
    end_id = tokenizer.word_index.get("end")

    for _ in range(max_caption_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_caption_length)
        prediction = model.predict(
            (image_features.reshape(1, cnn_output_dim), sequence),
            verbose=0,
        )[0].copy()
        sequence_ids = tokenizer.texts_to_sequences([in_text])[0]
        prediction = sanitize_prediction(
            prediction,
            sequence_ids,
            min_words,
            end_id,
            blocked_ids,
            repetition_penalty,
        )
        ranked_indices = np.argsort(prediction)[::-1]
        index = None
        selected_probability = None
        for candidate_id in ranked_indices:
            if prediction[candidate_id] <= 0.0:
                continue
            if has_repeated_ngram(sequence_ids, int(candidate_id), ngram_size=3):
                continue
            index = int(candidate_id)
            selected_probability = float(prediction[candidate_id])
            break
        if index is None:
            break
        word = tokenizer.index_word.get(index)
        if word is None:
            break
        if word == "end":
            break
        generated_words.append(word)
        if selected_probability is not None:
            generated_probabilities.append(selected_probability)
        in_text += " " + word

    caption = " ".join(generated_words)
    confidence = float(np.mean(generated_probabilities)) if generated_probabilities else 0.0
    if return_details:
        return {
            "caption": caption,
            "confidence": confidence,
            "token_probabilities": generated_probabilities,
        }
    return caption


def beam_search_caption(
    model,
    image_features,
    tokenizer,
    max_caption_length,
    cnn_output_dim,
    beam_width=5,
    min_words=3,
    repetition_penalty=1.35,
    return_details=False,
):
    start = tokenizer.word_index["start"]
    end_id = tokenizer.word_index.get("end")
    blocked_ids = blocked_token_ids(tokenizer)
    sequences = [([start], 0.0, 0.0, [])]

    for _ in range(max_caption_length):
        candidates = []
        for seq, log_score, _, chosen_probabilities in sequences:
            generated_len = max(0, len(seq) - 1)
            if seq[-1] == end_id:
                normalized = normalized_beam_score(log_score, generated_len)
                candidates.append((seq, log_score, normalized, chosen_probabilities))
                continue

            padded = pad_sequences([seq], maxlen=max_caption_length)
            prediction = model.predict(
                (image_features.reshape(1, cnn_output_dim), padded),
                verbose=0,
            )[0].copy()
            prediction = sanitize_prediction(
                prediction,
                seq,
                min_words,
                end_id,
                blocked_ids,
                repetition_penalty,
            )

            top_words = np.argsort(prediction)[::-1][: beam_width * 3]

            for word_index in top_words:
                if prediction[word_index] <= 0.0:
                    continue
                if has_repeated_ngram(seq, int(word_index), ngram_size=3):
                    continue
                probability = max(float(prediction[word_index]), 1e-12)
                next_seq = seq + [int(word_index)]
                next_log_score = log_score + np.log(probability)
                next_normalized = normalized_beam_score(next_log_score, max(1, len(next_seq) - 1))
                candidates.append((next_seq, next_log_score, next_normalized, chosen_probabilities + [probability]))

        if not candidates:
            break

        sequences = sorted(candidates, key=lambda item: item[2], reverse=True)[:beam_width]

    words = []
    best_sequence, best_log_score, _, best_probabilities = max(sequences, key=lambda item: item[2])
    for word_index in best_sequence:
        word = tokenizer.index_word.get(word_index)
        if word in {None, "start"}:
            continue
        if word == "end":
            break
        words.append(word)
    caption = " ".join(words)
    if best_probabilities:
        confidence = float(np.exp(np.mean(np.log(np.clip(best_probabilities, 1e-12, 1.0)))))
    else:
        confidence = 0.0
    if return_details:
        return {
            "caption": caption,
            "confidence": confidence,
            "log_score": float(best_log_score),
            "token_probabilities": best_probabilities,
        }
    return caption


def save_pickle(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(value, file)


def load_pickle(path):
    with path.open("rb") as file:
        return pickle.load(file)


def load_trained_components(paths):
    missing = [path.name for path in (paths["model"], paths["tokenizer"], paths["metadata"]) if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing trained artifacts: {', '.join(missing)}")

    model = load_model(paths["model"])
    tokenizer = load_pickle(paths["tokenizer"])
    metadata = load_pickle(paths["metadata"])
    return model, tokenizer, metadata


def generate_caption_for_image_path(
    image_path,
    paths=None,
    beam_width=5,
    min_words=3,
    feature_extractor=None,
    repetition_penalty=1.35,
    model=None,
    tokenizer=None,
    metadata=None,
):
    if model is None or tokenizer is None or metadata is None:
        if paths is None:
            paths = artifact_paths()
        model, tokenizer, metadata = load_trained_components(paths)
    extractor = feature_extractor or build_feature_extractor()
    image_array = np.expand_dims(preprocess_image(image_path), axis=0)
    image_features = extractor.predict(image_array, verbose=0).flatten()

    greedy = greedy_caption(
        model,
        image_features,
        tokenizer,
        metadata["max_caption_length"],
        metadata["cnn_output_dim"],
        min_words,
        repetition_penalty,
        return_details=True,
    )
    beam = beam_search_caption(
        model,
        image_features,
        tokenizer,
        metadata["max_caption_length"],
        metadata["cnn_output_dim"],
        beam_width,
        min_words,
        repetition_penalty,
        return_details=True,
    )
    return {"greedy": greedy, "beam": beam}


def group_references_by_image(caption_lines):
    grouped = defaultdict(list)
    for item in caption_lines:
        image_id, caption_text = item.split("\t", 1)
        tokens = [word for word in caption_text.split() if word not in {"start", "end"}]
        grouped[image_id].append(tokens)
    return grouped


def evaluate_bleu_scores(
    model,
    tokenizer,
    metadata,
    test_ids,
    test_features,
    test_captions,
    evaluation_path,
    beam_width=5,
    min_words=3,
    evaluation_limit=None,
):
    refs_by_image = group_references_by_image(test_captions)
    references = []
    greedy_candidates = []
    beam_candidates = []
    samples = []
    smoothing = SmoothingFunction().method1

    image_ids = sorted(test_ids)
    if evaluation_limit is not None:
        image_ids = image_ids[:evaluation_limit]

    for image_id in tqdm(image_ids, desc="Evaluating BLEU"):
        image_features = test_features[image_id]
        greedy = greedy_caption(
            model,
            image_features,
            tokenizer,
            metadata["max_caption_length"],
            metadata["cnn_output_dim"],
            min_words,
            repetition_penalty=1.35,
        ).split()
        beam = beam_search_caption(
            model,
            image_features,
            tokenizer,
            metadata["max_caption_length"],
            metadata["cnn_output_dim"],
            beam_width,
            min_words,
            repetition_penalty=1.35,
        ).split()
        refs = refs_by_image[image_id]

        references.append(refs)
        greedy_candidates.append(greedy)
        beam_candidates.append(beam)

        if len(samples) < 5:
            samples.append(
                {
                    "image_id": image_id,
                    "references": [" ".join(tokens) for tokens in refs],
                    "greedy": " ".join(greedy),
                    "beam": " ".join(beam),
                }
            )

    results = {
        "evaluated_images": len(image_ids),
        "greedy_bleu_1": float(corpus_bleu(references, greedy_candidates, weights=(1, 0, 0, 0), smoothing_function=smoothing)),
        "greedy_bleu_4": float(corpus_bleu(references, greedy_candidates, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)),
        "beam_bleu_1": float(corpus_bleu(references, beam_candidates, weights=(1, 0, 0, 0), smoothing_function=smoothing)),
        "beam_bleu_4": float(corpus_bleu(references, beam_candidates, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothing)),
        "samples": samples,
    }

    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    with evaluation_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"Saved BLEU evaluation to {evaluation_path}")
    print(f"Greedy BLEU-1: {results['greedy_bleu_1']:.4f}")
    print(f"Greedy BLEU-4: {results['greedy_bleu_4']:.4f}")
    print(f"Beam BLEU-1: {results['beam_bleu_1']:.4f}")
    print(f"Beam BLEU-4: {results['beam_bleu_4']:.4f}")
    return results


def prepare_dataset(limit_images=None, seed=42):
    if not CAPTIONS_PATH.exists():
        raise FileNotFoundError(f"Captions file not found: {CAPTIONS_PATH}")
    if limit_images is not None and limit_images < 5:
        raise ValueError("--limit-images must be at least 5.")

    captions_df = filter_existing_images(load_caption_table())
    image_ids = sorted(captions_df["image_name"].unique())
    if limit_images:
        image_ids = image_ids[:limit_images]
        captions_df = captions_df[captions_df["image_name"].isin(image_ids)].copy()
    if len(image_ids) < 5:
        raise ValueError("Use at least 5 images so train, validation, and test splits are not empty.")

    train_ids, val_ids, test_ids = split_image_ids(image_ids, random_state=seed)
    train_df = captions_df[captions_df["image_name"].isin(train_ids)]
    val_df = captions_df[captions_df["image_name"].isin(val_ids)]
    test_df = captions_df[captions_df["image_name"].isin(test_ids)]

    train_captions = make_caption_lines(train_df)
    val_captions = make_caption_lines(val_df)
    test_captions = make_caption_lines(test_df)
    tokenizer = build_tokenizer([line.split("\t", 1)[1] for line in train_captions])

    return train_ids, val_ids, test_ids, train_captions, val_captions, test_captions, tokenizer


def main():
    parser = argparse.ArgumentParser(description="Train and run a Flickr8K image caption generator.")
    parser.add_argument("--check", action="store_true", help="Check dataset, environment, and artifact status.")
    parser.add_argument("--extract-features", action="store_true", help="Extract InceptionV3 image features.")
    parser.add_argument("--force-extract", action="store_true", help="Overwrite existing extracted features.")
    parser.add_argument("--train", action="store_true", help="Train the caption model.")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate saved model on the test set with BLEU.")
    parser.add_argument("--caption-image", type=Path, help="Generate a caption for one image path.")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--dropout-rate", type=float, default=0.25)
    parser.add_argument("--embedding-dim", type=int, default=256)
    parser.add_argument("--lstm-units", type=int, default=256)
    parser.add_argument("--dense-units", type=int, default=256)
    parser.add_argument("--feature-batch-size", type=int, default=32, help="Batch size for InceptionV3 feature extraction.")
    parser.add_argument("--limit-images", type=int, help="Use a smaller image subset for a quick smoke test.")
    parser.add_argument("--evaluation-limit", type=int, help="Evaluate BLEU on only the first N test images.")
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--min-words", type=int, default=3, help="Minimum generated words before allowing end token.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits and training.")
    args = parser.parse_args()

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    set_random_seeds(args.seed)
    paths = artifact_paths(args.limit_images)
    train_ids, val_ids, test_ids, train_captions, val_captions, test_captions, tokenizer = prepare_dataset(
        args.limit_images,
        args.seed,
    )

    print(f"Images: train={len(train_ids)}, val={len(val_ids)}, test={len(test_ids)}")
    print(f"Captions: train={len(train_captions)}, val={len(val_captions)}, test={len(test_captions)}")
    print(f"Vocabulary size: {len(tokenizer.word_index) + 1}")

    if args.check:
        print(f"Python/TensorFlow: {tf.__version__}")
        print(f"Project folder: {BASE_DIR}")
        print(f"Images folder: {IMAGES_DIR}")
        print(f"Captions file: {CAPTIONS_PATH}")
        summarize_artifacts(paths)

    if args.extract_features:
        extractor = build_feature_extractor()
        features = extract_image_features(
            extractor,
            train_ids | val_ids | test_ids,
            save_path=paths["features"],
            batch_size=args.feature_batch_size,
            force_rebuild=args.force_extract,
        )
        print(f"Saved features to {paths['features']}")

    if args.train:
        if not paths["features"].exists():
            raise FileNotFoundError("Run with --extract-features before --train.")

        features = load_pickle(paths["features"])
        missing_features = sorted((train_ids | val_ids) - set(features))
        if missing_features:
            raise ValueError(
                "Feature file does not match this dataset split. "
                "Run again with --extract-features using the same --limit-images value."
            )
        train_features = {image_id: features[image_id] for image_id in train_ids}
        val_features = {image_id: features[image_id] for image_id in val_ids}
        model, history, max_caption_length, cnn_output_dim = train_model(
            train_captions,
            val_captions,
            train_features,
            val_features,
            tokenizer,
            args.epochs,
            args.batch_size,
            paths["checkpoint"],
            args.embedding_dim,
            args.lstm_units,
            args.dense_units,
            args.dropout_rate,
            args.learning_rate,
        )
        model.save(paths["model"])
        save_pickle(paths["tokenizer"], tokenizer)
        save_pickle(
            paths["metadata"],
            {
                "max_caption_length": max_caption_length,
                "cnn_output_dim": cnn_output_dim,
                "limit_images": args.limit_images,
                "embedding_dim": args.embedding_dim,
                "lstm_units": args.lstm_units,
                "dense_units": args.dense_units,
                "dropout_rate": args.dropout_rate,
                "learning_rate": args.learning_rate,
                "seed": args.seed,
                "beam_width": args.beam_width,
                "min_words": args.min_words,
            },
        )
        save_history(history, paths["history"])
        print(f"Saved model to {paths['model']}")
        print(f"Final train loss: {history.history['loss'][-1]:.4f}")
        if "val_loss" in history.history:
            print(f"Final validation loss: {history.history['val_loss'][-1]:.4f}")
        plot_history(history, paths["plot"])

    if args.evaluate:
        if not paths["features"].exists():
            raise FileNotFoundError("Run with --extract-features before --evaluate.")
        model, tokenizer, metadata = load_trained_components(paths)
        features = load_pickle(paths["features"])
        missing_test_features = sorted(set(test_ids) - set(features))
        if missing_test_features:
            raise ValueError(
                "Feature file does not contain the full test split. "
                "Run again with --extract-features using the same --limit-images value."
            )
        test_features = {image_id: features[image_id] for image_id in test_ids}
        evaluate_bleu_scores(
            model,
            tokenizer,
            metadata,
            test_ids,
            test_features,
            test_captions,
            paths["evaluation"],
            args.beam_width,
            args.min_words,
            args.evaluation_limit,
        )

    if args.caption_image:
        if not args.caption_image.exists():
            raise FileNotFoundError(f"Image not found: {args.caption_image}")
        captions = generate_caption_for_image_path(
            args.caption_image,
            paths,
            args.beam_width,
            args.min_words,
        )
        print(f"Image: {args.caption_image}")
        print(f"Greedy caption: {captions['greedy']['caption']}")
        print(f"Greedy confidence: {captions['greedy']['confidence']:.2%}")
        print(f"Beam search caption: {captions['beam']['caption']}")
        print(f"Beam confidence: {captions['beam']['confidence']:.2%}")


if __name__ == "__main__":
    main()
