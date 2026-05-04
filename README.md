# Image Caption Generator on Flickr8K

This project generates natural language captions for images from the Flickr8K dataset using a CNN-LSTM pipeline.

## What This Project Does

1. Reads image-caption pairs from `captions.txt`
2. Cleans caption text and adds `start` / `end` tokens
3. Extracts image features using pretrained InceptionV3
4. Trains an LSTM-based decoder to predict captions word by word
5. Generates captions with greedy decoding and beam search
6. Evaluates caption quality with BLEU scores
7. Serves the trained full model through a Flask webpage

## Architecture

```mermaid
flowchart LR
    A[Input Image] --> B[InceptionV3 Feature Extractor]
    B --> C[2048-d Image Features]
    D[Partial Caption Tokens] --> E[Embedding Layer]
    E --> F[LSTM Decoder]
    C --> G[Feature Projection]
    G --> H[Merge]
    F --> H
    H --> I[Dense + Softmax]
    I --> J[Next Word Prediction]
```

## Project Files

- `image_caption_generator.py` - main training, evaluation, and inference script
- `predict.py` - simple standalone prediction command
- `app.py` - Flask web app
- `templates/` and `static/` - webpage files
- `captions.txt` - Flickr8K captions
- `images/` - Flickr8K images
- `artifacts/` - saved features, models, tokenizer, metrics, and plots

## Setup

Use Python 3.11 or 3.12.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Quick Commands

Check project status:

```powershell
python image_caption_generator.py --check
```

Generate a caption with the full model:

```powershell
python predict.py images\1000268201_693b08cb0e.jpg
```

Run BLEU evaluation on a practical subset:

```powershell
python image_caption_generator.py --evaluate --evaluation-limit 100
```

Run full BLEU evaluation later if you want the entire test split:

```powershell
python image_caption_generator.py --evaluate
```

Start the Flask webpage:

```powershell
python app.py
```

## Training

Full training:

```powershell
python image_caption_generator.py --extract-features --train --epochs 15 --batch-size 128 --seed 42
```

If features already exist and you want to rebuild them:

```powershell
python image_caption_generator.py --extract-features --force-extract --train --epochs 15 --batch-size 128 --seed 42
```

Quick smoke test:

```powershell
python image_caption_generator.py --extract-features --train --limit-images 50 --epochs 3 --batch-size 8 --seed 42
```

## Improvements Added

- `ModelCheckpoint` support for best-model saving
- reproducible runs through a `--seed` option
- training history saving to JSON for future runs
- BLEU evaluation support
- improved decoding with repetition penalty and safer end-token handling
- separate `predict.py` entry point
- Flask webpage support
- pinned dependency versions

## Current Full-Model Artifacts

These full-model files exist in `artifacts/`:

- `image_features_full.pkl`
- `tokenizer_full.pkl`
- `caption_model_full.keras`
- `caption_model_best_full.keras`
- `metadata_full.pkl`
- `training_loss_full.png`
- `evaluation_full.json`

## Sample Output

Example using the current full model on `images\1000268201_693b08cb0e.jpg`:

- Greedy: `a young boy is sitting on a table in front of a table`
- Beam: `a young boy sitting in front of a house`

## BLEU Results

Saved evaluation file:

- `artifacts/evaluation_full.json`

Current saved BLEU scores from the first 100 test images:

- Greedy BLEU-1: `0.4918`
- Greedy BLEU-4: `0.1213`
- Beam BLEU-1: `0.5639`
- Beam BLEU-4: `0.1499`

## Limitations

- Captions can still repeat words or choose wrong objects
- Beam search is better than greedy, but still imperfect
- Native Windows TensorFlow runs on CPU, so training and evaluation are slow
- BLEU helps measure caption quality, but it does not fully capture human judgment
- This model uses global image features, so it is weaker than attention-based captioning systems

## Next Good Upgrades

- add dropout tuning and hyperparameter search
- move to an attention-based decoder
- improve beam search with stronger repetition blocking
- store more sample outputs automatically after evaluation
- deploy the Flask webpage more cleanly for demo use
