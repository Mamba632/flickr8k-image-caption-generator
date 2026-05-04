# Project Report: Image Caption Generator using Flickr8K

## 1. Problem Statement

The goal of this project is to build a deep learning system that can look at an image and generate a short natural language caption describing it.

## 2. Dataset

- Dataset: Flickr8K
- Images: 8,091
- Captions: 5 captions per image
- Caption file used: `captions.txt`

## 3. Approach

The project uses a CNN-LSTM architecture:

- CNN encoder: pretrained InceptionV3
- Text decoder: Embedding + LSTM
- Output: next-word prediction using softmax

## 4. Workflow

1. Read image-caption pairs
2. Clean caption text
3. Add `start` and `end` tokens
4. Split dataset into train, validation, and test sets
5. Extract image features with InceptionV3
6. Train the decoder on partial captions
7. Generate captions with greedy and beam search
8. Evaluate with BLEU

## 5. Architecture Summary

```text
Image -> InceptionV3 -> Feature Vector
Caption Prefix -> Embedding -> LSTM
Feature Vector + LSTM Output -> Dense -> Softmax -> Next Word
```

## 6. Results

Sample full-model output:

- Greedy caption: `a young boy is sitting on a table in front of a table`
- Beam caption: `a young boy sitting in front of a house`

Saved BLEU results on 100 test images:

- Greedy BLEU-1: 0.4918
- Greedy BLEU-4: 0.1213
- Beam BLEU-1: 0.5639
- Beam BLEU-4: 0.1499

## 7. Strengths

- Uses a real image-captioning deep learning pipeline
- Includes full training, evaluation, and inference
- Saves model artifacts properly
- Includes a Flask-based webpage for interaction

## 8. Limitations

- Captions are not always grammatically strong
- Some outputs still repeat or confuse objects
- Training and evaluation are slow on CPU
- Global image features are weaker than modern attention-based methods

## 9. Future Work

- Add attention
- Tune hyperparameters more deeply
- Improve decoding further
- Add more automatic sample reporting
- Deploy the Flask app for easy demonstrations
