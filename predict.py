import argparse
from pathlib import Path

from image_caption_generator import artifact_paths, generate_caption_for_image_path


def main():
    parser = argparse.ArgumentParser(description="Generate captions from a trained image captioning model.")
    parser.add_argument("image", type=Path, help="Path to the image file.")
    parser.add_argument("--limit-images", type=int, help="Use artifacts from a smoke-test model with the same limit.")
    parser.add_argument("--beam-width", type=int, default=5)
    parser.add_argument("--min-words", type=int, default=3)
    args = parser.parse_args()

    if not args.image.exists():
        raise FileNotFoundError(f"Image not found: {args.image}")

    captions = generate_caption_for_image_path(
        args.image,
        artifact_paths(args.limit_images),
        beam_width=args.beam_width,
        min_words=args.min_words,
    )

    print(f"Image: {args.image}")
    print(f"Greedy caption: {captions['greedy']['caption']}")
    print(f"Greedy confidence: {captions['greedy']['confidence']:.2%}")
    print(f"Beam search caption: {captions['beam']['caption']}")
    print(f"Beam confidence: {captions['beam']['confidence']:.2%}")


if __name__ == "__main__":
    main()
