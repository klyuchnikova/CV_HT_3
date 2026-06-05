#!/usr/bin/env python3
"""CLI for synthetic bicycle generation (Stage 2.5)."""

import argparse
from pathlib import Path

import torch

import stage25


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic bicycle images with SD+ControlNet")
    parser.add_argument(
        "--train-annot",
        type=Path,
        default=Path("../data/coco-2017-dataset/annotations/instances_train_balanced_1k.json"),
    )
    parser.add_argument(
        "--train-images",
        type=Path,
        default=Path("../data/coco-2017-dataset/train2017"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("../data/coco-2017-dataset/synthetic_bicycles"),
    )
    parser.add_argument(
        "--augmented-annot",
        type=Path,
        default=Path("../data/coco-2017-dataset/annotations/instances_train_augmented.json"),
    )
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    meta = stage25.load_or_generate_synthetic(
        synthetic_dir=args.output_dir,
        annot_path=args.train_annot,
        images_dir=args.train_images,
        num_images=args.num_images,
        device=device,
        force_regenerate=args.force,
    )

    stage25.build_augmented_coco_json(
        base_annot_path=args.train_annot,
        synthetic_meta=meta,
        output_path=args.augmented_annot,
    )

    stage25.visualize_synthetic_samples(
        args.output_dir,
        num_samples=6,
        save_path=args.output_dir.parent / "synthetic_bicycle_samples.png",
    )

    print(f"Done. Generated/loaded {len(meta)} synthetic images.")


if __name__ == "__main__":
    main()
