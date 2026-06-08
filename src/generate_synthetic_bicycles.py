#!/usr/bin/env python3
"""CLI for synthetic bicycle generation + pseudo-labeling (Stage 2.5)."""

import argparse
from pathlib import Path

import torch

import stage25


def parse_args():
    parser = argparse.ArgumentParser(description="Generate and pseudo-label synthetic bicycles")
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
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("../checkpoints/stage25/baseline_best.pth"),
    )
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--num-classes", type=int, default=11)
    parser.add_argument("--score-threshold", type=float, default=0.6)
    parser.add_argument("--max-boxes-per-image", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not args.skip_generation:
        stage25.load_or_generate_synthetic(
            synthetic_dir=args.output_dir,
            annot_path=args.train_annot,
            images_dir=args.train_images,
            num_images=args.num_images,
            device=device,
            force_regenerate=args.force,
        )

    pseudo_path = args.output_dir / "pseudo_labels.json"
    annotated, summary = stage25.pseudo_label_synthetic_images(
        synthetic_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        num_classes=args.num_classes,
        device=device,
        score_threshold=args.score_threshold,
        max_boxes_per_image=args.max_boxes_per_image,
        save_path=pseudo_path,
    )

    stage25.build_augmented_coco_json(
        base_annot_path=args.train_annot,
        synthetic_meta=annotated,
        output_path=args.augmented_annot,
    )

    stage25.visualize_pseudo_labels(
        args.output_dir,
        annotated,
        num_samples=6,
        save_path=args.output_dir.parent / "synthetic_pseudo_labels.png",
    )

    print(f"Done. Kept {summary['kept']} / {summary['total_images']} synthetic images.")


if __name__ == "__main__":
    main()
