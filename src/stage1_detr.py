"""Stage 1: DETR fine-tuning — COCO eval, loss plots, error analysis."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm.auto import tqdm


def _label_to_cat_id(annot_path: str | Path) -> dict[int, int]:
    with open(annot_path, "r") as f:
        categories = json.load(f)["categories"]
    return {idx: cat["id"] for idx, cat in enumerate(categories)}


def _cxcywh_norm_to_coco_xywh(boxes_norm, orig_h: int, orig_w: int):
    """DETR normalized cxcywh -> original-image COCO xywh."""
    results = []
    for cx, cy, bw, bh in boxes_norm:
        w = float(bw * orig_w)
        h = float(bh * orig_h)
        x = float(cx * orig_w - w / 2)
        y = float(cy * orig_h - h / 2)
        if w > 1 and h > 1:
            results.append([x, y, w, h])
    return results


def _norm_boxes_to_xyxy_orig(boxes_norm, orig_h, orig_w, resized_h, resized_w):
    out = []
    sx, sy = orig_w / resized_w, orig_h / resized_h
    for cx, cy, bw, bh in boxes_norm:
        cx, cy, bw, bh = cx * resized_w, cy * resized_h, bw * resized_w, bh * resized_h
        x1, y1 = (cx - bw / 2) * sx, (cy - bh / 2) * sy
        x2, y2 = (cx + bw / 2) * sx, (cy + bh / 2) * sy
        out.append([x1, y1, x2, y2])
    return out


def _box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0
    inter = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


@torch.no_grad()
def evaluate_detr_coco(
    model,
    val_loader,
    val_annot_path: str | Path,
    device,
    score_threshold: float = 0.3,
):
    """Run COCO bbox eval on a fine-tuned DETR model."""
    model.eval()
    label_to_cat_id = _label_to_cat_id(val_annot_path)
    coco_gt = COCO(str(val_annot_path))
    results = []

    for images, targets, image_ids in tqdm(val_loader, desc="DETR COCO eval"):
        images = [img.to(device) for img in images]
        batch_out = model(images)

        for b, (target, image_id) in enumerate(zip(targets, image_ids)):
            image_id = int(image_id)
            orig_h, orig_w = target["orig_size"].tolist()

            probs = batch_out["pred_logits"][b].softmax(-1)
            scores, labels = probs[:, :-1].max(-1)
            keep = scores > score_threshold

            scores = scores[keep].cpu().numpy()
            labels = labels[keep].cpu().numpy()
            boxes = batch_out["pred_boxes"][b][keep].cpu().numpy()

            for bbox, score, label in zip(
                _cxcywh_norm_to_coco_xywh(boxes, orig_h, orig_w), scores, labels
            ):
                results.append(
                    {
                        "image_id": image_id,
                        "category_id": int(label_to_cat_id[int(label)]),
                        "bbox": bbox,
                        "score": float(score),
                    }
                )

    if not results:
        return {"mAP": 0.0, "mAP50": 0.0, "num_detections": 0}

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return {
        "mAP": float(coco_eval.stats[0]),
        "mAP50": float(coco_eval.stats[1]),
        "num_detections": len(results),
    }


def plot_metrics_table(metrics: dict, save_path: str | Path | None = None):
    rows = ["mAP", "mAP50"]
    values = [metrics.get(k, 0.0) for k in rows]

    fig, ax = plt.subplots(figsize=(5, 2))
    ax.axis("off")
    ax.table(
        cellText=[["Metric", "Value"], *[[r, f"{v:.4f}"] for r, v in zip(rows, values)]],
        loc="center",
        cellLoc="center",
    )
    ax.set_title("DETR validation metrics (COCO eval)", pad=16)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved metrics table to {save_path}")
    plt.show()


def plot_loss_curves(log_dir: str | Path, save_path: str | Path | None = None):
    """Plot train/val loss curves from TensorBoard logs."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    log_dir = Path(log_dir)
    if not list(log_dir.glob("events.out.tfevents.*")):
        raise FileNotFoundError(f"No TensorBoard logs in {log_dir}")

    ea = EventAccumulator(str(log_dir))
    ea.Reload()
    tags = ea.Tags().get("scalars", [])

    train_tags = [
        ("total", "train/loss_total_epoch"),
        ("CE", "train/loss_ce_epoch"),
        ("bbox", "train/loss_bbox_epoch"),
        ("GIoU", "train/loss_giou_epoch"),
    ]
    val_tags = [
        ("total", "val/loss_total_epoch"),
        ("CE", "val/loss_ce_epoch"),
        ("bbox", "val/loss_bbox_epoch"),
        ("GIoU", "val/loss_giou_epoch"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, group in zip(axes, [train_tags, val_tags]):
        for label, tag in group:
            if tag in tags:
                events = ea.Scalars(tag)
                ax.plot([e.step for e in events], [e.value for e in events], label=label)
        ax.set_xlabel("epoch")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    axes[0].set_title("Training losses")
    axes[1].set_title("Validation losses")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved loss curves to {save_path}")
    plt.show()


@torch.no_grad()
def analyze_detection_errors(
    model,
    val_dataset,
    device,
    score_threshold: float = 0.3,
    iou_threshold: float = 0.5,
    max_images: int | None = None,
):
    """
    Match each GT box to its best prediction:
    - correct: same class + IoU >= threshold
    - localization: same class + IoU < threshold (or best match is weak)
    - classification: IoU >= threshold but wrong class
    - missed: no prediction above score threshold with any overlap
    """
    model.eval()
    counters = Counter(correct=0, localization=0, classification=0, missed=0)
    examples = defaultdict(list)

    n = len(val_dataset) if max_images is None else min(max_images, len(val_dataset))

    for idx in tqdm(range(n), desc="Error analysis"):
        image, target, image_id = val_dataset[idx]
        image_id = int(image_id)
        orig_h, orig_w = target["orig_size"].tolist()
        resized_h, resized_w = image.shape[1], image.shape[2]

        output = model([image.to(device)])
        probs = output["pred_logits"][0].softmax(-1)
        scores, labels = probs[:, :-1].max(-1)
        keep = scores > score_threshold

        pred_labels = labels[keep].cpu().numpy()
        pred_boxes = _norm_boxes_to_xyxy_orig(
            output["pred_boxes"][0][keep].cpu().numpy(),
            orig_h,
            orig_w,
            resized_h,
            resized_w,
        )

        gt_labels = target["labels"].cpu().numpy()
        gt_boxes = _norm_boxes_to_xyxy_orig(
            target["boxes"].cpu().numpy(), orig_h, orig_w, resized_h, resized_w
        )

        used_preds = set()
        for gt_box, gt_label in zip(gt_boxes, gt_labels):
            best_iou, best_pred = 0.0, -1
            for p_idx, pred_box in enumerate(pred_boxes):
                if p_idx in used_preds:
                    continue
                iou = _box_iou(gt_box, pred_box)
                if iou > best_iou:
                    best_iou, best_pred = iou, p_idx

            if best_pred < 0:
                counters["missed"] += 1
                if len(examples["missed"]) < 5:
                    examples["missed"].append(image_id)
                continue

            pred_label = pred_labels[best_pred]
            used_preds.add(best_pred)

            if pred_label == gt_label and best_iou >= iou_threshold:
                counters["correct"] += 1
            elif pred_label == gt_label:
                counters["localization"] += 1
                if len(examples["localization"]) < 5:
                    examples["localization"].append(image_id)
            elif best_iou >= iou_threshold:
                counters["classification"] += 1
                if len(examples["classification"]) < 5:
                    examples["classification"].append(image_id)
            else:
                counters["missed"] += 1
                if len(examples["missed"]) < 5:
                    examples["missed"].append(image_id)

    summary = dict(counters)
    print("Error analysis (per GT box):")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    print("Example image ids:", dict(examples))
    return summary, examples


def plot_error_analysis(summary: dict, save_path: str | Path | None = None):
    labels = list(summary.keys())
    values = [summary[k] for k in labels]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=["#2ecc71", "#f39c12", "#e74c3c", "#95a5a6"])
    ax.set_title("DETR error breakdown (per GT box)")
    ax.set_ylabel("count")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved error analysis plot to {save_path}")
    plt.show()
