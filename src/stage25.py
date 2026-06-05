"""Stage 2.5: synthetic bicycle generation + Faster R-CNN ablation."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm.auto import tqdm

BICYCLE_COCO_ID = 2
SYNTHETIC_IMAGE_SIZE = 512


def get_bicycle_reference_images(annot_path: str | Path, images_dir: str | Path, max_refs: int = 50):
    """Collect real COCO train images that contain bicycles."""
    with open(annot_path, "r") as f:
        coco = json.load(f)

    bicycle_image_ids = sorted(
        {
            ann["image_id"]
            for ann in coco["annotations"]
            if ann["category_id"] == BICYCLE_COCO_ID
        }
    )

    id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}
    images_dir = Path(images_dir)

    refs = []
    for image_id in bicycle_image_ids:
        file_name = id_to_file.get(image_id)
        if not file_name:
            continue
        path = images_dir / file_name
        if path.exists():
            refs.append(path)

    random.shuffle(refs)
    return refs[:max_refs]


def setup_controlnet_pipeline(device: torch.device):
    from diffusers import ControlNetModel, StableDiffusionControlNetPipeline

    controlnet = ControlNetModel.from_pretrained(
        "lllyasviel/sd-controlnet-depth",
        torch_dtype=torch.float16,
    )
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        "runwayml/stable-diffusion-v1-5",
        controlnet=controlnet,
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe = pipe.to(device)
    if device.type == "cuda":
        pipe.enable_model_cpu_offload()
    return pipe


def extract_depth_from_image(image_path: str | Path, device: torch.device):
    from transformers import pipeline

    depth_estimator = pipeline(
        "depth-estimation",
        model="Intel/dpt-hybrid-midas",
        device=0 if device.type == "cuda" else -1,
    )
    image = Image.open(image_path).convert("RGB")
    depth = depth_estimator(image)["depth"]
    return depth.resize((SYNTHETIC_IMAGE_SIZE, SYNTHETIC_IMAGE_SIZE))


def default_bicycle_prompts():
    return [
        "a bicycle parked on a city street, high quality, realistic, 4k",
        "a mountain bike on a forest trail, high quality, realistic",
        "a road bicycle racing on a track, high quality, realistic",
        "a vintage bicycle standing near a cafe, high quality, realistic",
        "a bicycle in a park with green grass, high quality, realistic",
        "a bicycle next to a modern building, high quality, realistic",
        "a bicycle locked to a pole in an urban environment",
        "a bicycle leaning against a wall on a sunny day",
        "a bicycle on a bridge overlooking a river",
        "a bicycle parked in front of a traditional house",
        "a mountain bike on a dirt road, outdoor scene",
        "a bicycle under a tree in a park, shadows and sunlight",
        "a bicycle on a cobblestone street, european style",
        "a bicycle with a basket, parked near flowers",
        "a bicycle in a rainy street with reflections",
    ]


def heuristic_bicycle_bbox(width: int, height: int, margin_ratio: float = 0.15):
    """Full-image bbox with margins — reasonable prior for SD bicycle scenes."""
    mx = int(width * margin_ratio)
    my = int(height * margin_ratio)
    return [mx, my, width - 2 * mx, height - 2 * my]


def generate_synthetic_bicycles(
    synthetic_dir: str | Path,
    annot_path: str | Path,
    images_dir: str | Path,
    num_images: int = 100,
    device: torch.device | None = None,
    seed: int = 42,
):
    synthetic_dir = Path(synthetic_dir)
    synthetic_dir.mkdir(parents=True, exist_ok=True)

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    random.seed(seed)
    np.random.seed(seed)

    prompts = default_bicycle_prompts()
    ref_images = get_bicycle_reference_images(annot_path, images_dir)
    if not ref_images:
        raise FileNotFoundError(
            "No bicycle reference images found. Check annot_path and images_dir."
        )

    pipe = setup_controlnet_pipeline(device)
    generated = []

    for i in tqdm(range(num_images), desc="Generating synthetic bicycles"):
        prompt = random.choice(prompts)
        out_path = synthetic_dir / f"synthetic_bicycle_{i:04d}.jpg"

        try:
            ref_image = random.choice(ref_images)
            depth_image = extract_depth_from_image(ref_image, device)
            result = pipe(
                prompt=prompt,
                image=depth_image,
                num_inference_steps=25,
                guidance_scale=7.5,
                controlnet_conditioning_scale=0.85,
            ).images[0]

            result.save(out_path, quality=95)
            bbox = heuristic_bicycle_bbox(result.width, result.height)
            generated.append(
                {
                    "file_name": out_path.name,
                    "height": result.height,
                    "width": result.width,
                    "bbox": bbox,
                    "category_id": BICYCLE_COCO_ID,
                }
            )
        except Exception as exc:
            print(f"Failed to generate image {i}: {exc}")

    return generated


def load_existing_synthetic(synthetic_dir: str | Path, num_images: int | None = None):
    synthetic_dir = Path(synthetic_dir)
    files = sorted(synthetic_dir.glob("synthetic_bicycle_*.jpg"))
    if num_images is not None:
        files = files[:num_images]

    annotations = []
    for img_path in files:
        img = Image.open(img_path)
        annotations.append(
            {
                "file_name": img_path.name,
                "height": img.height,
                "width": img.width,
                "bbox": heuristic_bicycle_bbox(img.width, img.height),
                "category_id": BICYCLE_COCO_ID,
            }
        )
    return annotations


def load_or_generate_synthetic(
    synthetic_dir: str | Path,
    annot_path: str | Path,
    images_dir: str | Path,
    num_images: int = 100,
    device: torch.device | None = None,
    force_regenerate: bool = False,
):
    synthetic_dir = Path(synthetic_dir)
    existing = load_existing_synthetic(synthetic_dir)

    if not force_regenerate and len(existing) >= num_images:
        print(f"Using {len(existing[:num_images])} existing synthetic images from {synthetic_dir}")
        return existing[:num_images]

    print(f"Generating {num_images} synthetic bicycle images...")
    return generate_synthetic_bicycles(
        synthetic_dir=synthetic_dir,
        annot_path=annot_path,
        images_dir=images_dir,
        num_images=num_images,
        device=device,
    )


def build_augmented_coco_json(
    base_annot_path: str | Path,
    synthetic_meta: list[dict],
    output_path: str | Path,
    synthetic_prefix: str = "synthetic/",
):
    with open(base_annot_path, "r") as f:
        coco = json.load(f)

    max_img_id = max(img["id"] for img in coco["images"]) if coco["images"] else 0
    max_ann_id = max(ann["id"] for ann in coco["annotations"]) if coco["annotations"] else 0

    for meta in synthetic_meta:
        max_img_id += 1
        max_ann_id += 1
        x, y, w, h = meta["bbox"]

        coco["images"].append(
            {
                "id": max_img_id,
                "file_name": f"{synthetic_prefix}{meta['file_name']}",
                "height": meta["height"],
                "width": meta["width"],
            }
        )
        coco["annotations"].append(
            {
                "id": max_ann_id,
                "image_id": max_img_id,
                "category_id": meta["category_id"],
                "bbox": [float(x), float(y), float(w), float(h)],
                "area": float(w * h),
                "iscrowd": 0,
            }
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(coco, f)

    print(f"Saved augmented annotations: {output_path}")
    print(f"  images: {len(coco['images'])}, annotations: {len(coco['annotations'])}")
    return output_path


def visualize_synthetic_samples(synthetic_dir: str | Path, num_samples: int = 6, save_path=None):
    synthetic_dir = Path(synthetic_dir)
    files = sorted(synthetic_dir.glob("synthetic_bicycle_*.jpg"))[:num_samples]
    if not files:
        print("No synthetic images to visualize.")
        return

    cols = min(3, len(files))
    rows = (len(files) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for ax, img_path in zip(axes, files):
        img = Image.open(img_path)
        ax.imshow(img)
        ax.set_title(img_path.name, fontsize=9)
        ax.axis("off")

    for ax in axes[len(files):]:
        ax.axis("off")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved synthetic preview to {save_path}")
    plt.show()


class FasterRCNNDataset(Dataset):
    """COCO subset loader for torchvision Faster R-CNN (xyxy boxes, 1-indexed labels)."""

    def __init__(
        self,
        image_dirs,
        annot_path,
        transforms=None,
        min_box_area: float = 32 * 32,
    ):
        self.image_dirs = [Path(d) for d in image_dirs]
        self.transforms = transforms
        self.min_box_area = min_box_area

        with open(annot_path, "r") as f:
            coco = json.load(f)

        self.images = {img["id"]: img for img in coco["images"]}
        self.categories = coco["categories"]

        anns_by_image = defaultdict(list)
        for ann in coco["annotations"]:
            x, y, w, h = ann["bbox"]
            if w * h >= self.min_box_area:
                anns_by_image[ann["image_id"]].append(ann)

        self.image_ids = [
            img_id for img_id in self.images if len(anns_by_image.get(img_id, [])) > 0
        ]
        self.anns_by_image = anns_by_image

        print(f"FasterRCNNDataset: {len(self.image_ids)} images from {annot_path}")

    def __len__(self):
        return len(self.image_ids)

    def _resolve_image_path(self, file_name: str) -> Path:
        if file_name.startswith("synthetic/"):
            file_name = file_name.split("/", 1)[1]
        for root in self.image_dirs:
            candidate = root / file_name
            if candidate.exists():
                return candidate
        raise FileNotFoundError(f"Image not found: {file_name} in {self.image_dirs}")

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        img_info = self.images[image_id]
        image_path = self._resolve_image_path(img_info["file_name"])

        image = cv2.imread(str(image_path))
        if image is None:
            return self.__getitem__((index + 1) % len(self.image_ids))

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        anns = self.anns_by_image[image_id]

        boxes = []
        labels = []
        for ann in anns:
            x, y, w, h = ann["bbox"]
            boxes.append([x, y, x + w, y + h])
            labels.append(ann["category_id"])

        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)

        if self.transforms:
            transformed = self.transforms(
                image=image,
                bboxes=boxes,
                labels=labels,
            )
            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)

        if len(boxes) == 0:
            return self.__getitem__((index + 1) % len(self.image_ids))

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
            "area": (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]),
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }
        return image, target


def get_frcnn_train_transforms(image_size: int = 640):
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(p=0.3),
            A.Resize(height=image_size, width=image_size),
            ToTensorV2(p=1.0),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            min_area=32 * 32,
            min_visibility=0.1,
            label_fields=["labels"],
        ),
    )


def get_frcnn_valid_transforms(image_size: int = 640):
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            ToTensorV2(p=1.0),
        ],
        bbox_params=A.BboxParams(
            format="pascal_voc",
            min_area=1,
            min_visibility=0.0,
            label_fields=["labels"],
        ),
    )


def create_frcnn_dataloaders(
    train_image_dirs,
    train_annot_path,
    val_image_dirs,
    val_annot_path,
    batch_size: int = 4,
    image_size: int = 640,
    num_workers: int = 0,
):
    train_dataset = FasterRCNNDataset(
        image_dirs=train_image_dirs,
        annot_path=train_annot_path,
        transforms=get_frcnn_train_transforms(image_size),
    )
    val_dataset = FasterRCNNDataset(
        image_dirs=val_image_dirs,
        annot_path=val_annot_path,
        transforms=get_frcnn_valid_transforms(image_size),
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=lambda batch: tuple(zip(*batch)),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=lambda batch: tuple(zip(*batch)),
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, val_dataset


def create_detection_model(num_classes: int):
    model = fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def train_one_epoch_frcnn(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0
    num_batches = 0

    for images, targets in tqdm(loader, desc="Training", leave=False):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        optimizer.zero_grad()
        losses.backward()
        optimizer.step()

        total_loss += losses.item()
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate_frcnn(model, val_loader, coco_gt: COCO, device, score_threshold: float = 0.05):
    model.eval()
    results = []

    for images, targets in tqdm(val_loader, desc="Evaluating", leave=False):
        images = [img.to(device) for img in images]
        outputs = model(images)

        for output, target in zip(outputs, targets):
            image_id = int(target["image_id"].item())
            keep = output["scores"] > score_threshold
            boxes = output["boxes"][keep].cpu().numpy()
            scores = output["scores"][keep].cpu().numpy()
            labels = output["labels"][keep].cpu().numpy()

            for box, score, label in zip(boxes, scores, labels):
                x1, y1, x2, y2 = box
                results.append(
                    {
                        "image_id": image_id,
                        "category_id": int(label),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(score),
                    }
                )

    if not results:
        print("No detections produced.")
        return {"mAP": 0.0, "mAP50": 0.0, "AP_bicycle": 0.0, "AP50_bicycle": 0.0}

    coco_dt = coco_gt.loadRes(results)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    metrics = {
        "mAP": float(coco_eval.stats[0]),
        "mAP50": float(coco_eval.stats[1]),
    }

    bicycle_cat_id = BICYCLE_COCO_ID
    cat_index = None
    for idx, cat_id in enumerate(coco_eval.params.catIds):
        if cat_id == bicycle_cat_id:
            cat_index = idx
            break

    if cat_index is not None:
        precision = coco_eval.eval["precision"]
        if precision.size > 0:
            ap = precision[:, :, cat_index, 0, -1]
            ap = ap[ap > -1]
            metrics["AP_bicycle"] = float(ap.mean()) if ap.size else 0.0
            ap50 = precision[0, :, cat_index, 0, -1]
            ap50 = ap50[ap50 > -1]
            metrics["AP50_bicycle"] = float(ap50.mean()) if ap50.size else 0.0
        else:
            metrics["AP_bicycle"] = 0.0
            metrics["AP50_bicycle"] = 0.0

    return metrics


def train_frcnn_model(
    model_name: str,
    train_loader,
    val_loader,
    val_annot_path: str | Path,
    num_classes: int,
    checkpoint_dir: str | Path,
    log_dir: str | Path,
    epochs: int = 5,
    lr: float = 0.005,
    device: torch.device | None = None,
):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_dir = Path(checkpoint_dir)
    log_dir = Path(log_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    coco_gt = COCO(str(val_annot_path))
    model = create_detection_model(num_classes=num_classes).to(device)
    optimizer = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        momentum=0.9,
        weight_decay=0.0005,
    )
    writer = SummaryWriter(log_dir=str(log_dir / model_name))

    best_metrics = None
    print(f"\n{'=' * 60}\nTraining {model_name}\n{'=' * 60}")

    for epoch in range(epochs):
        train_loss = train_one_epoch_frcnn(model, train_loader, optimizer, device)
        metrics = evaluate_frcnn(model, val_loader, coco_gt, device)

        writer.add_scalar("train/loss", train_loss, epoch)
        for key, value in metrics.items():
            writer.add_scalar(f"val/{key}", value, epoch)

        print(f"Epoch {epoch + 1}/{epochs} | loss={train_loss:.4f} | metrics={metrics}")

        if best_metrics is None or metrics.get("mAP", 0) >= best_metrics.get("mAP", 0):
            best_metrics = metrics
            torch.save(model.state_dict(), checkpoint_dir / f"{model_name}_best.pth")
            print(f"  saved best checkpoint (mAP={metrics.get('mAP', 0):.4f})")

    writer.close()
    return best_metrics


def plot_ablation_table(baseline_metrics, augmented_metrics, save_path=None):
    rows = ["mAP", "mAP50", "AP_bicycle", "AP50_bicycle"]
    baseline = [baseline_metrics.get(k, 0.0) for k in rows]
    augmented = [augmented_metrics.get(k, 0.0) for k in rows]
    delta = [a - b for a, b in zip(augmented, baseline)]

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    table = ax.table(
        cellText=[
            ["Metric", "Baseline", "With synthetic", "Delta"],
            *[
                [row, f"{b:.4f}", f"{a:.4f}", f"{d:+.4f}"]
                for row, b, a, d in zip(rows, baseline, augmented, delta)
            ],
        ],
        loc="center",
        cellLoc="center",
    )
    table.scale(1, 1.5)
    ax.set_title("Stage 2.5 ablation: synthetic bicycle infusion", pad=20)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved comparison table to {save_path}")
    plt.show()
