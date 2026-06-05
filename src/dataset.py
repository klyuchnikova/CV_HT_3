import os
import subprocess
import shutil

def download_coco_selective(only_detection=True):
    os.makedirs(os.path.expanduser('~/.kaggle'), exist_ok=True)
    dataset = "awsaf49/coco-2017-dataset"

    if only_detection:
        cmd = [
            "kaggle", "datasets", "download", dataset,
            "--unzip",
            "-p", "./coco_2017",
            "--files", "train2017.zip",  # Training images
            "--files", "val2017.zip",    # Validation images  
            "--files", "annotations_trainval2017.zip"  # Annotations
        ]
    else:
        cmd = ["kaggle", "datasets", "download", dataset, "--unzip"]

    subprocess.run(cmd, check=True)
    import zipfile
    with zipfile.ZipFile("coco_2017/annotations_trainval2017.zip", 'r') as zip_ref:
        instance_files = [f for f in zip_ref.namelist() 
                         if 'instances' in f and not 'person_keypoints' in f]
        for f in instance_files:
            zip_ref.extract(f, "coco_2017/annotations/")

    print("Download complete!")

class CocoDetectionDataset(Dataset):
    def __init__(
        self,
        images_dir,
        annot_path,
        transforms=None,
        selected_classes=None,
        image_size=IMAGE_SIZE,
        return_image_id=True,
    ):
        self.images_dir = Path(images_dir)
        self.annot_path = annot_path
        self.transforms = transforms
        self.selected_classes = selected_classes
        self.image_size = image_size
        self.return_image_id = return_image_id

        with open(annot_path, "r") as f:
            self.coco = json.load(f)

        self.images = self.coco["images"]
        self.annotations = self.coco["annotations"]
        self.categories = self.coco["categories"]

        self.cat_id_to_name = {
            cat["id"]: cat["name"]
            for cat in self.categories
        }

        if selected_classes is None:
            self.selected_classes = [
                cat["name"] for cat in self.categories
            ]

        self.class_name_to_label = {
            class_name: idx
            for idx, class_name in enumerate(self.selected_classes)
        }

        self.cat_id_to_label = {
            cat["id"]: self.class_name_to_label[cat["name"]]
            for cat in self.categories
            if cat["name"] in self.class_name_to_label
        }

        self.image_id_to_info = {
            img["id"]: img
            for img in self.images
        }

        self.image_id_to_annotations = defaultdict(list)

        for ann in self.annotations:
            image_id = ann["image_id"]
            cat_id = ann["category_id"]

            if cat_id not in self.cat_id_to_label:
                continue

            x, y, w, h = ann["bbox"]

            if w <= 1 or h <= 1:
                continue

            self.image_id_to_annotations[image_id].append(ann)

        # Keep only images that have at least one valid selected annotation
        self.image_ids = [
            img["id"]
            for img in self.images
            if len(self.image_id_to_annotations[img["id"]]) > 0
        ]

        print(f"Loaded {len(self.image_ids)} images from {annot_path}")
        print(f"Classes: {self.selected_classes}")

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        img_info = self.image_id_to_info[image_id]

        file_name = img_info["file_name"]
        image_path = self.images_dir / file_name

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)

        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32)
        image /= 255.0

        anns = self.image_id_to_annotations[image_id]

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            cat_id = ann["category_id"]

            label = self.cat_id_to_label[cat_id]

            boxes.append([x, y, w, h])
            labels.append(label)
            areas.append(w * h)
            iscrowd.append(ann.get("iscrowd", 0))

        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)

        if self.transforms is not None:
            transformed = self.transforms(
                image=image,
                bboxes=boxes,
                labels=labels,
            )

            image = transformed["image"]
            boxes = transformed["bboxes"]
            labels = transformed["labels"]

        # After Albumentations, some boxes may be dropped
        boxes = np.array(boxes, dtype=np.float32)
        labels = np.array(labels, dtype=np.int64)

        if len(boxes) == 0:
            # Defensive fallback: pick another sample
            new_index = random.randint(0, len(self.image_ids) - 1)
            return self.__getitem__(new_index)

        # DETR official repo expects boxes in normalized cxcywh format.
        # Albumentations gives COCO xywh after Resize.
        _, h, w = image.shape

        boxes_normalized = []

        for box in boxes:
            x, y, bw, bh = box

            cx = x + bw / 2.0
            cy = y + bh / 2.0

            cx /= w
            cy /= h
            bw /= w
            bh /= h

            boxes_normalized.append([cx, cy, bw, bh])

        boxes_normalized = torch.as_tensor(
            boxes_normalized,
            dtype=torch.float32,
        )

        labels = torch.as_tensor(labels, dtype=torch.long)

        area = boxes[:, 2] * boxes[:, 3]
        area = torch.as_tensor(area, dtype=torch.float32)

        iscrowd = torch.zeros((len(labels),), dtype=torch.int64)

        target = {
            "boxes": boxes_normalized,
            "labels": labels,
            "image_id": torch.tensor([image_id], dtype=torch.long),
            "area": area,
            "iscrowd": iscrowd,
            "orig_size": torch.as_tensor([img_info["height"], img_info["width"]]),
            "size": torch.as_tensor([h, w]),
        }

        if self.return_image_id:
            return image, target, image_id

        return image, target

def get_train_transforms(image_size=IMAGE_SIZE):
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),

            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.3,
            ),

            A.Resize(height=image_size, width=image_size),

            ToTensorV2(p=1.0),
        ],
        bbox_params=A.BboxParams(
            format="coco",
            min_area=16,
            min_visibility=0.1,
            label_fields=["labels"],
        ),
    )


def get_valid_transforms(image_size=IMAGE_SIZE):
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            ToTensorV2(p=1.0),
        ],
        bbox_params=A.BboxParams(
            format="coco",
            min_area=1,
            min_visibility=0.0,
            label_fields=["labels"],
        ),
    )

def cxcywh_to_xyxy(boxes):
    cx, cy, w, h = boxes.unbind(-1)

    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h

    return torch.stack([x1, y1, x2, y2], dim=-1)


def rescale_boxes(boxes, image_size):
    h, w = image_size

    scale = torch.tensor(
        [w, h, w, h],
        dtype=torch.float32,
        device=boxes.device,
    )

    return boxes * scale