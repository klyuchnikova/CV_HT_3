# CV_HT_3 — COCO detection homework

Two-part project: fine-tune **DETR** on a small COCO subset (Stage 1), then generate synthetic bicycles and run a **Faster R-CNN** ablation (Stage 2.5).

Main code lives in [`src/coco-detection.ipynb`](src/coco-detection.ipynb). DETR training was also run on Kaggle — see [`coco-detection-kaggle.ipynb`](coco-detection-kaggle.ipynb).

---

## Quick start

```bash
conda env create -f environment.yml
conda activate coco_detection
pip install ipykernel
python -m ipykernel install --user --name=coco_detection --display-name="Python (coco_detection)"
```

Unzip COCO 2017 into `data/coco-2017-dataset/` (train + val images + full annotation JSONs).

Stage 2.5 generation needs **PyTorch ≥ 2.4** (`requirements-stage25.txt`).

Optional CLI for synthetic bikes:

```bash
cd src
python generate_synthetic_bicycles.py --num-images 100
```

---

## 1. Building the dataset

### Why bother with a subset?

Full COCO is huge and DETR is slow. I wanted something that trains in a reasonable time on a GPU, but still covers the homework requirement of **at least 10 classes**.

So I picked **10 transport-related classes** from COCO:

`person`, `bicycle`, `car`, `motorcycle`, `airplane`, `bus`, `train`, `truck`, `boat`, `traffic light`

Then I **balanced** the split: cap how many images each class can contribute, and make **bicycle** artificially rare on purpose — that's the class we try to fix later with synthetic data.

### How the subset is built

The logic is in `create_balanced_annotation_subset()` (see Kaggle notebook, "Sampling subset" section). In short:

1. Start from full `instances_train2017.json` / `instances_val2017.json`.
2. For each class, sample up to **300 train / 100 val** images (images where that class appears).
3. For **bicycle**, use a lower cap: **100 train images** (`MAX_RARE_CLASS_TRAIN`).
4. Drop tiny boxes (`min area = 32×32`).
5. Write new JSON files — **no image copying**, just new annotation files pointing at original COCO paths.

Output files:

| File | Images | Boxes | Bicycle boxes | Bicycle images |
|------|--------|-------|---------------|----------------|
| `instances_train_balanced_1k.json` | 9,424 | 29,105 | 1,381 | 654 |
| `instances_val_balanced_200.json` | 950 | 3,049 | 150 | 80 |

The name "1k" is a bit misleading — an image can contain several classes, so the union is ~9k images. That's normal.

![COCO subset sample — green boxes are ground truth](docs/images/coco_subset_sample.png)

![Same idea after resize to 244×244 for DETR](docs/images/coco_resized_sample.png)

### Kaggle

DETR fine-tuning was done on **Kaggle GPU** for speed. Same notebook logic, different paths:

- Notebook: [`coco-detection-kaggle.ipynb`](coco-detection-kaggle.ipynb)
- COCO mounted at `/kaggle/input/coco-2017-dataset/`
- Outputs go to `/kaggle/working/` (checkpoints, logs, profiler trace)

Locally I point paths at `../data/coco-2017-dataset/` — same JSONs, same code.

---

## 2. Stage 1 — DETR fine-tuning

### Setup

| Parameter | Value | Why |
|-----------|-------|-----|
| Model | `detr_resnet50` (torch.hub) | Standard DETR baseline |
| Image size | **244×244** | Fits GPU memory + faster epochs (paper uses ~800; this is a tradeoff) |
| Epochs | 10 | Time budget |
| Batch size | 16 local / 32 Kaggle | Whatever fits |
| LR | `2e-5` (head), `1e-5` (backbone) | Typical DETR fine-tuning range |
| Queries | 100 | Default |

Training loop logs **classification + bbox losses** to TensorBoard (`runs/detr_coco_subset/`), saves checkpoints (`checkpoints/detr_best.pth`), and records a **profiler trace** (`profiler_traces/detr_trace/`).

Best checkpoint: **epoch 9**, val loss ≈ **1.50**.

### Results

COCO eval on the val subset (score threshold **0.05** — DETR outputs low confidences, so 0.3 would kill almost everything):

| Metric | Value |
|--------|-------|
| **mAP** | 0.030 |
| **mAP50** | 0.046 |

Some classes do okay-ish (`person` AP ≈ 0.13), many others are near zero (`bicycle`, `train`, `truck`, …). Not surprising: small images, only 10 epochs, DETR needs long training to shine.

![DETR predictions (red) vs ground truth (green)](docs/images/detr_predictions.png)

![Another val example — mostly misses on hard classes](docs/images/detr_predictions_2.png)

**Takeaway:** pipeline works (train → checkpoint → eval → viz), but this is a **speed-run DETR**, not a strong detector. For the homework that's fine — the interesting failure modes (wrong class, loose boxes, low scores) are visible in the plots.

---

## 3. Stage 2.5 — Synthetic bicycles & Faster R-CNN ablation

### Why generate images?

Bicycle is the **rare class** in our subset. Idea: add **fake but realistic** bicycle photos so a detector sees more examples without manually labeling.

We don't hand-label synthetics — that would be painful and wrong half the time.

### How generation works

Pipeline in [`src/stage25.py`](src/stage25.py):

1. **Stable Diffusion 1.5 + ControlNet Depth**
   - Pick random real COCO bicycle images as references.
   - Extract a depth map → use it as structure guidance.
   - Prompt along the lines of *"a bicycle on a street, photorealistic..."*
   - Save as `synthetic_bicycle_XXXX.jpg`

2. **Pseudo-labeling with the baseline detector**
   - Train a normal Faster R-CNN on real data first.
   - Run it on each synthetic image.
   - Keep bicycle boxes with score > **0.6**.
   - Filter out nested / duplicate boxes (`filter_hierarchical_boxes`).
   - Skip images with no usable bicycle box.

3. **Merge into COCO JSON**
   - `build_augmented_coco_json()` adds synthetic images + boxes to the train annotations → `instances_train_augmented.json`.

![Example synthetic bicycle](docs/images/synthetic_bicycle.png)

![Synthetic images with pseudo-labels from the baseline model](docs/images/pseudo_labels.png)

Augmented train set: **9,679 images**, **1,798 bicycle boxes** in **909 images** (+255 images vs baseline).

### Why two "augmented" models?

We trained **three** Faster R-CNN ResNet-50-FPN models:

| Model | Train data | Purpose |
|-------|------------|---------|
| **baseline** | Real balanced train JSON only | Reference detector |
| **augmented** | Real + synthetic JSON | First ablation run |
| **augmented_v2** | Same augmented JSON | Second run — after fixing pseudo-label filtering and re-running labeling |

So `augmented` vs `augmented_v2` is not two different datasets — it's **two training attempts** on the same augmented data, to check whether cleaned-up labels change anything. In practice both behave similarly.

---

## 4. Faster R-CNN (ResNet-50) — params & results

### Why Faster R-CNN here?

DETR was the Stage 1 learning exercise. For the bicycle ablation we wanted something that **trains fast** and gives **sensible mAP** on a small subset. Faster R-CNN is the boring reliable choice.

### Hyperparameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Backbone | ResNet-50-FPN | torchvision default |
| Input size | **640×640** | Standard for FRCNN |
| Epochs | **5** | Enough to converge on this subset |
| Batch size | 4 | GPU memory |
| LR | 0.005 | SGD default-ish for detection |
| Eval score threshold | 0.05 | Same spirit as DETR — don't filter too hard |
| Classes | 10 + background | COCO ids 1–10 |

**Important eval detail:** predictions are in 640×640 space; we **scale boxes back** to original image size before COCOeval. Without that, mAP looked ~0.01 even when the model was fine.

### Final val metrics (correct eval)

| Model | mAP | mAP50 | AP_bicycle (train best epoch*) |
|-------|-----|-------|--------------------------------|
| **baseline** | **0.422** | **0.706** | 0.0075 |
| **augmented** | 0.407 | 0.693 | 0.0120 |
| **augmented_v2** | 0.398 | 0.665 | 0.0072 |

\*Per-epoch bicycle AP from training logs; overall mAP from final checkpoint eval.

![Ablation table — baseline vs augmented](docs/images/stage25_ablation.png)

### What we actually learned

- **Baseline is strong** (~42% mAP) on this 10-class subset after 5 epochs. CNN detectors just converge faster than DETR here.
- **Synthetic infusion did not boost overall mAP** — augmented models are slightly *worse*. Possible reasons: pseudo-label noise, domain gap (SD look ≠ COCO look), only ~250 extra usable synthetics after filtering, 5 epochs may not be enough to benefit.
- **Bicycle AP during training** ticked up a bit on the augmented run (0.007 → 0.012 at best epoch), but it's still tiny in absolute terms — rare class + short training + noisy labels.
- The pipeline itself **does work**: generate → pseudo-label → merge JSON → train → compare. The ablation answer for this setup is basically *"nice idea, no clear win yet"*.

---

## Repo map

```
src/coco-detection.ipynb      # full pipeline (Stage 1 + 2.5)
coco-detection-kaggle.ipynb   # DETR training on Kaggle
src/stage25.py                # synthetic gen, pseudo-labels, FRCNN train/eval
src/stage1_detr.py            # DETR eval / plots helpers
src/generate_synthetic_bicycles.py
checkpoints/                  # detr_best.pth, stage25/*.pth (gitignored)
docs/images/                  # figures for this README
```

TensorBoard logs and profiler traces are gitignored — regenerate by running the notebook.
