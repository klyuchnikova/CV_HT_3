# CV_HT_3

## Env setup

```bash
conda env create -f environment.yml
pip install ipykernel
python -m ipykernel install --user --name=coco_detection --display-name="Python (coco_detection)"
jupyter kernelspec list
```

## Load DETR

```bash
conda activate coco_detection
python3 src/load_detr.py
```

## Unzip COCO 2017

```bash
mkdir -p data/coco-2017-dataset/val
mkdir -p data/coco-2017-dataset/train

unzip data/coco_2017/val2017.zip -d data/coco-2017-dataset/val2017
unzip data/coco_2017/train2017.zip -d data/coco-2017-dataset/train2017
```

## Gen files

```bash
cd src
python generate_synthetic_bicycles.py --num-images 100
```