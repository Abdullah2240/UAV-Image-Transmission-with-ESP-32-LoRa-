# Person detector

Fine-tunes YOLO11n (or YOLOv8n) on aerial search-and-rescue data, for the simulation and the ground station. The on-drone model (phase 3) is a smaller single-class model trained with Espressif's esp-detection pipeline (docs/02 section C).

## 1. Get the data

| Dataset | Where | Notes |
|---|---|---|
| HERIDAL | [Zenodo record 5662351](https://zenodo.org/records/5662351), VOC format, 8.3 GB, CC BY 3.0 | 4000×3000 wilderness images, people ≈ 60 px |
| SARD | [IEEE DataPort](https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard) (login), CC BY 4.0 | 1,981 frames from drone video |
| AFO (water) | [Hugging Face](https://huggingface.co/datasets/Voxel51/AFO-Aerial_Floating_Objects) | Non-commercial licence; people in water |
| COCO 2017 (subset) | `python get_coco.py` downloads 8,000 photos with people + 1,000 without (val 500 + 100) | Labels CC BY 4.0, photos Flickr; people close to the camera, as in the room demo. Photos with crowd regions are skipped |

## 2. Convert to YOLO tiles

All sets at once: `python build_dataset.py` (any set missing under `data/raw/` is skipped). By hand, HERIDAL only:

```
python prepare_dataset.py --images <HERIDAL>/trainImages --labels <HERIDAL>/trainImages --out data/sar --split train
python prepare_dataset.py --images <HERIDAL>/testImages  --labels <HERIDAL>/testImages  --out data/sar --split val
```
Large images are cut into 1024 px tiles with 256 px overlap; 20% of empty tiles are kept as negatives.

## 3. Train

```
python train.py                          # GPU or Colab recommended
python train.py --device cpu --epochs 5  # smoke test on a laptop
python train.py --export                 # ONNX for ESP-DL quantisation
```

Target to beat (published, docs/02 section B): YOLOv8n 86.8 mAP50 on SARD, 62.9–70.5 on HERIDAL.

Tests: `python -m pytest detector/tests`.
