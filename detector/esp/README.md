# On-camera person classifier (ESP32-CAM)

Retrains the small model the sender runs on the camera (`firmware/src/sender/tflm/person_detect_model_data.cpp`).
The old one (Google's Visual Wake Words model) gives real people 23-79% and empty corners up to 64% on our frames.
The new model has the same interface, so the firmware code does not change:

- input 96x96 grey, int8 (the firmware writes `grey - 128`; scale 1/127.5, zero point -1)
- output 2 values: index 0 = not person, index 1 = person
- only the five ops the firmware registers: Conv2D, DepthwiseConv2D, AveragePool2D, Reshape, Softmax
- MobileNetV1 width 0.25, like the old model, so it fits the 81 KB arena and is about the same size (~300 KB)

## On the lab PC (Windows, Python 3.12)

Do this once, from the repo folder:

```
py -3.12 -m venv detector\esp\.venv
detector\esp\.venv\Scripts\pip install -r detector\esp\requirements-esp.txt
```

First do a two-minute trial run. It checks that the conversion works on this PC before the long training:

```
detector\esp\.venv\Scripts\python detector\esp\make_crops.py --limit 20 --out detector\data\esp_crops_try
detector\esp\.venv\Scripts\python detector\esp\train_esp.py --crops detector\data\esp_crops_try --epochs 1 --no-pretrained --out detector\results\esp_try
```

Then the three steps:

```
detector\esp\.venv\Scripts\python detector\esp\make_crops.py
detector\esp\.venv\Scripts\python detector\esp\train_esp.py
detector\esp\.venv\Scripts\python detector\esp\eval_old_vs_new.py
```

1. `make_crops.py` cuts 96x96 grey crops from `detector/data/sar` into `detector/data/esp_crops/{train,val}/{person,background}`. Each picture is shrunk to 640 px wide (the camera's VGA frame) and turned grey exactly the way the camera does it. Add pictures taken with the camera itself with `--extra <folder>`; you can repeat it. Each folder needs `images/` and `labels/` in YOLO format (`0 cx cy w h`, class 0 = person). Camera pictures matter most, because the SAR pictures are taken from the air. `--limit 20` gives a quick trial run.
2. `train_esp.py` trains on the CPU. That takes roughly 10-40 minutes, depending on how many crops there are. It starts from ImageNet weights, which it downloads once. If the PC is offline, it trains from scratch instead, or you can force that with `--no-pretrained`. The script refuses to export a model that uses an op the firmware lacks or that has the wrong input scale.
3. `eval_old_vs_new.py` runs the old and the new model on the val crops, fed exactly the way the camera feeds them, and prints precision and recall at 0.5 / 0.55 / 0.65 / 0.85.

TensorFlow on native Windows uses the CPU only. That is enough for this model.

## What comes out (`detector/results/esp_person/`)

| File | What |
|---|---|
| `person_detect_model_data.cpp` | Drop-in replacement for the firmware file |
| `model.tflite` | The same model as a file |
| `metrics.json` | Val accuracy, precision and recall per threshold, ops used, flatbuffer size, arena estimate |
| `model.keras` | Trained weights, to train further later |

## Put it in the firmware

1. Copy `detector/results/esp_person/person_detect_model_data.cpp` over `firmware/src/sender/tflm/person_detect_model_data.cpp`. The header stays the same.
2. Build and flash the sender as usual.
3. On the serial monitor you should see `person model: ok`. `FAILED (memory?)` means the arena (ARENA_BYTES in `detector_tflm.cpp`) is too small.
4. Choose the threshold `DET_PERSON_MIN` in `detector_tflm.cpp` (now 0.55) from the precision/recall table in `metrics.json`.

Tests (no TensorFlow needed): `python -m pytest detector/esp/tests`.
