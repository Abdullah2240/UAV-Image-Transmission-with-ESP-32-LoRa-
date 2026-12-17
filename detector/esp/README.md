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

## One-pass detector with boxes of any size (`train_det.py`, Dec 2026)

The classifier above can only answer "person in this square?", so the firmware asks it about the four quarters of
the frame and the whole frame: a person is reported as a whole quarter, and their position is a quarter centre.
The detector replaces that with one model run over the whole frame that returns a box per person, of their size.

- input 160x120 grey (the VGA frame shrunk 4x by block averages), int8, same quantisation as the classifier
- output two raw int8 grids, 5 values per cell (objectness logit, x and y offset logits in the cell, log width and
  log height over the head's anchor): stride 8 (20x15, anchor 16 px, people under 40 px tall in the input) and
  stride 16 (10x8, anchor 48 px, closer people). The firmware does the sigmoid/exp and the overlap merge
  (`vision::decode_grid` + `vision::merge_boxes`, host-tested)
- only Conv2D and DepthwiseConv2D: no new op to register
- 74k parameters, 9.6 M MACs per frame (old classifier: 7.2 M per check, 5-7 checks per frame), ~118 KB int8 flatbuffer, arena estimate 77 KB (fits the 110 KB ESP-NN arena); estimated ~140 ms per frame at 160 MHz

```
python detector/esp/train_det.py --cache <dir> --epochs 40 --steps 500   # cache: train.npz / val.npz, see below
python detector/esp/eval_det.py --cache <dir> --data detector/data/sar-practice --new detector/results/esp_det/model.tflite
python detector/esp/eval_det.py --photos <camera JPEGs> --sheet <out.jpg> --new detector/results/esp_det/model.tflite
```

The cache is every `sar-practice` picture letterboxed to 4:3 and turned into camera grey once (train 192x144, so
random zoom has room; val 160x120), as `x` (pictures), `boxes` (x0 y0 x1 y1 in those pixels), `n` (boxes per
picture), `src` (0 = AFO water, 1 = COCO everyday) and `names`. Training draws half its pictures from each.

**Before using `sender_demo_det`: recalibrate the send rules.** Its detection cutoff (0.70) is above the policy's
possible and likely averages (0.50, 0.65 in `sar_policy.h` `PolicyConfig`), so every person that passes gets a
POSSIBLE picture and a LIKELY upgrade a frame later and the averaging rules decide nothing. Set `PolicyConfig` from
this model's scores on real camera frames first (the firmware prints a warning at start until then).

Firmware: env `sender_demo_det` (flag `USE_TFDET`, `firmware/src/sender/detector_tfdet.cpp`, model bytes in
`tflm/person_det_model_data.cpp`). Copy `detector/results/esp_det/person_det_model_data.cpp` there after retraining.

Results on the 1,730 `sar-practice` test pictures (8,193 people), both models int8 as the firmware runs them;
found = a reported box contains the person's centre (generous to the quarters); old scheme without its colour
patches. Full tables per cutoff in `detector/results/esp_det/eval.json`.

| At most this many false boxes per picture | Old: quarters + whole | New: one pass | New, box also tight (IoU >= 0.3) |
|---|---|---|---|
| 0.1 | 5% | 17% | 14% |
| 0.25 | 15% (water 5%, everyday 54%) | 29% (water 36%, everyday 2%) | 24% |
| 0.5 | 35% (water 26%, everyday 69%) | 41% (water 50%, everyday 4%) | 36% |

The everyday weakness turned out to be calibration: the stride-16 grid (bigger, closer people) finds them but scores
lower than the stride-8 grid, so one cutoff hid it. Adding 1.1 to its objectness logit (`HEAD_LOGIT_OFFSETS`,
firmware `HEAD_LOGIT_OFFSET`, `eval_det.py --offsets 0,1.1,1.1`), same model, at 0.25 false boxes per picture:

| | all | water | everyday | over 160 px | empty pictures with a box |
|---|---|---|---|---|---|
| Old: quarters + whole | 15% | 5% | 54% | 73% | 11% |
| New, one cutoff | 29% | 36% | 2% | 4% | 0% |
| New, per-grid offsets (in the firmware) | 34% | 36% | 25% | 51% | 5% |

A 3-grid model (extra stride-32 grid, close-up crops from the everyday photos, 11 rounds from these weights,
17 Dec) did not beat it overall: with offsets 1.6 it reaches 78% on people over 160 px but 31% on water, so it was not
kept (`detector/results/esp_det/compare_3way*.json`; the code builds it by default, the firmware takes 2 or 3 grids).
On the 13 indoor close-up camera photos the 3-grid model put boxes on most visible people at a 0.5 cutoff, with some
false boxes on glare; the old scheme found 2 of them. Nobody labelled those photos: judged by eye.

Next: more training
with close, big, indoor people (the user's camera photos, labelled) before it replaces the classifier in the demo.
