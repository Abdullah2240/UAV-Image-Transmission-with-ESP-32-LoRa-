# Training the on-drone detector

**Why a second model:** full YOLO (YOLO11n) takes 1–4 s per frame on an ESP32-S3, and the drone passes a person in about 2 s (docs/02 section C). So detection is split in two:

| Where | Model | Speed | Job |
|---|---|---|---|
| Drone (ESP32-S3) | **ESPDet-Pico**, 1 class, int8, 224×224, trained by us on aerial data | ≈ 125 ms per tile; a VGA frame = 4 tiles ≈ 0.5 s | Find candidates, crop them, send |
| Ground station (PC) | YOLO11n fine-tuned on aerial data (`train.py`) | Fast on a PC | Second opinion on every received picture (`ground_station.py --verify`) |

Espressif's ready-made `pedestrian_detect` model was trained on street-level photos, so it is a placeholder only. These steps replace it with a model trained on drone images.

## Board

| Board | Neural detector on board? | What it runs |
|---|---|---|
| ESP32-S3 camera board (Freenove, XIAO Sense, ESP32-S3-EYE) | **Yes** | Our ESPDet-Pico model (env `sender_freenove_s3_sarmodel`) |
| ESP32-P4 | Yes, ≈ 2.5× faster | Same model, `--target esp32p4` |
| AI-Thinker ESP32-CAM (original ESP32, no AI instructions) | **No** | Colour-contrast candidate finder (`firmware/lib/vision`) + YOLO check on the ground |

## Steps

1. **Data**: tile HERIDAL (+ SARD, + AFO for water) into `data/sar` with `prepare_dataset.py` (README.md).
2. **esp-detection** (Espressif, Ultralytics-based, AGPL-3.0), in a separate Python 3.8 environment:
   ```
   git clone https://github.com/espressif/esp-detection
   cd esp-detection
   conda create -n espdet python=3.8 && conda activate espdet
   pip install -r requirements.txt
   ```
3. **Train, quantise and install** (GPU recommended; same command on Colab):
   ```
   cd <CSN>/detector
   python make_onboard_model.py --espdet <path>/esp-detection --size 224 224 --target esp32s3
   ```
   This makes a 200-tile calibration set, runs `espdet_run.py` (train → ONNX → int8 `.espdl`), and copies the generated ESP-DL component to `firmware/components/sarperson_detect`.
4. **Flash**: `cd firmware && pio run -e sender_freenove_s3_sarmodel -t upload`.

The drone runs the model on 4 overlapping 352×272 tiles of each VGA frame (`src/sender/detector_espdl.cpp`), so a person 10–35 px tall in the frame is not shrunk away.

## Check before flying

- On the PC: `deploy/eval_quantized_model.py` in esp-detection reports the int8 model's accuracy. Compare it with the float model; a drop of more than a few mAP points means a bigger calibration set is needed.
- Target: recall comparable to YOLOv8n on HERIDAL (≈ 54–63% at 640 px, docs/02 section B). Missed people are the costly error; false candidates are filtered by the 3-of-5-frames rule and the ground YOLO check.
