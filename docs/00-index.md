# Research pack — Task-Aware Selective Image Transmission over LoRa (flood search-and-rescue)

As of 2026-12-03. Start here.

## Decisions for the professor

| # | Decision | Recommendation | Evidence |
|---|---|---|---|
| 1 | Person detector | **Two models.** Ground/PC: YOLO11n fine-tuned on SARD + HERIDAL (+ AFO for water). Drone: a small single-class ESPDet-Pico (224 px, int8) **retrained by us on the same aerial data** (`detector/train_onboard.md`), run on 4 tiles per frame. Espressif's ready-made model is street-level only. AI-Thinker boards cannot run a neural network: they use a colour-contrast finder, checked by YOLO on the ground | YOLOv8n reaches 86.8 mAP50 on SARD but only 63–70 on HERIDAL. Full YOLO11n takes 1–4 s per frame on ESP32: too slow to run live (doc 02 B, C) |
| 2 | Compression | Stripped-header JPEG tiles (B3), ROI scaled so the person is about 48 px tall. WebP is the stretch goal | 45–78% fewer bytes than plain JPEG for small crops; survives packet loss (doc 03) |
| 3 | Sending policy | Each person's image sent once; after that, 13-byte position and velocity updates; detections gated by confidence across frames; ACKs feed the measured signal strength back to the drone | Simulation: 100% recall with images at 1–15 km and 0 false reports, using 5–6× fewer pixel bytes than sending on every detection (doc 07) |
| 4 | Radio band | 920–925 MHz (AS923-1). Licence-exempt in Pakistan at ≤ 200 mW ERP, or 1 W under the academic test exemption. No legal duty cycle; we self-limit to 10% | PTA SRD/IoT framework v1.4 (doc 02 E) |
| 5 | Camera / resolution | Detect on VGA frames; crop the ROI from a higher-resolution frame; fly at 20–30 m | Ground resolution: 3.3–4.9 cm/px at VGA (doc 02 A) |
| 6 | Hardware | **ESP32-S3 camera board** + SX1262 module (team to confirm). An AI-Thinker ESP32-CAM works for the radio link and the colour finder, but cannot run the neural detector | doc 06, `detector/train_onboard.md` |

## Documents

| Doc | Contents |
|---|---|
| [01-research-brief.md](01-research-brief.md) | Concept, tiered sending, packet format, send-once logic (corrected after the source audit) |
| [02-sources-verified.md](02-sources-verified.md) | Facts checked against opened sources: cameras, detectors, ESP32 speeds, datasets, Pakistan LoRa rules, audit of doc 01 |
| [03-compression-benchmark.md](03-compression-benchmark.md) | Measured: bytes, SSIM, detectability and airtime for 6 codecs on person crops |
| [04-related-work.md](04-related-work.md) | 12 papers + survey; what our method adds |
| [05-simulation-design.md](05-simulation-design.md) | Python simulation: data, drone-pass model, tracker, channel, metrics, baselines |
| [06-build-plan.md](06-build-plan.md) | Phases, folder layout, hardware trade-offs, decisions log |
| [07-simulation-results.md](07-simulation-results.md) | First simulation: our policy vs 3 baselines at 1–15 km |
| [08-compression-and-sending.md](08-compression-and-sending.md) | What is sent per person (description, best view, one picture) and the 11 Dec scheme benchmark |
| [08-lg01-gateway.md](08-lg01-gateway.md) | Dragino LG01-P 433 as the ground receiver: flash budget, flashing the ATmega328P, serial → TCP, ground station |
| [09-hardware-results.md](09-hardware-results.md) | First full over-the-air session (15 Dec): measured bytes and airtime, the wire-speed fix, overheating and colour cast |
| [10-quantization-tables.md](10-quantization-tables.md) | Do custom JPEG quantization tables beat the standard ones for 32x32 person tiles? Measured on 30 crops |
| [11-airtime-and-picture-modes.md](11-airtime-and-picture-modes.md) | What a picture costs at SF7, picture quality modes, the three certainty levels |
| [12-on-board-detector-timing.md](12-on-board-detector-timing.md) | Measured on the board: 8.3 s per inference, 59 s per frame with the old library; **fixed 16 Dec: 103 ms per check, 0.8–0.9 s per frame (ESP-NN, `sender_demo_nn`)** |
| [UAV-LoRa-hardware-report.docx](UAV-LoRa-hardware-report.docx) | IEEE-format paper on the 15 Dec hardware session (S. Hassan): delivery, cost per person vs a full frame, the wire-speed fix, camera aiming, colour correction; figures in `figures/hw15dec/` |
| [demo-day.md](demo-day.md) | Demo setup, script, troubleshooting, rehearsal checklist |

## Code

| Path | Contents |
|---|---|
| `protocol/` | Packet format: `SPEC.md`, Python `packets.py` (tested), C `packets.h` |
| `sim/` | Codecs, LoRa airtime, compression benchmark, tracker, send-once policy, link model, end-to-end simulation (tested) |
| `firmware/` | ESP32 sender (drone: camera → detector → tracker/policy → ROI tiles → LoRa) and receiver (ground: LoRa → USB + ACKs); PlatformIO, board set per env; on-board ESP-DL detector env |
| `ground/` | PC ground station: rebuilds ROI images, logs detections, optional YOLO second opinion on each image (tested) |
| `detector/` | YOLO fine-tuning: dataset tiling (tested), training + ONNX export scripts |
| `firmware/lib/sar_policy` | The tracker + send-once policy in C++ for the ESP32, tested on the PC against the same scenarios as the Python version |

**Setup on any laptop:** [SETUP-ANY-LAPTOP.md](SETUP-ANY-LAPTOP.md). **17 Dec progress:** [13-progress-17-dec.md](13-progress-17-dec.md).
