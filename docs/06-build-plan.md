# 06 — Build plan: from documents to working code

As of 2026-12-03. This turns docs 01–05 into code. Hardware is not chosen yet, so everything is written to work with **any ESP32 camera board + any SX126x/SX127x LoRa module**; the board and radio are picked in one config file.

## What exists vs what we write

| Piece | Ready-made library (we use, don't write) | Our code |
|---|---|---|
| Camera capture | Espressif `esp32-camera` driver (OV2640/OV3660/OV5640) | `firmware/sender/src/camera.*` — init per board, grab frame, crop ROI |
| LoRa radio | `RadioLib` (SX1262, SX1276/78) | `firmware/common/radio.*` — one wrapper for both chips, our settings |
| JPEG encode on ESP32 | `frame2jpg` / `fmt2jpg` inside esp32-camera | Tile encoder + header stripping (`roi_codec.*`) |
| Packet format | — | `protocol/` — byte-exact spec, Python + C versions, tested |
| Detection on ESP32 | Espressif ESP-DL (later) | `detector.h` interface; stub now, real model in phase 3 |
| Tracking + send-once policy | — | `sim/tracker.py`, `sim/policy.py`, then ported to C |
| Ground station | `pyserial`, Pillow | `ground/ground_station.py` — parse, rebuild ROI, show detections |
| YOLO model | Ultralytics YOLO11n / YOLOv8n | `detector/` — dataset prep, fine-tune on SARD + HERIDAL, export |

## Repository layout

```
CSN/
  docs/                 research pack (01–06)
  protocol/             packet format: SPEC.md, packets.py, packets.h, tests
  firmware/
    common/             board_config.h, radio.h/.cpp (shared by both nodes)
    sender/             PlatformIO project: drone node (camera + LoRa)
    receiver/           PlatformIO project: ground node (LoRa -> USB serial)
  ground/               ground_station.py (PC app)
  sim/                  Python simulation + benchmarks (codecs, LoRa airtime, tracker, policy)
  detector/             YOLO fine-tuning + export scripts
```

## Phases

| Phase | Goal | Done when | Needs hardware? |
|---|---|---|---|
| Phase | Status 2026-12-03 |
|---|---|
| 0 | **Done** — Python + C, byte-identical (host tests) |
| 1 | **Code done and compiling**: sender + receiver for Freenove ESP32-S3, sender for XIAO ESP32-S3 (AI-Thinker and ESP-DL builds not yet compiled); hardware test pending |
| 2 | **Done** (fast mode) — docs/07 |
| 3 | Scripts done (detector/); on-board ESP-DL detector wired (`_espdl` env); training pending data + GPU |
| 4 | Tracker + policy **ported to firmware** and host-tested; SF switching on air pending |
| 5 | Pending hardware |

| **0. Protocol** | One packet format shared by firmware, simulation and ground station | Python encode/decode round-trips; C header matches byte layout | No |
| **1. Link bring-up** | Camera frame → ROI tiles → LoRa → ground PC shows the picture | Sender sends a fixed-box ROI every 10 s; ground station rebuilds it and prints RSSI/SNR | Yes (2 ESP32 + 2 LoRa modules) |
| **2. Algorithm in simulation** | Tracker + confidence-gated send-once policy + channel adaptation | `sim` drone pass shows pixels sent once per person and recall ≥ baselines | No |
| **3. Detector** | Person detector: YOLO on PC; small model on ESP32 | Fine-tuned YOLO11n mAP on SARD; ESP-DL model runs on board | Training: no. On-board: yes |
| **4. Integration** | Port tracker + policy to firmware; ACK-driven SF/quality | End-to-end demo with a person walking under a raised camera | Yes |
| **5. Evaluation** | Report + paper numbers | Sim sweeps + field test at 0.5–2 km | Yes |

Phases 0, 2 and 3 (training) need no hardware and start now. Phase 1 code is written now and compiled once the board is known.

## Hardware trade-offs

### Camera board (sender)

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **ESP32-S3 camera board** (Freenove ESP32-S3 WROOM CAM, XIAO ESP32S3 Sense, ESP32-S3-EYE) | Vector instructions for on-board AI (≈ 120 ms per 224 px detector tile); 8 MB PSRAM; free pins for LoRa; USB built in | ≈ Rs 3,000–5,000 (price **unverified**); XIAO Sense now ships OV3660/OV5640, not OV2640 | **Best for the project** — the only one that can do the "detect on the drone" part |
| **AI-Thinker ESP32-CAM** | Very cheap, common in Pakistan; same camera driver | Almost no free GPIO once camera + SD are used (LoRa needs 5–6 pins → must drop SD card); old ESP32 core **cannot run any neural detector**; needs a USB-serial adapter to flash | Link test, plus the **colour-contrast candidate finder** (no neural network) with YOLO confirming on the ground. Not for the full demo |
| **ESP32-P4** board | ≈ 2.5× faster AI than S3 | No built-in radio; fewer cheap camera boards; newer ecosystem | Only if detection speed becomes the bottleneck |

### LoRa module

| Option | Band | Pros | Cons |
|---|---|---|---|
| **SX1262** (Ebyte E22-900M, Waveshare Core1262-HF, Seeed Wio-SX1262) | 850–930 MHz → use **920–925 MHz** | Newer chip: ≈ 4 dB better sensitivity, lower current, up to +22 dBm; 920–925 MHz is licence-exempt in Pakistan at ≤ 200 mW | Needs a BUSY pin (one extra GPIO); 3.3 V only; some modules need a TCXO setting |
| **SX1276 / RFM95** | 868/915 MHz → tune to 920–925 MHz | Mature, many tutorials; same RadioLib API | Older, slightly worse sensitivity; check the module is the high-frequency variant |
| **Ra-02 (SX1278)** | 433 MHz | Cheapest and easy to find locally; 433 MHz travels a bit further per watt and through foliage | Pakistan limit < 100 mW ERP at 433 (SRD); lower-frequency antenna is bigger; 433 band is more crowded |

**Rule:** sender and receiver must use the **same chip family and band**. Mixing SX1262 and SX1276 works on the air (same LoRa modulation) but keep both on the same band.

### Toolchain

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **PlatformIO + Arduino** | One project per node, libraries pinned in `platformio.ini`, builds from command line and VS Code; RadioLib + esp32-camera both work | First build downloads ≈ 1 GB of toolchain | **Chosen for phases 1, 2, 4** |
| Arduino IDE | Easiest install | Hard to share settings and libraries across two boards and five people | Fine for a quick test only |
| ESP-IDF | Espressif's native framework; needed for ESP-DL detector | Steeper learning curve, longer builds | Phase 3 on-board detector (can be mixed in later via PlatformIO's `framework = arduino, espidf`) |

## Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-12-03 | Write hardware-agnostic firmware; board + radio set in `board_config.h` | Hardware not chosen yet |
| 2026-12-03 | RadioLib pinned to 7.x | v8 removed the multi-argument `begin()` API; 7.x is what most examples use |
| 2026-12-03 | Receiver node is "dumb": forwards every packet to the PC over USB serial and sends ACKs; all rebuilding happens in Python | Easier to debug and change; PC has the memory and the decoder |
| 2026-12-03 | JPEG header sent **once** per (quality, tile size) in a HDR packet and cached by the ground station; tiles then carry only entropy-coded data | ESP32's built-in JPEG encoder uses its own tables, so the PC cannot regenerate the header itself (doc 03 codec B) |
| 2026-12-03 | Phase-1 detector is a stub (fixed or centre box) | Lets the link and ROI path be tested before any model exists |

## Detector split (2026-12-03)

YOLO is too slow on the ESP32 (1–4 s per frame vs ≈ 2 s a person stays in view), so:

| Build (env) | Detector on the drone | Status |
|---|---|---|
| `sender_*` (all boards, default) | Colour-contrast candidate finder (`lib/vision`), confidence ≤ 0.55, needs 3 of 5 frames; YOLO checks on the ground | Compiles on all 3 boards; host-tested |
| `sender_freenove_s3_espdl` | Espressif pedestrian model on 4 tiles per frame (street-level training: placeholder) | Written; not yet compiled (memory) |
| `sender_freenove_s3_sarmodel` | **Our** ESPDet-Pico aerial model on 4 tiles (`detector/make_onboard_model.py`) | Needs training first (GPU + data) |
| any env + `-DUSE_STUB_DETECTOR` | Fixed centre box, for radio-link tests | Compiles |

## Code review 2026-12-03 — fixed

An independent review of firmware, protocol and ground station found 10 issues; all fixed, tests added where possible (56 tests pass).

| # | Issue | Fix |
|---|---|---|
| 1 | A lost ROI_INFO made the ground ACK the previous ROI's tile bitmap, so a missing picture could be marked complete | Ground node follows (track, roi) from each tile; drone accepts a tile ACK only for the ROI it is sending |
| 2 | JPEG header parts were not acknowledged; one lost part left every later picture grey | Each HDR part is ACKed and retried; header marked known only when all parts are confirmed |
| 3 | ROI_INFO sent once; if lost, the PC dropped every tile | ROI_INFO repeated each resend round; PC keeps tiles per (track, roi) and ignores repeats |
| 4 | Restarting the PC script lost cached headers | Ground station saves headers to `ground/out/headers/` and reloads them |
| 5 | A truncated serial line crashed the ground station | Malformed packets raise ValueError and are skipped |
| 6 | Blocking sends made the policy resend pixels immediately and endlessly | ACK timer restarts when sending ends (`on_roi_sent`); at most 3 resends per person (Python and C++) |
| 7 | An undecodable tile crashed rendering | Counted as missing, shown grey |
| 8 | A noise packet while waiting ended the ACK wait early | Receive errors are skipped; only a timeout ends the wait |
| 9 | HELLO (origin) was never confirmed | Retried until ACKed (5 tries) |
| 10 | ROI actions beyond 8 per frame were dropped | Buffers sized to the action count |

Compiled 2026-12-03: all six Arduino builds (sender + receiver × Freenove S3, XIAO S3, AI-Thinker), 9–13% of flash, no errors. The ESP-DL build (`sender_freenove_s3_espdl`) installed its platform and compiler but was stopped by the PC's low-memory guard before compiling; not yet compiled.

## Open — needs the team

- [ ] What hardware is on hand today (board, LoRa module, band)? Then fill `firmware/common/board_config.h`.
- [ ] Two of each: one sender, one receiver.
- [ ] Antennas matched to the band (920 MHz or 433 MHz).
