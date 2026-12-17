# 09: What a picture costs on our link (SF7), and the picture modes

As of 2026-12-15. Our link: LoRa 433.5 MHz, SF7, 125 kHz, coding rate 4/5, max 255 bytes per packet. Camera: OV5640 on the ESP32-CAM, frames of 640 × 480. Airtime from `sim/lora_phy.py` (Semtech formula); picture sizes measured on our camera and over the air (11 Dec), quality modes from `sim/bench_modes.py`.

## The link

| | Value |
|---|---|
| Raw speed at SF7 | **5.47 kbit/s** (about 680 bytes per second, before packet overhead) |
| Real throughput | lower: every packet has a preamble and header, at most 255 bytes, and pictures wait for an ACK |
| Range at SF7 | estimate only, not measured yet: roughly 1–2 km near the ground with obstacles, several km for a drone in the air with clear line of sight. Measured so far: a few metres indoors, −44 to −62 dBm, SNR about 10 dB |

## What each kind of picture costs (SF7)

| What is sent | Bytes | Bits | LoRa packets | Time on air at SF7 |
|---|---|---|---|---|
| Full photo, raw (640 × 480 colour) | 614,400 | 4,915,200 | 2,458 | **16 min** |
| Full photo, compressed (camera JPEG, average of 13 real photos) | 16,521 | 132,168 | 67 | **26 s** |
| Person cut out, raw (64 × 64 colour) | 8,192 | 65,536 | 33 | **13 s** |
| **Person cut out + quantised + compressed (what we send)** | **~520** (331–578 measured) | **~4,160** | **3** | **0.9 s** |
| Description only: position (13 B) + clothing colour and posture (6 B) | 19 | 152 | 2 | **0.1 s** |

From raw photo to what we send: about **1,180 times less data**. A person stays in view about 2 s, so at SF7 only the cut-out picture fits; a full photo never does.

**What actually goes out per person today:** position 13 B → (1.5 s watching for the best view) → description 6 B → one picture ~450–580 B. Position updates (13 B) follow every few frames.

## Quantisation, compression, encryption

- **Quantisation** throws away fine detail (the JPEG quality setting decides how much). This is where the savings come from, and it is lossy: the receiver cannot get the detail back.
- **Compression** packs what is left into as few bits as possible (JPEG does both). Our extra saving: the JPEG header (~600 B) is sent once and cached on the ground.
- **Encryption** hides the content; it does not make anything smaller. Not used yet.

## Quality vs size (person picture, measured on 24 people)

"Recognised" = a person detector (YOLO11n) still finds the person in the received picture.

| Person height | JPEG quality | Bytes | Packets | SF7 time | Recognised |
|---|---|---|---|---|---|
| 48 px | 10 | 183 | 2–3 | 0.35 s | 21% |
| 48 px | 15 | 240 | 2–3 | 0.43 s | 29% |
| 48 px | 20 | 291 | 2–3 | 0.51 s | 46% |
| 48 px | 30 | 381 | 2–3 | 0.64 s | 67% |
| 48 px | 40 | 451 | 2–3 | 0.74 s | 71% |
| 48 px | 60 | 552 | 2–3 | 0.89 s | 79% |
| 64 px | 40 | 551 | 3 | 0.91 s | 75% |
| 64 px | 60 | 681 | 3 | 1.10 s | 88% |
| 96 px | 40 | 1,083 | 6–7 | 1.80 s | **92%** |
| 96 px | 60 | 1,374 | 6–7 | 2.22 s | 100% |

Lessons: the person's **size** in the picture matters more than the JPEG quality. Quality above ~60 does not help: a 32 × 32 piece then no longer fits one packet and is squeezed back down. Each quality used costs its JPEG header once per camera start (~600 B, 3 packets).

## Picture modes

| Mode | "Possible person" picture | "Likely person" picture | Use when |
|---|---|---|---|
| Saver | 48 px, q15: 240 B, 0.4 s | 48 px, q30: 381 B, 0.6 s | long range or busy channel |
| **Balanced (default)** | 48 px, q20: 291 B, 0.5 s | 48 px, q40: 451 B, 0.7 s | normal |
| Detail | 48 px, q30: 381 B, 0.6 s | 96 px, q40: 1,083 B, 1.8 s | short range, best pictures |

The quality also drops automatically when the ground reports a weak signal (SNR in each ACK).

## When to send (three levels)

| Level | Rule (camera model's confidence) | Sent |
|---|---|---|
| Ignore | below the "possible" rule | nothing |
| Possible person | seen in 3 of the last 5 frames, average ≥ 50% | position + description + **low-quality picture** |
| Likely person | seen in 4 of the last 5 frames, average ≥ 65%; or 2 of the last 3 frames ≥ 85% | **better picture** (once) |
| Confirmed | the trained model on the laptop also finds a person | nothing extra: marked on the ground |

**Every picture says why it was sent** (17 Dec): ROI_INFO carries the rule, the occasion (new, resent, clearer view, raised from possible) and the score the rule saw; the gallery shows it as a sentence. The same day the rules were tightened: missed frames now count, one lucky frame is no longer enough for "likely", DETECT carries the average instead of the last frame, and the camera's detector passes on everything from 35% (it used to hide all below 55%, so the 50% rule never decided anything). Tested on the PC, **not yet built for or run on the board**.

Simulated mission with the rules before 17 Dec (`sim/run_sim.py`, 10 runs per distance, balanced mode), three levels vs the earlier single rule (one frame ≥ 60% or 3 of 5 ≥ 40% → one picture):

| Distance | People found | With a picture | Airtime | Picture data | First report after |
|---|---|---|---|---|---|
| 1 km | 100% → 100% | 100% → 100% | 16 → **12 s** | 8.1 → **5.9 kB** | 0.2 → 0.5 s |
| 10 km | 100% → 100% | 100% → 100% | 24 → **21 s** | 9.1 → **6.8 kB** | 0.3 → 0.5 s |
| 15 km | 100% → 100% | 100% → 100% | 63 → **47 s** | 11.8 → **8.4 kB** | 0.7 → 1.0 s |

No false reports in either. The simulation's false detections are weak and flicker (around 42%); the real camera's false alarms (the chair at 80%) are steady, which is why the laptop's trained model has the final word.

On the camera: `sender_demo` (balanced) or `sender_demo_detail`; the ground shows `DETECT POSSIBLE` / `DETECT LIKELY` and a badge on each picture in the gallery.

**The 50 / 65 / 85% are placeholders.** They will be set from the camera model's own scores on labelled pictures (11 Dec: real people vs the chair and the wall that scored 67–80%), not from the laptop model.

## For whoever continues the camera side

| Topic | Where | State |
|---|---|---|
| Three certainty levels | `firmware/lib/sar_policy/` (camera), `sim/policy.py` (simulation), same rules in both; tests in `firmware/test_host/host_tests.cpp` and `sim/tests/test_tracker_policy.py` | Built and tested on the PC, **not yet run on the board** |
| Picture modes (quality + person size per level) | `MODE_Q` / `MODE_PX` in `firmware/src/sender/main.cpp`; builds `sender_demo` (balanced) and `sender_demo_detail` | Built, not yet run on the board |
| Best view, clothing colour + posture (DESCRIBE) | `firmware/src/sender/main.cpp` (view slots), `firmware/lib/vision` (`dominant_colour`, `pose_from_box`), `protocol/` | Built, not yet run on the board |
| Laptop side: level badge, description, colour fix, shared header cache | `ground/ground_station.py`, `ground/demo.py` | Tested on recorded packets |
| Tiny camera model (replacement for the weak TFLM person model) | `detector/esp/` (crops, training, int8 export as a drop-in `.cpp`, old-vs-new comparison); read its README | Pipeline tested without TensorFlow; first real run needs the training PC |
| Measurements | `sim/bench_scheme.py`, `sim/bench_modes.py`, `sim/run_sim.py`, `sim/bench_quant.py` (doc 10) | Results in `sim/results/` |

Open items, in the order they help the demo:
1. **Heat / resets:** the camera's own 5 V supply plus a 470–1000 µF capacitor across its 5V/GND (doc 09); `sender_demo` already runs at 1 frame/s and 160 MHz.
2. **Camera model:** train the tiny model (`detector/esp/README.md`), adding ground-level pictures from our own camera with `--extra`, then compare with `eval_old_vs_new.py` before flashing.
3. **Calibrate the 50 / 65 / 85 % thresholds** on the camera model's own scores (people vs the chair/wall false alarms of 11 Dec).
4. **Say where in the frame the person was found** (quarter, colour patch with its colour, or whole frame) in the DESCRIBE packet: one extra byte; idea from the 15 Dec session.
5. **Custom quantisation table** `chroma_keep` (doc 10) halves colour error at the same bytes, but needs the ESP32 JPEG encoder to accept a custom table.
6. With 1 frame/s, "possible" takes ~3 s and "likely" ~5 s (+1.5 s best view): the person must stay in view ~8 s in the demo.
