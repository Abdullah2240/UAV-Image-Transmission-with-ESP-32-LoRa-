# 08: How a person's picture is chosen, described and compressed

As of 2026-12-11. This covers what the drone sends when it finds a person, and what we tested on the way. Scripts: `sim/bench_scheme.py` (results in `sim/results/scheme_summary.md`, `fig_scheme_airtime.png`), earlier codec study `sim/bench_compression.py` (doc 03).

## The idea in one line

**Meaning often, pixels once, and only the best pixels.** Every person costs about 6 bytes of description plus one small picture (~450–580 bytes), instead of a video stream or a full photo every few seconds.

## What the drone sends for one person

| Step | Packet | Bytes on air | SF7 airtime | Why |
|---|---|---|---|---|
| 1 | DETECT: position, confidence, size, speed | 13 | 46 ms | Repeated every few frames: cheap, so it can go often |
| 2 | Watch for 1.5 s (no packet) | 0 | 0 | **Best view:** keep the clearest frame of this person, not the first one |
| 3 | DESCRIBE: main clothing colour + upright/lying | 6 | 36 ms | **Meaning without pixels:** "red, lying down" reaches the rescuer even if no picture gets through |
| 4 | ROI picture: 32×32 JPEG tiles, header sent once and cached on the ground | ~450–580 | 0.6–0.9 s | One picture per person; lost tiles are resent alone |
| 5 | LOST when the person leaves the view | 9 | 41 ms | The map keeps their last position |

A full 640×480 JPEG would be about 15 KB, roughly 24 s at SF7. A person costs about 3% of that.

## The building blocks, and where each came from

| Block | What it does | Evidence |
|---|---|---|
| Header stripped and cached (codec B3) | The ~600-byte JPEG header is sent once; every picture after that is only its data | −45% bytes at 48 px (doc 03) |
| Independent 32×32 tiles | A lost packet costs one tile, not the picture; only missing tiles are resent | SSIM after a lost packet 0.61 vs 0.06 for one stream (doc 03) |
| Person scaled to 48 px tall | Size is normalised before coding: bigger costs bytes for little gain | 92% of people still detectable within 600 B at 48 px, 33% at 96 px (doc 03) |
| **Scene around the person instead of grey padding** (new, 11 Dec) | The tile grid is filled with real surroundings | +50% bytes, but **YOLO finds 71% instead of 46%** of people at q=40 (table below). Context helps recognition. |
| Quality follows the link | Each ACK reports the signal; strong link q=40, medium 30, weak 20 | Live: q rose from 30 to 40 at SNR 10 dB on 11 Dec, pictures visibly sharper |
| **Best view** (new) | The person is watched for 1.5 s and the highest-confidence frame is sent | Same bytes; a blurred or half-in-frame first view is replaced. Measured on hardware next session |
| **DESCRIBE** (new) | 6 bytes: clothing colour (RGB565) + posture | At long range a picture takes 4 s (SF10) to 17 s (SF12); the description takes 0.25 s to 1 s |
| Pixels only with evidence (three levels, 15 Dec) | Possible person: low-quality picture; likely person: a better one; one frame is never enough unless ≥ 85% | 25–30% less airtime than the earlier single rule, same people found (doc 11) |
| Ground double-check | A trained YOLO checks every received picture | Filters persistent false positives the camera's small model makes (chair, wall text on 11 Dec) |

## Ideas we tested and rejected (11 Dec benchmark)

People from COCO samples, scaled exactly the way the drone does (48 px tall, 32×32 tile grid). Detect kept = YOLO11n still finds the person.

| Scheme (quality 40) | Bytes | SF7 airtime | Detect kept | Verdict |
|---|---|---|---|---|
| S0 grey padding (firmware before 11 Dec) | 297 | 517 ms | 46% | Cheapest, but loses recognisability |
| **S1 scene context (current)** | **451** | **742 ms** | **71%** | **Kept** |
| S2 person tiles q40, background tiles q10 | 451 | 742 ms | 71% | No effect: at 48 px every tile touches the person |
| S3 person in colour, background grey | 451 | 742 ms | 71% | Same reason |
| S4 everything grey | 406 | 678 ms | 50% | −10% bytes for −21 points detectability: colour is worth its bytes |
| T one-packet grey thumbnail (person 28 px) | 192 | 312 ms | 21% | Too small to recognise: not worth a packet |

Lessons:
- **At these picture sizes the codec is no longer the bottleneck.** The wins now come from *what* is sent and *when*: one picture per person, the best view, meaning in bytes, and a ground double-check.
- Foreground-weighted quality pays only when the picture is much bigger than the person (people far below 48 px, or bigger ROIs). Kept as an idea for a camera with higher resolution.
- WebP would save another 30–42% (doc 03) but has no ESP32 encoder.

## How to rerun

```
cd sim
.venv\Scripts\python bench_scheme.py        # about 7 minutes, 24 people
```
