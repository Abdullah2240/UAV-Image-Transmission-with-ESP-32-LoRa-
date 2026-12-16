# 10 — Quantization tables for the ROI tile codec

As of 2026-12-16. Experiment: `sim/bench_quant.py`. Raw data: `sim/results/quant_raw.csv`,
summary `sim/results/quant_summary.md`, figure `sim/results/fig_quant.png`.

## Why this is worth doing at all

JPEG's quantization table is the dial that trades bytes for quality: it says how coarsely each of the
64 frequency coefficients in an 8×8 block is rounded. The codec currently uses the **standard Annex-K
tables**, scaled by a quality number — tables designed in 1992 for large photographs viewed on a screen.

We send **32×32 tiles of a person about 48 px tall**. Nobody tuned Annex-K for that.

The reason a custom table is attractive here is specific to this design: the table lives in the JPEG
header, the drone sends the header **once** (`HDR` packet), and the ground station caches it
(`ground/out/headers/q30_32x32_m0.bin`, 623 B on hardware). `codecs_roi._header_for()` even
regenerates it from `(size, mode, quality)`. So **a custom table costs zero bytes per picture.**
Every image after the first is free to use whatever table we like.

## What was tested

Four table families, each swept over 20 scale factors to trace a rate–distortion curve:

| Table | Idea |
|---|---|
| `annexk` | the standard tables — what the codec uses today (baseline) |
| `flat` | every coefficient quantized equally |
| `lowfreq` | step grows with frequency: protect the silhouette, discard fine texture |
| `chroma_keep` | luma as Annex-K, chroma ~2.5× gentler — keep colour for a human rescuer |

**Data: 30 crops** — 5 taken by our own ESP32-CAM in the lab on 15 Dec (`sim/data/real_crops/`,
extracted from the full frames in `ground/out/full_*.jpg`) and 25 COCO person crops. Each is resized
to the 64×64 ROI the hardware actually sends and encoded as four 32×32 tiles, exactly as `enc_B3` does.
Payload counts entropy data only; the header is excluded because it is cached.

Metrics: **SSIM** against the original, and **dominant-colour error**, the RGB distance between the mean
colour of the original and of the rebuilt picture. The second metric exists because a rescuer looking at
the picture cares about "the one in the red jacket" in a way SSIM does not reward.

## Result 1 — no custom table beats Annex-K on bytes

Median payload needed to reach an SSIM target:

| Table | SSIM 0.70 | SSIM 0.80 | SSIM 0.90 |
|---|---|---|---|
| `annexk` | **252** | **384** | 862 |
| `flat` | 285 | 445 | **830** |
| `lowfreq` | 263 | 391 | 859 |
| `chroma_keep` | 268 | 396 | 876 |

Annex-K wins at both operating points we use. `flat` is clearly worse at low rates, confirming that
JPEG's frequency weighting is doing real work. **`lowfreq` was a failed hypothesis**: the prediction was
that at 48 px the silhouette carries the information and fine texture is wasted, so crushing high
frequencies should pay. It does not — it is consistently a little worse than the standard table.

An earlier run on only the 5 real crops appeared to show `chroma_keep` winning by 9%. That did not
survive a larger sample and a finer scale grid, and was an artifact of too little data.

## Result 2 — at a fixed byte budget, chroma matters

Matching on SSIM is the wrong comparison for this project: what we have is an **airtime budget**, not a
quality target. At equal bytes:

| Budget | Table | median SSIM | median colour error |
|---|---|---|---|
| 300 B | `annexk` | 0.7667 | 1.31 |
| 300 B | `lowfreq` | 0.7670 | 0.99 |
| 300 B | `chroma_keep` | 0.7685 | **1.00** |
| **450 B** | **`annexk`** | **0.8354** | **0.97** |
| **450 B** | **`lowfreq`** | **0.8310** | **0.65** |
| **450 B** | **`chroma_keep`** | **0.8327** | **0.49** |
| 600 B | `annexk` | 0.8716 | 0.54 |
| 600 B | `lowfreq` | 0.8664 | 0.38 |
| 600 B | `chroma_keep` | 0.8678 | **0.36** |

The 450 B row is the real operating point: the measured median payload on hardware was **447 B**
(`docs/09-hardware-results.md`).

**At 450 B, `chroma_keep` halves the colour error (0.97 → 0.49, −49%) for a 0.3% SSIM cost, and costs
no extra bytes.** The effect holds at 300 B and 600 B. SSIM is unchanged within noise because chroma
contributes little to a luma-dominated structural metric — which is exactly the blind spot the second
metric was added to cover.

## Result 3 — it cannot ship with the current drone encoder

`firmware/src/sender/roi_codec.cpp` encodes each tile with

    fmt2jpg(tile, sizeof(tile), ROI_TILE, ROI_TILE, PIXFORMAT_RGB565, q, &jpg, &jlen)

and the esp32-camera API is `fmt2jpg(..., uint8_t quality, ...)` — **a quality integer and nothing
else**. There is no way to pass quantization tables, and quality scales the luma and chroma tables
together, so chroma cannot be made gentler through that knob. The encoder ships precompiled in the
ESP-IDF SDK. So `chroma_keep` is not deployable as the firmware stands.

### A workaround that was tested and is not good enough

Quantization error is proportional to step size, so amplifying chroma before encoding and dividing it
out on the ground should buy chroma precision without touching the encoder (classic companding). It
needs no firmware encoder change.

Measured over the same 30 crops (chroma scaled by `k`, undone after decode):

| boost `k` | bytes @ q40 | SSIM | colour error |
|---|---|---|---|
| 1.0 (off) | 708 | 0.8855 | 0.55 |
| **1.3** | 718 (+1.4%) | 0.8884 | **0.44 (−20%)** |
| 1.6 | 735 | 0.8907 | 0.57 |
| 2.0 | 747 | 0.8896 | 0.85 |

It works, but weakly: about −20% colour error at `k`=1.3 for 1.4% more bytes, and at q=30 the gain
almost disappears (0.59 → 0.57). Against `chroma_keep`'s −49% at zero byte cost, it is not worth the
complexity of a matched boost/unboost pair on both sides.

**Method note:** a first version of this test used PIL's `convert("YCbCr")`, and reported the
pre-emphasis making colour *worse* (0.59 → 5.6). That was an artifact: PIL's `RGB→YCbCr→RGB`
round-trip alone costs 2.43 colour error with no modification, and the test did two of them. The table
above redoes the conversion in float with the JPEG matrix. Any future colour experiment in this repo
should avoid PIL colour-space conversions for the same reason.

## Recommendation

`chroma_keep` is the right table — free, no measurable structural cost, and it halves the colour error
of the picture a human rescuer looks at. **Shipping it requires replacing the drone's JPEG encoder**
with one that accepts quantization tables (a baseline JPEG encoder is a few KB of flash, and the
sender build currently uses only 23.8% of 3 MB). That is the recommended next engineering task; the
chroma pre-emphasis workaround is not worth doing in its place.

**What this does not fix:** the `DESCRIBE` colour names. Those are computed on the drone by
`vision::dominant_colour` from the camera frame *before* encoding, so no quantization table can affect
them. The green cast that made every person "lime" on 15 Dec is a sensor white-balance problem
(`docs/09`, §4), separate from this.

## Limitations

| # | Limitation | Effect |
|---|---|---|
| Q1 | 30 crops, of which only 5 are from our camera | Medians have a wide spread; the real-camera subset is too small to stand alone |
| Q2 | COCO crops are ground-level, not aerial | Same limitation as `docs/03` C1 |
| Q3 | Pillow/libjpeg encoder, not the ESP32's `jpge` | **Verified blocking**: `fmt2jpg` takes a quality integer only. See Result 3 |
| Q4 | Colour error is a whole-ROI mean, not a per-garment measure | A crude proxy for "could a rescuer match the description" |
| Q5 | No detectability metric here | `docs/03` measures whether YOLO still sees a person; this run does not |

## Next step: search for the table instead of guessing it

Four hand-designed families is a crude sample of a 128-dimensional space (two tables of 64 steps). The
literature optimizes the table directly, and specifically **for a task** rather than for PSNR:

- Optimizing JPEG quantization tables for low-bit-rate **mobile visual search** —
  <https://ieeexplore.ieee.org/document/6410738>
- Luo et al., *The Rate-Distortion-Accuracy Tradeoff: JPEG Case Study* —
  <https://arxiv.org/pdf/2008.00605> — optimizes for downstream **task accuracy**, not fidelity
- Quantization-aware methods for low-bit-rate compression —
  <https://arxiv.org/pdf/2408.12691>

For us the task is "can a rescuer, or the ground YOLO check, still identify a person", so the objective
should be bytes at fixed detectability, not bytes at fixed SSIM. That is the obvious next experiment and
it needs no new hardware.
