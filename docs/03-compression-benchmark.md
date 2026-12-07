# 03 — Compression benchmark on person crops

As of 2026-12-03. Script: `sim/bench_compression.py` (codecs in `sim/codecs_roi.py`, airtime in `sim/lora_phy.py`). Raw numbers: `sim/results/compression_raw.csv`. Rerun with `MAX_CROPS=12 sim/.venv/Scripts/python sim/bench_compression.py`.

## Answer

**Use B3: JPEG tiles with the headers stripped.** It cuts the bytes per person crop by **78% at 24 px, 45% at 48 px and 19% at 96 px** compared with plain JPEG (at the same SSIM ≥ 0.90). It costs only 1–5% more than one unbroken stripped stream, and it **survives a lost packet** (SSIM 0.61 against 0.06). It also runs on the ESP32 today, using the camera driver's JPEG encoder.

- **WebP (C)** is 30–42% smaller again for crops 48 px tall and up. But there is no maintained ESP32 encoder, so it is a stretch goal.
- **JPEG 2000 (D)** loses at these tiny sizes: its fixed codestream overhead and its wavelet levels don't fit 30–120 px crops. Drop it.
- **The "grey + low-res colour" idea (B2)** didn't help here. Colour at 1/8 resolution with 4-bit levels costs SSIM, so B2 never beats B1 at the same size.
- **Lossless (PNG/ZIP)** is 5–15× bigger than B3. The "zip the ROI" idea only makes sense for metadata.

**Crop size matters more than the codec.** A person 48 px tall keeps 92% detectability within 600 bytes (one SF7 burst ≈ 1.2 s). At 96 px tall, the same 600 bytes keep only 33%. **Rule for the sender:** scale every ROI so the person is about **48 px tall** before encoding.

![Bytes vs SSIM, person 48 px tall](figures/fig_bytes_ssim_48px.png)

## Setup

| Item | Value |
|---|---|
| Images | 15 public COCO val2017 photos with people (downloaded from images.cocodataset.org) |
| Person crops | 12, found by YOLO11n (conf ≥ 0.6, box ≥ 120 px tall), plus a 15% context margin |
| Person sizes | Each crop rescaled so the person is **24, 48 or 96 px tall**. This stands in for aerial ground resolution: 48 px ≈ a person at VGA from 20–30 m, or at UXGA from 40 m (doc 02 section A) |
| Quality sweep | 10 levels per codec (5–90) |
| Quality metrics | SSIM and PSNR against the uncompressed crop |
| Detectability | YOLO11n (COCO weights) on the decoded crop (upscaled to 256 px tall, padded to 320×320). A crop is "kept" when person confidence is ≥ 0.25 and was ≥ 0.25 before compression. Before compression: 92% at 24 px, 100% at 48 and 96 px |
| Airtime | Bytes split into 255-byte packets with a 5-byte tile header; SX1276 time-on-air formula, BW 125 kHz, CR 4/5 |
| Machine | Laptop CPU; Pillow 12 (libjpeg, libwebp, OpenJPEG) |

| Codec | What it is |
|---|---|
| A_jpeg | Ordinary JPEG file, headers included (baseline) |
| B1_jpeg_stripped | Same JPEG with header (tables, SOF, SOS) removed. The receiver re-attaches it (caches it per quality and size) |
| B2_luma+chroma/8 | B1 on brightness only, plus colour at 1/8 resolution, 4-bit, zlib |
| B3_tiles32_stripped | B1 cut into independent 32×32 tiles, each decodable alone (SSDV-style) |
| C_webp | WebP lossy, method 6 |
| D_jpeg2000 | JPEG 2000 raw codestream, quality mapped to 120:1 … 4:1 compression ratio |
| L_png, L_zip_gray | Lossless references |

## Results

Cells: median bytes needed per crop (in brackets: how many of 12 crops reached that SSIM at all), mean SSIM and detectability within a byte budget, and airtime for the median "SSIM ≥ 0.90" size.

### Person 24 px tall (crop ≈ 16×30 px, raw RGB 1,336 B)

| Codec | Bytes @SSIM≥0.80 | Bytes @SSIM≥0.90 | SSIM @≤300 B | Detect kept @≤300 B | SSIM @≤600 B | Detect kept @≤600 B | SF7 airtime (ms) | SF10 airtime (ms) |
|---|---|---|---|---|---|---|---|---|
| A_jpeg | 704 (12/12) | 798 (11/12) | — | 0% | — | 0% | 1302 | 7504 |
| B1_jpeg_stripped | **72** (12/12) | **173** (11/12) | 0.928 | 27% | 0.949 | 64% | 287 | 1640 |
| B2_luma+chroma/8 | 92 (9/12) | 180 (7/12) | 0.871 | 27% | 0.880 | 18% | 297 | 1722 |
| **B3_tiles32_stripped** | 74 (12/12) | 175 (11/12) | 0.927 | 27% | 0.949 | 64% | 287 | 1681 |
| C_webp | 135 (12/12) | 180 (11/12) | 0.938 | 73% | 0.956 | 64% | 297 | 1722 |
| D_jpeg2000 | 498 (3/12) | 498 (1/12) | 0.451 | 0% | 0.573 | 18% | 794 | 4551 |
| L_png | 1060 | 1060 | — | 0% | — | 0% | 1722 | 9923 |
| L_zip_gray | 364 | 364 | 0.333 | 27% | 0.833 | 82% | 600 | 3445 |

### Person 48 px tall (crop ≈ 31×59 px, raw RGB 5,322 B)

| Codec | Bytes @SSIM≥0.80 | Bytes @SSIM≥0.90 | SSIM @≤300 B | Detect kept @≤300 B | SSIM @≤600 B | Detect kept @≤600 B | SF7 airtime (ms) | SF10 airtime (ms) |
|---|---|---|---|---|---|---|---|---|
| A_jpeg | 908 | 1383 | — | 0% | — | 0% | 2224 | 12792 |
| B1_jpeg_stripped | 276 | 758 | 0.809 | 67% | 0.888 | 92% | 1245 | 7176 |
| B2_luma+chroma/8 | 271 (10/12) | 797 (5/12) | 0.784 | 58% | 0.842 | 58% | 1302 | 7504 |
| **B3_tiles32_stripped** | 283 | 764 | 0.809 | 67% | 0.886 | **92%** | 1250 | 7217 |
| C_webp | 301 | **535** | 0.676 | 50% | **0.913** | **100%** | **881** | 5126 |
| D_jpeg2000 | 831 | 914 (10/12) | 0.370 | 0% | 0.729 | 67% | 1470 | 8446 |
| L_png | 3549 | 3549 | — | 0% | — | 0% | 5697 | 32758 |
| L_zip_gray | 1406 | 1406 | — | 0% | — | 0% | 2259 | 12997 |

### Person 96 px tall (crop ≈ 60×120 px, raw RGB 21,547 B)

| Codec | Bytes @SSIM≥0.80 | Bytes @SSIM≥0.90 | SSIM @≤300 B | Detect kept @≤300 B | SSIM @≤600 B | Detect kept @≤600 B | SF7 airtime (ms) | SF10 airtime (ms) |
|---|---|---|---|---|---|---|---|---|
| A_jpeg | 1548 | 3198 | — | 0% | — | 0% | 5118 | 29395 |
| B1_jpeg_stripped | 923 | 2573 | 0.395 | 0% | 0.710 | 33% | 4135 | 23779 |
| B2_luma+chroma/8 | 904 (10/12) | 3583 (4/12) | 0.195 | 0% | 0.695 | 58% | 5748 | 33044 |
| **B3_tiles32_stripped** | 968 | 2595 | 0.296 | 0% | 0.650 | 33% | 4170 | 23984 |
| C_webp | **759** | **1497** | — | 0% | 0.582 | **75%** | **2393** | 13734 |
| D_jpeg2000 | 1911 | 3392 | 0.212 | 8% | 0.531 | 67% | 5436 | 31240 |
| L_png | 12798 | 12798 | — | 0% | — | 0% | 20483 | 117703 |
| L_zip_gray | 5372 | 5372 | — | 0% | — | 0% | 8602 | 49443 |

"—" = no setting fits the budget (shown as SSIM 0 in the auto-generated summary).

### One lost packet (person 96 px, q = 40)

| Codec | Mean SSIM after losing the first 250-byte packet |
|---|---|
| B1 (one stream) | **0.055** — the JPEG falls apart after the gap |
| B3 (independent tiles) | **0.608** — only the lost tiles go grey; the rest decodes |

Figures for all three sizes: `docs/figures/fig_bytes_ssim_24px.png`, `…_48px.png`, `…_96px.png`.

## What this means for the design

1. **Headers are the biggest cost at our sizes.** A standard JPEG header (quantization + Huffman tables) is about 600 bytes, more than the picture data of a 24–48 px person. Sending it once and caching it (`HDR` packet, protocol/SPEC.md) is the single biggest saving.
2. **Normalise crop size before encoding.** Downscale every ROI so the person is about 48 px tall. Bigger crops cost a lot more bytes for little gain in "can a detector still see a person". Smaller crops (24 px) are cheap but lose detectability under a tight budget.
3. **Use the tile codec (B3) on the drone.** It costs almost the same bytes as B1, a lost packet costs only its tiles, and resending a missing tile (ACK bitmap) is cheap.
4. **Budget per person:** about 300–760 bytes at 48 px means 2–4 packets, **0.6–1.25 s at SF7** or 3.6–7.2 s at SF10. That fits the ≈ 2.3 s a person stays in view at SF7, and supports "pixels once per person" (doc 01 section 6).
5. **WebP is the upgrade path.** At 48–96 px it needs 30–42% fewer bytes. Porting libwebp's encoder to the ESP32-S3 is a possible stretch goal; it would need its own speed measurement.
6. **Chroma tricks:** colour at 1/8 resolution (B2) didn't pay off in SSIM. A gentler version (colour at 1/2–1/4, 6-bit levels) is still worth one more test, because colour (a bright jacket) matters to human rescuers even when SSIM doesn't reward it.

## Assumptions and limitations

| # | Assumption / limitation | Effect | Fix later |
|---|---|---|---|
| C1 | COCO photos are ground-level, not aerial | Texture and pose differ from drone views | Rerun on SARD/HERIDAL crops once downloaded (doc 05 section 2) |
| C2 | Pillow/libjpeg encoder, not the ESP32's built-in JPEG encoder (jpge) | Table sizes and bytes will differ somewhat on the device | Measure on hardware in phase 1 (doc 06) |
| C3 | Light run: 12 crops, not 24 (the PC was low on memory) | Medians have wide spread | Rerun with `MAX_CROPS=24` |
| C4 | SSIM on tiny images uses a 7-pixel window (smaller where needed) | SSIM is noisy below ≈ 30 px | Also report PSNR (in CSV) |
| C5 | Detectability uses COCO-trained YOLO11n on upscaled crops | Proxy for the ground-station detector | Use the fine-tuned SAR model (doc 06 phase 3) |
| C6 | WebP/JPEG 2000 byte counts include their own container headers | Slightly favours stripped JPEG | Strip RIFF/codestream headers too if C or D are adopted |
| C7 | JPEG 2000 quality mapped to 120:1 … 4:1 on a log scale. The first run used a linear 200:1 … 6:1 mapping, which produced headers with almost no image data | First-run D numbers were invalid and were discarded | — |
