# Task-Aware Selective Image Transmission over LoRa — Research Brief

As of 2026-12-02. Project 1 from `Task.docx`. Use case: detect stranded people after a flood or disaster from a drone, and send only what matters over LoRa.

> **Corrections applied 2026-12-03** after the source audit in doc 02 section F: camera field of view and ground resolution (section 2), the 0.802 mAP result's model (section 3), the colour-acuity claim (section 5), SSDV/RadioLib/StuartCAM links (section 8), and several source links. Decision-grade numbers now live in docs 02–05.

## 1. Summary

- **Recommended detector:** YOLO11n (or YOLOv8n) fine-tuned on aerial search-and-rescue person data (SARD + HERIDAL). It runs on the PC for the simulation. On the device, a quantized tiny model runs through ESP-DL on an ESP32-S3.
- **Recommended compression:** cropped ROI → YCbCr with heavy chroma subsampling → packetized JPEG tiles (SSDV-style) with JPEG headers stripped. Each packet decodes on its own, so a lost packet costs one tile, not the image.
- **Resolves "send once vs. send again":** send ROI pixels once per tracked person. Then send small metadata updates (about 13 bytes, about 46 ms at SF7) every few frames: track id, position, velocity. Resend pixels only on a lost ACK or a much better view.
- **Compute placement:** detection must run on the sender. If it ran on the receiver, the full image would have to travel over LoRa, which defeats the point. The receiver can do the heavy work: rebuild, enhancement, re-check, forecasting.
- **Professor decides:** detector (section 3), codec (section 4), board (section 8).

## 2. Key numbers (the constraints everything is built on)

### LoRa time on air

Computed with the Semtech AN1200.13 / SX1276 datasheet §4.1.1.7 formula: BW 125 kHz, CR 4/5, 8-symbol preamble, explicit header, CRC on, LowDataRateOptimize on at SF11–12.

| Payload (bytes) | SF7 (ms) | SF9 (ms) | SF10 (ms) | SF12 (ms) |
|---|---|---|---|---|
| 13 (one detection, see section 7) | 46 | 165 | 289 | 1155 |
| 31 (three detections batched) | 72 | 247 | 453 | 1810 |
| 50 | 98 | 329 | 616 | 2302 |
| 128 | 215 | 677 | 1231 | 4923 |
| 255 (max packet) | 400 | 1250 | 2296 | 9019 |

| Data to send | Packets (240 B payload) | SF7 | SF9 | SF12 |
|---|---|---|---|---|
| 1 KB ROI | 5 | 2.0 s | 6.3 s | 45 s |
| 2 KB ROI | 9 | 3.6 s | 11.3 s | 81 s |
| 5 KB | 22 | 8.8 s | 27.5 s | 198 s |
| 15 KB full QVGA JPEG | 64 | 25.6 s | 80 s | 577 s (9.6 min) |

**Duty cycle:** in the EU 868 MHz band, the 1% rule means one 400 ms packet must be followed by about 40 s of silence. Pakistan (PTA framework v1.4) sets power limits but no duty cycle; we plan for 920–925 MHz and self-limit (doc 02 section E). Packet overhead (preamble plus header) is fixed, so small packets waste airtime. Batching matters.

### Drone timing

These are assumptions to confirm: altitude 30 m, speed 10 m/s, horizontal field of view ≈ 55° (OV2640 stock 66.5° is diagonal; OV5640 module states H 55°; doc 02 section A).

- Ground footprint across the track ≈ 2 × 30 × tan(27.5°) ≈ **31 m**. Along the track (4:3 frame) ≈ **23 m**.
- A stationary person stays in view for about 23 m / 10 m/s ≈ **2.3 s**.
- Inference on the ESP32-S3 takes about 125 ms per frame (Espressif pedestrian model, 224×224). That gives about 5–8 frames per second, so **15–25 frames per person per pass**.
- Over those 2.3 s, at SF7 we can send about one 1 KB ROI. At SF12 we can't even finish one.

**Conclusion: physics forces "pixels once, metadata often".** The professor's point (no duplicate image data) and ours (don't miss a person) both fit. See section 6.

### Ground resolution (a big risk)

- QVGA (320 px wide) over 31 m ≈ **0.098 m/pixel**. A person lying down (0.5 × 1.7 m) is about **5 × 17 pixels**, too small for a reliable detector.
- VGA (640 px) ≈ 4.9 cm/px, which gives about 10 × 35 px. Workable but small; UXGA gives 2 cm/px (doc 02 section A). HERIDAL people average about 60×60 px in 4000×3000 images.
- **Options:** fly lower (15–20 m); capture higher resolution and detect on tiles; or accept a shorter range per frame. Decide this in the simulation.

## 3. Human detection models

The listed models are not all detectors. ViT-Base-Patch16-224, ResNet-50 and EfficientNet-B0 are **image classifiers**: they answer "is there a person in this picture?" and give no box or location. They can serve as a detector's backbone, but they don't box anything on their own. DETR-ResNet-50 **is** a detector (it outputs boxes). I don't know which model "HCast" means. If it is the Haar cascade or HOG (classic OpenCV detectors), it is included below.

| Option | Type | Boxes? | Runs where | Speed | Fit for aerial person | Notes |
|---|---|---|---|---|---|---|
| **YOLO11n / YOLOv8n** fine-tuned on SARD + HERIDAL (+ VisDrone pretrain) | One-stage CNN detector | Yes | PC, Jetson, ESP32-P4. On the ESP32-S3: 6–26 s per frame | Fast on PC/GPU | Best. Fine-tuned YOLOv8n: 86.8 mAP50 on SARD, 62.9–70.5 on HERIDAL (doc 02 section B). The 0.802 mAP50 on Jetson Nano was a YOLOv5s variant | **Recommended** for the simulation and as the teacher model. Ultralytics tooling, easy fine-tuning |
| **Espressif `pedestrian_detect`** (ESP-DL) | Tiny quantized CNN | Yes | ESP32-S3 on the device | About 113 ms inference + 12 ms pre/post at 224×224 | Trained for ground-level pedestrians, so the top-down view needs retraining | **Recommended on the device**, as a starting point. Or quantize our own tiny YOLO with ESP-DL tools |
| **DETR-ResNet-50 / RT-DETR** | Transformer detector | Yes | PC / receiver only | Heavy (about 41M parameters for DETR-R50) | Good after fine-tuning. RT-DETR was benchmarked on SARD/HERIDAL in AegisBench | Use only on the receiver, to re-check or verify |
| **ViT-B/16, ResNet-50, EfficientNet-B0** | Classifiers | **No** | — | — | Only "person yes/no" per tile | A possible second-stage check on a crop, not the main detector |
| **Haar cascade / HOG + SVM** | Classic CV | Yes | ESP32 | Fast | Poor from the air; tuned for upright, frontal people | Baseline only |

**Datasets:** SARD (1,981 frames of actors posing as injured or lost people; the Roboflow copy has 5,755 images, so state which one we use), HERIDAL (wilderness, 40–65 m altitude, people about 60×60 px), VisDrone (general aerial footage, pretraining).

**Recommendation:** fine-tune YOLO11n on SARD + HERIDAL for the simulation and the report numbers. For the device, quantize a small model through ESP-DL on an ESP32-S3, and use the PC model as the accuracy ceiling.

## 4. Compression options

We pick 3–4 options for the professor to compare. All of them apply **after** cropping the ROI, which is the biggest saving.

| # | Method | Size for a small person crop | MCU cost | Packet-loss tolerance | Progressive (stop any time) | Effort |
|---|---|---|---|---|---|---|
| A | **Plain JPEG of the crop** (baseline) | Medium. Headers alone (quantization + Huffman tables) are a few hundred bytes, which is huge for a tiny crop | Low. The OV2640 encodes JPEG in hardware; re-encoding a crop on the ESP32 is fine | Bad: one lost packet can break the whole crop | No | Lowest |
| B | **SSDV-style packetized JPEG tiles, headers stripped, aggressive chroma** | Smaller than A. Fixed tables known to both sides, so no header bytes | Low–medium | **Good**: each packet is a separate group of 8×8/16×16 blocks; a loss costs one tile | Partly (send center tiles first) | Medium. SSDV is open source and proven on balloon radio links |
| C | **WebP lossy** | 25–34% smaller than JPEG at the same SSIM (Google's own figures) | High. I found no well-supported ESP32 encoder, so it would need porting | Bad (one bitstream) | No | High |
| D | **Wavelet + ROI priority (JPEG 2000 Maxshift / SPIHT-style)** | Small at low bitrates | High on an MCU | Medium | **Yes**: the ROI bits go first and the stream can be cut at any byte, which suits adapting to the channel | High. Good for the paper |

**Recommendation (updated 2026-12-03 after the measurements in doc 03):** **B (stripped-header JPEG tiles)** as our method, **A** as the baseline. **C (WebP)** is 30–42% smaller for crops ≥ 48 px but has no ESP32 encoder, so it is the stretch goal. **D (JPEG 2000)** loses at these tiny sizes; dropped.

**Further savings, roughly in order of impact:**
1. Crop to the box plus a small margin (send the ROI, not the frame).
2. Strip the JPEG headers; both sides hard-code the same tables (SSDV does this).
3. Store color at very low resolution (section 5).
4. Pick quality and scale from the tier and the channel: a bad SNR means a smaller crop and lower quality.
5. Put several detections in one packet, so the fixed LoRa overhead is paid once.
6. Encode positions as deltas from a mission origin sent once (section 7), not full GPS each time.
7. ZIP/DEFLATE only on raw (uncompressed) pixel data; on JPEG output it gains almost nothing.

## 5. Answers to the team's ideas

### "Grayscale + a color matrix in the metadata, then recolor on the receiver"

This idea already exists and works. It is **chroma subsampling**: split the image into brightness (Y) and two color channels (Cb, Cr). Human vision has lower acuity for color than for brightness. JPEG already stores one color sample per 2×2 block (4:2:0).

We can push it further. Send Y at full resolution and color at 1/8 resolution, one Cb/Cr pair per 8×8 block:

- Raw cost: 1 + 2/64 ≈ **1.03 bytes/pixel**, against 3 bytes/pixel for full RGB. Color becomes almost free.
- The receiver scales the color up and can sharpen it with **colorization using optimization** (Levin et al., SIGGRAPH 2004). That method spreads sparse color hints along brightness edges, which is exactly "grayscale + a small color matrix".
- Keep some color for search and rescue: a bright jacket against mud is a key cue.

### "Merge 9 pixels into 1. Can we get the quality back?"

**Not exactly.** Averaging 3×3 into 1 throws away 8 values. Many different images give the same average, so no algorithm can recover the original. It can only be **estimated**:

- **Bicubic upscaling:** cheap, gives a blurry result.
- **Super-resolution (Real-ESRGAN):** sharp, but it **invents** detail. For rescue evidence that is risky: it could invent a person-like texture or erase one. Use it for display only, never for the decision, and label it.

**If it must be retrievable, use layers:**
1. Send a **base layer**: the binned / low-quality crop. This arrives fast.
2. If the channel allows, send **enhancement layers**: the difference (residual) between the original and what the receiver rebuilt.
3. With all layers received, the reconstruction can be exact (lossless). With only some, it is a fair approximation.

Wavelet coding (option D) gives this behavior natively. It also works well in the report: "quality improves as the airtime budget allows."

### "ZIP the ROI block, not the whole image"

Agreed on cropping first. DEFLATE on a raw grayscale crop gives only a modest gain (lossless compressors usually manage about 2× on photos; approximate, we will measure it). A lossy codec on the crop (B) gives far more. Keep ZIP only for metadata batches, if at all.

### Receiver-side AI sharpening

This is a fine stretch goal (Real-ESRGAN), with the warning above about invented detail.

## 6. Send once vs. resend: confidence-gated tracking

### Per-person state machine on the sender

1. **Candidate** (confidence about 0.3–0.6): don't send yet. Collect evidence over the next frames. We know where a stationary object should reappear from the drone's speed, heading and altitude (it moves opposite to the flight direction in the image).
2. **Confirm** when either:
    - one frame has confidence ≥ 0.6, or
    - the person is seen in ≥ 3 of the last 5 frames at ≥ 0.4.

   All thresholds get tuned in the simulation. Don't multiply probabilities across frames: the frames are strongly correlated, so they are not independent evidence.
3. **Confirmed:** send DETECT metadata at once (13 bytes, 46 ms at SF7), then the **best** ROI crop seen so far (highest confidence × size), with an ACK requested.
4. **Tracked:** every k frames send a metadata update (track id, ground position, velocity, confidence), batched with other people. **Don't resend pixels** unless:
    - the ROI was not ACKed (selective resend of only the missing tiles), or
    - a much better view appears (confidence up by ≥ 0.15, or the crop is 2× larger), or
    - the person was lost and found again after T seconds.
5. **Lost:** send a LOST event with the last position and velocity.

This meets the professor's rule (image bytes go once) and our safety rule (repeated cheap confirmations, plus ACKs so delivery is guaranteed).

### Tracking and velocity

- Match people frame to frame with **SORT**: a Kalman filter predicts each track's position, and IoU matching with the Hungarian algorithm assigns detections. **ByteTrack** also uses low-confidence boxes to keep tracks alive, which fits our 0.3–0.6 candidates.
- Convert pixels to ground meters using ground resolution, drone GPS, altitude and heading.
- **Velocity** = Δ ground position / Δt. Movement left after removing the drone's own motion is the person's own movement.
- **Receiver forecast:** p(t) = p₀ + v·t, kept up to date by its own Kalman filter. "Last seen here, moving north-east at 0.8 m/s; likely here at 14:05."
- **Fixed-camera case** (camera on a stationary mount): same logic, with drone motion set to zero. The design doesn't depend on a drone.

## 7. Refined packet format

LoRa already includes a payload length (explicit header) and a 16-bit payload CRC, so **we drop our own length and CRC fields**.

**Common header (2 bytes):**

| Byte | Bits | Field |
|---|---|---|
| 0 | 7–5 | type (HELLO, DETECT, ROI_INFO, ROI_TILE, ACK, LOST) |
| 0 | 4 | ack_requested |
| 0 | 3–0 | node id (16 senders) |
| 1 | 7–0 | sequence number (wraps at 256) |

**HELLO** (once per mission): origin latitude and longitude as int32 ×1e-7 (8 B), SF/BW in use (1 B), frame size (1 B). Later positions are offsets from this origin.

**DETECT** = 2 B header + 2 B time (0.1 s ticks, wraps every 109 min) + **9 B per person**:

| Field | Size | Encoding |
|---|---|---|
| track id | 1 B | 0–255 |
| class + confidence | 1 B | 4-bit class, 4-bit confidence (steps of 1/16) |
| east offset | 2 B | int16, 0.5 m steps (±16 km) |
| north offset | 2 B | int16, 0.5 m steps |
| vx, vy | 2 B | int8 each, 0.1 m/s steps (±12.7 m/s) |
| box size | 1 B | 4-bit width, 4-bit height, in 0.25 m steps |

One person = **13 B (46 ms at SF7)**. Three people batched = **31 B (72 ms)**. The same three sent separately cost 138 ms.

**ROI_INFO** (first packet of a crop): track id, roi id, crop width/height, codec + quality, chroma factor, tile count, about 8 B.

**ROI_TILE** = 2 B header + track id (1 B) + roi id 4 bits / layer 4 bits (1 B) + tile index (1 B) + up to 250 B of tile data. Only 5 B of overhead per 255 B packet.

**ACK** = 2 B header + acked sequence number (1 B) + a 32-bit bitmap of received tiles (4 B) + **receiver-measured RSSI and SNR** (2 B). The sender learns the channel quality from every ACK and uses it to pick the tier, SF and quality. That closes the "adapt to channel quality" loop the task asks for.

## 8. ESP32 + LoRa software: existing code

The normal send/receive work is well covered by existing code. We don't need to write radio drivers.

| What | Source | Notes |
|---|---|---|
| LoRa radio library | [RadioLib (jgromes)](https://github.com/jgromes/RadioLib) | SX1262 and SX1276/78; Arduino ESP32 and an [ESP-IDF component](https://components.espressif.com/components/jgromes/radiolib). Version 8 removes old methods ([releases](https://github.com/jgromes/RadioLib/releases)), so pin one version |
| Camera driver | [espressif/esp32-camera](https://components.espressif.com/components/espressif/esp32-camera) | OV2640; JPEG mode is the fast path; PSRAM needed above CIF |
| ESP32-CAM + LoRa image transfer | [StuartCAM: ESP32CAM picture transfers with LoRa](https://stuartsprojects.github.io/2021/11/21/StuartCAM-ESP32CAM-Picture-Transfers-with-LoRa.html), [Large data transfers with LoRa part 1](https://stuartsprojects.github.io/2021/02/26/Large-Data-Transfers-with-LoRa-Part1.html) / [part 2](https://stuartsprojects.github.io/2021/03/03/Large-Data-Transfers-with-LoRa-Part2.html), [SX12XX-LoRa library](https://github.com/StuartsProjects/SX12XX-LoRa) | Closest existing project to ours (uses SX1278 and SX1280 modules). Notes that the AI-Thinker ESP32-CAM is critically short of GPIOs |
| ESP32-CAM + SX1276 | [Zoio](https://www.github.com/zenitheesc/Zoio) | Uses **FSK** at 38.4 kbps (not LoRa modulation): faster, much shorter range. A useful comparison point |
| Packetized image format | [SSDV (fsphil, now on Codeberg)](https://codeberg.org/fsphil/ssdv), [FEC fork (bristol-seds)](https://github.com/bristol-seds/ssdv) | 256 B packets (FEC mode: 205 B image data + header, CRC, 32 B Reed-Solomon), loss tolerant. Basis of option B |
| On-device detection | [ESP-DL pedestrian_detect](https://components.espressif.com/components/espressif/pedestrian_detect), [Edge-AI workshop (YOLO11n on S3)](https://developer.espressif.com/workshops/edge-ai-with-esp32-s3/assignment-6/) | Both from Espressif |
| Hardware option | [XIAO ESP32-S3 + Wio-SX1262 kit](https://wiki.seeedstudio.com/wio_sx1262_with_xiao_esp32s3_kit/) | ESP32-S3R8 + SX1262, 862–930 MHz. I haven't checked whether the camera version (XIAO ESP32-S3 Sense) fits the same LoRa board |

**Board recommendation:** use an ESP32-S3 with a camera, not the AI-Thinker ESP32-CAM. The S3 has the vector instructions ESP-DL uses, more free pins and 8 MB PSRAM.

## 9. Build plan

**Deliverables:** demo, report, prototype simulation; later a paper-style evaluation.

1. **Python simulation (PC)**
    1. Fine-tune YOLO11n on SARD + HERIDAL.
    2. Simulate a drone pass by sliding an overlapping window across large HERIDAL images. This reproduces the frame-to-frame overlap the professor described.
    3. Tracker + state machine (section 6) + tier logic.
    4. Codecs A, B and D on the crops.
    5. LoRa model: airtime formula, duty cycle, packet loss against SNR, ACK/selective resend.
2. **Metrics**
    - bytes and airtime per person found
    - time from first sighting to the receiver knowing
    - persons missed
    - ROI quality (PSNR/SSIM)
    - **task metric:** does the receiver's detector still find the person in the rebuilt crop?
3. **Baselines**
    - full JPEG every frame
    - ROI every frame (no dedup)
    - ROI once without ACK
    - ours
4. **Hardware:** two ESP32-S3 + SX1262 nodes. Measure real airtime, RSSI/SNR and inference time, and compare them with the simulation.
5. **Demo:** a receiver PC app with a map of tracks, ROI thumbnails, forecast positions and a live channel readout.

## 10. Decisions and open questions

- [ ] Professor: which detector (section 3) and which codec (section 4)?
- [ ] Which board and LoRa module do we have or will we buy? Which frequency band, and which regulatory duty cycle applies?
- [ ] Flight assumptions: altitude, speed, frame rate (section 2 assumes 30 m, 10 m/s, 5–8 fps).
- [ ] Does the drone give us GPS + heading + altitude (needed for ground positions and velocity)?
- [ ] What is "HCast"?

## Sources

Numbers marked "my calculation" come from the Semtech formula. Other facts come from search results; open the pages before quoting them in the report.

**LoRa time on air**
- [SX1276 datasheet §4.1.1.7 (time-on-air formula, same as Semtech AN1200.13)](https://cdn.sparkfun.com/assets/7/7/3/2/2/SX1276_Datasheet.pdf)
- [lora-air-time calculator](https://github.com/ifTNT/lora-air-time)

**Multimedia over LoRa**
- [Multimedia transmission over LoRa: survey (2025)](https://pmc.ncbi.nlm.nih.gov/articles/PMC12694538/)
- [iCrop: send only informative segments over LoRa](https://par.nsf.gov/servlets/purl/10544307)
- [Reliable LoRa image transmission (IIS 2024)](https://www.iacis.org/iis/2024/1_iis_2024_199-207.pdf)
- [Packet compressed sensing (SSDV limits)](https://ar5iv.labs.arxiv.org/html/2009.11455)

**Person detection and datasets**
- [SARD dataset](https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard)
- [HERIDAL / aerial SAR person detection](https://arxiv.org/pdf/2111.09406)
- [AegisBench (YOLOv11, RT-DETR on SARD/HERIDAL)](https://arxiv.org/pdf/2611.00077)
- [VisDrone→HERIDAL transfer, YOLOv5s-PBFPN, Jetson Nano (MDPI Drones 9(8):514)](https://www.mdpi.com/2504-446X/9/8/514)
- [Improved YOLOv11n small targets](https://pmc.ncbi.nlm.nih.gov/articles/PMC12788067/)
- [Small-object YOLO across versions](https://arxiv.org/pdf/2504.09900)

**Tracking**
- [ByteTrack (ECCV 2022)](https://www.arxiv.org/pdf/2110.06864)

**Compression and image reconstruction**
- [WebP compression study](https://developers.google.com/speed/webp/docs/webp_study)
- [WebP FAQ](https://developers.google.com/speed/webp/faq)
- [Chroma subsampling](https://en.wikipedia.org/wiki/Chroma_subsampling)
- [Linux kernel V4L2 planar YUV formats (4:2:0 layout)](https://docs.kernel.org/userspace-api/media/v4l/pixfmt-yuv-planar.html)
- [Levin et al., Colorization using Optimization (PDF)](https://homepages.inf.ed.ac.uk/ksubr/Files/Papers/p689-levin.pdf)
- [Colorization survey](https://arxiv.org/pdf/2204.13322)
- [JPEG 2000 ROI coding / Maxshift](https://ece.uwaterloo.ca/~z70wang/publications/icip02a.pdf)
- [Real-ESRGAN paper](https://arxiv.org/abs/2107.10833v2)
- [Real-ESRGAN code](https://github.com/xinntao/real-esrgan)
