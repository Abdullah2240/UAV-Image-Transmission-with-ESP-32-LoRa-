# 02 — Verified facts and sources

As of 2026-12-03. Every number here was taken from a page or PDF that was actually opened (not a search snippet). Where a fact is not published anywhere we could open, it is listed as an **open question** to measure or ask, never as a sourced fact. Sources that could not be opened were replaced by ones that could, or removed together with their claim. Sections: A cameras, B detectors on datasets, C detectors on ESP32 chips, D datasets, E LoRa regulations (Pakistan), F audit of the sources in doc 01.

## Decisions this doc feeds

| Question | Answer from the evidence | Section |
|---|---|---|
| Which camera resolution for detection? | **VGA (640 px)** at 20–30 m: 3.3–4.9 cm/px, 12.5–25 fps on ESP32-S3. QVGA is too coarse for people from the air. | A |
| Use high resolution at all? | Yes, for the **ROI crop only** (UXGA/5 MP gives 1–2.6 cm/px); detect on a downscaled copy. | A |
| Which detector on device? | A **single-class ESPDet-Pico-style person detector** (Espressif esp-detection), 224–416 px input: ~115–450 ms on S3, ~46–200 ms on P4. Full YOLO11n is ~1–4 s per frame on these chips: not live. | C |
| Which detector for the simulation / receiver? | YOLOv8n/YOLO11n fine-tuned on SARD (87 mAP50 published for v8n) — expect a big drop on HERIDAL-like scenes (63–70 mAP50 for v8n). | B |
| Which chip? | **ESP32-P4 is ~2.5× faster** than S3 for the same model; S3 is fine if we accept ~8 tiles/s at 224 px. S3 has the larger choice of cheap camera + LoRa boards (doc 01 section 8). Hardware decision for the team. | C |
| Which LoRa band? | **920–925 MHz** (AS923-1): licence-exempt in Pakistan at ≤ 200 mW ERP, or 1 W EIRP under the academic test exemption; no legal duty cycle. 865–868 MHz is limited to < 20 mW. | E |
| Flood-specific data? | Add **AFO** (floating objects, non-commercial licence) and **SeaDronesSee** (people in open water). | D |

## A. Cameras (OV2640, OV5640) on ESP32-S3

| Sensor | Native res | Max fps (datasheet) | Stock-module FOV | Measured fps on ESP32-S3 (esp32-camera, JPEG) | Sources |
|---|---|---|---|---|---|
| **OV2640** — 1/4", 2.2 µm, on-chip JPEG engine | 1600×1200 (UXGA) | UXGA 15, SVGA 30, CIF 60 | ESP32-S3-EYE: 66.5° (Espressif does not say diagonal; assumed). 65° (f 4.8 mm) reported on Seeed forum for XIAO lens. 120° wide lens sold separately. | XCLK 20 MHz, quality 85, fb_count 1 / 2: **QVGA 25 / 50, VGA 12.5 / 25, SVGA 12.5 / 25, UXGA 6.3 / 12.5** (one hobbyist benchmark) | [OV2640 datasheet](https://www.uctronics.com/download/cam_module/OV2640DS.pdf), [ESP32-S3-EYE guide](https://github.com/espressif/esp-who/blob/master/docs/en/get-started/ESP32-S3-EYE_Getting_Started_Guide.md), [Seeed forum](https://forum.seeedstudio.com/t/what-is-the-specification-of-ov2640-lens-xiao-esp32s3-sense/280341), [wide lens](https://www.tindie.com/products/mmm999/ov2640-21mm-66120-wide-angle-lens-camera-module/), [micropython-camera-API benchmark](https://github.com/cnadler86/micropython-camera-API) |
| **OV5640** — 1/4", 1.4 µm BSI, autofocus option | 2592×1944 (5 MP) | 5 MP 15, 1080p 30, 720p 60, VGA 90, QVGA 120 | Waveshare ESP32-S3-CAM module: **D 68°, H 55°, V 42°**, f 4.1 mm | Espressif: 1600×1200 at 25 fps on S3 (conditions not stated). s60sc recorder: FHD 6, QXGA 5, 5 MP 4 fps. VGA/QVGA on S3: no published figure found (**open question:** measure) | [OV5640 datasheet](https://cdn.sparkfun.com/datasheets/Sensors/LightImaging/OV5640_datasheet.pdf), [Waveshare docs](https://docs.waveshare.com/ESP32-S3-CAM-OVxxxx), [Espressif camera solutions](https://docs.espressif.com/projects/esp-techpedia/en/latest/esp-friends/solution-introduction/camera/dvp-mipi-csi-camera-solution.html), [ESP32-CAM_MJPEG2SD](https://github.com/s60sc/ESP32-CAM_MJPEG2SD) |
| AI-Thinker ESP32-CAM (OV2640, original ESP32) — for comparison | — | — | ~65° (M5Stack page for a similar board) | Recording to SD: QVGA 40, VGA 20, SVGA 20, UXGA 5 fps | [ESP32-CAM_MJPEG2SD](https://github.com/s60sc/ESP32-CAM_MJPEG2SD), [M5Stack ESP32-CAM](https://docs.m5stack.com/en/unit/ESP32-CAM) |

Driver notes ([esp32-camera README](https://github.com/espressif/esp32-camera)): default XCLK 20 MHz; with ≥ 2 frame buffers the driver captures continuously ("only with JPEG"), which roughly doubles fps; "except when using CIF or lower resolution with JPEG, the driver requires PSRAM".

**Board warning:** Seeed's XIAO ESP32S3 Sense **no longer ships with the OV2640** — it moved to OV3660, then OV5640, and units "may ship with either" ([Seeed wiki](https://wiki.seeedstudio.com/xiao_esp32s3_camera_usage/), [getting started](https://wiki.seeedstudio.com/xiao_esp32s3_getting_started/)). Read the sensor ID at runtime.

### Ground sampling distance (horizontal FOV ≈ 55°)

HFOV 55° is the OV5640 module's stated value; for OV2640, 66.5° diagonal on 4:3 gives ≈ 55° (±5°, measure it). GSD = 2·h·tan(27.5°) / width_px. Footprint width: 20.8 m at 20 m, 31.2 m at 30 m, 41.6 m at 40 m.

| Resolution (width) | 20 m | 30 m | 40 m |
|---|---|---|---|
| QVGA (320) | 6.5 cm/px | 9.8 | 13.0 |
| VGA (640) | 3.3 | 4.9 | 6.5 |
| UXGA (1600) | 1.3 | 2.0 | 2.6 |
| 5 MP (2592, OV5640) | 0.8 | 1.2 | 1.6 |

**This corrects doc 01 section 2**, which assumed 66° *horizontal* and gave 0.12 m/px at QVGA/30 m; the corrected value is 0.098 m/px, and the footprint along track at 30 m is ≈ 23 m (4:3), so a stationary person stays in view ≈ 2.3 s at 10 m/s.

Implications:
- Person in water (head + shoulders ≈ 0.4–0.5 m) is 3–7 px at QVGA: too small. VGA gives 7–15 px; UXGA/5 MP 20–50 px.
- Plan: **detect on VGA (or tiles of a higher-res frame), crop the ROI from the full-resolution frame.**
- A 120° lens triples the swath but makes GSD ≈ 3.3× worse and adds fisheye distortion: not for detection.
- Downscaled modes may crop rather than subsample on some sensor settings (OV5640 1080p is a crop): whether esp32-camera keeps the full FOV at VGA is not documented — **open question:** measure with a ruler target.

## B. Published detector accuracy on aerial SAR datasets

| Dataset (version, input) | Model | P | R | mAP50 | mAP50:95 | Source |
|---|---|---|---|---|---|---|
| SARD original (1,981 imgs, 640×360, imgsz 640) | **YOLOv8n fine-tuned** | 93 | 78 | **86.8** | 54.9 | [Sambolek & Ivasic-Kos, ICPRAM 2024, Table 2](https://www.scitepress.org/Papers/2024/124116/124116.pdf) |
| same | YOLOv8s | 94 | 81 | 90.3 | 60.6 | same |
| same | YOLOv8x | 95 | 83 | 91.3 | 63.8 (text says 68.8) | same |
| same | YOLOv8n, COCO weights only (no fine-tune) | 61 | 26 | 35.9 | 16.5 | same |
| SARD Roboflow (5,755 imgs, 640×640) | YOLO11m @1024 | 95.5 | 89.1 | 92.8 | 60.1 | [AegisBench, Table 8](https://arxiv.org/html/2611.00077v1) |
| same | RT-DETR-l | 97.2 | 88.8 | 92.9 | 63.3 | same |
| same | Faster R-CNN R50-FPN v2 | 96.7 | 87.9 | 89.6 | 61.5 | same |
| HERIDAL test (101 imgs, 1,024 px tiles, 256 overlap) | YOLO11m | 85.5 | 76.9 | 80.3 | 51.0 | same |
| same | RT-DETR-l | 88.1 | 79.2 | 83.5 | 55.6 | same |
| HERIDAL test | AIR (RetinaNet, tiled) | 94.9 | 92.9 | AP 91.7 | – | [Sambolek/Marušić et al., arXiv 2111.09406, Table 3](https://arxiv.org/html/2111.09406v1) |
| HERIDAL, 640 px | YOLOv5s, VisDrone→HERIDAL pretrain | 79.9 | 67.0 | 73.8 | 34.3 | [MDPI Drones 9(8):514](https://www.mdpi.com/2504-446X/9/8/514) |
| same | YOLOv5s-PBFPN-Deconv (best) | 84.2 | 74.3 | **80.2** | 38.8 | same |
| HERIDAL test (trained on SARD + mixed) | **YOLOv8n @640** | 81.4 | 54.4 | **62.9** | 28.8 | [CEUR-WS Vol-4224 Paper 2](https://ceur-ws.org/Vol-4224/Paper2.pdf) |
| same, 4000×3000 source | YOLOv8n @768 | 78.3 | 62.8 | 70.5 | – | same |

Notes:
- **No published YOLO11n result on SARD or HERIDAL was found.** AegisBench only reports yolo11m and rtdetr-l. We will produce our own nano numbers in the simulation.
- Fine-tuning matters enormously: YOLOv8n goes from 35.9 to 86.8 mAP50 on SARD.
- AegisBench shows recall collapsing in low light — recall is the metric that matters for rescue.
- The "mAP@50 0.802 on a Jetson Nano" in doc 01 is the YOLOv5s-PBFPN-Deconv model (≈ 450 ms/frame, ≈ 2 fps on Nano without TensorRT), not a YOLOv8/11 model.

## C. Detector speed on ESP32-S3 and ESP32-P4 (int8)

| Model | Input | ESP32-S3 | ESP32-P4 | Source |
|---|---|---|---|---|
| ESP-DL `pedestrian_detect` (pico_s8_v1) | 224×224 | 10.6 + **113.3** + 1.1 ms | 3.6 + **45.9** + 0.4 ms | [esp-dl pedestrian_detect](https://github.com/espressif/esp-dl/tree/master/models/pedestrian_detect) |
| ESPDet-Pico (0.36 M params, 1 class) | 224×224 | 126.2 ms | 51.4 ms | [esp-detection](https://github.com/espressif/esp-detection) |
| same | 160×288 | 115.5 ms | 45.9 ms | same |
| same | 416×416 | 449.5 ms | 201.7 ms | same |
| espdet_pico face | 224 / 416 | 129.4 / 422.1 ms | 47.2 / 176.9 ms | [esp-dl human_face_detect](https://github.com/espressif/esp-dl/tree/master/models/human_face_detect) |
| YOLO11n COCO (80 classes) | 320 | 961.5 ms | 312.5 ms | [esp-dl coco_detect](https://github.com/espressif/esp-dl/tree/master/models/coco_detect) |
| same | 640 | 3,906 ms | 1,366 ms | same |
| YOLO11n, Espressif workshop | 320 / 640 | ≈ 7.7 s / ≈ 26 s | "0.55–2.5 s" (text) | [workshop assignment 6](https://developer.espressif.com/workshops/edge-ai-with-esp32-s3/assignment-6/) |
| TFLite Micro person detection (Visual Wake Words classifier, no boxes) | input size not stated on the page | **54 ms** with ESP-NN (2,300 ms without) | 73 ms | [esp-tflite-micro](https://github.com/espressif/esp-tflite-micro) |
| Edge Impulse FOMO | 96×96 | no published ESP32-S3 figure found (**open question:** measure) | — | [FOMO docs](https://docs.edgeimpulse.com/docs/edge-impulse-studio/learning-blocks/object-detection/fomo-object-detection-for-constrained-devices) (Cortex-M7 ~30 fps) |

The two YOLO11n S3 figures differ (≈ 1 s vs ≈ 7.7 s at 320) — the coco_detect table is newer ESP-DL; treat the workshop figure as an older/unoptimized build.

**Recommendation:** train a single-class "person" model with Espressif's esp-detection pipeline (Ultralytics-based, AGPL-3.0) at 224–288 px, run it on VGA tiles. On S3 that is ≈ 120 ms per tile (≈ 8 tiles/s); on P4 ≈ 46 ms. A 54 ms tile classifier (VWW-style) can act as a cheap first pass that triggers the detector.

## D. Datasets

| Dataset | Size | Resolution | Licence / access | Source |
|---|---|---|---|---|
| SARD | 1,981 images, 6,532 persons, pose classes | Frames from drone video; the ICPRAM 2024 paper used them at 640×360 (native resolution not stated on the pages opened) | CC BY 4.0; IEEE DataPort login needed; DOI 10.21227/ahxm-k331 | [IEEE DataPort](https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard) |
| SARD (Roboflow mirror) | 5,755 images (augmented re-export) | 640×640 | per mirror (not checked) | [AegisBench](https://arxiv.org/html/2611.00077v1) |
| HERIDAL | 1,647 images (1,546 train / 101 test), 3,229 persons ≈ 60×60 px, flown 40–65 m | 4000×3000 | Zenodo VOC re-export CC BY 3.0 (8.3 GB); use this copy (the original site states no licence on pages opened) | [arXiv 2111.09406](https://arxiv.org/html/2111.09406v1), [Zenodo](https://zenodo.org/records/5662351) |
| AFO — Aerial Floating Objects (water rescue) | 3,647 images, 39,991 objects | 1280×720 – 3840×2160 | CC BY-NC-SA 3.0 (non-commercial) | [Hugging Face card](https://huggingface.co/datasets/Voxel51/AFO-Aerial_Floating_Objects/blob/main/README.md) |
| SeaDronesSee (people in open water) | > 54,000 frames, 400,000 instances, 5–260 m altitude | — | Dataset **CC0 1.0** (code MIT), per the project README | [arXiv 2105.01922](https://arxiv.org/abs/2105.01922v2), [GitHub README](https://github.com/Ben93kie/SeaDronesSee) |

## E. LoRa regulations — Pakistan

Region assumed from the team's location (Pakistan). Primary source: [PTA Regulatory Framework for SRD and Terrestrial IoT Services v1.4, 18 Dec 2025](https://www.pta.gov.pk/assets/media/2025-12-18-Revised-IoT-and-SRD-Framework-18-Dec-2025.pdf).

**Answer:** use **920–925 MHz** (LoRaWAN AS923-1). Pakistan sets **power limits only — no duty-cycle, listen-before-talk or dwell-time rule**. We will still self-limit to a 10% duty cycle (EU-style good practice) and model 1% as the conservative case.

| Band | Status in Pakistan | Max power | Duty cycle / LBT / dwell | Source |
|---|---|---|---|---|
| 433.05–434.79 MHz | Licence-exempt SRD (Annex A #22: telemetry, telecommand, IoT); also LPWAN band (Annex C) | SRD < 100 mW ERP; LPWAN 1 W EIRP (subject to FAB approval) | None stated | PTA v1.4 |
| 865–868 MHz | Licence-exempt SRD (#23, non-specific); must stop if it interferes with cellular | **< 20 mW ERP** (too weak for a drone link) | None stated | PTA v1.4 |
| **920–925 MHz** | Licence-exempt SRD (#24, telemetry/IoT); also LPWAN band; must stop if it interferes with cellular | SRD **≤ 200 mW ERP** (≈ 23 dBm ERP); LPWAN **1 W EIRP** (FAB approval) | None stated | PTA v1.4 |
| 868–870 MHz (EU868 upper) | **Not listed — treat as not allowed** | — | — | PTA v1.4 |
| 902–920, 925–928 MHz (rest of US915) | **Not listed** | — | — | PTA v1.4 |

- LoRaWAN plans for Pakistan per [LoRa Alliance RP002-1.0.3](https://lora-alliance.org/wp-content/uploads/2021/05/RP002-1.0.3-FINAL-1.pdf): EU433, IN865-867, AS923-1 (changed from EU868 to IN865). RP002 states it is not an authoritative regulatory source. [TTN's country table](https://www.thethingsnetwork.org/docs/lorawan/frequencies-by-country/) has an empty Pakistan row.
- **Catch — range definition:** PTA defines SRDs as working over "short distance i.e. indoor or the range of a maximum of 100m for outdoor connectivity". A km-range drone link arguably falls outside that. The cleaner route is the **academic test-and-trial exemption (§2.3)**: no LPWAN licence for academia in Annex C bands, ≤ 10 devices per model, non-commercial, non-interference, CoC/NOC valid 6 months, academic licence fee waived.
- **Type approval:** every Annex A device needs PTA type approval; a radio module installed in a finished device needs its own approval; imports need a Certificate of Compliance to clear customs ([PTA type-approval FAQ](https://www.pta.gov.pk/assets/media/2025-07-23-TA-FAQs.pdf)). Buy modules that are already PTA-approved where possible.
- **Airborne use:** the PTA framework says nothing about drones; "terrestrial" there means not space-based. No airborne-SRD rule exists in that framework; **open question for PTA:** any separate rule for airborne SRDs. The drone itself falls under the Civil Unmanned Aircraft Rules 2024 (CAA registration, remote-pilot licence for Category II+), reported as a draft awaiting Cabinet approval ([Dawn](https://www.dawn.com/news/1841590/will-new-drone-registration-rules-fly-or-not)); the official rule text was not found online — **open question for CAA:** whether the rules are in force and what our test flights need.
- **Airtime budget per node** (self-imposed): 1% = 36 s/h ≈ 90 max-size SF7 packets or ≈ 780 one-person DETECT packets; 10% = 360 s/h. A 255-byte SF7 packet (399.6 ms) is allowed.

**Comparison regimes** (for the simulation's "strict" scenario):
- **EU868** ([CEPT ERC Rec 70-03, March 2024](https://docdb.cept.org/download/4435), harmonised standard ETSI EN 300 220): 863–865 MHz 25 mW, 0.1% or LBT+AFA; 865–868 MHz 25 mW, 1% or LBT; 868.0–868.6 MHz 25 mW, 1%; 868.7–869.2 MHz 25 mW, 0.1%; 869.4–869.65 MHz 500 mW, 10%; 869.7–870 MHz 25 mW, 1%; 433.05–434.79 MHz 10 mW, < 10%. The same conditions apply to SRDs on aircraft, but users should check with the aviation regulator.
- **US915** ([47 CFR §15.247](https://www.law.cornell.edu/cfr/text/47/15.247)): hopping channels < 250 kHz wide: ≤ 0.4 s per 20 s, ≥ 50 channels, 1 W; ≥ 250 kHz: 0.4 s per 10 s, ≥ 25 channels. Non-hopping digital modulation needs ≥ 500 kHz 6-dB bandwidth.

**To confirm with PTA in writing:** whether a km-range drone link must use the §2.3 LPWAN route; which body (CAA, Ministry of Defence) must clear the test flights.

Also opened: [PTA SRD framework announcement](https://pta.gov.pk/category/pta-issues-regulatory-framework-for-srd-and-iot-services-127226206-2023-06-01), [2021 PTA draft](https://www.samenacouncil.org/initiatives/open_consultations/PTA-draft_srd_framework_09072021.pdf), [TÜV summary of v1.4](https://www.tuv.com/regulations-and-standards/en/pakistan-telecommunication-authority-pta-regulatory-framework-for-short-range-devices-srd-and-terrestrial-internet-of-things-iot-services-version-1-4.html), [TTN duty-cycle page](https://www.thethingsnetwork.org/docs/lorawan/duty-cycle/).

## F. Audit of doc 01 sources

36 URLs checked; 34 opened directly or via an alternate copy. Corrections have been applied to doc 01 (its "Corrections applied" note lists them).

| # | Source | Opened | Claim in doc 01 | Result |
|---|---|---|---|---|
| 1 | [RadioLib](https://github.com/jgromes/RadioLib) | Yes | SX126x/SX127x on ESP32 | Verified (SX1261/62/68, SX1272–79; ESP32 listed) |
| 2 | [RadioLib ESP-IDF component](https://components.espressif.com/components/jgromes/radiolib) | Yes | v8 removes old methods | Verified via [releases](https://github.com/jgromes/RadioLib/releases): 8.0.0 removes old `begin()` overloads, floats from the API; `setPacketSentAction` → `setIrqAction` |
| 3 | [esp32-camera](https://components.espressif.com/components/espressif/esp32-camera) | Yes | JPEG fastest; PSRAM above CIF | Verified; precisely: PSRAM needed except JPEG at CIF or lower |
| 4 | [StuartCAM post](https://stuartsprojects.github.io/2021/11/21/StuartCAM-ESP32CAM-Picture-Transfers-with-LoRa.html) | Yes | ESP32CAM short of GPIOs | Verified ("critically short of spare IO pins"); modules used are SX1278 and SX1280 |
| 5–6 | [Large data transfers 1](https://stuartsprojects.github.io/2021/02/26/Large-Data-Transfers-with-LoRa-Part1.html), [2](https://stuartsprojects.github.io/2021/03/03/Large-Data-Transfers-with-LoRa-Part2.html) | Yes | Background | Verified |
| 7 | [SX12XX-LoRa](https://github.com/StuartsProjects/SX12XX-LoRa) | Yes | Library | Verified; a 2024 update removed some ESP32 examples |
| 8 | [Zoio](https://www.github.com/zenitheesc/Zoio) | Yes | FSK 38.4 kbps, 400×296 in ≈ 2 s | Verified |
| 9 | [fsphil/ssdv](https://github.com/fsphil/ssdv) | Archived | 256-B packets | Verified at new home [codeberg.org/fsphil/ssdv](https://codeberg.org/fsphil/ssdv) (Reed-Solomon by KA9Q) |
| 10 | [bristol-seds/ssdv](https://github.com/bristol-seds/ssdv) | Yes | "224-B payload" | **Corrected:** 256 B = 224 B + 32 B RS FEC; the 224 B hold a 15-B header, **205 B image data**, 4-B CRC; no-FEC mode 237 B payload; adds CBEC erasure code |
| 11 | [pedestrian_detect](https://components.espressif.com/components/espressif/pedestrian_detect) | Yes | ≈ 113 + 12 ms on S3 | Verified (also P4: 3.6/45.9/0.4 ms) |
| 12 | [Edge-AI workshop](https://developer.espressif.com/workshops/edge-ai-with-esp32-s3/assignment-6/) | Yes | YOLO11n 6–26 s on S3 | Verified (≈ 7.7 s at 320, ≈ 26 s at 640; P4 0.55–2.5 s) |
| 13 | [XIAO S3 + Wio-SX1262 kit](https://wiki.seeedstudio.com/wio_sx1262_with_xiao_esp32s3_kit/) | Yes | S3R8, SX1262, 862–930 MHz | Verified; no camera (Sense) mention |
| 14 | AN1200.13 (Mouser copy blocked; Semtech URL 404) | **Replaced** | Time-on-air formula | Now cited from the [SX1276 datasheet §4.1.1.7](https://cdn.sparkfun.com/assets/7/7/3/2/2/SX1276_Datasheet.pdf) (opened): same formula; all airtime cells recomputed and match (SF12 uses LowDataRateOptimize) |
| 15 | [lora-air-time](https://github.com/ifTNT/lora-air-time) | Yes | Calculator | Verified |
| 16 | [LoRa multimedia survey](https://pmc.ncbi.nlm.nih.gov/articles/PMC12694538/) | Yes | 2025 survey | Verified (*Sensors*, Nov 2025) |
| 17 | [iCrop](https://par.nsf.gov/servlets/purl/10544307) | Yes | Sends informative segments | Verified (ICCCN 2024) |
| 18 | [IIS 2024](https://www.iacis.org/iis/2024/1_iis_2024_199-207.pdf) | Yes | Resize + retransmission | Verified (Kim et al., IIS 25(1)) |
| 19 | Correia et al., NTIC 2022 (comum.rcaap.pt, bot wall) | **Removed** | "JPEG vs WebP comparison" | Could not be opened; no claim in the pack depends on it any more (WebP numbers now come from our own benchmark, doc 03) |
| 20 | [PCSI](https://ar5iv.labs.arxiv.org/html/2009.11455) | Yes | SSDV too complex for small MCUs | Verified |
| 21 | [SARD](https://ieee-dataport.org/documents/search-and-rescue-image-dataset-person-detection-sard) | Yes | 1,981 frames | Verified |
| 22 | [arXiv 2111.09406](https://arxiv.org/html/2111.09406v1) | Yes | HERIDAL 40–65 m, ≈ 60 px | Verified (mostly 4000×3000, ≈ 2 cm/px) |
| 23 | [AegisBench](https://arxiv.org/html/2611.00077v1) | Yes | YOLOv11, RT-DETR; Roboflow 5,755 | Verified (also Faster R-CNN) |
| 24 | [unibo PDF](https://cris.unibo.it/bitstream/11585/1022671/1/drones-09-00514-2.pdf) | No (403) | mAP50 0.802 on Jetson Nano | **Corrected:** model is YOLOv5s-PBFPN-Deconv (≈ 450 ms/frame); use [MDPI Drones 9(8):514](https://www.mdpi.com/2504-446X/9/8/514) |
| 25 | [PMC12788067](https://pmc.ncbi.nlm.nih.gov/articles/PMC12788067/) | Yes | Improved YOLO11n | Verified (VisDrone 39.3 vs 32.6 mAP50) |
| 26 | [arXiv 2504.09900](https://arxiv.org/pdf/2504.09900) | Yes | Small-object YOLO comparison | Verified |
| 27 | [ByteTrack](https://www.arxiv.org/pdf/2110.06864) | Yes | Kalman + IoU + low-score boxes | Verified (Hungarian; second association IoU only) |
| 28–29 | [WebP study](https://developers.google.com/speed/webp/docs/webp_study), [FAQ](https://developers.google.com/speed/webp/faq) | Yes | 25–34% smaller | Verified (vendor figures) |
| 30 | [Chroma subsampling](https://en.wikipedia.org/wiki/Chroma_subsampling) | Yes | "colour at ≈ 1/3 the detail" | **Not on page** (only "lower acuity"); number dropped from doc 01 |
| 31 | Intel IPP (403) | **Replaced** | 4:2:0 layout | Now cited from [Linux kernel V4L2 planar YUV formats](https://docs.kernel.org/userspace-api/media/v4l/pixfmt-yuv-planar.html) (opened): "The chroma plane is subsampled by 2 in each direction" |
| 32 | [Levin et al. PDF](https://homepages.inf.ed.ac.uk/ksubr/Files/Papers/p689-levin.pdf) + [CrossRef record](https://api.crossref.org/works/10.1145/1015706.1015780) | Yes | Colorization by optimization | **Verified:** ACM TOG 23(3):689–694; "neighboring pixels in space-time that have similar intensities should have similar colors"; works in YUV; user colour scribbles |
| 33 | [Colorization survey](https://arxiv.org/pdf/2204.13322) | Yes | Survey | Verified |
| 34 | [Maxshift / GBbBShift](https://ece.uwaterloo.ca/~z70wang/publications/icip02a.pdf) | Yes | JPEG 2000 ROI | Verified (Wang, Banerjee, Evans, Bovik, ICIP 2002) |
| 35–36 | [Real-ESRGAN paper](https://arxiv.org/abs/2107.10833v2), [code](https://github.com/xinntao/real-esrgan) | Yes | Real-ESRGAN | Verified |
| + | [facebook/detr-resnet-50](https://huggingface.co/facebook/detr-resnet-50) | Yes | ≈ 41 M params | Verified: 41,631,008 |

Time on air (SX1276 datasheet §4.1.1.7): `T_sym = 2^SF/BW`; `T_preamble = (n_preamble + 4.25)·T_sym`; `n_payload = 8 + max(ceil((8PL − 4SF + 28 + 16CRC − 20IH) / (4(SF − 2DE)))·(CR + 4), 0)`; `T_packet = T_preamble + n_payload·T_sym`. DE = 1 (LowDataRateOptimize) is required when T_sym > 16 ms, i.e. SF11–12 at 125 kHz. Implemented in `sim/lora_phy.py` and unit-tested against 399.6 ms (SF7, 255 B) and 9019 ms (SF12, 255 B).

## Assumptions log

| # | Assumption | Why | Revisit when |
|---|---|---|---|
| V1 | Our region is **Pakistan** | The team works there (PC region setting); drives section E | Testing happens elsewhere |
| V2 | OV2640's 66.5° FOV is diagonal, giving ≈ 55° horizontal (±5°) | Espressif does not label it; 4:3 geometry; matches the OV5640 module's stated H 55° | Measured with a ruler target on the real camera |
| V3 | Downscaled camera modes keep the full field of view | Not documented for esp32-camera | Same ruler measurement at VGA |
| V4 | The single hobbyist fps benchmark (micropython-camera-API) represents ESP32-S3 + OV2640 capture speed | Only published per-resolution numbers found | Measured on our board (phase 1) |
| V5 | Published accuracy on SARD/HERIDAL transfers to flood scenes only roughly; we expect lower recall on water | No flood-specific benchmark for nano models was found | Fine-tuning with AFO / SeaDronesSee (detector/) |
| V6 | Espressif's latency tables are representative for our firmware build | Vendor-measured; same ESP-DL versions we would use | Measured on the board in phase 3 |
| V7 | Point-to-point LoRa (not LoRaWAN) is treated as an SRD/LPWAN use under PTA v1.4 | The framework covers both; no separate rule for private links found | PTA answers the open questions in section E |

