# 07 — First simulation results: does "pixels once, metadata often" work?

As of 2026-12-03. Code: `sim/run_sim.py` (uses `sim/tracker.py`, `sim/policy.py`, `sim/channel.py`, `sim/lora_phy.py`). Raw table: `sim/results/sim_summary.md`. This is the **fast mode** from doc 05: a statistical detector model, not real images. Its job is to compare the sending policies before any hardware exists.

## Answer

**Our policy finds every person the camera saw, at every range tested (1–15 km). It delivers an image of each person, with zero false reports, using about 1.1–1.6 kB of pixels per person.**

- **Full frames (BL1)** need 1,966 s of airtime for a 182 s mission. Reports arrive ~13 minutes late at short range and never arrive at 10 km and beyond.
- **An image on every detection (BL2)** is what the professor warned about. It sends **5–6× more pixel data** than ours for the same people, and 3–9 false reports. At 15 km almost none of its images arrive (6%).
- **Naive send-once (BL3, no tracking, no ACK)** is cheapest at short range. At 10–15 km it **misses 12–54% of people** and most images, because nothing is resent.
- **Adapting the spreading factor from the ACK SNR** matters only at long range. At 15 km it lifts recall from 0.87 to 1.00 and image recall from 0.62 to 1.00 (OURS vs OURS_SF7).

This settles the "send once vs resend" question from our planning discussion. Send the pixels once, confirmed by ACK. Keep sending tiny updates. Resend only what the ACK says is missing. That beats both extremes.

## Results (median of 10 seeds per cell)

Recall = share of people who entered the camera view that the ground station heard about.

| Range (mean SNR) | Method | Recall (any) | Recall (with image) | Time to first report (s) | Location error (m) | Airtime (s) | Pixel kB | kB per person found | False reports |
|---|---|---|---|---|---|---|---|---|---|
| 1 km (+21 dB) | BL1 full frame / 2 s | 0.75 | 0.75 | 813 | 0.0 | 1966 | 1230 | 205 | 2 |
| | BL2 ROI every detection | 1.00 | 1.00 | 1.2 | 1.5 | 83 | 45.8 | 6.21 | 9 |
| | BL3 ROI once, no ACK | 1.00 | 1.00 | 0.9 | 1.3 | 12 | 6.8 | 0.91 | 4 |
| | **OURS** | **1.00** | **1.00** | **0.2** | **1.0** | 16 | 8.1 | 1.07 | **0** |
| 5 km (+4 dB) | BL1 | 0.67 | 0.67 | 774 | 0.0 | 1966 | 1230 | 246 | 2 |
| | BL2 | 1.00 | 1.00 | 1.2 | 1.5 | 83 | 45.8 | 6.21 | 9 |
| | BL3 | 1.00 | 1.00 | 0.9 | 1.3 | 12 | 6.8 | 0.91 | 4 |
| | **OURS** | **1.00** | **1.00** | **0.2** | **1.0** | 16 | 8.1 | 1.07 | **0** |
| 10 km (−4 dB) | BL1 | 0.00 | 0.00 | — | — | 1966 | 1230 | — | 0 |
| | BL2 | 1.00 | 1.00 | 1.6 | 1.4 | 83 | 45.8 | 6.21 | 7 |
| | BL3 | 0.88 | 0.46 | 0.9 | 1.2 | 12 | 6.8 | 1.04 | 4 |
| | OURS_SF7 (ablation) | 1.00 | 1.00 | 0.3 | 1.0 | 19 | 10.1 | 1.34 | 0 |
| | **OURS** | **1.00** | **1.00** | **0.3** | **1.0** | 24 | 9.1 | 1.22 | **0** |
| 15 km (−8 dB) | BL1 | 0.00 | 0.00 | — | — | 1966 | 1230 | — | 0 |
| | BL2 | 1.00 | 0.06 | 3.2 | 1.4 | 83 | 45.8 | 6.21 | 3 |
| | BL3 | 0.46 | 0.00 | 1.0 | 1.2 | 12 | 6.8 | 1.99 | 2 |
| | OURS_SF7 (ablation) | 0.87 | 0.62 | 1.4 | 0.9 | 35 | 19.5 | 2.51 | 0 |
| | **OURS** | **1.00** | **1.00** | **0.7** | **1.0** | 63 | 11.8 | 1.61 | **0** |

Notes on reading the table:
- BL1's "location error 0.0" is an artifact: a delivered full frame is credited with the person's true position.
- OURS spends more airtime at 15 km (63 s) because it switches to slower spreading factors to get through. That is the intended trade: slower but delivered. 63 s over a 182 s mission is a 35% duty cycle. That's legal in Pakistan (no duty-cycle rule) but above our self-imposed 10%. Next step: make the policy respect a duty-cycle budget by dropping to metadata-only when the budget runs out.
- Zero false reports for OURS comes from the confidence gate (3 of 5 frames ≥ 0.4, or one frame ≥ 0.6). Single low-confidence false detections never get confirmed.

## Scenario and assumptions

| # | Assumption | Value | Source / why |
|---|---|---|---|
| R1 | Area, people | 200×200 m, 8 people, 30% drifting (σ 0.4 m/s) | Flood: stranded and drifting people |
| R2 | Flight | 30 m altitude, 10 m/s, 6 fps, lawnmower with 25 m strip spacing, 3 s turns | docs/02 A footprint 31×23 m |
| R3 | Detector model | P(detect) 0.8 per visible person per frame; confidence N(0.62, 0.15); 0.03 false positives per frame with confidence N(0.42, 0.08) | Roughly fine-tuned nano-YOLO recall on SARD/HERIDAL (docs/02 B) |
| R4 | Position error | 0.5 m per detection + 1 m per frame (GPS/attitude) | Typical consumer GPS + small attitude errors |
| R5 | ROI | 520 B (person ≈ 48 px, codec B3) | docs/03 |
| R6 | Full frame | 15 KB QVGA JPEG every 2 s | docs/01 |
| R7 | Link | 923 MHz, 17 dBm, +4 dB antennas, −10 dB misc. loss, path-loss exponent 2.5, 4 dB shadowing, logistic packet success around each SF's floor | docs/05 section 5; to be replaced by measured RSSI/SNR |
| R8 | Channel | One shared half-duplex channel; ACKs use airtime too; packets queue behind each other | Point-to-point LoRa |
| R9 | ARQ | OURS: one selective-repeat round for missing tiles, then ACK | protocol/SPEC.md |

## Limitations and next steps

1. **No real images yet.** Next: the drone-pass model over HERIDAL/SARD images with the real YOLO detector (docs/05 section 3).
2. **The link model is unvalidated.** Replace R7 with RSSI/SNR measured from the two-node hardware test (phase 1).
3. **No duty-cycle budget enforcement** in the policy yet (see the 15 km note above).
4. **Single run per seed:** add 95% confidence intervals and the full experiment grid from docs/05 section 9 (altitude, speed, density, thresholds).
