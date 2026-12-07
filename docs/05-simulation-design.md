# 05 — Python simulation design

As of 2026-12-03. Companion to `01-research-brief.md`. Code lives in `sim/`.

**What the simulation must answer:** for the same drone pass over people, how many people does the ground station learn about, how fast, how accurately located, and at what airtime cost — for our method against simpler baselines, across speed, altitude, range and channel quality.

## 1. Architecture

```
            SENDER (drone, simulated ESP32-S3)                         CHANNEL                    RECEIVER (ground PC)
 large aerial image ─► drone-pass model ─► frames ─► detector ─► tracker ─► policy ─► codec ─► packetizer ─► LoRa link model ─► reassembly ─► rebuild ROI ─► map + forecast
                         (pose, time)                 (boxes,conf) (tracks)  (tier,SF,q)          ▲    (PER(SNR,SF), duty cycle)   │                     ▲
                                                                                                  └──────── ACK: tile bitmap + RSSI/SNR ◄──────────┘   re-detect on ROI
```

| Module (`sim/`) | Job | Status |
|---|---|---|
| `lora_phy.py` | Time on air, fragmentation | done, tested |
| `codecs_roi.py` | Codecs A, B1, B2, B3, C, D | done, tested |
| `bench_compression.py` | Codec benchmark (doc 03) | done |
| `drone_pass.py` | Virtual camera over a large image; ground truth per frame | to build |
| `detector.py` | YOLO11n wrapper + a fast "confidence model" for big sweeps | to build |
| `tracker.py` | SORT-style Kalman + IoU, ego-motion compensated | to build |
| `policy.py` | Confidence gating, state machine, tier/quality/SF choice | to build |
| `packets.py` | Byte-exact packet format from brief section 7 | to build |
| `channel.py` | Path loss, SNR, packet error, duty cycle, ACKs | to build |
| `receiver.py` | Reassembly, ROI rebuild, track map, Kalman forecast | to build |
| `run_experiment.py` + `configs/*.yaml` | Sweeps, baselines, plots | to build |

## 2. Data

| Use | Dataset | Why |
|---|---|---|
| Train / fine-tune detector | SARD + HERIDAL (+ VisDrone pretrain) | Aerial SAR people; see doc 02 for exact sizes and licences |
| Drone pass, real imagery | HERIDAL full-size images (≈4000×3000) | Large enough to slide a smaller virtual camera across with overlap |
| Temporal sequences | SARD (frames extracted from drone video) | Real frame-to-frame overlap for tracker tests |
| Flood-specific check | Water/flood aerial set (doc 02 lists candidates) | Our scenario is flood rescue, not only wilderness |
| Controlled motion | Composite: paste person cut-outs onto large backgrounds | Exact ground truth position and velocity for the velocity/forecast metric |

## 3. Drone-pass model

- Inputs: altitude *h*, speed *v*, heading, horizontal FOV, sensor width in pixels *W*, frame rate *f*.
- Footprint width `F = 2·h·tan(HFOV/2)`; camera GSD `g_cam = F / W` m/px.
- Source image GSD `g_src` (from the dataset's flight altitude and camera) sets the window size in source pixels: `F / g_src`; the window is resized to the camera resolution, so small/low-res cameras are reproduced honestly (people shrink to few pixels).
- Each frame the window moves `v / f / g_src` source pixels along the heading, giving natural overlap (e.g. 10 m/s at 6 fps over a 23 m along-track footprint at 30 m altitude = 93% overlap between frames).
- Noise: ±2° roll/pitch jitter (window shift), motion blur ∝ v·exposure, JPEG at camera quality, brightness changes.
- Pose log per frame (time, GPS, altitude, heading) with GPS noise σ = 2 m — the same data a real flight controller gives the sender.
- People: static (stranded on roofs or debris) or moving (walk 0.5–1.5 m/s, swim/drift with current 0.2–1 m/s) in composite mode.

## 4. Sender

1. **Detector.** Real mode: YOLO11n (fine-tuned) on each frame, optionally tiled. Fast mode: a confidence model fitted to real detector outputs (P(detect) and confidence distribution as a function of person size in pixels, blur, occlusion) so thousands of runs finish in minutes.
2. **Tracker.** Kalman state in ground coordinates (east, north, ve, vn); predicted box = previous position shifted by the drone's own motion; IoU + distance gating, Hungarian assignment; low-confidence boxes kept for the second association pass (ByteTrack idea).
3. **Policy** (brief section 6): candidate → confirmed (single frame ≥ 0.6, or ≥ 3 of 5 frames ≥ 0.4) → send DETECT + best ROI → tracked updates every *k* frames → LOST. Resend pixels only on missing ACK, much better view, or re-acquisition after *T* s.
4. **Tier, quality and SF from channel.** Last ACK SNR → link margin → pick SF (lowest SF with margin ≥ 3 dB), then ROI size and codec quality to fit the airtime budget left this hour under the duty-cycle limit.
5. **Packetizer + queue.** Priority queue: new-person DETECT > ACK-missing tiles > ROI tiles > track updates. Several DETECT records batched per packet.

## 5. Channel model

- Path loss: log-distance `PL(d) = PL(d0) + 10·n·log10(d/d0) + X_σ`, with *n* = 2.0–2.3 for air-to-ground line of sight and shadowing σ = 3–6 dB; antenna height gain from altitude. (Values to be checked against measured RSSI from the hardware stage.)
- SNR = P_tx + G − PL − noise floor (−174 + 10·log10(BW) + NF, NF = 6 dB).
- Packet error rate: logistic around the SF's demodulation floor (SF7 −7.5 dB … SF12 −20 dB, Semtech datasheet), steepened with payload length.
- Half-duplex: sender cannot receive while transmitting; ACK window after each burst.
- Duty cycle and power from doc 02 section E: default **Pakistan 920–925 MHz, 200 mW ERP, self-imposed 10% duty cycle**; strict scenario **1%** (EU-like). The limiter blocks sending once the hourly budget is used.
- Optional: interference bursts (other LoRa users) as random packet loss.

## 6. Receiver

- Reassembles tiles by (track id, roi id, tile index); missing tiles shown grey and re-requested via ACK bitmap.
- Rebuilds ROI (codec decode, colour from low-res chroma), optional display-only super-resolution (marked as such).
- Re-runs a larger detector on the ROI to confirm (a second opinion that costs no airtime).
- Map of tracks; Kalman forecast `p(t) = p0 + v·t` with growing uncertainty ellipse.

## 7. Metrics

| Metric | Definition |
|---|---|
| Person recall at receiver | People with ≥ 1 DETECT delivered / people that entered the field of view |
| Time to first report | Seconds from first frame the person is visible to DETECT received |
| Localization error | Ground distance between reported and true position (m) |
| Velocity error | Reported vs true velocity (m/s), composite mode |
| Forecast error | Distance after 30 / 60 s between forecast and true position |
| Airtime per person | Total LoRa seconds spent / people reported |
| Duplicate pixel bytes | ROI bytes sent for a person whose ROI was already ACKed |
| ROI quality | SSIM / PSNR of rebuilt ROI vs camera crop |
| Task quality | Receiver detector confidence on rebuilt ROI ≥ 0.25 |
| False reports | DETECTs with no real person within 5 m |
| Energy proxy | TX seconds × TX current + inference time × active current |

## 8. Baselines and ablations

| ID | Method |
|---|---|
| BL1 | Full JPEG frame every *N* seconds (what a naive camera node does) |
| BL2 | ROI crop on every detection, every frame (no tracking — the "duplicate" case the professor warned about) |
| BL3 | ROI once on first detection ≥ 0.5, no ACK, no updates |
| BL4 | Metadata only, no pixels |
| **Ours** | Confidence gating + tracking + pixels once + updates + ACK + channel adaptation |
| Ablations | Ours without: ACK; gating; adaptive SF; chroma trick (B1 instead of B2); batching |

## 9. Experiment grid

| Factor | Values |
|---|---|
| Altitude | 20, 30, 40 m |
| Speed | 5, 10, 15 m/s |
| Camera | OV2640 at QVGA / VGA / UXGA-tiled; OV5640 at VGA / 5 MP-tiled (per doc 02 camera facts) |
| Range | 0.5, 1, 2, 5, 10 km |
| SF | fixed 7, 9, 12; adaptive |
| People per km² | 5, 20, 100 |
| Thresholds | confirm 0.5 / 0.6 / 0.7; update period *k* = 5, 10, 20 frames |

Each cell: 20 seeds; report mean ± 95% CI.

## 10. Milestones

1. `drone_pass.py` + `packets.py` + `channel.py` with unit tests (week 1).
2. Detector fine-tune on SARD + HERIDAL; fit the fast confidence model (week 2).
3. `tracker.py` + `policy.py` + `receiver.py`; one end-to-end run (week 3).
4. Baselines, sweeps, plots for the report (week 4).
5. Hardware stage: replace the channel model's guesses with measured RSSI/SNR and airtime from two ESP32-S3 + SX1262 nodes.

## 11. Assumptions log

| # | Assumption | Why | Change when |
|---|---|---|---|
| S1 | Altitude 30 m, speed 10 m/s | Typical small multirotor SAR survey | Professor/team gives flight plan |
| S2 | Detector runs on the sender at 5–8 fps | ESP-DL pedestrian model ≈ 125 ms/frame on S3 (doc 02) | Board decision |
| S3 | Drone pose (GPS, altitude, heading) is available to the sender | Needed for ground positions and velocity | Drone/flight controller chosen |
| S4 | Point-to-point LoRa, one ground station, no LoRaWAN | Simpler; full control of packet format and ACKs | Professor requires LoRaWAN |
| S5 | Path-loss exponent 2.0–2.3 for air-to-ground | Line of sight from altitude | Replace with measured values |
| S6 | People static or ≤ 1.5 m/s | Stranded people, walking, drifting | Scenario changes |
