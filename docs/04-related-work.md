# 04 — Related work: image, ROI and semantic transmission over LoRa

As of 2026-12-03. Ten papers plus one survey. "Opened" = full text or publisher/index page read. For entries 11 and 12 the bibliographic record was opened (CrossRef) and the technical details come from the 2025 survey (opened); they are marked **[details from survey]**.

**Bottom line:** every building block of our method exists somewhere, but no paper found combines (1) on-board person detection on an MCU-class drone camera, (2) multi-frame tracking so each person's pixels are sent once and later updates are a few bytes, (3) a closed loop choosing tier and quality from object importance *and* RSSI/SNR returned in ACKs, and (4) a loss-tolerant stripped-header tile codec with heavy chroma subsampling. The closest competitors are **iCrop** (ROI over LoRa, static, fixed SF) and **VISTA-LoRa** (semantic regions, per-frame, no channel feedback).

## Comparison

| # | Paper | Sends | Codec | Detection / ROI on node | Channel-adaptive | Key numbers |
|---|---|---|---|---|---|---|
| 1 | Jebril et al. 2018, *Sensors* | Full JPEG (hex, 84-char packets, stop-and-wait) | Camera JPEG | No | No (manual SF) | 309–319 packets; 1 min 7 s (SF7) – 14 min 27 s (SF12); lossless to 6 km at SF12 |
| 2 | Pham 2018, MENACOMM | 128×128 grey image | Loss-tolerant JPEG-like, block interleaving | Pixel-change event trigger | No | Q10 → 911 B (4–5 packets); PSNR 25–29 dB at 20–40% packet loss |
| 3 | Kirichek et al. 2017, LNCS 10531 | Images + voice from a quadcopter | JPEG vs JPEG 2000 | No | No (sweeps) | "Several km"; 160×120 images (per survey) |
| 4 | Chen, Eager, Makaroff 2019 | Resized JPEG 480×320 | JPEG Q10–50 (9–28 KB) | No | No (batch ACK + reservation) | 12 KB in ≈ 7 s at SF7/BW500; −24% to −49% time vs stop-and-wait |
| 5 | Zhang et al. 2021, WF-IoT (CIRA); Cai et al. 2024, IEEE IoT-J | QVGA headerless JPEG sections | CIRAJpeg; lost blocks filled from previous frame | No (2021 paper) | Recovery only | ≈ 2.7 KB per QVGA image; 14–20 packets |
| 6 | Chaparro, Pérez, Mendez 2022, *Electronics* | 128×128 compressed-sensing measurements | Wavelet + CS, TwIST at receiver | Classification (location unclear) | No (SDR) | 4 packets, 2.51 s (abstract) |
| 7 | Howard et al. 2020, PCSI (arXiv) | Random pixel subsets; any packet improves image | Compressed sensing | No | No | 320×240 in 1–2 min at 1200-baud AFSK — **not LoRa** |
| 8 | Tao et al. 2024, ICCCN (**iCrop**) | Top-5 informative leaf segments | Compressed segments, 64-B packets, HELLO/ACK/NACK/FIN | **Yes** (segmentation + saliency on node, CNN on server) | No (fixed SF; ARQ) | ≈ 1 min at SF7 vs > 100 min full image; up to 13× faster than JPEG; 90% vs 94.3% accuracy |
| 9 | Khan 2026, IEEE WCL (**VISTA-LoRa**) | Only detector-relevant regions | LF/HF-weighted DCT + Reed-Solomon | Region selection (on node or not: not stated in the records opened); semantic check at receiver | Airtime-normalised optimiser; no RSSI/SNR feedback | 4.5–6.4× smaller payload; 91.7% semantic confidence kept vs 75.0% |
| 10 | Das, Mohanty, Borkotoky 2026, arXiv (**CDA**) | Label, compressed ROI or raw ROI by confidence | Not stated | Yes (edge classifier) | Confidence-gated only; radio not named | No numbers in abstract |
| 11 | Jalajamony et al. 2023, SoutheastCon **[details from survey]** | Thermal dry-spot metadata from a drone | On-board segmentation | Yes | No | < 1 min |
| 12 | Ji et al. 2019, IEEE SAS **[details from survey]** | Changed 10×10 patches of 160×160 | DSSIM threshold | Change detection | Threshold only | — |

## Citations and how our method differs

1. **Jebril, Sali, Ismail, Rasid.** "Overcoming Limitations of LoRa Physical Layer in Image Transmission." *Sensors* 18(10):3257, 2018. [doi:10.3390/s18103257](https://doi.org/10.3390/s18103257) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC6210999/). — Whole frames from a static mast; we send detections and crops and pick SF/quality from ACK feedback.
2. **Pham, C.** "Enabling and deploying long-range IoT image sensors with LoRa technology." IEEE MENACOMM 2018. [PDF](https://cpham.perso.univ-pau.fr/Paper/MENACOMM18.pdf). — Closest prior art for loss-tolerant coding; we trigger on *people* (semantic), send each crop once per track, and adapt to the link.
3. **Kirichek, Pham V.-D., Kolechkin, Al-Bahri, Paramonov.** "Transfer of Multimedia Data via LoRa." LNCS 10531, pp. 708–720, 2017. [doi:10.1007/978-3-319-67380-6_67](https://doi.org/10.1007/978-3-319-67380-6_67) · [RUDN record](https://repository.rudn.ru/ru/records/article/record/5963/). — UAV + LoRa but whole frames, no on-board intelligence. (Just before the 2018 window; kept as the earliest UAV example.)
4. **Chen, Eager, Makaroff.** "Efficient Image Transmission Using LoRa Technology in Agricultural Monitoring IoT Systems." 2019. [PDF](https://www.cs.usask.ca/faculty/makaroff/papers/tonghao-lorawan.pdf). IEEE iThings/GreenCom/CPSCom/SmartData 2019, Atlanta (venue as cited in the reference list of the [Chaparro 2022 CrossRef record](https://api.crossref.org/works/10.3390/electronics11111764)). — Transport efficiency only; we shrink the payload semantically.
5. **Zhang, Yeung, Wong, Cheung, Lam.** "LoRaWAN-based Camera with (CIRA) Compression and Image Recovery Algorithm." IEEE WF-IoT 2021, pp. 136–141. [doi:10.1109/WF-IoT51360.2021.9595674](https://doi.org/10.1109/WF-IoT51360.2021.9595674) · [CityU record](https://scholars.cityu.edu.hk/en/publications/lorawan-based-camera-with-cira-compression-and-image-recovery-alg/). Follow-up: Cai, Jiang, Cheung, Lam, "An AIoT LoRaWAN Control System With Compression and Image Recovery Algorithm (CIRA) for Extreme Weather", *IEEE IoT-J* 11:32701–32713, 2024 ([CrossRef record](https://api.crossref.org/works/10.1109/JIOT.2024.3450590); no abstract available, so we make no claim about its method). — Whole-frame recovery from the previous frame (fixed camera); we work on a moving drone with object-level ROI and tracking.
6. **Chaparro, Pérez, Mendez.** "A Communication Framework for Image Transmission through LPWAN Technology." *Electronics* 11:1764, 2022. [doi:10.3390/electronics11111764](https://doi.org/10.3390/electronics11111764) · [CrossRef record with abstract](https://api.crossref.org/works/10.3390/electronics11111764): "an image of 128×128 pixels with four packets and one frequency channel in 2.51 s", using compressive sensing. — SDR lab setup; we use standard ESP32 + SX126x with detection-driven crops.
7. **Howard, Barthelmes, Ravasio, Huang, Poag, Mannam.** "Packet Compressed Sensing Imaging (PCSI)." arXiv:2009.11455, 2020. [arXiv](https://arxiv.org/abs/2009.11455). — Loss tolerance via random pixels; ours via independent tiles of the ROI only.
8. **Tao, Butcher, Silvestri, Esposito.** "iCrop: Enabling High-Precision Crop Disease Detection via LoRa Technology." ICCCN 2024. [doi:10.1109/ICCCN61486.2024.10637527](https://doi.org/10.1109/ICCCN61486.2024.10637527) · [PDF](https://par.nsf.gov/servlets/purl/10544307). — Static leaf images, fixed SF, full ARQ; we add a moving platform, cross-frame dedup, and RSSI/SNR-adaptive tiers.
9. **Khan, M.T.R.** "VISTA-LoRa: Task-Oriented Semantic Visual Transmission for Ultra-Low-Bitrate LoRa." *IEEE Wireless Commun. Lett.* 15:3174–3178, 2026. [doi:10.1109/LWC.2026.3691811](https://doi.org/10.1109/LWC.2026.3691811) · [METU record](https://avesis.metu.edu.tr/yayin/952581eb-b122-4658-8011-2aceddc9aec4/vista-lora-task-oriented-semantic-visual-transmission-for-ultra-low-bitrate-lora). Single author per the [CrossRef record](https://api.crossref.org/works/10.1109/LWC.2026.3691811). — Strongest recent competitor. Per-frame; we add temporal tracking (no repeated crops), ACK-driven channel adaptation, and a real drone/ESP32-S3 deployment. **Read the full paper before submitting anything** — overlap must be addressed head-on.
10. **Das, Mohanty, Borkotoky.** "Confidence-driven adaptive semantic transmission for task-oriented communication." arXiv:2611.11132, 2026. [arXiv](https://arxiv.org/abs/2611.11132). — Same confidence-gating idea, no LoRa, no tracking; our tier is chosen jointly from confidence, importance and channel quality.
11. **Jalajamony et al.** "Aerial to Terrestrial Edge Communication Using LoRa in Drone-Aided Precision Agriculture." SoutheastCon 2023, pp. 722–723. [doi:10.1109/SoutheastCon51012.2023.10115215](https://doi.org/10.1109/SoutheastCon51012.2023.10115215) Authors: Muraleedharan Jalajamony, Nair, Jones-Whitehead, Abbas, Harris, Fernandez ([CrossRef](https://api.crossref.org/works/10.1109/SoutheastCon51012.2023.10115215)) **[details from survey]**. — Metadata only; we also deliver image evidence.
12. **Ji, Yoon, Choo, Jang, Smith.** "LoRa-based Visual Monitoring Scheme for Agriculture IoT." IEEE SAS 2019. [doi:10.1109/SAS.2019.8706100](https://doi.org/10.1109/SAS.2019.8706100) · [CrossRef](https://api.crossref.org/works/10.1109/SAS.2019.8706100) **[details from survey]**. — Pixel change, not semantic objects.

**Survey:** De, Muraleedharan Jalajamony, Adhinarayanan, Joshi, Upadhyay, Fernandez. "Multimedia Transmission over LoRa Networks for IoT Applications: A Survey of Strategies, Deployments, and Open Challenges." *Sensors* 25(23):7128, 2025. [doi:10.3390/s25237128](https://doi.org/10.3390/s25237128) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12694538/). Across its ≈ 40 surveyed works, almost none combine on-node detection with channel adaptation.

## Claimed contributions (draft, for the report / paper)

1. A confidence-gated, track-based sending policy: ROI pixels once per person, then ≈ 13-byte position/velocity updates — removing the overlap duplication of a moving drone without risking a missed person.
2. A closed-loop tier selector using object importance and receiver-reported RSSI/SNR to pick SF, ROI size and quality under the regional duty-cycle budget.
3. A packet-loss-tolerant ROI codec (independent stripped-header JPEG tiles, luma + 1/8 chroma) measured against JPEG, WebP and JPEG 2000 on person crops (doc 03).
4. An end-to-end simulation plus ESP32-S3 + SX1262 prototype evaluated on recall, time-to-report, localization error and airtime per person.

## Open items

- **Read VISTA-LoRa in full** before any paper submission (only its index record and CrossRef metadata were opened).
- Not found anywhere: "LoRaCam"; a 2025 MDPI "ROI image LoRa" paper.
- Not opened, not cited for any claim: Shiddiq 2025 autoencoder paper (*Arab. J. Sci. Eng.*, [doi:10.1007/s13369-025-10160-7](https://doi.org/10.1007/s13369-025-10160-7)).

## Assumptions log

| # | Assumption | Why | Revisit when |
|---|---|---|---|
| W1 | Search window 2018–2026, plus Kirichek 2017 as the earliest UAV + LoRa imaging example | Covers the LoRa image literature; 2017 kept because it is the only drone case before 2018 | Writing the paper's related-work section |
| W2 | The 2025 *Sensors* survey (≈ 40 works) is taken as representative of the field | It is the most recent systematic survey we could open | A newer survey appears |
| W3 | "Our method differs" is judged from abstracts, full texts or survey summaries as marked per entry, not from re-running their systems | No code or data released by most papers | Reviewers ask for a quantitative comparison |
| W4 | Venue for Chen 2019 is taken from another paper's reference list | Its own record could not be opened | Before final citation formatting |
