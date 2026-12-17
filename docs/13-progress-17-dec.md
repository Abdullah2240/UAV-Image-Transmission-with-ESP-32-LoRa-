# 17 Dec: where the project stands

Everything below is on `main`. The last version tested on the boards is the tag `board-tested-16-dec`. Nothing from
today has run on the boards yet. Setup for another laptop: `docs/SETUP-ANY-LAPTOP.md`.

## 1. Send rules say why each picture was sent (`sim/policy.py`, `firmware/lib/sar_policy`)

| Before | After |
|---|---|
| The detector dropped anything under 0.55, so the 0.5 rule could never fire | Detector keeps 0.35 and up; the rules decide |
| Frames where the person was missed were ignored | A missed frame counts as 0 |
| One frame at 0.85 jumped straight to "likely" | "Very sure" needs 2 of the last 3 frames at 0.85 or more |
| DETECT carried the last frame's score | DETECT carries the average the rule used |
| No reason per picture | Every picture says its rule, its reason (new person, no ACK, better view, upgrade) and the score |

Rules (5-frame window): possible = seen in 3 or more, average 0.50 or more; likely = seen in 4 or more, average 0.65 or
more; strong = 2 of the last 3 at 0.85 or more. ROI_INFO grew from 10 to 12 bytes (`protocol/SPEC.md`). The ground
station reads both sizes, and the Uno and gateway pass it through unchanged. Simulation (10 runs each): at 15 km,
pictures of real people 0.95 → 0.99 and false alarms 0.9 → 0.6 per run, for 15% more airtime. Thresholds are still
placeholders until the camera model is final.

## 2. Laptop double-check: plain YOLO11m (`ground/`, `detector/results/verify_yolo11m`)

Tested on 37 clear people and 17 empty pictures our camera actually sent (`detector/eval_camera_crops.py`; labels in
`detector/camera_crop_labels.json`; the photos stay off GitHub).

| Model | People found | Empty called "person" |
|---|---|---|
| Our first SAR fine-tune (YOLO11n), cutoff 0.25 | 6 / 37 | 1 / 17 |
| **Plain YOLO11m, cutoff 0.10 (now the default)** | **21 / 37** | **0 / 17** |
| YOLO11m fine-tuned on drone-style pictures | 37 / 37 | 10 / 17 (rejected) |
| RT-DETR-L | 35 / 37 | 6 / 17 |

## 3. Camera: one-pass box detector (`detector/esp`, `firmware/src/sender/detector_tfdet.cpp`, env `sender_demo_det`)

Replaces "4 quarters + whole frame" with one pass over the whole 160×120 frame that returns a box for each person.
74k parameters, about 77 of 110 KB working memory (estimate), about 140 ms per frame at 160 MHz (estimated from the
amount of computation; old scheme 5–7 checks at 103 ms each). Test set, about 1 false box per 4 pictures:

| | All | Water | Everyday | Over 160 px |
|---|---|---|---|---|
| Old: quarters + whole frame | 15% | 5% | 54% | 73% |
| **New, with the per-grid score offsets now in the firmware** | **34%** | **36%** | **25%** | **51%** |

Much better from the drone's height, worse than the quarters on people close to the camera (the indoor demo). Keep
`sender_demo_nn` (quarters) for the demo until `sender_demo_det` has been flashed and watched.

## Next, in order

1. Flash the camera from `main` (`firmware/flash.py camera`) and check DETECT POSSIBLE/LIKELY and "Sent because" in the
   gallery.
2. Flash `sender_demo_det` once and measure the real time per frame and memory.
3. 50+ full photos from our camera (`ai_thinker_snapshot`), boxed: the best training data for both models.
4. Set the 50/65/85% thresholds from the final camera model's scores.
5. Tracking assumes 30 m height: give the real demo height, or tracks keep splitting.
