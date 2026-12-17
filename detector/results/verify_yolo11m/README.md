# Laptop second opinion: which model (17 Dec)

**Decision: plain YOLO11m at a 0.10 cutoff** (`ground/demo.py` TRAINED_CHOICES, `ground_station.VERIFY_PERSON_MIN`).
The fine-tune below is kept as code and numbers only; its weights (120 MB) are not in git.

## The camera's own pictures (37 clear people, 17 clearly nobody, received crops from the 15-16 Dec demos)
Photos are not in the repo (faces). Score = highest person confidence on the ground station's 320 px canvas.

| Model | AUC | at 0.25: people / false | at 0.10 | highest "nobody" score |
|---|---|---|---|---|
| first SAR fine-tune (yolo11n, AFO+COCO) | 0.77 | 6/37, 1/17 | | |
| YOLO11n (untouched) | 0.83 | 7/37, 0/17 | | |
| **YOLO11m (untouched)** | **0.90** | 17/37, 0/17 | **21/37, 0/17** | 0.03 |
| RT-DETR-L (untouched) | 0.93 | 35/37, 6/17 | | 0.40 |
| YOLO11m fine-tuned, round 1 | 0.81 | 37/37, 10/17 | 37/37, 11/17 | 0.79 |
| YOLO11m fine-tuned, round 3 | 0.84 | 37/37, 13/17 | 37/37, 16/17 | 0.73 |

## Drone-style test pictures (detector/bench_verify.py: 400 val people + 400 empty places, 48/96 px, drone codec)
See bench.txt. The fine-tune wins here (48 px, found at 5% false alarms: 95% vs 57% for YOLO11m), but these pictures
are made the same way as its training pictures, so that number flatters it. On the real camera it called most empty
pictures a person, so it is not used.

## The fine-tune (detector/make_verify_set.py + detector/train_verify.py)
16,000 drone-style pictures from sar-practice train (11,000 with people, 4,000 empty), YOLO11m, 320 px, Apple GPU,
1.4 s per batch of 32, about 12 min per round. Stopped after 3 of 5 rounds (battery). Round 2 got worse (mAP50 0.70 ->
0.34 -> 0.71, results.csv): the learning rate warm-up is too high for an already-trained model. Next try: lr0 0.002,
no warm-up, more empty pictures that look like the camera's (indoor, ceilings, glare), and the user's own photos.
