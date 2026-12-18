# Laptop second opinion: 8 open models on the camera's own pictures (18 Dec)

Test set: 37 pictures with a person and 17 without, as the camera sent them on 15–16 Dec (labelled by eye,
`detector/camera_crop_labels.json`), plus 3 with a person and 2 without from the 18 Dec live run. Each picture goes on the
same 320 px canvas as `ground/ground_station.py` `yolo_verifier`. Script: `detector/compare_laptop_models.py`.
Photos are not in git (faces).

| Model | AUC | People found, 0 false alarms | People found, 1 false alarm | Time per picture (M3 Pro) |
|---|---|---|---|---|
| **RT-DETR-L, plain** | **0.93** | **25/37** (cutoff 0.40) | **30/37** (0.33) | 249 ms |
| YOLO11n, 1-round AFO test | 0.91 | 20/37 | 22/37 | 11 ms |
| YOLO11s, plain | 0.91 | 23/37 | 29/37 | 19 ms |
| YOLO11m, plain (17 Dec default) | 0.90 | 23/37 | 23/37 | 38 ms |
| YOLO11n, plain | 0.83 | 16/37 | 21/37 | 11 ms |
| YOLO11m, our crop fine-tune | 0.81 | 1/37 | 10/37 | 37 ms |
| YOLO11n, our AFO+COCO fine-tune | 0.77 | 0/37 | 6/37 | 10 ms |
| YOLO11x, plain | 0.75 | 16/37 | 18/37 | 81 ms |

**Chosen: RT-DETR-L at 0.38.** 28/37 people, 1/17 false on the 17 Dec set; 3/3 people, 0/2 false on 18 Dec.
YOLO11m at its 0.10 cutoff found 21/37 and 1/3. Why the YOLO models miss: the camera sends a fixed quarter of the frame,
so a close person arrives as a cropped, blurry head and shoulders, which YOLO rarely calls a person.
