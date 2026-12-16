import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset as B  # noqa: E402
import get_coco as C  # noqa: E402


def test_box_becomes_normalised_centre_and_is_clipped():
    assert C.to_yolo([100, 50, 200, 100], 400, 200) == (0.5, 0.5, 0.5, 0.5)
    assert C.to_yolo([-10, 0, 20, 10], 100, 100) == (0.05, 0.05, 0.1, 0.1)


COCO = {
    "images": [{"id": i, "file_name": f"{i:012d}.jpg", "width": 100, "height": 100} for i in range(1, 6)],
    "annotations": [
        {"image_id": 1, "category_id": 1, "bbox": [0, 0, 50, 50], "iscrowd": 0},
        {"image_id": 1, "category_id": 1, "bbox": [50, 50, 50, 50], "iscrowd": 0},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0},
        {"image_id": 2, "category_id": 1, "bbox": [0, 0, 90, 90], "iscrowd": 1},  # crowd: left out
        {"image_id": 3, "category_id": 18, "bbox": [0, 0, 10, 10], "iscrowd": 0},  # a dog only: empty photo
    ],
}


def test_pick_people_and_empty_photos_skipping_crowds():
    got = dict(C.pick(COCO, n_people=5, n_empty=5))
    assert set(got) == {"000000000001.jpg", "000000000003.jpg", "000000000004.jpg", "000000000005.jpg"}
    assert got["000000000001.jpg"].count("\n") == 2 and got["000000000001.jpg"].startswith("0 0.25")
    assert got["000000000003.jpg"] == ""


def test_pick_respects_the_counts():
    got = C.pick(COCO, n_people=1, n_empty=2)
    assert sum(1 for _, t in got if t) == 1 and sum(1 for _, t in got if not t) == 2


def test_coco_build_end_to_end(tmp_path):
    root = tmp_path / "coco"
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        Image.new("RGB", (64, 48)).save(root / split / "images" / "a.jpg")
        (root / split / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.4\n")
    (root / "done.txt").write_text("{}")
    w = B.Writer(tmp_path / "out", 1024, 256, 0.2)
    B.build_coco(root, w)
    assert w.counts["coco"] == {"train_images": 1, "val_images": 1, "train_people": 1, "val_people": 1}
