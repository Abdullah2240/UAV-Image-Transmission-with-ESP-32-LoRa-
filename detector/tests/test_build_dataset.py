import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_dataset as B  # noqa: E402


def test_afo_boxes_keep_people_only_in_pixels():
    s = {"ground_truth": {"detections": [
        {"label": "human", "bounding_box": [0.5, 0.25, 0.1, 0.2]},
        {"label": "wind/sup-board", "bounding_box": [0.1, 0.1, 0.1, 0.1]}]}}
    assert B.afo_boxes(s, 2000, 1000) == [(1000, 250, 1200, 450)]


def test_afo_split_is_stable():
    assert B.afo_split({"_rand": 0.05}) == "val"
    assert B.afo_split({"_rand": 0.5}) == "train"


def test_sard_labels_become_single_class():
    assert B.yolo_to_single_class("3 0.5 0.5 0.1 0.2\n1 0.1 0.1 0.05 0.05\nbad line\n") == \
        "0 0.5 0.5 0.1 0.2\n0 0.1 0.1 0.05 0.05\n"


def test_heridal_split_from_folder_name():
    assert B.heridal_split(Path("HERIDAL/testImages/x.xml")) == "val"
    assert B.heridal_split(Path("HERIDAL/trainImages/x.xml")) == "train"


def test_sard_build_end_to_end(tmp_path):
    for split in ("train", "valid"):
        (tmp_path / "sard" / split / "images").mkdir(parents=True)
        (tmp_path / "sard" / split / "labels").mkdir(parents=True)
        Image.new("RGB", (64, 64)).save(tmp_path / "sard" / split / "images" / "a.jpg")
        (tmp_path / "sard" / split / "labels" / "a.txt").write_text("2 0.5 0.5 0.2 0.4\n")
    w = B.Writer(tmp_path / "out", 1024, 256, 0.2)
    B.build_sard(tmp_path / "sard", w)
    assert w.counts["sard"] == {"train_images": 1, "val_images": 1, "train_people": 1, "val_people": 1}
    assert (tmp_path / "out" / "labels" / "val" / "sard_a.txt").read_text() == "0 0.5 0.5 0.2 0.4\n"
