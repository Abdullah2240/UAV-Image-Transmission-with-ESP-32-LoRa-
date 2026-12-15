import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_dataset import parse_voc, tile_boxes  # noqa: E402

VOC = """<annotation><size><width>4000</width><height>3000</height></size>
<object><name>human</name><bndbox><xmin>100</xmin><ymin>200</ymin><xmax>160</xmax><ymax>260</ymax></bndbox></object>
<object><name>human</name><bndbox><xmin>1000</xmin><ymin>990</ymin><xmax>1060</xmax><ymax>1050</ymax></bndbox></object>
</annotation>"""


def test_parse_voc(tmp_path):
    p = tmp_path / "a.xml"
    p.write_text(VOC)
    (w, h), boxes = parse_voc(p)
    assert (w, h) == (4000, 3000)
    assert boxes == [(100, 200, 160, 260), (1000, 990, 1060, 1050)]


def test_tiles_keep_boxes_in_yolo_format():
    tiles = tile_boxes((4000, 3000), [(100, 200, 160, 260)], tile=1024, overlap=256)
    first = tiles[(0, 0)]
    assert len(first) == 1
    cx, cy, bw, bh = first[0]
    assert abs(cx - 130 / 1024) < 1e-6 and abs(cy - 230 / 1024) < 1e-6
    assert abs(bw - 60 / 1024) < 1e-6 and abs(bh - 60 / 1024) < 1e-6


def test_box_cut_by_tile_edge_kept_only_if_mostly_inside():
    # box straddles x=1024 (tile 0 ends at 1024): 1000..1060 -> 24 px inside of 60 (40%) -> dropped from tile 0
    tiles = tile_boxes((4000, 3000), [(1000, 990, 1060, 1050)], tile=1024, overlap=256, min_visible=0.6)
    assert tiles.get((0, 0), []) == []
    assert len(tiles[(768, 768)]) == 1  # next tile (stride 768) holds it whole


def test_empty_tiles_are_listed_for_negatives():
    tiles = tile_boxes((2048, 1024), [], tile=1024, overlap=0)
    assert set(tiles) == {(0, 0), (1024, 0)}
    assert all(v == [] for v in tiles.values())


def test_calibration_set_copies_n_images(tmp_path):
    from make_onboard_model import make_calibration_set
    src = tmp_path / "train"
    src.mkdir()
    for i in range(5):
        (src / f"t{i}.jpg").write_bytes(b"x")
    (src / "label.txt").write_text("0 0.5 0.5 0.1 0.1")
    assert make_calibration_set(src, tmp_path / "calib", n=3) == 3
    assert len(list((tmp_path / "calib").glob("*.jpg"))) == 3


def test_parse_voc_tolerates_missing_size_and_broken_objects(tmp_path):
    # some HERIDAL labels have no <size>, and a label file may hold an object without a box
    p = tmp_path / "a.xml"
    p.write_text("<annotation><object><name>human</name><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>30</xmax>"
                 "<ymax>40</ymax></bndbox></object><object><name>human</name></object><object/></annotation>")
    size, boxes = parse_voc(p)
    assert size is None and boxes == [(1, 2, 30, 40)]
