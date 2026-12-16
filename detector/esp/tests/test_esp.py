import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ESP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ESP))
import esp_common as C  # noqa: E402
import make_crops as M  # noqa: E402

OLD_CPP = ESP.parents[1] / "firmware" / "src" / "sender" / "tflm" / "person_detect_model_data.cpp"


def firmware_grey(v):
    r, g, b = (v >> 11) * 255 // 31, ((v >> 5) & 0x3F) * 255 // 63, (v & 0x1F) * 255 // 31
    return (305 * r + 600 * g + 119 * b) >> 10


@pytest.fixture(scope="module")
def old_model():
    return C.read_c_array(OLD_CPP.read_text())


def test_grey_known_values():
    rgb = np.array([[[255, 255, 255], [0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)
    assert C.rgb_to_camera_grey(rgb).tolist() == [[255, 0, 75, 149, 29]]


def test_grey_matches_firmware_on_every_rgb565_value():
    v = np.arange(65536, dtype=np.uint32)
    rgb = np.stack([(v >> 11) << 3, ((v >> 5) & 0x3F) << 2, (v & 0x1F) << 3], -1).astype(np.uint8)
    assert np.array_equal(C.rgb_to_camera_grey(rgb), firmware_grey(v).astype(np.uint8))


def test_grey_quantises_low_bits_like_rgb565():
    assert C.rgb_to_camera_grey(np.array([[[7, 3, 7]]], np.uint8))[0, 0] == 0


def test_camera_crop_matches_firmware_loop():
    grey = np.random.default_rng(1).integers(0, 256, (240, 320), dtype=np.uint8)
    cx, cy, side = 300, 20, 77  # partly outside the frame
    got = C.camera_crop(grey, cx, cy, side)
    x0, y0 = cx - side // 2, cy - side // 2
    for oy in range(96):
        sy = y0 + oy * side // 96
        for ox in range(96):
            sx = x0 + ox * side // 96
            want = grey[sy, sx] if 0 <= sx < 320 and 0 <= sy < 240 else 128
            assert got[oy, ox] == want


def test_model_input_is_grey_minus_128():
    assert C.to_model_input(np.array([0, 128, 255], np.uint8)).tolist() == [-128, 0, 127]
    assert np.allclose(C.to_float_input(np.array([0, 255], np.uint8)), [-127 / 127.5, 128 / 127.5])


def test_person_square_margin_and_jitter():
    box = (100, 50, 120, 110)  # 20 x 60
    cx, cy, side = C.person_square(box)
    assert (cx, cy) == (110, 80) and side == pytest.approx(78)
    rng = np.random.default_rng(0)
    for _ in range(100):
        jx, jy, js = C.person_square(box, rng)
        assert 78 * 0.85 <= js <= 78 * 1.5
        assert abs(jx - 110) <= 0.1 * js and abs(jy - 80) <= 0.1 * js


def test_background_square_avoids_boxes_and_stays_in_frame():
    rng = np.random.default_rng(0)
    boxes = [(100, 100, 140, 180), (300, 50, 330, 120)]
    for _ in range(200):
        cx, cy, side = C.background_square(640, 480, boxes, 60, rng)
        sq = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
        assert side == 60
        assert sq[0] >= -18 and sq[1] >= -18 and sq[2] <= 658 and sq[3] <= 498  # at most 30% off the frame
        assert all(C.iou(sq, b) < 0.05 and not C.overlaps(sq, b) for b in boxes)


def test_background_rejects_square_that_contains_a_small_person():
    assert C.overlaps((0, 0, 200, 200), (90, 90, 100, 110))  # IoU tiny, but the person is inside


def test_background_square_gives_up_when_no_room():
    assert C.background_square(100, 100, [(0, 0, 100, 100)], 100, np.random.default_rng(0)) is None


def test_crops_skip_tiny_people_and_make_more_background():
    grey = np.full((480, 640), 90, np.uint8)
    boxes = [(100, 100, 130, 180), (400, 300, 405, 310)]  # second is 10 px tall: skipped
    persons, bgs = M.crops_for_picture(grey, boxes, np.random.default_rng(0), False, [])
    assert len(persons) == 1 and persons[0].shape == (96, 96)
    assert len(bgs) in (1, 2) and all(b.shape == (96, 96) for b in bgs)


def test_yolo_to_boxes():
    assert C.yolo_to_boxes(["0 0.5 0.5 0.25 0.5"], 640, 480) == [(240.0, 120.0, 400.0, 360.0)]


def test_c_array_round_trip_matches_original_structure(old_model):
    text = C.write_c_array(old_model)
    assert C.read_c_array(text) == old_model
    assert "const int g_person_detect_model_data_len = 300568;" in text
    assert 'alignas(8) const unsigned char g_person_detect_model_data[] = {' in text
    assert '#include "person_detect_model_data.h"' in text
    assert text.index("#ifdef USE_TFLM") < text.index("#include") and text.rstrip().endswith("#endif  // USE_TFLM")
    orig = OLD_CPP.read_text()
    for line in ("#ifdef USE_TFLM", '#include "person_detect_model_data.h"',
                 "alignas(8) const unsigned char g_person_detect_model_data[] = {", "#endif  // USE_TFLM"):
        assert line in orig


def test_old_model_uses_exactly_the_firmware_ops(old_model):
    assert set(C.op_names(old_model)) == C.FIRMWARE_OPS


def test_old_model_patch_fixes_14_tensors(old_model):
    patched, n = C.patch_quantized_dimension(old_model)
    assert n == 14 and len(patched) == len(old_model)
    assert C.patch_quantized_dimension(patched)[1] == 0


def test_old_model_input_quant_and_arena(old_model):
    scale, zp = C.input_quant(old_model)
    assert scale == pytest.approx(1 / 127.5, abs=1e-4) and zp == -1
    assert 40_000 < C.arena_estimate(old_model) < C.ARENA_BYTES


def test_threshold_metrics():
    m = C.threshold_metrics(np.array([0.9, 0.6, 0.4, 0.7]), np.array([1, 1, 1, 0]), (0.5,))
    assert m["0.5"]["precision"] == pytest.approx(2 / 3) and m["0.5"]["recall"] == pytest.approx(2 / 3)


def test_make_crops_end_to_end(tmp_path):
    rng = np.random.default_rng(0)
    for split in ("train", "val"):
        (tmp_path / "sar" / "images" / split).mkdir(parents=True)
        (tmp_path / "sar" / "labels" / split).mkdir(parents=True)
        for i in range(3):
            Image.fromarray(rng.integers(0, 256, (600, 800, 3), dtype=np.uint8)).save(
                tmp_path / "sar" / "images" / split / f"p{i}.jpg")
            (tmp_path / "sar" / "labels" / split / f"p{i}.txt").write_text("0 0.3 0.4 0.05 0.15\n")
    flat = tmp_path / "cam"
    (flat / "images").mkdir(parents=True)
    (flat / "labels").mkdir()
    Image.new("RGB", (320, 240), (40, 90, 30)).save(flat / "images" / "c0.jpg")
    (flat / "labels" / "c0.txt").write_text("0 0.5 0.5 0.1 0.4\n")
    out = tmp_path / "crops"
    subprocess.run([sys.executable, str(ESP / "make_crops.py"), "--src", str(tmp_path / "sar"), "--extra", str(flat),
                    "--out", str(out), "--limit", "2"], check=True)
    cam_split = next(s for s, pics in M.list_pictures(flat).items() if pics)  # flat folder: split by name hash
    for split in ("train", "val"):
        names = sorted(p.name for p in (out / split / "person").glob("*.png"))
        assert [n for n in names if n.startswith("sar_")] == ["sar_p0_0.png", "sar_p1_0.png"]  # --limit 2
        assert ("cam_c0_0.png" in names) == (split == cam_split)
        assert list((out / split / "background").glob("*.png"))
    x, y = C.load_crops(out / "train")
    assert x.shape[1:] == (96, 96) and set(y.tolist()) == {0, 1}


def test_trained_model_uses_only_firmware_ops(tmp_path):
    pytest.importorskip("tensorflow")
    import keras
    import tensorflow as tf

    import train_esp as T
    model = T.build_model(keras)
    x = np.random.default_rng(0).integers(0, 256, (8, 96, 96), dtype=np.uint8)
    tflite = T.convert(tf, model, x, np.random.default_rng(0))
    ops, scale, zp = T.check_firmware_fit(tflite)
    assert set(ops) <= C.FIRMWARE_OPS
    assert C.arena_estimate(tflite) < C.ARENA_BYTES and len(tflite) < 350_000
