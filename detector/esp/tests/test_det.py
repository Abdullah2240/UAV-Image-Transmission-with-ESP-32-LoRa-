"""One-pass camera detector: targets, decoding, augmentation and the exported model (no TensorFlow needed except
for the last test, which is skipped without it)."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ESP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ESP))
import det_common as D  # noqa: E402
import esp_common as C  # noqa: E402
import train_det as T  # noqa: E402

ROOT = ESP.parents[1]
FIRMWARE_OPS = {"CONV_2D", "DEPTHWISE_CONV_2D", "RESHAPE"}  # registered in detector_tfdet.cpp


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def perfect_outputs(boxes):
    """What a perfect model would output for these boxes: targets turned back into raw head values."""
    return [np.concatenate([np.where(t[..., :1] > 0, 9.0, -9.0), logit(t[..., 1:3]), t[..., 3:5]], -1)
            for t in D.make_targets(boxes)]


def test_letterbox_keeps_aspect_and_fills_bands_grey():
    img = Image.new("RGB", (200, 100), (255, 255, 255))
    g, s, ox, oy = D.letterbox(img, 160, 120)
    assert g.shape == (120, 160) and s == pytest.approx(0.8) and (ox, oy) == (0, 20)
    assert abs(int(g[0, 0]) - 128) <= 1 and g[60, 80] == 255 and abs(int(g[119, 159]) - 128) <= 1


def test_yolo_boxes_person_class_only():
    b = D.yolo_boxes("0 0.5 0.5 0.2 0.4\n2 0.1 0.1 0.1 0.1\n", 200, 100, 0.8, 0, 20)
    assert b.shape == (1, 4) and np.allclose(b, [[64.0, 44.0, 96.0, 76.0]])


def test_small_person_goes_to_stride8_head_big_to_stride16():
    t8, t16, t32 = D.make_targets(np.array([[20, 20, 30, 40], [80, 10, 120, 100]], np.float32))
    assert t32[55 // 32, 100 // 32, 0] == 1  # 90 px tall: also on the big-people grid
    assert t8[..., 0].sum() == 1 and t8[30 // 8, 25 // 8, 0] == 1
    assert t16[..., 0].sum() == 1 and t16[55 // 16, 100 // 16, 0] == 1
    # cells around a person's centre are neither person nor background
    assert t8[30 // 8, 25 // 8 + 1, 5] == 0 and t8[30 // 8, 25 // 8, 5] == 1
    # the big person is not taught as background on the small-people grid
    assert t8[55 // 8, 100 // 8, 5] == 0


def test_tiny_person_is_ignored_not_background():
    t8 = D.make_targets(np.array([[50, 50, 51, 52]], np.float32))[0]
    assert t8[..., 0].sum() == 0 and t8[51 // 8, 50 // 8, 5] == 0


def test_perfect_outputs_decode_back_to_the_boxes():
    boxes = np.array([[10, 20, 30, 60], [50, 10, 150, 115], [100, 30, 108, 50]], np.float32)
    got = sorted(D.nms(D.decode(perfect_outputs(boxes), 0.5)))
    assert np.array([g[:4] for g in got]) == pytest.approx(boxes[np.argsort(boxes[:, 0])], abs=0.05)


def test_nms_keeps_the_best_of_overlapping_boxes():
    keep = D.nms([(0, 0, 10, 10, 0.6), (1, 1, 11, 11, 0.9), (50, 50, 60, 60, 0.4)], 0.4)
    assert [k[4] for k in keep] == [0.9, 0.4]
    assert len(D.nms([(0, 0, 10, 10, 0.6), (1, 1, 11, 11, 0.9)], 0.4, top=1)) == 1


def test_augment_moves_boxes_with_the_picture():
    img = np.full((144, 192), 60, np.uint8)
    img[40:80, 100:120] = 250  # a bright "person"
    box = np.array([[100, 40, 120, 80]], np.float32)
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(40):
        x, b = T.augment(img, box, rng)
        assert x.shape == (D.IN_H, D.IN_W) and x.dtype == np.uint8
        for x0, y0, x1, y1 in b:
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            inner = x[int(y0) + 2:int(y1) - 2, int(x0) + 2:int(x1) - 2].astype(float)
            ring = np.concatenate([x[max(0, int(y0) - 4):int(y0) - 1, int(x0):int(x1)].ravel(),
                                   x[int(y1) + 1:int(y1) + 4, int(x0):int(x1)].ravel()]).astype(float)
            if inner.size and ring.size and ring.mean() < 200:  # skip pictures washed out by light or glare
                assert inner.mean() > ring.mean() + 20
                checked += 1
    assert checked >= 10


def test_firmware_head_constants_match():
    src = (ROOT / "firmware" / "src" / "sender" / "detector_tfdet.cpp").read_text()
    assert f"#define N_HEADS {len(D.HEADS)}" in src
    assert "HEAD_STRIDE[N_HEADS] = {%s}" % ", ".join(str(h[0]) for h in D.HEADS) in src
    assert "HEAD_ANCHOR[N_HEADS] = {%s}" % ", ".join(f"{h[1]:.1f}f" for h in D.HEADS) in src
    assert "HEAD_LOGIT_OFFSET[N_HEADS] = {%s}" % ", ".join(f"{v:.1f}f" for v in D.HEAD_LOGIT_OFFSETS) in src
    assert f"#define IN_W {D.IN_W}" in src and f"#define IN_H {D.IN_H}" in src


MODEL = ROOT / "detector" / "results" / "esp_det" / "model.tflite"
FW_CPP = ROOT / "firmware" / "src" / "sender" / "tflm" / "person_det_model_data.cpp"


@pytest.mark.skipif(not MODEL.exists(), reason="no trained detector in detector/results/esp_det")
def test_firmware_holds_the_trained_model_and_it_fits():
    data = MODEL.read_bytes()
    assert C.read_c_array(FW_CPP.read_text().replace("g_person_det_model", "g_person_detect_model")) == data
    assert set(C.op_names(data)) <= FIRMWARE_OPS
    assert C.input_quant(data) == (pytest.approx(1 / 127.5, rel=1e-3), -1)
    assert C.arena_estimate(data) <= 110 * 1024


@pytest.mark.skipif(not MODEL.exists() or importlib.util.find_spec("tensorflow") is None,
                    reason="needs the trained detector and TensorFlow")
def test_trained_model_grids():
    interp = C.load_interpreter(MODEL.read_bytes())
    heads = T.tflite_heads(interp, np.full((D.IN_H, D.IN_W), 128, np.uint8))
    assert [h.shape[:2] for h in heads] == D.head_shapes()[:len(heads)] and len(heads) >= 2


def test_stop_time_already_past_means_tomorrow():
    import datetime as dt
    now = dt.datetime(2026, 12, 17, 22, 0)
    assert T.stop_time("06:00", now) == dt.datetime(2026, 12, 18, 6, 0)
    assert T.stop_time("23:30", now) == dt.datetime(2026, 12, 17, 23, 30)
    assert T.stop_time("22:00", now) == dt.datetime(2026, 12, 18, 22, 0)


def test_two_grid_targets_give_big_people_to_the_last_grid():
    big = np.array([[40, 5, 120, 115]], np.float32)  # 110 px tall: the stride-32 grid's, in a 3-grid model
    t3 = D.make_targets(big)
    t2 = D.make_targets(big, 2)
    assert len(t3) == 3 and t3[1][..., 0].sum() == 0 and t3[2][..., 0].sum() == 1
    assert len(t2) == 2 and t2[1][..., 0].sum() == 1
