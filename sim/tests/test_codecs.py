import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import codecs_roi as C  # noqa: E402


def _img(w=70, h=110):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx * 3 % 256, yy * 2 % 256, (xx + yy) % 256], -1).astype(np.uint8)
    noise = rng.integers(0, 20, base.shape, dtype=np.uint8)
    return Image.fromarray(base + noise)


def test_every_codec_roundtrips_to_same_size():
    img = _img()
    for name, (enc, dec) in C.CODECS.items():
        data, meta = enc(img, 50)
        out = dec(data, meta)
        assert out.size == img.size, name
        assert len(data) > 0, name


def test_stripped_jpeg_decodes_identically_to_full_jpeg():
    img = _img()
    full, _ = C.enc_A(img, 40)
    stripped, meta = C.enc_B1(img, 40)
    assert np.array_equal(np.asarray(C.dec_A(full, {})), np.asarray(C.dec_B1(stripped, meta)))
    assert len(stripped) < len(full) - 300


def test_tile_codec_survives_a_lost_tile():
    img = _img(64, 64)
    data, meta = C.enc_B3(img, 50)
    out = C.dec_B3(data, meta, lost={1})
    assert out.size == img.size
    assert np.asarray(out)[0, 40].tolist() == [128, 128, 128]
