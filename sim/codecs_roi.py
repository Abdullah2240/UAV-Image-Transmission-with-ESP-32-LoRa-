"""ROI codecs compared in the compression benchmark.

Every codec exposes encode(img, q) -> bytes and decode(data, meta) -> PIL.Image.
`meta` holds what the receiver already knows from the ROI_INFO packet
(crop size, quality, codec id), so it is not counted in the payload bytes.

A  : plain JPEG file (headers included)            -- baseline
B1 : JPEG with headers stripped (receiver rebuilds them from size + quality)
B2 : B1 on luma only + chroma sent at 1/8 resolution, 4-bit, zlib
B3 : B1 cut into independent 32x32-pixel tiles (packet-loss tolerant, SSDV-like)
C  : WebP lossy
D  : JPEG 2000 raw codestream (wavelet, embedded / truncatable)
L  : lossless references: PNG, zlib on raw grayscale
"""
from __future__ import annotations

import io
import zlib

import numpy as np
from PIL import Image

# ---------------------------------------------------------------- helpers


def _jpeg_bytes(img: Image.Image, q: int, subsampling: int = 2) -> bytes:
    buf = io.BytesIO()
    kw = {"quality": q, "optimize": False}
    if img.mode == "RGB":
        kw["subsampling"] = subsampling  # 2 = 4:2:0
    img.save(buf, "JPEG", **kw)
    return buf.getvalue()


def _split_jpeg(data: bytes) -> tuple[bytes, bytes]:
    """Split a baseline JPEG into (header up to and incl. SOS segment, entropy data incl. EOI)."""
    i = 2  # skip SOI
    while i < len(data):
        if data[i] != 0xFF:
            raise ValueError("bad marker")
        marker = data[i + 1]
        seglen = int.from_bytes(data[i + 2 : i + 4], "big")
        if marker == 0xDA:  # SOS
            end = i + 2 + seglen
            return data[:end], data[end:]
        i += 2 + seglen
    raise ValueError("no SOS")


def _header_for(size: tuple[int, int], mode: str, q: int, subsampling: int = 2) -> bytes:
    """Receiver side: regenerate the exact header by encoding a dummy image of the same size/quality.

    Works because Pillow/libjpeg writes standard Annex-K tables scaled by quality and the
    header only depends on size, mode, quality and subsampling (optimize=False).
    """
    dummy = Image.new(mode, size)
    hdr, _ = _split_jpeg(_jpeg_bytes(dummy, q, subsampling))
    return hdr


# ---------------------------------------------------------------- codecs


def enc_A(img, q):
    return _jpeg_bytes(img, q), {}


def dec_A(data, meta):
    return Image.open(io.BytesIO(data)).convert("RGB")


def enc_B1(img, q):
    _, body = _split_jpeg(_jpeg_bytes(img, q))
    return body[:-2], {"size": img.size, "q": q}  # EOI (FFD9) is implied too


def dec_B1(data, meta):
    hdr = _header_for(meta["size"], "RGB", meta["q"])
    return Image.open(io.BytesIO(hdr + data + b"\xff\xd9")).convert("RGB")


CHROMA_FACTOR = 8


def enc_B2(img, q, factor=CHROMA_FACTOR):
    ycc = img.convert("YCbCr")
    y, cb, cr = ycc.split()
    _, body = _split_jpeg(_jpeg_bytes(y, q))
    w, h = img.size
    cw, ch = max(1, round(w / factor)), max(1, round(h / factor))
    c = np.stack([np.asarray(cb.resize((cw, ch), Image.BOX)), np.asarray(cr.resize((cw, ch), Image.BOX))])
    c4 = (c.astype(np.uint16) >> 4).astype(np.uint8)  # 4-bit chroma
    packed = (c4.ravel()[0::2] << 4) | np.pad(c4.ravel(), (0, c4.size % 2))[1::2]
    chroma = zlib.compress(packed.astype(np.uint8).tobytes(), 9)
    payload = len(body[:-2]).to_bytes(2, "big") + body[:-2] + chroma
    return payload, {"size": img.size, "q": q, "csize": (cw, ch)}


def dec_B2(data, meta):
    n = int.from_bytes(data[:2], "big")
    ybody, chroma = data[2 : 2 + n], data[2 + n :]
    hdr = _header_for(meta["size"], "L", meta["q"])
    y = Image.open(io.BytesIO(hdr + ybody + b"\xff\xd9")).convert("L")
    cw, ch = meta["csize"]
    packed = np.frombuffer(zlib.decompress(chroma), np.uint8)
    c4 = np.empty(packed.size * 2, np.uint8)
    c4[0::2], c4[1::2] = packed >> 4, packed & 0x0F
    c = (c4[: 2 * cw * ch].reshape(2, ch, cw).astype(np.uint16) * 16 + 8).astype(np.uint8)
    cb = Image.fromarray(c[0]).resize(meta["size"], Image.BICUBIC)
    cr = Image.fromarray(c[1]).resize(meta["size"], Image.BICUBIC)
    return Image.merge("YCbCr", (y, cb, cr)).convert("RGB")


TILE = 32


def _tiles(img):
    w, h = img.size
    for ty in range(0, h, TILE):
        for tx in range(0, w, TILE):
            yield tx, ty, img.crop((tx, ty, min(tx + TILE, w), min(ty + TILE, h)))


def enc_B3(img, q):
    """Independent tiles; each tile = 2-byte length + stripped body. Tile geometry is implied by crop size."""
    out = bytearray()
    for _, _, t in _tiles(img):
        _, body = _split_jpeg(_jpeg_bytes(t, q))
        body = body[:-2]
        out += len(body).to_bytes(2, "big") + body
    return bytes(out), {"size": img.size, "q": q}


def dec_B3(data, meta, lost: set[int] | None = None):
    w, h = meta["size"]
    canvas = Image.new("RGB", (w, h), (128, 128, 128))
    pos, idx = 0, 0
    for ty in range(0, h, TILE):
        for tx in range(0, w, TILE):
            n = int.from_bytes(data[pos : pos + 2], "big")
            body = data[pos + 2 : pos + 2 + n]
            pos += 2 + n
            tw, th = min(TILE, w - tx), min(TILE, h - ty)
            if lost and idx in lost:
                idx += 1
                continue
            hdr = _header_for((tw, th), "RGB", meta["q"])
            canvas.paste(Image.open(io.BytesIO(hdr + body + b"\xff\xd9")).convert("RGB"), (tx, ty))
            idx += 1
    return canvas


def enc_C(img, q):
    buf = io.BytesIO()
    img.save(buf, "WEBP", quality=q, method=6)
    return buf.getvalue(), {}


def dec_C(data, meta):
    return Image.open(io.BytesIO(data)).convert("RGB")


def enc_D(img, q):
    """q is mapped to a compression ratio on a log scale: q=5 -> 120:1 ... q=95 -> 4:1."""
    ratio = float(np.exp(np.interp(q, [5, 95], [np.log(120), np.log(4)])))
    buf = io.BytesIO()
    img.save(buf, "JPEG2000", irreversible=True, quality_mode="rates", quality_layers=[ratio], no_jp2=True)
    return buf.getvalue(), {}


def dec_D(data, meta):
    return Image.open(io.BytesIO(data)).convert("RGB")


def enc_PNG(img, q=None):
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue(), {}


def enc_ZIPGRAY(img, q=None):
    return zlib.compress(img.convert("L").tobytes(), 9), {"size": img.size}


CODECS = {
    "A_jpeg": (enc_A, dec_A),
    "B1_jpeg_stripped": (enc_B1, dec_B1),
    "B2_luma+chroma/8": (enc_B2, dec_B2),
    "B3_tiles32_stripped": (enc_B3, dec_B3),
    "C_webp": (enc_C, dec_C),
    "D_jpeg2000": (enc_D, dec_D),
}
LOSSLESS = {"L_png": enc_PNG, "L_zip_gray": enc_ZIPGRAY}
