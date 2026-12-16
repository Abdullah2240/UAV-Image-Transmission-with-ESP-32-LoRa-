"""Shared helpers for the on-camera person classifier. No TensorFlow import here, so tests run without it.

- grey conversion and crop sampling exactly like firmware/src/sender/detector_tflm.cpp (person_prob)
- box geometry for person/background crops
- C array writer/reader for person_detect_model_data.cpp
- a tiny .tflite flatbuffer reader: op names, quantized_dimension patch, arena estimate
"""
import re
import struct

import numpy as np

MODEL_SIZE = 96
ARENA_BYTES = 81 * 1024
FIRMWARE_OPS = {"AVERAGE_POOL_2D", "CONV_2D", "DEPTHWISE_CONV_2D", "RESHAPE", "SOFTMAX"}


# ---------- camera grey ----------

def rgb_to_camera_grey(rgb):
    """HxWx3 uint8 RGB -> HxW uint8 grey, as the ESP32 computes it from an RGB565 frame."""
    rgb = np.asarray(rgb, dtype=np.uint32)
    r5, g6, b5 = rgb[..., 0] >> 3, rgb[..., 1] >> 2, rgb[..., 2] >> 3
    r, g, b = r5 * 255 // 31, g6 * 255 // 63, b5 * 255 // 31
    return ((305 * r + 600 * g + 119 * b) >> 10).astype(np.uint8)


def camera_crop(grey, cx, cy, side):
    """Square crop of `side` px centred on (cx, cy), sampled to 96x96 like person_prob (nearest, 128 outside)."""
    h, w = grey.shape
    side = max(1, int(side))
    x0, y0 = int(cx) - side // 2, int(cy) - side // 2
    o = np.arange(MODEL_SIZE)
    sx, sy = x0 + o * side // MODEL_SIZE, y0 + o * side // MODEL_SIZE
    out = np.full((MODEL_SIZE, MODEL_SIZE), 128, np.uint8)
    vx, vy = (sx >= 0) & (sx < w), (sy >= 0) & (sy < h)
    out[np.ix_(vy, vx)] = grey[np.ix_(sy[vy], sx[vx])]
    return out


def to_model_input(grey96):
    """uint8 crop -> int8 tensor values written by the firmware (g - 128)."""
    return (np.asarray(grey96, np.int16) - 128).astype(np.int8)


def to_float_input(grey96):
    """Float training input matching int8 input with scale 1/127.5 and zero point -1."""
    return (np.asarray(grey96, np.float32) - 127.0) / 127.5


# ---------- geometry ----------

def yolo_to_boxes(lines, w, h):
    """YOLO label lines -> pixel boxes (x0, y0, x1, y1)."""
    boxes = []
    for line in lines:
        p = line.split()
        if len(p) < 5:
            continue
        cx, cy, bw, bh = (float(v) for v in p[1:5])
        boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return boxes


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def overlaps(square, box, limit=0.05):
    """True when the square shares more than `limit` of the box (or IoU above limit)."""
    ix = max(0.0, min(square[2], box[2]) - max(square[0], box[0]))
    iy = max(0.0, min(square[3], box[3]) - max(square[1], box[1]))
    area = max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))
    return ix * iy / area >= limit or iou(square, box) >= limit


def person_square(box, rng=None, margin=1.3):
    """(cx, cy, side) around a box; random size and position jitter when rng is given."""
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * margin
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if rng is not None:
        side *= rng.uniform(0.85, 1.5)
        cx += rng.uniform(-0.1, 0.1) * side
        cy += rng.uniform(-0.1, 0.1) * side
    return cx, cy, side


def background_square(w, h, boxes, side, rng, tries=50):
    """Random square of `side` px that does not overlap any box, or None.

    Up to 30% of it may hang off the frame (filled with 128 by camera_crop), as in the firmware's quarter and
    full-frame checks, so grey bands are not a person-only cue."""
    side = min(side, max(w, h))
    for _ in range(tries):
        x0, y0 = rng.uniform(-0.3 * side, w - 0.7 * side), rng.uniform(-0.3 * side, h - 0.7 * side)
        sq = (x0, y0, x0 + side, y0 + side)
        if not any(overlaps(sq, b) for b in boxes):
            return x0 + side / 2, y0 + side / 2, side
    return None


# ---------- C array ----------

C_TEMPLATE = """// Person classifier for the on-board detector (96x96 grey int8 in, [not person, person] int8 out),
// trained by detector/esp/train_esp.py. Drop-in replacement for the original file. Built only with USE_TFLM.
#ifdef USE_TFLM

#include "person_detect_model_data.h"

// Keep model aligned to 8 bytes to guarantee aligned 64-bit accesses.
alignas(8) const unsigned char g_person_detect_model_data[] = {{
{body}
}};
const int g_person_detect_model_data_len = {n};
#endif  // USE_TFLM
"""


def write_c_array(data):
    data = bytes(data)
    rows = [", ".join(f"0x{b:02x}" for b in data[i:i + 13]) + "," for i in range(0, len(data), 13)]
    return C_TEMPLATE.format(body="\n".join("    " + r for r in rows), n=len(data))


def read_c_array(text):
    """Model bytes from a person_detect_model_data.cpp file."""
    body = text[text.index("g_person_detect_model_data[]"):]
    body = body[body.index("{") + 1:body.index("}")]
    data = bytes(int(v, 16) for v in re.findall(r"0x([0-9a-fA-F]{2})", body))
    m = re.search(r"g_person_detect_model_data_len\s*=\s*(\d+)", text)
    if m and int(m.group(1)) != len(data):
        raise ValueError(f"length mismatch: {m.group(1)} declared, {len(data)} found")
    return data


# ---------- .tflite flatbuffer ----------

OP_NAMES = {0: "ADD", 1: "AVERAGE_POOL_2D", 2: "CONCATENATION", 3: "CONV_2D", 4: "DEPTHWISE_CONV_2D",
            6: "DEQUANTIZE", 9: "FULLY_CONNECTED", 14: "LOGISTIC", 17: "MAX_POOL_2D", 18: "MUL", 19: "RELU",
            21: "RELU6", 22: "RESHAPE", 25: "SOFTMAX", 34: "PAD", 39: "TRANSPOSE", 40: "MEAN", 41: "SUB",
            43: "SQUEEZE", 45: "STRIDED_SLICE", 47: "EXP", 53: "CAST", 56: "ARG_MAX", 60: "PADV2",
            74: "SUM", 76: "SHAPE", 77: "POW", 80: "REDUCE_MAX", 83: "PACK", 97: "HARD_SWISH", 114: "QUANTIZE"}
TYPE_BYTES = {0: 4, 1: 2, 2: 4, 3: 1, 4: 8, 6: 1, 7: 2, 9: 1, 10: 8}  # float32 f16 int32 uint8 int64 bool int16 int8 f64


class _Table:
    def __init__(self, buf, pos):
        self.buf, self.pos = buf, pos
        self.vt = pos - struct.unpack_from("<i", buf, pos)[0]
        self.vt_len = struct.unpack_from("<H", buf, self.vt)[0]

    def field_pos(self, index):
        slot = 4 + 2 * index
        if slot >= self.vt_len:
            return None
        off = struct.unpack_from("<H", self.buf, self.vt + slot)[0]
        return self.pos + off if off else None

    def scalar(self, index, fmt, default=0):
        p = self.field_pos(index)
        return struct.unpack_from(fmt, self.buf, p)[0] if p is not None else default

    def _ref(self, index):
        p = self.field_pos(index)
        return None if p is None else p + struct.unpack_from("<I", self.buf, p)[0]

    def table(self, index):
        p = self._ref(index)
        return None if p is None else _Table(self.buf, p)

    def vector(self, index):
        """(element start, count) or (None, 0)."""
        p = self._ref(index)
        if p is None:
            return None, 0
        return p + 4, struct.unpack_from("<I", self.buf, p)[0]

    def tables(self, index):
        start, n = self.vector(index)
        return [_Table(self.buf, start + 4 * i + struct.unpack_from("<I", self.buf, start + 4 * i)[0])
                for i in range(n)]

    def ints(self, index):
        start, n = self.vector(index)
        return list(struct.unpack_from(f"<{n}i", self.buf, start)) if n else []


def _root(buf):
    return _Table(buf, struct.unpack_from("<I", buf, 0)[0])


def op_names(model):
    """Builtin op names used by the model's operators."""
    root = _root(bytes(model))
    codes = []
    for oc in root.tables(1):
        code = max(oc.scalar(0, "<b"), oc.scalar(3, "<i"))
        codes.append(OP_NAMES.get(code, f"BUILTIN_{code}"))
    used = {op.scalar(0, "<I") for sg in root.tables(2) for op in sg.tables(3)}
    return sorted({codes[i] for i in used})


def patch_quantized_dimension(model):
    """Set QuantizationParameters.quantized_dimension to 0 where it is >= the tensor rank.

    Old converters wrote out-of-range values that modern runtimes reject. Returns (patched bytes, count)."""
    buf = bytearray(model)
    count = 0
    for sg in _root(bytes(buf)).tables(2):
        for t in sg.tables(0):
            q = t.table(4)
            if q is None:
                continue
            p = q.field_pos(6)
            if p is not None and struct.unpack_from("<i", buf, p)[0] >= len(t.ints(0)):
                struct.pack_into("<i", buf, p, 0)
                count += 1
    return bytes(buf), count


def arena_estimate(model):
    """Rough lower bound of the TFLM arena (bytes): peak of simultaneously live activation tensors."""
    root = _root(bytes(model))
    buffers = root.tables(4)
    sg = root.tables(2)[0]
    tensors = sg.tables(0)

    def is_const(i):
        b = tensors[i].scalar(2, "<I")
        return b < len(buffers) and buffers[b].vector(0)[1] > 0

    def size(i):
        n = 1
        for d in tensors[i].ints(0):
            n *= max(d, 1)
        return n * TYPE_BYTES.get(tensors[i].scalar(1, "<b"), 4)

    ops = sg.tables(3)
    first, last = {}, {}
    for i in sg.ints(1):
        first[i] = -1
    for k, op in enumerate(ops):
        for i in op.ints(1) + op.ints(2):
            if i >= 0 and not is_const(i):
                first.setdefault(i, k)
                last[i] = k
    for i in sg.ints(2):
        last[i] = len(ops)
    peak = 0
    for k in range(len(ops)):
        peak = max(peak, sum(size(i) for i in first if first[i] <= k <= last.get(i, first[i])))
    return peak


def input_quant(model):
    """(scale, zero_point) of the first input tensor."""
    root = _root(bytes(model))
    sg = root.tables(2)[0]
    q = sg.tables(0)[sg.ints(1)[0]].table(4)
    s0, ns = q.vector(2)
    z0, nz = q.vector(3)
    scale = struct.unpack_from("<f", root.buf, s0)[0] if ns else 0.0
    zp = struct.unpack_from("<q", root.buf, z0)[0] if nz else 0
    return scale, zp


# ---------- interpreter ----------

def load_interpreter(model):
    try:
        import tensorflow as tf
        make = tf.lite.Interpreter
    except ImportError:
        from ai_edge_litert.interpreter import Interpreter as make
    it = make(model_content=bytes(model))
    it.allocate_tensors()
    return it


def person_probs(interp, crops):
    """P(person) per 96x96 uint8 crop, fed and read exactly like the firmware."""
    inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
    scale, zp = out["quantization"]
    probs = []
    for c in crops:
        interp.set_tensor(inp["index"], to_model_input(c).reshape(inp["shape"]))
        interp.invoke()
        o = interp.get_tensor(out["index"]).reshape(-1).astype(np.float32)
        none, person = (o[0] - zp) * scale, (o[1] - zp) * scale
        s = none + person
        probs.append(person / s if s > 0 else 0.0)
    return np.array(probs, np.float32)


def threshold_metrics(probs, labels, thresholds=(0.5, 0.55, 0.65, 0.85)):
    labels = np.asarray(labels).astype(bool)
    out = {}
    for t in thresholds:
        pred = np.asarray(probs) >= t
        tp, fp, fn = int((pred & labels).sum()), int((pred & ~labels).sum()), int((~pred & labels).sum())
        out[str(t)] = {"precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / (tp + fn) if tp + fn else 0.0,
                       "accuracy": float((pred == labels).mean()) if len(labels) else 0.0}
    return out


def load_crops(folder):
    """(uint8 crops N x 96 x 96, labels 0/1) from folder/{background,person}/*.png."""
    from pathlib import Path

    from PIL import Image
    xs, ys = [], []
    for label, name in enumerate(("background", "person")):
        for p in sorted((Path(folder) / name).glob("*.png")):
            xs.append(np.asarray(Image.open(p).convert("L"), np.uint8))
            ys.append(label)
    x = np.stack(xs) if xs else np.zeros((0, MODEL_SIZE, MODEL_SIZE), np.uint8)
    return x, np.array(ys, np.int32)
