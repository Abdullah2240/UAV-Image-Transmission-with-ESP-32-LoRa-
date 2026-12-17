"""Train the on-camera person detector: one pass over the whole frame, a box of the right size per person.

    python detector/esp/train_det.py --cache <dir with train.npz/val.npz from the cache step> --epochs 20
    python detector/esp/train_det.py --cache ... --epochs 1 --steps 30      # quick trial

Replaces the four quarters + 96x96 person/not-person checks (detector_tflm.cpp). Input: the VGA frame shrunk to
160x120 grey, int8 (grey - 128; scale 1/127.5, zero point -1, as the classifier). Two output grids, both raw int8:
stride 8 (20x15) for people up to ~40 px tall in the input, stride 16 (10x8) for bigger, closer people. Per cell:
objectness logit, x and y offset logits inside the cell, log width and log height over the head's anchor. The
firmware applies the sigmoid and exp (vision::decode_grid). Only CONV_2D and DEPTHWISE_CONV_2D: no new op for the
firmware to register.

Writes detector/results/esp_det/{model.tflite, person_det_model_data.cpp, metrics.json, model.keras}.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import det_common as D
from esp_common import arena_estimate, input_quant, op_names, to_float_input

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 1.5
# (depthwise stride, pointwise filters at width 1); the stride-8 head reads after block 6, the stride-16 head at the end
BLOCKS = [(2, 16), (1, 24), (2, 32), (1, 32), (1, 48), (2, 64), (1, 64), (1, 96), (1, 96)]
S8_AFTER = 4  # index of the last block at stride 8


def ch(n):
    return max(8, int(n * WIDTH + 4) // 8 * 8)


def build_model(keras):
    L = keras.layers
    x = inp = keras.Input((D.IN_H, D.IN_W, 1), name="frame")

    def bn_relu(x, name):
        return L.ReLU(6.0, name=name + "_relu")(L.BatchNormalization(name=name + "_bn")(x))

    x = bn_relu(L.Conv2D(8, 3, strides=2, padding="same", use_bias=False, name="conv1")(x), "conv1")
    heads = []
    for i, (s, f) in enumerate(BLOCKS):
        x = bn_relu(L.DepthwiseConv2D(3, strides=s, padding="same", use_bias=False, name=f"dw{i}")(x), f"dw{i}")
        x = bn_relu(L.Conv2D(ch(f), 1, use_bias=False, name=f"pw{i}")(x), f"pw{i}")
        if i == S8_AFTER or i == len(BLOCKS) - 1:
            name = "s8" if i == S8_AFTER else "s16"
            h = bn_relu(L.DepthwiseConv2D(3, padding="same", use_bias=False, name=name + "_dw")(x), name + "_dw")
            heads.append(L.Conv2D(5, 1, name=name)(h))
    return keras.Model(inp, heads)


def macs(model, keras):
    total = 0
    for layer in model.layers:
        if isinstance(layer, keras.layers.DepthwiseConv2D):
            _, h, w, c = layer.output.shape
            total += h * w * c * layer.kernel_size[0] * layer.kernel_size[1]
        elif isinstance(layer, keras.layers.Conv2D):
            _, h, w, c = layer.output.shape
            total += h * w * c * layer.kernel_size[0] * layer.kernel_size[1] * layer.input.shape[-1]
    return total


def old_classifier_macs(keras):
    """MACs of the classifier the firmware runs now (MobileNetV1 0.25, 96x96 grey), for the speed estimate."""
    import train_esp
    return macs(train_esp.build_model(keras), keras)


# ---------------------------------------------------------------- data

def augment(img, boxes, rng):
    """192x144 grey letterboxed picture -> 160x120 input with random zoom, shift, flip, blur, light; boxes follow."""
    H, W = img.shape
    base = min(D.IN_W / W, D.IN_H / H)
    k = base * float(np.exp(rng.uniform(np.log(0.55), np.log(1.8))))
    cx, cy = W / 2 + rng.uniform(-0.35, 0.35) * W, H / 2 + rng.uniform(-0.35, 0.35) * H
    if k * W <= D.IN_W:  # zoomed out: keep the picture inside the frame
        cx = W / 2 + rng.uniform(-1, 1) * (D.IN_W / k - W) / 2
        cy = H / 2 + rng.uniform(-1, 1) * max(0.0, D.IN_H / k - H) / 2
    flip = rng.random() < 0.5
    # output pixel (u, v) <- source (a*u + c, e*v + f)
    a, e = 1 / k, 1 / k
    c, f = cx - D.IN_W / 2 / k, cy - D.IN_H / 2 / k
    if flip:
        a, c = -a, cx + D.IN_W / 2 / k
    out = Image.fromarray(img).transform((D.IN_W, D.IN_H), Image.AFFINE, (a, 0, c, 0, e, f), Image.BILINEAR,
                                         fillcolor=128)
    if rng.random() < 0.5:
        out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.3)))
    x = np.asarray(out, np.float32)
    x = (x - 128) * rng.uniform(0.6, 1.4) + 128 + rng.uniform(-40, 40)            # contrast, brightness
    if rng.random() < 0.25:                                                        # a ceiling light's glare
        yy, xx = np.mgrid[0:D.IN_H, 0:D.IN_W]
        gx, gy, r = rng.uniform(0, D.IN_W), rng.uniform(0, D.IN_H * 0.6), rng.uniform(10, 45)
        x += 255 * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * r * r))
    x += rng.normal(0, rng.uniform(0, 6), x.shape)                                 # sensor noise
    x = np.clip(x, 0, 255).astype(np.uint8)
    if len(boxes):
        b = boxes.copy()
        b[:, [0, 2]] = (b[:, [0, 2]] - c) / a
        b[:, [1, 3]] = (b[:, [1, 3]] - f) / e
        if flip:
            b[:, [0, 2]] = b[:, [2, 0]]
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        cl = b.copy()
        cl[:, [0, 2]] = cl[:, [0, 2]].clip(0, D.IN_W)
        cl[:, [1, 3]] = cl[:, [1, 3]].clip(0, D.IN_H)
        vis = (cl[:, 2] - cl[:, 0]).clip(0) * (cl[:, 3] - cl[:, 1]).clip(0)
        boxes = cl[vis >= 0.35 * np.maximum(area, 1e-6)]
    return x, boxes


class Batches:
    """Balanced batches: half from the water pictures (AFO), half from everyday photos (COCO), built in threads."""

    def __init__(self, cache, batch, steps, seed, workers=5):
        self.x, self.n, self.src = cache["x"], cache["n"], cache["src"]
        self.off = np.concatenate([[0], np.cumsum(self.n)])
        self.boxes = cache["boxes"]
        self.by_src = [np.nonzero(self.src == s)[0] for s in (0, 1)]
        self.batch, self.steps, self.seed, self.workers = batch, steps, seed, workers

    def _one(self, i, rng):
        img, b = augment(self.x[i], self.boxes[self.off[i]:self.off[i + 1]], rng)
        return to_float_input(img)[..., None], D.make_targets(b)

    def epoch(self, ep):
        import queue
        q = queue.Queue(maxsize=8)
        todo = list(range(self.steps))
        lock = threading.Lock()

        def work(wid):
            rng = np.random.default_rng((self.seed, ep, wid))
            while True:
                with lock:
                    if not todo:
                        return
                    todo.pop()
                idx = np.concatenate([rng.choice(s, self.batch // 2) for s in self.by_src])
                items = [self._one(i, rng) for i in idx]
                q.put((np.stack([a for a, _ in items]), [np.stack([t[h] for _, t in items]) for h in range(2)]))

        ts = [threading.Thread(target=work, args=(w,), daemon=True) for w in range(self.workers)]
        for t in ts:
            t.start()
        for _ in range(self.steps):
            yield q.get()


def make_loss(tf):
    def loss(y_true, y_pred):
        obj, w = y_true[..., 0], y_true[..., 5]
        logit = y_pred[..., 0]
        p = tf.sigmoid(logit)
        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=obj, logits=logit)
        pt = obj * p + (1 - obj) * (1 - p)
        alpha = obj * 0.5 + (1 - obj) * 0.5
        focal = alpha * (1 - pt) ** 2 * bce * w
        npos = tf.maximum(tf.reduce_sum(obj), 1.0)
        xy = tf.abs(tf.sigmoid(y_pred[..., 1:3]) - y_true[..., 1:3])
        wh = tf.abs(y_pred[..., 3:5] - y_true[..., 3:5])
        box = tf.reduce_sum((tf.reduce_sum(xy, -1) * 2 + tf.reduce_sum(wh, -1)) * obj)
        return (tf.reduce_sum(focal) + box) / npos
    return loss


# ---------------------------------------------------------------- export

def convert(tf, model, frames):
    def representative():
        for g in (0, 255):  # pin the input range to [-1, 1]: scale 1/127.5, zero point -1
            yield [to_float_input(np.full((1, D.IN_H, D.IN_W, 1), g, np.uint8))]
        for f in frames:
            yield [to_float_input(f)[None, ..., None]]

    import tempfile
    tmp = tempfile.mkdtemp()
    model.export(tmp, verbose=False)  # Keras 3: through a SavedModel, so the weights are frozen into the model
    conv = tf.lite.TFLiteConverter.from_saved_model(tmp)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


C_TEMPLATE = """// Person detector for the camera (160x120 grey int8 in; two raw int8 grids out: stride 8 and stride 16, five
// values per cell), trained by detector/esp/train_det.py. Built only with USE_TFDET.
#ifdef USE_TFDET

#include "person_det_model_data.h"

alignas(16) const unsigned char g_person_det_model_data[] = {{
{body}
}};
const int g_person_det_model_data_len = {n};
#endif  // USE_TFDET
"""


def write_c_array(data):
    rows = [", ".join(f"0x{b:02x}" for b in data[i:i + 13]) + "," for i in range(0, len(data), 13)]
    return C_TEMPLATE.format(body="\n".join("    " + r for r in rows), n=len(data))


def tflite_heads(interp, frame_u8):
    """Runs the int8 model like the firmware: returns the two grids dequantized, stride 8 first."""
    inp = interp.get_input_details()[0]
    interp.set_tensor(inp["index"], (frame_u8.astype(np.int16) - 128).astype(np.int8)[None, ..., None])
    interp.invoke()
    outs = []
    for o in interp.get_output_details():
        s, zp = o["quantization"]
        outs.append((interp.get_tensor(o["index"])[0].astype(np.float32) - zp) * s)
    return sorted(outs, key=lambda a: -a.shape[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--out", default=str(ROOT / "results" / "esp_det"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps", type=int, default=300, help="batches per epoch")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-at", default="", help="HH:MM: stop training then (local time) and export what there is")
    ap.add_argument("--init", default="", help="model.keras to continue training from")
    ap.add_argument("--describe", action="store_true", help="print size and speed estimate, then stop")
    a = ap.parse_args()

    import tensorflow as tf
    import keras
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras.utils.set_random_seed(a.seed)
    model = keras.models.load_model(a.init, compile=False) if a.init else build_model(keras)
    m_new, m_old = macs(model, keras), old_classifier_macs(keras)
    print(f"params {model.count_params():,}  MACs {m_new / 1e6:.2f} M per frame; old classifier {m_old / 1e6:.2f} M per "
          f"check -> estimated {103 * m_new / m_old:.0f} ms per frame on the board (old: 103 ms per check, 5-7 checks)")
    train = np.load(a.cache / "train.npz")
    if a.describe:
        tfl = convert(tf, model, train["x"][:20, 12:132, 16:176])
        print(f"int8 flatbuffer {len(tfl):,} B, arena estimate {arena_estimate(tfl):,} B, ops {op_names(tfl)}")
        return

    batches = Batches(train, a.batch, a.steps, a.seed)
    sched = keras.optimizers.schedules.CosineDecay(a.lr, max(1, a.epochs * a.steps), alpha=0.05)  # --epochs 0: export only
    opt = keras.optimizers.Adam(sched)
    loss = make_loss(tf)

    @tf.function
    def step(x, t8, t16):
        with tf.GradientTape() as tape:
            p8, p16 = model(x, training=True)
            l8, l16 = loss(t8, p8), loss(t16, p16)
            total = l8 + l16
        g = tape.gradient(total, model.trainable_variables)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return l8, l16

    t0 = time.time()
    stop = None
    if a.stop_at:
        import datetime as dt
        hh, mm = map(int, a.stop_at.split(":"))
        now = dt.datetime.now()
        stop = now.replace(hour=hh, minute=mm, second=0).timestamp()
    done_epochs = 0
    for ep in range(a.epochs):
        if stop and time.time() + (time.time() - t0) / max(ep, 1) > stop:
            print(f"stopping before epoch {ep + 1}: it would end after {a.stop_at}", flush=True)
            break
        te, s8, s16 = time.time(), 0.0, 0.0
        for k, (x, (t8, t16)) in enumerate(batches.epoch(ep)):
            l8, l16 = step(tf.constant(x), tf.constant(t8), tf.constant(t16))
            s8, s16 = s8 + float(l8), s16 + float(l16)
        print(f"epoch {ep + 1}/{a.epochs}: loss s8 {s8 / a.steps:.3f} s16 {s16 / a.steps:.3f}  "
              f"{time.time() - te:.0f} s (total {(time.time() - t0) / 60:.1f} min)", flush=True)
        done_epochs = ep + 1
        Path(a.out).mkdir(parents=True, exist_ok=True)
        model.save(str(Path(a.out) / "model.keras"))  # checkpoint: a power cut loses at most one epoch

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out / "model.keras"))
    val = np.load(a.cache / "val.npz")
    rng = np.random.default_rng(a.seed)
    calib = train["x"][rng.choice(len(train["x"]), 300, replace=False), 12:132, 16:176]
    tfl = convert(tf, model, calib)
    ops = op_names(tfl)
    scale, zp = input_quant(tfl)
    (out / "model.tflite").write_bytes(tfl)
    (out / "person_det_model_data.cpp").write_text(write_c_array(tfl), newline="\n")
    info = {"params": int(model.count_params()), "macs": int(m_new), "old_classifier_macs": int(m_old),
            "est_ms_per_frame": round(103 * m_new / m_old), "flatbuffer_bytes": len(tfl),
            "arena_estimate_bytes": int(arena_estimate(tfl)), "ops": ops, "input_scale": scale,
            "input_zero_point": int(zp), "epochs": done_epochs, "epochs_planned": a.epochs, "steps": a.steps, "batch": a.batch,
            "train_minutes": round((time.time() - t0) / 60, 1), "val_pictures": int(len(val["x"]))}
    (out / "model_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
