"""Train the on-camera person detector: one pass over the whole frame, a box of the right size per person.

    python detector/esp/train_det.py --cache <dir with train.npz/val.npz from the cache step> --epochs 20
    python detector/esp/train_det.py --cache ... --epochs 1 --steps 30      # quick trial

Replaces the four quarters + 96x96 person/not-person checks (detector_tflm.cpp). Input: the VGA frame shrunk to
160x120 grey, int8 (grey - 128; scale 1/127.5, zero point -1, as the classifier). Three output grids, all raw int8:
stride 8 (20x15) for people up to ~48 px tall in the input, stride 16 (10x8) for 32-96 px, stride 32 (5x4, after two
more blocks, so it sees a whole close person) for 80 px and up; the bands overlap (det_common.HEADS). Per cell:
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
BLOCKS = [(2, 16), (1, 24), (2, 32), (1, 32), (1, 48), (2, 64), (1, 64), (1, 96), (1, 96), (2, 96), (1, 96)]
HEAD_AFTER = {4: "s8", 8: "s16", 10: "s32"}  # block index -> head reading its output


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
        if i in HEAD_AFTER:
            name = HEAD_AFTER[i]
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

def augment(img, boxes, rng, closeup=0.0, camera=0.0, zoom=(0.55, 1.8)):
    """192x144 grey letterboxed picture -> (160x120 input, boxes); see augment_full."""
    x, b, _ = augment_full(img, boxes, rng, closeup, camera, zoom)
    return x, b


def camera_look(x, rng):
    """Float 160x120 grey -> what the ESP32-CAM indoors makes of it: dim or dark exposure, a strong ceiling light's
    glare, motion or focus blur, JPEG blocks and sensor noise (each at random)."""
    if rng.random() < 0.5:                                                         # dim / dark exposure
        x = 255 * (np.clip(x, 0, 255) / 255) ** rng.uniform(1.2, 2.5) * rng.uniform(0.35, 0.9)
    if rng.random() < 0.5:                                                         # glare, burnt out in the middle
        yy, xx = np.mgrid[0:D.IN_H, 0:D.IN_W]
        for _ in range(rng.integers(1, 3)):
            gx, gy, r = rng.uniform(0, D.IN_W), rng.uniform(-10, D.IN_H * 0.5), rng.uniform(6, 28)
            sx = r * rng.uniform(1.0, 2.0)
            x = x + rng.uniform(150, 350) * np.exp(-((xx - gx) ** 2 / (2 * sx * sx) + (yy - gy) ** 2 / (2 * r * r)))
    img = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    if rng.random() < 0.4:                                                         # blur: focus or motion
        if rng.random() < 0.5:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.8, 2.5)))
        else:                                                                      # motion: shifted copies
            arr, n = np.asarray(img, np.float32), int(rng.integers(3, 8))
            dx, dy = (1, 0) if rng.random() < 0.6 else (0, 1)
            img = Image.fromarray((sum(np.roll(arr, (i * dy, i * dx), (0, 1)) for i in range(n)) / n).astype(np.uint8))
    if rng.random() < 0.4:                                                         # JPEG blocks (the 640x480 frame)
        import io
        big = img.resize((640, 480), Image.BILINEAR)
        buf = io.BytesIO()
        big.save(buf, "JPEG", quality=int(rng.integers(8, 35)))
        img = Image.open(buf).convert("L").reduce(4)
    x = np.asarray(img, np.float32)
    return x + rng.normal(0, rng.uniform(1, 8), x.shape)


def augment_full(img, boxes, rng, closeup=0.0, camera=0.0, zoom=(0.55, 1.8)):
    """192x144 grey letterboxed picture -> 160x120 input with random zoom, shift, flip, blur, light; boxes follow.
    Returns (input, boxes of people visible enough to learn, boxes of people mostly cut off: not taught either way).

    closeup: chance of zooming onto one person (at least 16 px tall in the source) so they fill 30-100% of the
    frame height, like someone right in front of the camera; a third of those show only the head and shoulders, and
    the person may be cut off by the frame edge.
    camera: chance of the ESP32-CAM's indoor look (camera_look).
    zoom: random zoom range (1 = the picture fills the input); the camera's own frames never show grey bands."""
    H, W = img.shape
    base = min(D.IN_W / W, D.IN_H / H)
    k = base * float(np.exp(rng.uniform(np.log(zoom[0]), np.log(zoom[1]))))
    cx, cy = W / 2 + rng.uniform(-0.35, 0.35) * W, H / 2 + rng.uniform(-0.35, 0.35) * H
    tall = np.nonzero(boxes[:, 3] - boxes[:, 1] >= 16)[0] if len(boxes) else []
    if len(tall) and rng.random() < closeup:
        x0, y0, x1, y1 = boxes[rng.choice(tall)]
        bh = y1 - y0
        if rng.random() < 0.33:  # head and shoulders: the top ~40% of the person fills the frame
            part = rng.uniform(0.3, 0.5)
            k = rng.uniform(0.6, 1.0) * D.IN_H / (part * bh)
            cx = (x0 + x1) / 2 + rng.uniform(-0.25, 0.25) * D.IN_W / k
            cy = y0 + part * bh / 2 + rng.uniform(-0.1, 0.25) * D.IN_H / k
        else:
            k = rng.uniform(0.3, 1.0) * D.IN_H / bh
            cx = (x0 + x1) / 2 + rng.uniform(-0.45, 0.45) * D.IN_W / k  # may be cut off at the side
            cy = (y0 + y1) / 2 + rng.uniform(-0.3, 0.3) * D.IN_H / k
        k = min(k, 8 * base)
    elif k * W <= D.IN_W:  # zoomed out: keep the picture inside the frame
        cx = W / 2 + rng.uniform(-1, 1) * (D.IN_W / k - W) / 2
        cy = H / 2 + rng.uniform(-1, 1) * max(0.0, D.IN_H / k - H) / 2
    elif zoom[0] >= 0.9:  # a camera frame: keep the view inside it (no grey bands)
        hw, hh = D.IN_W / 2 / k, D.IN_H / 2 / k
        cx = float(np.clip(cx, min(hw, W / 2), max(W - hw, W / 2)))
        cy = float(np.clip(cy, min(hh, H / 2), max(H - hh, H / 2)))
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
    if rng.random() < camera:
        x = camera_look(x, rng)
    else:
        if rng.random() < 0.25:                                                    # a ceiling light's glare
            yy, xx = np.mgrid[0:D.IN_H, 0:D.IN_W]
            gx, gy, r = rng.uniform(0, D.IN_W), rng.uniform(0, D.IN_H * 0.6), rng.uniform(10, 45)
            x += 255 * np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * r * r))
        x += rng.normal(0, rng.uniform(0, 6), x.shape)                             # sensor noise
    x = np.clip(x, 0, 255).astype(np.uint8)
    ignore = np.zeros((0, 4), np.float32)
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
        frac = vis / np.maximum(area, 1e-6)
        # A person filling the frame stays a person even if most of them is outside (head and shoulders).
        keep = (frac >= 0.35) | ((frac >= 0.12) & (cl[:, 3] - cl[:, 1] >= 0.5 * D.IN_H))
        ignore = cl[~keep & (vis > 0)]
        boxes = cl[keep]
    return x, boxes, ignore


class Source:
    """Pictures of one kind (192x144 grey + boxes), how many go in each batch, and how they are augmented."""

    def __init__(self, name, x, boxes_per_pic, per_batch, closeup=0.0, camera=0.0, zoom=(0.55, 1.8)):
        self.name, self.x, self.boxes, self.per_batch = name, x, boxes_per_pic, per_batch
        self.closeup, self.camera, self.zoom = closeup, camera, zoom


def cache_pools(cache, batch, closeup=0.5, camera=0.0, extra=None, mix=None):
    """Sources from the sar-practice cache (src 0 = AFO water, 1 = COCO everyday) and, with `extra`
    (make_camera_set.py), the camera's own labelled frames (`cam_*`) and empty camera views (`neg_x`).
    mix: share of each batch per source (water, everyday, camera, empty); default half water, half everyday."""
    off = np.concatenate([[0], np.cumsum(cache["n"])])
    per = [cache["boxes"][off[i]:off[i + 1]] for i in range(len(cache["n"]))]
    idx = [np.nonzero(cache["src"] == s)[0] for s in (0, 1)]
    mix = mix or (0.5, 0.5, 0.0, 0.0)
    counts = [int(round(m * batch)) for m in mix]
    counts[1] += batch - sum(counts)
    pools = [Source("water", cache["x"][idx[0]], [per[i] for i in idx[0]], counts[0], 0.0, camera * 0.3),
             Source("everyday", cache["x"][idx[1]], [per[i] for i in idx[1]], counts[1], closeup, camera)]
    if extra is not None and counts[2]:
        o = np.concatenate([[0], np.cumsum(extra["cam_n"])])
        pools.append(Source("camera", extra["cam_x"], [extra["cam_boxes"][o[i]:o[i + 1]] for i in range(len(extra["cam_n"]))],
                          counts[2], 0.2, 0.3, (0.95, 1.6)))
    if extra is not None and counts[3]:
        pools.append(Source("empty", extra["neg_x"], [np.zeros((0, 4), np.float32)] * len(extra["neg_x"]), counts[3], 0.0, 0.5, (0.95, 1.6)))
    return [p for p in pools if p.per_batch]


class Batches:
    """Batches mixed from the pools in fixed shares (default half water, half everyday), built in threads."""

    def __init__(self, pools, batch, steps, seed, workers=5, n_heads=len(D.HEADS)):
        self.pools = pools
        self.batch, self.steps, self.seed, self.workers = batch, steps, seed, workers
        self.n_heads = n_heads

    def _one(self, pool, i, rng):
        img, b, ign = augment_full(pool.x[i], pool.boxes[i], rng, pool.closeup, pool.camera, pool.zoom)
        return to_float_input(img)[..., None], D.make_targets(b, self.n_heads, ign)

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
                items = [self._one(p, i, rng) for p in self.pools for i in rng.choice(len(p.x), p.per_batch)]
                q.put((np.stack([a for a, _ in items]), [np.stack([t[h] for _, t in items]) for h in range(self.n_heads)]))

        ts = [threading.Thread(target=work, args=(w,), daemon=True) for w in range(self.workers)]
        for t in ts:
            t.start()
        for _ in range(self.steps):
            yield q.get()


def stop_time(hhmm: str, now):
    """'HH:MM' -> the next such moment after `now` (a datetime): tomorrow if that time today has passed."""
    import datetime as dt
    hh, mm = map(int, hhmm.split(":"))
    stop = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    return stop + dt.timedelta(days=1) if stop <= now else stop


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


C_TEMPLATE = """// Person detector for the camera (160x120 grey int8 in; raw int8 grids out: stride 8, 16 (and 32), five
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
    """Runs the int8 model like the firmware: returns the grids dequantized, finest (stride 8) first."""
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
    ap.add_argument("--workers", type=int, default=5, help="threads building batches")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stop-at", default="", help="HH:MM: stop training then (local time) and export what there is")
    ap.add_argument("--init", default="", help="model.keras to continue training from")
    ap.add_argument("--warm", default="", help="model.keras to copy matching layers from into a fresh model")
    ap.add_argument("--closeup", type=float, default=0.5, help="share of everyday photos zoomed onto one person")
    ap.add_argument("--camera-look", type=float, default=0.0,
                    help="share of everyday pictures given the ESP32-CAM's indoor look (water: 0.3 of that)")
    ap.add_argument("--extra", type=Path, help="npz from make_camera_set.py: the camera's labelled frames and empty views")
    ap.add_argument("--mix", default="", help="batch shares water,everyday,camera,empty, e.g. 0.42,0.40,0.10,0.08")
    ap.add_argument("--min-battery", type=int, default=0, help="stop when on battery, or charging below this %%")
    ap.add_argument("--describe", action="store_true", help="print size and speed estimate, then stop")
    a = ap.parse_args()

    import tensorflow as tf
    import keras
    tf.config.threading.set_intra_op_parallelism_threads(a.threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    keras.utils.set_random_seed(a.seed)
    model = keras.models.load_model(a.init, compile=False) if a.init else build_model(keras)
    if a.warm:
        old = {layer.name: layer for layer in keras.models.load_model(a.warm, compile=False).layers}
        n = 0
        for layer in model.layers:
            src = old.get(layer.name)
            if src is not None and [w.shape for w in src.get_weights()] == [w.shape for w in layer.get_weights()]:
                layer.set_weights(src.get_weights())
                n += 1
        print(f"warm start: {n} of {len(model.layers)} layers copied from {a.warm}")
    m_new, m_old = macs(model, keras), old_classifier_macs(keras)
    print(f"params {model.count_params():,}  MACs {m_new / 1e6:.2f} M per frame; old classifier {m_old / 1e6:.2f} M per "
          f"check -> estimated {103 * m_new / m_old:.0f} ms per frame on the board (old: 103 ms per check, 5-7 checks)")
    train = np.load(a.cache / "train.npz")
    if a.describe:
        tfl = convert(tf, model, train["x"][:20, 12:132, 16:176])
        print(f"int8 flatbuffer {len(tfl):,} B, arena estimate {arena_estimate(tfl):,} B, ops {op_names(tfl)}")
        return

    n_heads = len(model.outputs)  # 2 for the committed model, 3 for a fresh one
    extra = np.load(a.extra) if a.extra else None
    mix = tuple(float(v) for v in a.mix.split(",")) if a.mix else None
    pools = cache_pools(train, a.batch, a.closeup, a.camera_look, extra, mix)
    print("batch: " + ", ".join(f"{p.per_batch} {p.name} (of {len(p.x)})" for p in pools), flush=True)
    batches = Batches(pools, a.batch, a.steps, a.seed, workers=a.workers, n_heads=n_heads)
    sched = keras.optimizers.schedules.CosineDecay(a.lr, max(1, a.epochs * a.steps), alpha=0.05)  # --epochs 0: export only
    opt = keras.optimizers.Adam(sched)
    loss = make_loss(tf)

    @tf.function
    def step(x, targets):
        with tf.GradientTape() as tape:
            preds = model(x, training=True)
            losses = [loss(t, p) for t, p in zip(targets, preds)]
            total = tf.add_n(losses)
        g = tape.gradient(total, model.trainable_variables)
        opt.apply_gradients(zip(g, model.trainable_variables))
        return losses

    def power_ok():
        if not a.min_battery:
            return True
        import re
        import subprocess
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        pct = int(re.search(r"(\d+)%", out).group(1)) if re.search(r"(\d+)%", out) else 100
        if "AC Power" not in out or pct <= a.min_battery:
            print(f"stopping: power ({pct}%, {'AC' if 'AC Power' in out else 'battery'})", flush=True)
            return False
        return True

    t0 = time.time()
    stop = None
    if a.stop_at:
        import datetime as dt
        stop = stop_time(a.stop_at, dt.datetime.now()).timestamp()
        print(f"will stop before an epoch that would end after {dt.datetime.fromtimestamp(stop):%a %H:%M}", flush=True)
    done_epochs = 0
    for ep in range(a.epochs):
        if stop and time.time() + (time.time() - t0) / max(ep, 1) > stop:
            print(f"stopping before epoch {ep + 1}: it would end after {a.stop_at}", flush=True)
            break
        if not power_ok():
            break
        te, sums = time.time(), np.zeros(n_heads)
        for k, (x, targets) in enumerate(batches.epoch(ep)):
            sums += [float(v) for v in step(tf.constant(x), [tf.constant(t) for t in targets])]
        print(f"epoch {ep + 1}/{a.epochs}: loss " + " ".join(f"s{st} {v / a.steps:.3f}" for (st, _, _), v in zip(D.HEADS, sums)) + "  "
              f"{time.time() - te:.0f} s (total {(time.time() - t0) / 60:.1f} min)", flush=True)
        done_epochs = ep + 1
        Path(a.out).mkdir(parents=True, exist_ok=True)
        model.save(str(Path(a.out) / "model.keras"))  # checkpoint: a power cut loses at most one epoch

    if done_epochs == 0 and not a.init:
        # Nothing trained (stopped at once by --stop-at or power): never overwrite a good model with random weights.
        raise SystemExit("no epoch ran and no --init model: nothing exported")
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
