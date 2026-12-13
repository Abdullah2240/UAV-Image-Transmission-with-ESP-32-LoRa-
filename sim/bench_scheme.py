"""Benchmark of whole ROI transmission schemes, emulating the drone's ROI geometry exactly.

The drone scales the person to ROI_PERSON_PX tall and cuts a grid of 32x32 tiles around them. This script
compares what goes over the air for one person under each scheme:

  S0 grey pad   : person in the top-left of the grid, rest flat grey (firmware before 11 Dec)
  S1 context    : every tile in colour at quality q, filled with the scene (firmware of 11 Dec)
  S2 fg-weighted: tiles touching the person in colour at q, other tiles in colour at Q_BG
  S3 fg+grey bg : tiles touching the person in colour at q, other tiles in GREY at Q_BG ("colour where it matters")
  S4 all grey   : every tile grey (luma only) at q, scene filled: for weak links
  T  thumbnail  : one 32x32 grey tile, person ~28 px tall, sent right after the detection (first look)

Metrics per scheme: bytes, LoRa packets, SF7 and SF10 airtime, SSIM inside the person box,
YOLO person confidence on the received picture, and "detect kept" (share of people YOLO still finds).

Usage:  .venv/Scripts/python bench_scheme.py
Writes: results/scheme_raw.csv, results/scheme_summary.md, results/fig_scheme_airtime.png
"""
from __future__ import annotations

import csv
import io
import math
import os
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from ultralytics import YOLO

import bench_compression as B
import codecs_roi as C
import lora_phy as L

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
TILE = 32
PERSON_PX = 48            # firmware ROI_PERSON_PX
THUMB_PERSON_PX = 28      # person height inside the 32x32 thumbnail
QUALITIES = [20, 30, 40]
Q_BG = 10
TILE_HDR = 5              # ROI_TILE packet header bytes (2 common + track, roi, index)
THUMB_HDR = 4             # THUMB packet header bytes (2 common + track, quality)
DET_CONF = B.DET_CONF
MAX_PEOPLE = int(os.environ.get("MAX_PEOPLE", 30))


def people(model, paths):
    """(image, person box) pairs from the COCO samples: people tall enough to scale down to 48 px."""
    out = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        res = model.predict(img, imgsz=640, conf=0.6, classes=[0], verbose=False)[0]
        for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy():
            if y2 - y1 >= 120:
                out.append((img, (float(x1), float(y1), float(x2), float(y2))))
    return out[:MAX_PEOPLE]


def roi_grid(img, box, person_px=PERSON_PX, grey_pad=False):
    """Emulates firmware roi_extract: returns (ROI image, person box inside the ROI)."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    s = min(1.0, person_px / bh)
    sw, sh = max(1, round(bw * s)), max(1, round(bh * s))
    W, H = math.ceil(sw / TILE) * TILE, math.ceil(sh / TILE) * TILE
    if grey_pad:
        roi = Image.new("RGB", (W, H), (132, 130, 132))
        roi.paste(img.crop((int(x1), int(y1), int(x2), int(y2))).resize((sw, sh), Image.BOX), (0, 0))
        return roi, (0, 0, sw, sh)
    src_w, src_h = W / s, H / s
    sx0 = min(max(0.0, (x1 + x2) / 2 - src_w / 2), max(0.0, img.width - src_w))
    sy0 = min(max(0.0, (y1 + y2) / 2 - src_h / 2), max(0.0, img.height - src_h))
    canvas = Image.new("RGB", (math.ceil(src_w), math.ceil(src_h)), (132, 130, 132))
    canvas.paste(img.crop((int(sx0), int(sy0), int(sx0 + src_w), int(sy0 + src_h))), (0, 0))
    roi = canvas.resize((W, H), Image.BOX)
    pb = ((x1 - sx0) * s, (y1 - sy0) * s, (x2 - sx0) * s, (y2 - sy0) * s)
    return roi, tuple(max(0, round(v)) for v in pb)


def fg_tiles(roi, pbox):
    """Indexes (raster order) of tiles that overlap the person box."""
    cols = roi.width // TILE
    x1, y1, x2, y2 = pbox
    out = set()
    for i in range((roi.width // TILE) * (roi.height // TILE)):
        tx, ty = (i % cols) * TILE, (i // cols) * TILE
        if tx < x2 and tx + TILE > x1 and ty < y2 and ty + TILE > y1:
            out.add(i)
    return out


MAX_TILE_DATA = 250  # protocol: a tile that does not fit is re-encoded at lower quality (as the firmware does)


def tile_body(tile, q, grey=False):
    """Returns (body, quality actually used)."""
    t = tile.convert("L") if grey else tile
    while True:
        _, body = C._split_jpeg(C._jpeg_bytes(t, q))
        if len(body) - 2 <= MAX_TILE_DATA or q <= 5:
            return body[:-2], q
        q -= 5


def tile_decode(body, q, grey=False):
    hdr = C._header_for((TILE, TILE), "L" if grey else "RGB", q)
    return Image.open(io.BytesIO(hdr + body + b"\xff\xd9")).convert("RGB")


def send_tiles(roi, plan):
    """plan: list of (q, grey) per tile. Returns (decoded ROI, bytes, packet sizes)."""
    cols = roi.width // TILE
    out = Image.new("RGB", roi.size)
    nbytes, pkts = 0, []
    for i, (q, grey) in enumerate(plan):
        tx, ty = (i % cols) * TILE, (i // cols) * TILE
        body, qq = tile_body(roi.crop((tx, ty, tx + TILE, ty + TILE)), q, grey)
        out.paste(tile_decode(body, qq, grey), (tx, ty))
        nbytes += len(body)
        pkts.append(len(body) + TILE_HDR)
    return out, nbytes, pkts


def thumbnail(img, box):
    """32x32 grey tile, person about THUMB_PERSON_PX tall, centred with scene around."""
    roi, _ = roi_grid(img, box, THUMB_PERSON_PX)
    x0 = max(0, (roi.width - TILE) // 2)
    return roi.crop((x0, 0, x0 + TILE, TILE))


def ssim_in(ref, out, pbox):
    x1, y1, x2, y2 = pbox
    if x2 - x1 < 8 or y2 - y1 < 8:
        return B.quality(ref, out)[1]
    return B.quality(ref.crop(pbox), out.crop(pbox))[1]


def airtime(pkts, sf):
    return sum(L.time_on_air(p, sf) for p in pkts)


def run():
    OUT.mkdir(exist_ok=True)
    model = YOLO(str(HERE / "yolo11n.pt"))
    ppl = people(model, B.fetch_samples())
    print(f"{len(ppl)} people")
    rows = []
    for pi, (img, box) in enumerate(ppl):
        roi, pbox = roi_grid(img, box)
        n = (roi.width // TILE) * (roi.height // TILE)
        fg = fg_tiles(roi, pbox)
        ref_conf = B.detect_conf(model, roi)
        grey_roi, grey_pbox = roi_grid(img, box, grey_pad=True)
        for q in QUALITIES:
            schemes = {
                "S0_grey_pad": (grey_roi, grey_pbox, [(q, False)] * n),
                "S1_context": (roi, pbox, [(q, False)] * n),
                "S2_fg_weighted": (roi, pbox, [(q if i in fg else Q_BG, False) for i in range(n)]),
                "S3_fg_colour_bg_grey": (roi, pbox, [(q, False) if i in fg else (Q_BG, True) for i in range(n)]),
                "S4_all_grey": (roi, pbox, [(q, True)] * n),
            }
            for name, (src, sb, plan) in schemes.items():
                out, nbytes, pkts = send_tiles(src, plan)
                rows.append(dict(person=pi, scheme=name, q=q, tiles=n, fg_tiles=len(fg), bytes=nbytes,
                                 packets=len(pkts), sf7_ms=1000 * airtime(pkts, 7), sf10_ms=1000 * airtime(pkts, 10),
                                 ssim_person=ssim_in(src.convert("L").convert("RGB") if name == "S4_all_grey" else src, out, sb),
                                 conf_ref=ref_conf, conf=B.detect_conf(model, out)))
            th = thumbnail(img, box)
            body, qq = tile_body(th, q, grey=True)
            dec = tile_decode(body, qq, grey=True)
            pk = [len(body) + THUMB_HDR]
            rows.append(dict(person=pi, scheme="T_thumbnail", q=q, tiles=1, fg_tiles=1, bytes=len(body),
                             packets=1, sf7_ms=1000 * airtime(pk, 7), sf10_ms=1000 * airtime(pk, 10),
                             ssim_person=B.quality(th.convert("L").convert("RGB"), dec)[1],
                             conf_ref=B.detect_conf(model, th), conf=B.detect_conf(model, dec)))
        print(f"person {pi + 1}/{len(ppl)}: {n} tiles, {len(fg)} on the person")
    with open(OUT / "scheme_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summarize(rows)
    plot(rows)


def summarize(rows):
    names = ["S0_grey_pad", "S1_context", "S2_fg_weighted", "S3_fg_colour_bg_grey", "S4_all_grey", "T_thumbnail"]
    lines = ["# ROI scheme benchmark (auto-generated by sim/bench_scheme.py)\n",
             f"People: {len({r['person'] for r in rows})} (COCO val2017 samples), person scaled to {PERSON_PX} px "
             f"tall in a grid of {TILE}x{TILE} tiles, background quality {Q_BG}, thumbnail person "
             f"{THUMB_PERSON_PX} px in one grey tile. Detect kept = YOLO11n still finds the person "
             f"(conf >= {DET_CONF}) among people it finds in the uncompressed ROI.\n"]
    for q in QUALITIES:
        lines.append(f"\n## Quality {q}\n")
        lines.append("| Scheme | Mean bytes | Packets | SF7 airtime (ms) | SF10 airtime (ms) | SSIM on person | "
                     "Detect kept | Bytes vs S1 |")
        lines.append("|---|---|---|---|---|---|---|---|")
        base = st.mean(r["bytes"] for r in rows if r["scheme"] == "S1_context" and r["q"] == q)
        for s in names:
            sub = [r for r in rows if r["scheme"] == s and r["q"] == q]
            ref = [r for r in sub if r["conf_ref"] >= DET_CONF]
            kept = f"{100 * st.mean(r['conf'] >= DET_CONF for r in ref):.0f}% ({len(ref)})" if ref else "-"
            mb = st.mean(r["bytes"] for r in sub)
            lines.append(f"| {s} | {mb:.0f} | {st.mean(r['packets'] for r in sub):.1f} | "
                         f"{st.mean(r['sf7_ms'] for r in sub):.0f} | {st.mean(r['sf10_ms'] for r in sub):.0f} | "
                         f"{st.mean(r['ssim_person'] for r in sub):.3f} | {kept} | {100 * (mb / base - 1):+.0f}% |")
    (OUT / "scheme_summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


def plot(rows):
    names = ["S0_grey_pad", "S1_context", "S2_fg_weighted", "S3_fg_colour_bg_grey", "S4_all_grey", "T_thumbnail"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for s in names:
        xs, ys = [], []
        for q in QUALITIES:
            sub = [r for r in rows if r["scheme"] == s and r["q"] == q]
            ref = [r for r in sub if r["conf_ref"] >= DET_CONF]
            if not ref:
                continue
            xs.append(st.mean(r["sf7_ms"] for r in sub))
            ys.append(100 * st.mean(r["conf"] >= DET_CONF for r in ref))
        ax.plot(xs, ys, marker="o", label=s)
    ax.set_xlabel("SF7 airtime per person (ms)")
    ax.set_ylabel("detect kept (%)")
    ax.set_title("Airtime vs detectability per ROI scheme (q = 20, 30, 40)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_scheme_airtime.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    run()
