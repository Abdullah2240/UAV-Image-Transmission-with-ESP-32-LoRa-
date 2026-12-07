"""Compression benchmark for person ROI crops.

Usage:  .venv/Scripts/python bench_compression.py
Writes: results/compression_raw.csv, results/compression_summary.md, results/fig_*.png
"""
from __future__ import annotations

import csv
import statistics as st
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from ultralytics import YOLO

import codecs_roi as C
import lora_phy as L

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "samples"
OUT = HERE / "results"

# Public COCO val2017 images that contain people (ground-level; see doc 03 limitations).
COCO_IDS = ["000000000785", "000000000872", "000000001000", "000000002153", "000000002261",
            "000000003156", "000000004395", "000000005060", "000000006471", "000000007386",
            "000000008690", "000000011197", "000000012639", "000000015497", "000000017627"]
PERSON_HEIGHTS = [24, 48, 96]          # person height in pixels after crop (emulates altitude / GSD)
MARGIN = 0.15                          # context margin around box
QUALITIES = [5, 10, 15, 20, 30, 40, 50, 60, 75, 90]
SSIM_TARGETS = [0.80, 0.90]
BUDGETS = [150, 300, 600, 1200]        # bytes
DET_CONF = 0.25
MAX_CROPS = int(__import__("os").environ.get("MAX_CROPS", 24))


def fetch_samples() -> list[Path]:
    DATA.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in COCO_IDS:
        p = DATA / f"{i}.jpg"
        if not p.exists():
            url = f"http://images.cocodataset.org/val2017/{i}.jpg"
            try:
                urllib.request.urlretrieve(url, p)
            except Exception as e:  # noqa: BLE001 - report and continue with what we have
                print("skip", url, e)
                continue
        paths.append(p)
    return paths


def person_crops(model, paths):
    crops = []
    for p in paths:
        img = Image.open(p).convert("RGB")
        res = model.predict(img, imgsz=640, conf=0.6, classes=[0], verbose=False)[0]
        for (x1, y1, x2, y2) in res.boxes.xyxy.cpu().numpy():
            if y2 - y1 < 120:
                continue
            mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
            box = (max(0, x1 - mx), max(0, y1 - my), min(img.width, x2 + mx), min(img.height, y2 + my))
            crops.append((p.stem, img.crop(tuple(int(v) for v in box)), (y2 - y1) / (box[3] - box[1])))
    return crops[:MAX_CROPS]


def scaled(crop: Image.Image, person_frac: float, person_h: int) -> Image.Image:
    h = max(8, round(person_h / person_frac))
    w = max(8, round(crop.width * h / crop.height))
    return crop.resize((w, h), Image.LANCZOS)


def detect_conf(model, img: Image.Image) -> float:
    """Upscale to 256 px tall, pad onto 320x320 grey canvas, return best person confidence."""
    s = 256 / img.height
    up = img.resize((max(1, round(img.width * s)), 256), Image.BICUBIC)
    canvas = Image.new("RGB", (max(320, up.width), 320), (114, 114, 114))
    canvas.paste(up, ((canvas.width - up.width) // 2, 32))
    r = model.predict(canvas, imgsz=320, conf=0.01, classes=[0], verbose=False)[0]
    return float(r.boxes.conf.max()) if len(r.boxes) else 0.0


def quality(ref: Image.Image, out: Image.Image) -> tuple[float, float]:
    a, b = np.asarray(ref), np.asarray(out)
    win = min(7, min(a.shape[:2]) // 2 * 2 - 1)
    return (peak_signal_noise_ratio(a, b, data_range=255),
            structural_similarity(a, b, channel_axis=2, data_range=255, win_size=win))


def run():
    OUT.mkdir(exist_ok=True)
    model = YOLO("yolo11n.pt")
    crops = person_crops(model, fetch_samples())
    print(f"{len(crops)} person crops")
    rows = []
    for ci, (src, crop, frac) in enumerate(crops):
        for ph in PERSON_HEIGHTS:
            ref = scaled(crop, frac, ph)
            ref_conf = detect_conf(model, ref)
            raw = ref.width * ref.height * 3
            for name, enc in C.LOSSLESS.items():
                data, _ = enc(ref)
                rows.append(dict(crop=ci, src=src, person_h=ph, w=ref.width, h=ref.height, codec=name, q=100,
                                 bytes=len(data), raw=raw, psnr=float("inf"), ssim=1.0,
                                 conf_ref=ref_conf, conf=ref_conf))
            for name, (enc, dec) in C.CODECS.items():
                for q in QUALITIES:
                    data, meta = enc(ref, q)
                    out = dec(data, meta)
                    psnr, ssim = quality(ref, out)
                    rows.append(dict(crop=ci, src=src, person_h=ph, w=ref.width, h=ref.height, codec=name, q=q,
                                     bytes=len(data), raw=raw, psnr=psnr, ssim=ssim,
                                     conf_ref=ref_conf, conf=detect_conf(model, out)))
        print(f"crop {ci + 1}/{len(crops)} done")
    with open(OUT / "compression_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    loss = loss_test(crops)
    summarize(rows, loss)
    plot(rows)


def loss_test(crops, q=40, person_h=96):
    """One lost 250-byte packet: B1 (single bitstream) vs B3 (independent tiles)."""
    res = {"B1": [], "B3": []}
    for _, crop, frac in crops:
        ref = scaled(crop, frac, person_h)
        d1, m1 = C.enc_B1(ref, q)
        # B1: cut out bytes of packet 0 -> stream after the gap is misaligned; libjpeg usually fails or garbles
        broken = d1[250:] if len(d1) > 250 else d1[: len(d1) // 2]
        try:
            out = C.dec_B1(broken, m1)
            res["B1"].append(quality(ref, out)[1])
        except Exception:  # noqa: BLE001 - undecodable counts as total loss
            res["B1"].append(0.0)
        d3, m3 = C.enc_B3(ref, q)
        # tiles that start inside the first 250 bytes are lost
        lost, pos, idx = set(), 0, 0
        while pos < len(d3):
            n = int.from_bytes(d3[pos:pos + 2], "big")
            if pos < 250:
                lost.add(idx)
            pos += 2 + n
            idx += 1
        out = C.dec_B3(d3, m3, lost=lost)
        res["B3"].append(quality(ref, out)[1])
    return {k: (st.mean(v), len(v)) for k, v in res.items()}


def summarize(rows, loss):
    codecs = list(C.CODECS) + list(C.LOSSLESS)
    lines = ["# Compression benchmark summary (auto-generated)\n",
             f"Crops: {len({r['crop'] for r in rows})}; person heights {PERSON_HEIGHTS} px; qualities {QUALITIES}.\n"]
    for ph in PERSON_HEIGHTS:
        sub = [r for r in rows if r["person_h"] == ph]
        dims = sorted({(r["w"], r["h"]) for r in sub})
        mean_w = st.mean(d[0] for d in dims)
        mean_h = st.mean(d[1] for d in dims)
        lines.append(f"\n## Person height {ph} px (crop about {mean_w:.0f}x{mean_h:.0f} px, raw RGB "
                     f"{st.mean(r['raw'] for r in sub):.0f} B)\n")
        lines.append("| Codec | median bytes @SSIM>=0.80 | median bytes @SSIM>=0.90 | "
                     "mean SSIM @<=300 B | det. kept @<=300 B | mean SSIM @<=600 B | det. kept @<=600 B | "
                     "SF7 airtime @SSIM>=0.90 (ms) | SF10 airtime @SSIM>=0.90 (ms) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for c in codecs:
            cr = [r for r in sub if r["codec"] == c]
            if not cr:
                continue
            by_crop = {}
            for r in cr:
                by_crop.setdefault(r["crop"], []).append(r)
            cells = []
            need90 = []
            for tgt in SSIM_TARGETS:
                need = []
                for rs in by_crop.values():
                    ok = [r["bytes"] for r in rs if r["ssim"] >= tgt]
                    need.append(min(ok) if ok else None)
                good = [n for n in need if n is not None]
                cells.append(f"{st.median(good):.0f} ({len(good)}/{len(need)})" if good else "not reached")
                if tgt == 0.90:
                    need90 = good
            for budget in (300, 600):
                ss, kept = [], []
                for rs in by_crop.values():
                    ok = [r for r in rs if r["bytes"] <= budget]
                    if ok:
                        best = max(ok, key=lambda r: r["ssim"])
                        ss.append(best["ssim"])
                        if best["conf_ref"] >= DET_CONF:
                            kept.append(best["conf"] >= DET_CONF)
                    else:
                        ss.append(0.0)
                        kept.append(False)
                cells.append(f"{st.mean(ss):.3f}")
                cells.append(f"{100 * sum(kept) / len(kept):.0f}%" if kept else "-")
            if need90:
                m = st.median(need90)
                cells.append(f"{1000 * L.airtime_for(int(m), 7):.0f}")
                cells.append(f"{1000 * L.airtime_for(int(m), 10):.0f}")
            else:
                cells += ["-", "-"]
            lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append("\n## One lost packet (person 96 px, q=40)\n")
    lines.append("| Codec | mean SSIM after losing the first 250-byte packet | crops |")
    lines.append("|---|---|---|")
    for k, (m, n) in loss.items():
        lines.append(f"| {k} | {m:.3f} | {n} |")
    det = [r for r in rows if r["codec"] == "L_png"]
    lines.append(f"\nReference detectability (uncompressed crop, conf>={DET_CONF}): "
                 + ", ".join(f"{ph}px: {100 * st.mean(r['conf_ref'] >= DET_CONF for r in det if r['person_h'] == ph):.0f}%"
                             for ph in PERSON_HEIGHTS))
    (OUT / "compression_summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


def plot(rows):
    for ph in PERSON_HEIGHTS:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for c in C.CODECS:
            pts = {}
            for r in rows:
                if r["codec"] == c and r["person_h"] == ph:
                    pts.setdefault(r["q"], []).append((r["bytes"], r["ssim"]))
            xs = [st.mean(b for b, _ in v) for _, v in sorted(pts.items())]
            ys = [st.mean(s for _, s in v) for _, v in sorted(pts.items())]
            ax.plot(xs, ys, marker="o", ms=3, label=c)
        ax.set_xscale("log")
        ax.set_xlabel("bytes per ROI (log)")
        ax.set_ylabel("mean SSIM")
        ax.set_title(f"Person {ph} px tall: bytes vs quality")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"fig_bytes_ssim_{ph}px.png", dpi=130)
        plt.close(fig)


if __name__ == "__main__":
    run()
