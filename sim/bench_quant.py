"""Quantization-table benchmark for the ROI tile codec.

The receiver rebuilds the JPEG header itself and the drone sends it only once (HDR packet, cached),
so the quantization table costs *no bytes per picture*. That means we are free to use a table tuned
for our content instead of JPEG's standard Annex-K tables, which were designed in 1992 for large
photographs - not for 32x32 tiles of a person about 48 px tall.

This script asks: at the same picture quality, which table sends fewest bytes?

Tables compared (each swept over a scale factor to trace a rate-distortion curve):
  annexk      the standard tables, what the codec uses today  (baseline)
  flat        every coefficient quantized equally
  lowfreq     gentle on low frequencies (silhouette), harsh on high (texture)
  chroma_keep luma as Annex-K, chroma far gentler - colour matters to a human rescuer
              even when SSIM does not reward it (docs/03, "what this means", item 6)

Metrics per encoded ROI:
  bytes       entropy data only, header excluded (it is cached)
  ssim        structural similarity of the rebuilt ROI against the original
  dcol        dominant-colour error: how far the rebuilt picture's mean colour moves, in RGB
              distance. This is what a human rescuer sees ("the one in the red jacket"). Note it is
              NOT the DESCRIBE colour: that is computed on the drone before encoding, so no choice
              of quantization table can affect it.

Usage:  sim/.venv/Scripts/python sim/bench_quant.py [--real-only]
Writes: sim/results/quant_raw.csv, sim/results/quant_summary.md, sim/results/fig_quant.png
"""
from __future__ import annotations

import argparse
import csv
import io
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

HERE = Path(__file__).resolve().parent
REAL = HERE / "data" / "real_crops"
OUT = HERE / "results"

ROI = 64          # the ROI size the hardware actually sends
TILE = 32         # tile size (four tiles per ROI)
SCALES = [0.30, 0.38, 0.46, 0.55, 0.65, 0.75, 0.85, 1.0, 1.15, 1.35,
          1.6, 1.9, 2.2, 2.6, 3.0, 3.5, 4.0, 4.8, 5.6, 6.5]

# ---------------------------------------------------------------- tables (natural row-major order)

ANNEXK_LUMA = [
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
]
ANNEXK_CHROMA = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
]


def _scale(table: list[int], s: float) -> list[int]:
    return [int(min(255, max(1, round(v * s)))) for v in table]


def _freq_table(dc: float, growth: float) -> list[int]:
    """Quantizer that grows with spatial frequency: step = dc * growth**(u+v).

    growth > 1 spends bits on the low frequencies (overall shape) and throws away fine texture.
    At a 48 px person that is the right trade: the silhouette carries the information, the
    skin texture does not survive the downscale anyway.
    """
    t = []
    for u in range(8):
        for v in range(8):
            t.append(int(min(255, max(1, round(dc * (growth ** (u + v)))))))
    return t


def tables_for(name: str, s: float) -> list[list[int]]:
    if name == "annexk":
        return [_scale(ANNEXK_LUMA, s), _scale(ANNEXK_CHROMA, s)]
    if name == "flat":
        v = int(min(255, max(1, round(16 * s))))
        return [[v] * 64, [v] * 64]
    if name == "lowfreq":
        return [_freq_table(6 * s, 1.35), _freq_table(10 * s, 1.35)]
    if name == "chroma_keep":
        # luma as standard, chroma quantized ~2.5x more gently so colour survives
        return [_scale(ANNEXK_LUMA, s), _scale(ANNEXK_CHROMA, s / 2.5)]
    raise ValueError(name)


TABLE_NAMES = ["annexk", "flat", "lowfreq", "chroma_keep"]

# ---------------------------------------------------------------- codec (mirrors codecs_roi.enc_B3)


def _split_jpeg(data: bytes) -> tuple[bytes, bytes]:
    i = 2
    while i < len(data):
        if data[i] != 0xFF:
            raise ValueError("bad marker")
        marker = data[i + 1]
        seglen = int.from_bytes(data[i + 2:i + 4], "big")
        if marker == 0xDA:
            end = i + 2 + seglen
            return data[:end], data[end:]
        i += 2 + seglen
    raise ValueError("no SOS")


def encode_roi(img: Image.Image, qtables: list[list[int]]) -> tuple[int, Image.Image]:
    """Encodes the ROI as four independent tiles. Returns (payload bytes, decoded ROI).

    Header bytes are excluded: the drone sends the header once and the ground station caches it.
    """
    payload = 0
    out = Image.new("RGB", img.size)
    for ty in range(0, img.height, TILE):
        for tx in range(0, img.width, TILE):
            tile = img.crop((tx, ty, tx + TILE, ty + TILE))
            buf = io.BytesIO()
            tile.save(buf, "JPEG", qtables=qtables, subsampling=2, optimize=False)
            data = buf.getvalue()
            hdr, body = _split_jpeg(data)
            payload += len(body)
            out.paste(Image.open(io.BytesIO(hdr + body)).convert("RGB"), (tx, ty))
    return payload, out


# ---------------------------------------------------------------- metrics


def dominant_rgb(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("RGB")).astype(float).reshape(-1, 3)
    return a.mean(axis=0)


def score(original: Image.Image, decoded: Image.Image) -> tuple[float, float]:
    a = np.asarray(original.convert("RGB"))
    b = np.asarray(decoded.convert("RGB"))
    ssim = structural_similarity(a, b, channel_axis=2)
    dcol = float(np.linalg.norm(dominant_rgb(original) - dominant_rgb(decoded)))
    return float(ssim), dcol


# ---------------------------------------------------------------- data


def load_crops(real_only: bool) -> list[tuple[str, Image.Image]]:
    crops: list[tuple[str, Image.Image]] = []
    for p in sorted(REAL.glob("*.png")):
        crops.append((f"real/{p.stem}", Image.open(p).convert("RGB").resize((ROI, ROI), Image.LANCZOS)))
    if not real_only:
        samples = HERE / "data" / "samples"
        for p in sorted(samples.glob("*.jpg")):
            crops.append((f"coco/{p.stem}", Image.open(p).convert("RGB").resize((ROI, ROI), Image.LANCZOS)))
    return crops


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-only", action="store_true", help="use only crops from our own camera")
    a = ap.parse_args()

    crops = load_crops(a.real_only)
    if not crops:
        raise SystemExit("no crops found; run the extraction step first (see docs/10)")
    OUT.mkdir(parents=True, exist_ok=True)

    rows = []
    for name, img in crops:
        for table in TABLE_NAMES:
            for s in SCALES:
                qt = tables_for(table, s)
                nbytes, dec = encode_roi(img, qt)
                ssim, dcol = score(img, dec)
                rows.append({"crop": name, "table": table, "scale": s,
                             "bytes": nbytes, "ssim": round(ssim, 4), "dcol": round(dcol, 2)})

    with open(OUT / "quant_raw.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # bytes needed to reach each SSIM target, per table (interpolating each crop's own curve)
    targets = [0.70, 0.80, 0.90]
    summary: dict[str, dict[float, list[float]]] = {t: {g: [] for g in targets} for t in TABLE_NAMES}
    colour_at: dict[str, list[float]] = {t: [] for t in TABLE_NAMES}
    for name, _ in crops:
        for table in TABLE_NAMES:
            pts = sorted([(r["ssim"], r["bytes"], r["dcol"]) for r in rows
                          if r["crop"] == name and r["table"] == table])
            for g in targets:
                hit = next(((b) for sm, b, _ in pts if sm >= g), None)
                if hit is not None:
                    summary[table][g].append(hit)
            near = min(pts, key=lambda p: abs(p[0] - 0.80))
            colour_at[table].append(near[2])

    lines = ["# Quantization-table benchmark", "",
             f"Crops: {len(crops)} ({'real camera only' if a.real_only else 'real camera + COCO'}), "
             f"ROI {ROI}x{ROI} sent as {(ROI // TILE) ** 2} tiles of {TILE}x{TILE}.",
             "Bytes are entropy data only: the header carries the table and is sent once and cached,",
             "so a custom table costs nothing per picture.", "",
             "## Median payload bytes to reach an SSIM target", "",
             "| Table | " + " | ".join(f"SSIM {g:.2f}" for g in targets) + " | colour error @ SSIM 0.80 |",
             "|---|" + "---|" * (len(targets) + 1)]
    for table in TABLE_NAMES:
        cells = []
        for g in targets:
            v = summary[table][g]
            cells.append(f"{st.median(v):.0f}" if v else "not reached")
        dc = colour_at[table]
        lines.append(f"| `{table}` | " + " | ".join(cells) + f" | {st.median(dc):.1f} |")
    lines += ["", "Lower is better in every column. `annexk` is the table the codec uses today.", "",
              "## At a fixed byte budget", "",
              "Matching on SSIM hides the real comparison: what we actually have is an airtime budget,",
              "so the fair question is what each table delivers for the same bytes.", "",
              "| Budget | Table | median SSIM | median colour error |", "|---|---|---|---|"]
    for budget in (300, 450, 600):
        for table in TABLE_NAMES:
            vals = []
            for name, _ in crops:
                pts = sorted([(r["bytes"], r["ssim"], r["dcol"]) for r in rows
                              if r["crop"] == name and r["table"] == table])
                below = [p for p in pts if p[0] <= budget]
                above = [p for p in pts if p[0] > budget]
                if not below or not above:
                    continue
                b0, s0, c0 = below[-1]
                b1, s1, c1 = above[0]
                f = (budget - b0) / (b1 - b0) if b1 != b0 else 0.0
                vals.append((s0 + f * (s1 - s0), c0 + f * (c1 - c0)))
            if not vals:
                continue
            lines.append(f"| {budget} B | `{table}` | {st.median([v[0] for v in vals]):.4f} "
                         f"| {st.median([v[1] for v in vals]):.2f} |")
    lines += ["", "The project's measured median payload on hardware was 447 B (docs/09), so the",
              "450 B rows are the operating point.", ""]
    (OUT / "quant_summary.md").write_text("\n".join(lines), encoding="utf-8")

    # rate-distortion figure: one line per table, median over crops
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=170)
    colours = {"annexk": "#5d6573", "flat": "#b07a2f", "lowfreq": "#2f6fb0", "chroma_keep": "#2f8f6f"}
    for table in TABLE_NAMES:
        xs, ys, cs = [], [], []
        for s in SCALES:
            sel = [r for r in rows if r["table"] == table and r["scale"] == s]
            xs.append(st.median([r["bytes"] for r in sel]))
            ys.append(st.median([r["ssim"] for r in sel]))
            cs.append(st.median([r["dcol"] for r in sel]))
        style = dict(color=colours[table], linewidth=2,
                     marker="o", markersize=4, label=table)
        ax1.plot(xs, ys, **style)
        ax2.plot(xs, cs, **style)
    for ax, lab in ((ax1, "SSIM (higher is better)"), (ax2, "dominant-colour error (lower is better)")):
        ax.set_xlabel("payload bytes per ROI (header excluded)", fontsize=9)
        ax.set_ylabel(lab, fontsize=9)
        ax.grid(color="#e3e6eb", linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8)
    ax1.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_quant.png", facecolor="white")
    print((OUT / "quant_summary.md").read_text(encoding="utf-8"))
    print(f"wrote {OUT/'quant_raw.csv'}, {OUT/'fig_quant.png'}")


if __name__ == "__main__":
    main()
