"""Builds one sheet per capture run: full camera view with the crop box drawn, next to the picture that was sent,
plus the YOLO person confidence on the sent picture. Usage: python show_shots.py <stamp> [weights]"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

import ground_station as G

out = Path(__file__).resolve().parent / "out"
stamp = sys.argv[1]
verify = G.yolo_verifier(sys.argv[2] if len(sys.argv) > 2 else str(out.parent.parent / "sim" / "yolo11n.pt"))
rows = []
for i in range(1, 9):
    snap, full = out / f"snap_{stamp}_{i}.png", out / f"full_{stamp}_{i}.jpg"
    if not snap.exists():
        continue
    crop = Image.open(snap).convert("RGB")
    conf = verify(crop)
    view = Image.open(full).convert("RGB") if full.exists() else Image.new("RGB", (640, 480), (200, 200, 200))
    d = ImageDraw.Draw(view)
    w, h = view.width // 4, view.height // 2  # centre box used by the snapshot detector
    x, y = (view.width - w) // 2, (view.height - h) // 2
    d.rectangle([x, y, x + w, y + h], outline=(255, 40, 40), width=3)
    view = view.resize((480, 360))
    big = crop.resize((crop.width * 5, crop.height * 5), Image.NEAREST)
    row = Image.new("RGB", (480 + big.width + 60, max(360, big.height) + 30), (245, 245, 245))
    row.paste(view, (10, 10)); row.paste(big, (500, 10))
    ImageDraw.Draw(row).text((10, row.height - 18), f"shot {i}: full view (red box = picture area) | sent picture "
                             f"{crop.width}x{crop.height} px | YOLO person {conf:.0%}", fill=(30, 30, 30))
    rows.append(row)
sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), (245, 245, 245))
yy = 0
for r in rows:
    sheet.paste(r, (0, yy)); yy += r.height
dest = out / f"shots_{stamp}.png"
sheet.save(dest)
print(dest)
