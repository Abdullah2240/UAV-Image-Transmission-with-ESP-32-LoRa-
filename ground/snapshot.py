"""Saves the full JPEG printed by the ai_thinker_snapshot firmware. Usage: python snapshot.py COM15"""
import sys
import time
from pathlib import Path

import ground_station as G

ser = G._open_serial(sys.argv[1], 115200)
ser.rts = True; time.sleep(0.2); ser.rts = False  # reset the camera board -> takes one photo
t0 = time.time()
while time.time() - t0 < 40:
    line = ser.readline().decode(errors="replace").strip()
    if not line:
        continue
    if line.startswith("JPG "):
        out = Path(__file__).resolve().parent / "out" / time.strftime("full_photo_%H%M%S.jpg")
        out.write_bytes(bytes.fromhex(line[4:]))
        print("saved", out)
        break
    print(line[:120])
ser.close()
