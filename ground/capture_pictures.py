"""Takes N pictures from a wired ESP32-CAM (sender_ai_thinker_wired_snap): resets the camera N times through the
base board's RTS line; each boot sends one centre picture, which is acknowledged and rebuilt like ground_station.

Usage: python capture_pictures.py COM15 [N]
"""
import sys
import time
from pathlib import Path

import ground_station as G

port, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4
out = Path(__file__).resolve().parent / "out"
ser = G._open_serial(port, 115200)
stamp = time.strftime("%H%M%S")
for shot in range(n):
    # every boot restarts at track 1 / picture 0, so each shot gets a fresh station and its own file name
    st, acker = G.GroundStation(out), G.Acker()
    ser.rts = True; time.sleep(0.2); ser.rts = False  # reset the camera board
    t0 = time.time()
    while time.time() - t0 < 12:
        line = ser.readline().decode(errors="replace")
        if not line:
            continue
        if line.startswith("JPG "):  # full view sent after the picture (snapshot build)
            (out / f"full_{stamp}_{shot + 1}.jpg").write_bytes(bytes.fromhex(line[4:].strip()))
            break
        try:
            parsed = G.parse_line(line)
        except ValueError:
            continue
        if parsed is None:
            continue
        rssi, snr, pkt = parsed
        reply = acker.handle(pkt, rssi, snr)
        if reply:
            ser.write(f"RX {rssi:.1f} {snr:.2f} {reply.hex()}\n".encode())
        st.handle(pkt, rssi, snr)
    if st.last_path is not None:
        dest = out / f"snap_{stamp}_{shot + 1}.png"
        st.last_path.replace(dest)
        print(f"shot {shot + 1}/{n}: {dest.name}")
    else:
        print(f"shot {shot + 1}/{n}: no picture")
ser.rts = True  # hold the camera in reset afterwards: no streaming, no heat
ser.close()
