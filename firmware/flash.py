"""Flashes one board of the demo, the same way on Windows, Mac and Linux.

    python firmware/flash.py list                      # which USB serial ports are there
    python firmware/flash.py camera [--port PORT]      # ESP32-CAM on its USB base board   (env sender_demo_nn)
    python firmware/flash.py uno    [--port PORT]      # Uno + LoRa Shield on the drone    (env uno_modem_demo)
    python firmware/flash.py gateway                   # LG01-P radio chip, over the LAN cable (env lg01_receiver)
    python firmware/flash.py camera --env sender_demo_det   # try the new box detector instead of the quarters
Camera and Uno must be the demo pair (both 19200 on the wire). With one board plugged in, the port is found by itself.
The camera gets sender_demo_nn: same program as sender_demo, but on Espressif's ESP-NN kernels, 103 ms per check and
0.8-0.9 s per frame on the board (16 Dec). Plain sender_demo uses the 2020 library: 8.3 s per check, about 59 s per frame.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENVS = {"camera": "sender_demo_nn", "uno": "uno_modem_demo", "gateway": "lg01_receiver"}


def pio() -> str:
    for p in (Path(sys.executable).parent / "pio", Path(sys.executable).parent / "pio.exe"):
        if p.exists():
            return str(p)
    found = shutil.which("pio") or shutil.which("platformio")
    if not found:
        sys.exit("PlatformIO not found: pip install -r requirements.txt in this Python environment")
    return found


def usb_ports():
    from serial.tools import list_ports
    return [p for p in list_ports.comports() if p.vid is not None]  # skips Bluetooth and debug ports


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("board", choices=["list", *ENVS])
    ap.add_argument("--port", help="serial port, e.g. COM5 or /dev/cu.usbserial-110")
    ap.add_argument("--env", help="PlatformIO environment instead of the default for this board")
    a = ap.parse_args()
    if a.board == "list":
        for p in usb_ports():
            print(f"{p.device:32s} {p.description}  (USB {p.vid:04x}:{p.pid:04x})")
        return
    env = a.env or ENVS[a.board]
    if a.board == "gateway":
        subprocess.run([pio(), "run", "-e", env], cwd=HERE, check=True)
        hexfile = HERE / ".pio" / "build" / env / "firmware.hex"
        print("built", hexfile)
        sys.path.insert(0, str(HERE.parent / "ground"))
        sys.argv = ["lg01_link.py", "flash", str(hexfile)]
        import lg01_link
        lg01_link.main()
        return
    port = a.port
    if not port:
        ports = usb_ports()
        if len(ports) != 1:
            sys.exit(f"{len(ports)} USB serial ports found; plug in only this board, or give --port "
                     f"(see: python firmware/flash.py list)")
        port = ports[0].device
        print("port", port, ports[0].description)
    subprocess.run([pio(), "run", "-e", env, "-t", "upload", "--upload-port", port], cwd=HERE, check=True)


if __name__ == "__main__":
    main()
