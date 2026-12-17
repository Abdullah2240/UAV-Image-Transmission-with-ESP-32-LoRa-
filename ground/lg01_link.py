"""Talks to the Dragino LG01-P gateway over its LAN cable (SSH):
- flash():  loads a .hex onto the gateway's radio microcontroller (Dragino's own merge + run-avrdude tools)
- lines():  streams the microcontroller's serial output (/dev/ttyATH0, 38400) line by line

The gateway's "bridge" service normally owns /dev/ttyATH0; it is stopped first, so our receiver program's
PKT lines reach the laptop directly. The gateway's SSH server is old (dropbear 2015, SHA-1 key exchange only),
which current paramiko releases no longer support: use paramiko 3.4.x.
Factory defaults: 10.130.1.1, root / dragino (change the password before putting the gateway on a shared network).
"""
from __future__ import annotations

import paramiko

READER = r"""
import os, sys, termios
fd = os.open('/dev/ttyATH0', os.O_RDWR | os.O_NOCTTY)
a = termios.tcgetattr(fd)
a[0] = 0; a[1] = 0; a[3] = 0
a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
a[4] = a[5] = termios.B38400
a[6][termios.VMIN] = 1; a[6][termios.VTIME] = 0
termios.tcsetattr(fd, termios.TCSANOW, a)
termios.tcflush(fd, termios.TCIFLUSH)
while True:
    sys.stdout.write(os.read(fd, 256)); sys.stdout.flush()
"""


def connect(host: str = "10.130.1.1", user: str = "root", password: str = "dragino") -> paramiko.SSHClient:
    c = paramiko.SSHClient()
    c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host, username=user, password=password, timeout=8, look_for_keys=False, allow_agent=False)
    return c


def run(c: paramiko.SSHClient, cmd: str, timeout: int = 180) -> str:
    _, o, e = c.exec_command(cmd, timeout=timeout)
    return (o.read() + e.read()).decode(errors="replace").strip()


def flash(c: paramiko.SSHClient, hex_path: str) -> str:
    sftp = c.open_sftp()
    sftp.put(hex_path, "/tmp/sketch.hex")
    sftp.close()
    run(c, "merge-sketch-with-bootloader.lua /tmp/sketch.hex")
    out = run(c, "run-avrdude /tmp/sketch.hex 2>&1 | grep -E 'flash verified|error'")
    run(c, "reset-mcu")
    return out


def lines(c: paramiko.SSHClient, reset: bool = True):
    """Yields text lines from the gateway's radio microcontroller until the connection closes."""
    run(c, "kill-bridge 2>/dev/null; killall -q python 2>/dev/null; sleep 1")
    sftp = c.open_sftp()
    with sftp.open("/tmp/mcu_reader.py", "w") as f:
        f.write(READER)
    sftp.close()
    ch = c.get_transport().open_session()
    ch.exec_command("python -u /tmp/mcu_reader.py")
    if reset:
        run(c, "reset-mcu")  # restart the MCU so its start-up line is seen too
    buf = b""
    while True:
        data = ch.recv(1024)
        if not data:
            return
        buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            yield line.decode(errors="replace").rstrip("\r") + "\n"


def main():
    """python ground/lg01_link.py flash firmware/.pio/build/lg01_receiver/firmware.hex   |   python ground/lg01_link.py listen"""
    import getpass
    import os
    import sys
    if len(sys.argv) < 2 or sys.argv[1] not in ("flash", "listen") or (sys.argv[1] == "flash" and len(sys.argv) < 3):
        sys.exit(main.__doc__)
    host = os.environ.get("LG01_HOST", "10.130.1.1")
    pw = os.environ.get("LG01_PASSWORD") or getpass.getpass(f"gateway password for root@{host}: ")
    c = connect(host, password=pw)
    if sys.argv[1] == "flash":
        print(flash(c, sys.argv[2]) or "no answer from run-avrdude: check the hex and the gateway's Sensor page")
    else:
        for line in lines(c):
            print(line, end="")


if __name__ == "__main__":
    main()
