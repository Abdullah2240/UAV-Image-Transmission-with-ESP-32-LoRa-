r"""One-command demo: checks the hardware, receives over LoRa and shows every picture in a live gallery.

    demo.bat                    (double-click: gateway over its LAN cable or WiFi, finds the Uno by itself)
    demo.bat --replay ground\recordings\lab_recording.txt   (rehearse without hardware: plays back real lab runs)

What it does:
 1. checks the gateway answers (10.130.1.1) and says what to fix if it does not
 2. finds the Uno + LoRa Shield on any COM port (it prints "MODEM ..." status lines) and keeps an eye on the
    camera-to-Uno wire
 3. receives packets from the gateway, rebuilds the pictures, and writes a gallery page that refreshes itself
 4. double-checks every picture with the best person model found in detector/data/models (see TRAINED_CHOICES)
Everything of one run goes to ground/out/demo_<date>_<time>/.
Gateway password: set LG01_PASSWORD, otherwise the factory default is tried and then you are asked.
"""
from __future__ import annotations

import argparse
import getpass
import html
import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ground_station as G  # noqa: E402
import packets as P  # noqa: E402

MODELS = HERE.parent / "detector" / "data" / "models"
# Plain YOLO11m first: it ranked the camera's own pictures best on 17 Dec (detector/results/verify_yolo11m/README.md).
# The fine-tuned verify_yolo11m.pt is not listed: it called 10 of 17 empty camera pictures a person. Use --verify to try it.
TRAINED_CHOICES = [MODELS / "yolo11m.pt", HERE.parent / "detector" / "results" / "practice_afo_coco" / "best.pt"]
TRAINED = next((p for p in TRAINED_CHOICES if p.exists()), TRAINED_CHOICES[0])


def say(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ---------------------------------------------------------------- checks


def gateway_ok(host: str) -> bool:
    try:
        with socket.create_connection((host, 22), timeout=3):
            return True
    except OSError:
        return False


def find_uno(timeout_s: float = 4.0):
    """Returns an open serial port to the Uno modem (prints MODEM lines), or None."""
    try:
        import serial
        from serial.tools import list_ports
    except ImportError:
        return None
    for port in list_ports.comports():
        if "CH340" not in (port.description or "") and "USB-SERIAL" not in (port.description or "").upper():
            continue
        try:
            s = serial.Serial()
            s.port, s.baudrate, s.timeout = port.device, 115200, 0.5
            s.rts = False
            s.dtr = False
            s.open()
        except Exception:  # noqa: BLE001 - port busy or gone: try the next one
            continue
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            line = s.readline().decode(errors="replace")
            if line.startswith("MODEM") or line.startswith("radio"):
                return s
        s.close()
    return None


def watch_uno(ser) -> None:
    """Background thread: turns the Uno's status lines into plain messages when something changes."""
    last = None
    quiet_since = time.time()
    while True:
        try:
            line = ser.readline().decode(errors="replace").strip()
        except Exception:  # noqa: BLE001 - USB unplugged or dropped
            say("!! The laptop lost the Uno (USB). Usual cause: the camera takes its power from the Uno. "
                "Give the camera its own 5 V supply, then restart demo.bat.")
            return
        if line.startswith("CAM "):  # the camera's own log, forwarded by the Uno (demo builds)
            print(f"   cam| {line[4:]}", flush=True)
            continue
        if not line.startswith("MODEM"):
            continue
        nums = [int(x) for x in line.replace(",", " ").split() if x.isdigit()]
        chars, sent, heard = nums[:3]
        bad = nums[3] if len(nums) > 3 else 0
        if last is None or nums != last:
            if last is not None and chars > last[0]:
                quiet_since = time.time()
            if bad and (last is None or bad > (last[3] if len(last) > 3 else 0)):
                say(f"   Uno: {bad} garbled line(s) on the camera wire so far (resent automatically)")
            last = nums
        elif chars == 0 and time.time() - quiet_since > 20:
            say("   Uno: no data from the camera yet. Press RESET on the camera; check IO14 -> D4 and the shared GND.")
            quiet_since = time.time()
        del sent, heard


# ---------------------------------------------------------------- gallery

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="3"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LoRa SAR ground station</title><style>
:root{{--bg:#f6f7f9;--fg:#14171c;--mut:#5d6573;--card:#fff;--line:#e3e6eb;--ok:#137a3c;--warn:#a15c00;--acc:#1f5fbf}}
@media (prefers-color-scheme:dark){{:root{{--bg:#0f1216;--fg:#e8ebf0;--mut:#9aa3b2;--card:#171b21;--line:#262c35;
--ok:#4cc27a;--warn:#e0a040;--acc:#6aa0ff}}}}
*{{box-sizing:border-box}}body{{margin:0;font:15px/1.45 system-ui,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}}
header{{padding:20px 28px;border-bottom:1px solid var(--line);display:flex;gap:28px;align-items:baseline;flex-wrap:wrap}}
h1{{font-size:18px;margin:0;font-weight:650}}.stat{{color:var(--mut)}}.stat b{{color:var(--fg);font-weight:650}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:16px;padding:24px 28px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
.card img{{width:100%;display:block;image-rendering:pixelated;background:#808080}}
.meta{{padding:10px 12px;display:grid;gap:2px}}.t{{font-weight:650}}.m{{color:var(--mut);font-size:13px}}
.ok{{color:var(--ok)}}.warn{{color:var(--warn)}}.swatch{{display:inline-block;width:11px;height:11px;border-radius:3px;
vertical-align:-1px;margin-right:5px;border:1px solid var(--line)}}
.empty{{padding:60px 28px;color:var(--mut)}}
.lvl{{font-size:12px;font-weight:600;padding:1px 7px;border-radius:999px;margin-left:6px;vertical-align:1px}}
.possible{{color:var(--warn);border:1px solid var(--warn)}}.likely{{color:var(--ok);border:1px solid var(--ok)}}</style></head><body>
<header><h1>Search &amp; rescue over LoRa: pictures received</h1>
<span class="stat">pictures <b>{n}</b></span><span class="stat">people detected <b>{people}</b></span>
<span class="stat">last signal <b>{signal}</b></span><span class="stat">updated <b>{now}</b></span></header>
{body}</body></html>"""


def write_gallery(out: Path, st: G.GroundStation, info: dict) -> Path:
    cards = []
    for c in reversed(info["rois"]):
        desc = st.described.get(c["track"])
        sw = f'<span class="swatch" style="background:{c["rgb"]}"></span>' if c.get("rgb") else ""
        check = ""
        if c["ground_conf"] is not None:
            check = (f'<span class="ok">trained model: person ({c["ground_conf"]:.0%})</span>' if c["ground_conf"] >= G.VERIFY_PERSON_MIN
                     else f'<span class="warn">trained model: probably not a person ({c["ground_conf"]:.0%})</span>')
        state = ('<span class="ok">complete</span>' if not c["missing"]
                 else f'<span class="warn">{len(c["missing"])} piece(s) lost</span>')
        badge = {1: '<span class="lvl possible">possible person</span>',
                 2: '<span class="lvl likely">likely person</span>'}.get(c.get("level", 0), "")
        cards.append(f'<div class="card"><img src="{html.escape(c["file"])}" alt="person {c["track"]}">'
                     f'<div class="meta"><span class="t">Person {c["track"]} &middot; {c["time"]} {badge}</span>'
                     f'<span class="m">{sw}{html.escape(desc) if desc else "no description"}</span>'
                     f'<span class="m">{c["w"]}&times;{c["h"]} px, {c["bytes"]} bytes, quality {c["q"]} &middot; {state}</span>'
                     + (f'<span class="m">Sent because {html.escape(c["why"])}</span>' if c.get("why") else "")
                     + (f'<span class="m">{c["on_air"]:.1f} s on air'
                        + (f', {c["after_seen"]:.1f} s after the person was first reported' if c.get("after_seen") is not None else "")
                        + "</span>" if c.get("on_air") is not None else "")
                     + (f'<span class="m">Taken {c["taken"]}, here {c["taken_to_done"]:.1f} s later</span>'
                        if c.get("taken_to_done") is not None else "")
                     + (f'<span class="m">{check}</span>' if check else "") + "</div></div>")
    body = f'<main>{"".join(cards)}</main>' if cards else '<div class="empty">Waiting for the first picture...</div>'
    page = PAGE.format(n=len(info["rois"]), people=len(info["tracks"]), signal=info["signal"],
                       now=time.strftime("%H:%M:%S"), body=body)
    path = out / "gallery.html"
    path.write_text(page, encoding="utf8")
    return path


# The picture's own rule gives its level; the track's latest level may have risen since.
_RULE_LEVEL = {P.RULE_POSSIBLE_MEAN: 1, P.RULE_LIKELY_MEAN: 2, P.RULE_LIKELY_STRONG: 2}


class DemoStation(G.GroundStation):
    """Ground station that also keeps what the gallery needs."""

    def __init__(self, out: Path, verifier=None, header_dir: Path | None = None):
        super().__init__(out, verifier, header_dir=header_dir)
        self.info = {"rois": [], "tracks": set(), "signal": "-"}
        self._bytes: dict[tuple, int] = {}
        self._rgb: dict[int, str] = {}

    def handle(self, p, rssi, snr, t_rx=None):
        if rssi or snr:
            self.info["signal"] = f"{rssi:.0f} dBm / SNR {snr:.1f} dB"
        if isinstance(p, P.Detect):
            self.info["tracks"].update((self.session, q.track) for q in p.people)
        if isinstance(p, P.RoiTile):
            key = (p.track, p.roi)
            self._bytes[key] = self._bytes.get(key, 0) + (0 if p.index in self.buffers.get(key, {}) else len(p.data))
        if isinstance(p, P.Describe):
            self._rgb[p.track] = "#%02x%02x%02x" % p.rgb
        if isinstance(p, P.Hello):
            super().handle(p, rssi, snr, t_rx)  # finishes the open picture under the old session first
            self._rgb.clear()
            self._bytes.clear()
            return
        super().handle(p, rssi, snr, t_rx)

    def finish_roi(self):
        key = self.current
        r = self.infos.get(key) if key else None
        path = super().finish_roi()
        if r is not None:
            conf = self.last_conf
            tm = self.last_timing
            self.info["rois"].append(dict(track=r.track, file=f"{self.roi_stem(r.track, r.roi)}_x4.png", w=r.w, h=r.h, q=r.quality,
                                          bytes=self._bytes.get(key, 0), missing=list(self.last_missing),
                                          time=G.clock(tm.get("rx_done"))[:8] or time.strftime("%H:%M:%S"), ground_conf=conf,
                                          on_air=tm.get("on_air_s"), after_seen=tm.get("after_first_seen_s"),
                                          taken=G.clock(tm.get("taken"))[:10], taken_to_done=tm.get("taken_to_done_s"),
                                          rgb=self._rgb.get(r.track), why=P.why_sent(r),
                                          level=_RULE_LEVEL.get(r.rule, self.levels.get(r.track, 0))))
            write_gallery(self.out, self, self.info)
        return path


def live_lines(host: str):
    """Lines from the gateway's receiver. If the link drops (USB power dip, cable), says so and reconnects,
    keeping the same gallery and pictures."""
    import lg01_link

    pw = os.environ.get("LG01_PASSWORD", "dragino")
    first = True
    while True:
        try:
            try:
                conn = lg01_link.connect(host, password=pw)
            except Exception:  # noqa: BLE001 - authentication or network: ask for the password only if reachable
                if not gateway_ok(host):
                    raise
                pw = getpass.getpass("Gateway password: ")
                conn = lg01_link.connect(host, password=pw)
            say("    Receiving. Now press RESET on the camera and walk into view. Ctrl+C to stop." if first
                else "    Gateway back. Receiving again.")
            first = False
            yield from lg01_link.lines(conn)
            say("!! Lost the gateway (stream ended). Reconnecting...")
        except KeyboardInterrupt:
            raise
        except Exception as e:  # noqa: BLE001 - network adapter dropped etc.: keep trying
            say(f"!! Lost the gateway ({type(e).__name__}). Check the LAN cable / network adapter. Retrying in 5 s...")
            time.sleep(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gateway", default="10.130.1.1")
    ap.add_argument("--replay", type=Path, help="play back a recorded session.log instead of live hardware")
    ap.add_argument("--speed", type=float, default=20.0, help="replay speed-up (lines per second)")
    ap.add_argument("--verify", help="YOLO weights for the double-check (default: the trained model if present)")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    out = HERE / "out" / time.strftime("demo_%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    weights = a.verify or (str(TRAINED) if TRAINED.exists() else None)
    verifier = None
    if weights:
        G.VERIFY_PERSON_MIN = G.verify_cutoff(weights)  # each model has its own cutoff
        say(f"Loading the trained person model for the double-check ({Path(weights).name}, "
            f"person from {G.VERIFY_PERSON_MIN:.0%})...")
        verifier = G.yolo_verifier(weights)
    st = DemoStation(out, verifier, header_dir=HERE / "out" / "headers")  # shared: a relaunch still decodes
    gallery = write_gallery(out, st, st.info)
    if not a.no_browser:
        webbrowser.open(gallery.as_uri())
    say(f"Gallery: {gallery}")

    if a.replay:
        say(f"Rehearsal: playing back {a.replay}")
        lines = (l for l in a.replay.open(encoding="utf8") if not time.sleep(1 / a.speed))
    else:
        say("1/3 Gateway...")
        if not gateway_ok(a.gateway):
            say(f"!! Gateway {a.gateway} not reachable. Check: gateway powered for 2 minutes, LAN cable in the "
                "gateway's LAN port, network adapter plugged in (or laptop on WiFi dragino-xxxxxx).")
            sys.exit(1)
        say("    Gateway OK")
        say("2/3 Uno + LoRa Shield...")
        uno = find_uno()
        if uno:
            say(f"    Uno found on {uno.port}")
            threading.Thread(target=watch_uno, args=(uno,), daemon=True).start()
        else:
            say("    Uno not found on USB (fine if it runs on a power bank). Continuing.")
        say("3/3 Receiver on the gateway...")
        lines = live_lines(a.gateway)

    log = (out / "session.log").open("a", encoding="utf8")
    try:
        for line in lines:
            t_rx, line = G.split_arrival(line)
            if t_rx is None and not a.replay:
                t_rx = time.time()  # live: stamp the arrival time into the recording
            log.write((f"@{t_rx:.3f} " if t_rx is not None else "") + (line if line.endswith("\n") else line + "\n"))
            log.flush()
            try:
                parsed = G.parse_line(line)
            except ValueError:
                continue
            if parsed is None:
                continue
            st.handle(parsed[2], parsed[0], parsed[1], t_rx)
    except KeyboardInterrupt:
        pass
    finally:
        st.finish_roi()
        write_gallery(out, st, st.info)
        log.close()
        say(f"Stopped. {len(st.info['rois'])} picture(s) in {out}")


if __name__ == "__main__":
    main()
