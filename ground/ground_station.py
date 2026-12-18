"""Ground station: reads the receiver node's serial output, rebuilds ROI images, logs detections.

Usage:
  python ground_station.py --port COM5            # live, from the receiver board
  python ground_station.py --replay session.log   # replay a recorded session
Output goes to ground/out/: [s<n>_]roi_t<track>_r<roi>.png (s<n> = drone session n, counted by HELLO) (x4 enlarged copy too), detections.csv, session.log
"""
from __future__ import annotations

import argparse
import csv
import io
import struct
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "protocol"))
import packets as P  # noqa: E402

GREY = (128, 128, 128)

# The AI-Thinker OV5640 at 10 MHz XCLK has a fixed green cast: its auto white balance never converges at that
# clock, and raising the clock to 20 MHz (which does fix it) overheats the board, so it is corrected here
# instead. First measured 2026-12-15 on one neutral scene (gains 1.08, 0.91, 1.02); that left the received
# pictures of the 17 Dec live run still +12.8 greener than red/blue. Re-measured 2026-12-18 over the mid-tones
# (no channel above 235 or below 10) of all 40 pictures of that run: R 87.4 G 120.5 B 95.0, mean 101.0.
COLOUR_GAIN = (1.155, 0.838, 1.063)
# Where the sensor is near saturation, green clips first, so scaling the channels turns lights and windows
# pink. Once even the dimmest raw channel reaches this, the pixel fades to neutral grey (fully at +60).
# The dimmest channel, not the brightest: a vivid red or blue shirt has one channel high but is not blown out.
HIGHLIGHT_FROM = 150
# The cast also changes with the light (stronger in dim rooms), so each finished picture gets a gentle extra
# balance from its own mid-tones: half-strength and capped, so a scene that really is one colour (a green
# wall) is not pushed to purple. 17 Dec run: green excess 12.8 -> 3.2; dim 18 Dec run: 17.8 -> 8.9.
PICTURE_BALANCE_LIMITS = (0.85, 1.2)


def colour_fix(img: "Image.Image") -> "Image.Image":
    """Undoes the camera's fixed green cast. Apply per tile, never to the grey 'missing tile' filler."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    out = np.clip(a * np.array(COLOUR_GAIN, dtype=np.float32), 0, 255)
    w = np.clip((a.min(axis=2) - HIGHLIGHT_FROM) / 60.0, 0, 1)[..., None]
    out = out * (1 - w) + out.mean(axis=2, keepdims=True) * w
    return Image.fromarray(np.round(out).astype(np.uint8), "RGB")


# The camera measures a person's clothing colour on its own (green-tinted) image and sends the raw value.
# Faint greens and yellow-greens are mostly that tint, so below this saturation they are named grey/black/white.
# On 282 descriptions from 15-18 Dec: "lime"/"green" names went from 148 to 42.
TINT_SATURATION = 0.45


def corrected_rgb(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """The camera's clothing colour with the same green-cast gains as the pictures."""
    return tuple(min(255, round(c * g)) for c, g in zip(rgb, COLOUR_GAIN))


def describe_colour(rgb: tuple[int, int, int]) -> str:
    """Clothing colour word after undoing the camera's green cast."""
    import colorsys
    fixed = corrected_rgb(rgb)
    h, s, v = colorsys.rgb_to_hsv(*(c / 255 for c in fixed))
    if 60 <= h * 360 <= 170 and s < TINT_SATURATION:
        return "black" if v < 0.2 else "grey" if v < 0.75 else "white"
    return P.colour_name(fixed)


def picture_balance(canvas: "Image.Image", boxes: list[tuple[int, int, int, int]]) -> "Image.Image":
    """Gentle per-picture white balance over the received tiles only (boxes), so the grey filler stays neutral."""
    if not boxes:
        return canvas
    a = np.asarray(canvas, dtype=np.float32).copy()
    px = np.concatenate([a[y0:y1, x0:x1].reshape(-1, 3) for x0, y0, x1, y1 in boxes])
    mid = px[(px.max(axis=1) < 220) & (px.min(axis=1) > 8)]
    if len(mid) < 30:  # almost all black or blown out: nothing reliable to balance on
        return canvas
    mean = mid.mean(axis=0)
    gain = np.clip(np.sqrt(mean.mean() / np.maximum(mean, 1)), *PICTURE_BALANCE_LIMITS)
    for x0, y0, x1, y1 in boxes:
        tile = a[y0:y1, x0:x1]
        # Lights and windows were already made neutral by colour_fix: leave bright pixels out of this extra balance,
        # or a green-heavy picture pushes them pink (18 Dec run: bright areas +15.5 pink before this).
        keep = np.clip((tile.min(axis=2, keepdims=True) - HIGHLIGHT_FROM) / 60.0, 0, 1)
        a[y0:y1, x0:x1] = np.clip(tile * (gain * (1 - keep) + keep), 0, 255)
    return Image.fromarray(np.round(a).astype(np.uint8), "RGB")


EOI = b"\xff\xd9"

# The laptop's second opinion calls a picture a person from this score. Set on 17 Dec for plain YOLO11m: it scores small
# people low (most under 0.25) but no empty camera picture above 0.03, so 0.10 finds 21 of 37 camera people, 0 of 17 false.
VERIFY_PERSON_MIN = 0.10
# Other models keep the cutoff they were used with before (our first SAR fine-tune: 0.25).
VERIFY_CUTOFFS = {"yolo11m.pt": 0.10,
                  # 18 Dec, camera pictures: 0.38 finds 28/37 people, 1/17 false; today's run 3/3 people, 0/2 false
                  "rtdetr-l.pt": 0.38}


def verify_cutoff(weights: str) -> float:
    return VERIFY_CUTOFFS.get(Path(weights).name, 0.25)


DETECT_AIR_S = 0.046  # a 13-byte DETECT on air at SF7 (protocol/SPEC.md): the least delay any detection can have
CAM_WRAP_S = 6553.6  # the camera's 0.1 s counter (16 bits) starts again after this


def split_arrival(line: str) -> tuple[float | None, str]:
    """'@<laptop unix time> <line>' (how session.log stores arrival times since 17 Dec) -> (time, line).
    Lines without the stamp (older recordings) give (None, line)."""
    if line.startswith("@"):
        stamp, _, rest = line.partition(" ")
        try:
            return float(stamp[1:]), rest
        except ValueError:
            pass
    return None, line


def clock(t: float | None) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}" if t else ""


def parse_line(line: str):
    """Packet lines (protocol/LINE.md) -> (rssi, snr, packet); other lines -> None. Bad packets raise ValueError.

    'PKT <rssi> <snr> <hex>' comes from a ground receiver; 'TX <hex>' comes straight from the drone (wired test).
    """
    _, line = split_arrival(line)
    parts = line.strip().split()
    if len(parts) == 4 and parts[0] == "PKT":
        rssi, snr, hexdata = float(parts[1]), float(parts[2]), parts[3]
    elif len(parts) == 2 and parts[0] == "TX":
        rssi, snr, hexdata = 0.0, 0.0, parts[1]
    else:
        return None
    try:
        return rssi, snr, P.decode(bytes.fromhex(hexdata))
    except struct.error as e:  # wrong body length (truncated line, foreign LoRa packet)
        raise ValueError(str(e)) from e


class Acker:
    """Answers ack requests exactly like the ground receiver firmware (wired test mode, --direct)."""

    def __init__(self):
        self.track, self.roi, self.bitmap, self.seq = 0xFF, 0xFF, 0, 0

    def _select(self, track: int, roi: int) -> None:
        if (track, roi) != (self.track, self.roi):
            self.track, self.roi, self.bitmap = track, roi, 0

    def handle(self, p, rssi: float, snr: float) -> bytes | None:
        """Returns the encoded ACK to send back, or None."""
        if isinstance(p, P.RoiInfo):
            self._select(p.track, p.roi)
        elif isinstance(p, P.RoiTile) and p.index < 32:
            self._select(p.track, p.roi)
            self.bitmap |= 1 << p.index
        if not p.ack_req:
            return None
        tile = isinstance(p, P.RoiTile)
        ack = P.Ack(node=0, seq=self.seq, ack_req=False, acked_seq=p.seq,
                    track=self.track if tile else 0xFF, roi=self.roi if tile else 0xFF,
                    bitmap=self.bitmap if tile else 0, rssi_dbm=round(rssi), snr_db=snr)
        self.seq = (self.seq + 1) & 0xFF
        return P.encode(ack)


_STD_LUMA = [16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29,
             51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121,
             120, 101, 72, 92, 95, 98, 112, 100, 103, 99]
_STD_CHROMA = [17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99, 47, 66, 99, 99,
               99, 99, 99, 99] + [99] * 32
_ZIGZAG = [0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
           35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47,
           55, 62, 63]


def rescale_header(header: bytes, quality: int) -> bytes:
    """Same JPEG header with its 8-bit quantisation tables replaced by the standard tables at `quality` (IJG scaling:
    5000/q below 50, 200-2q from 50), table 0 = luma, table 1 = chroma."""
    s = 5000 // quality if quality < 50 else 200 - 2 * quality
    out, i = bytearray(header), 2
    while i + 4 <= len(out) and out[i] == 0xFF:
        marker, seg = out[i + 1], struct.unpack(">H", out[i + 2:i + 4])[0]
        if marker == 0xDB:
            j = i + 4
            while j < i + 2 + seg:
                tid = out[j] & 0x0F
                std = _STD_LUMA if tid == 0 else _STD_CHROMA
                vals = [max(1, min(255, (v * s + 50) // 100)) for v in std]
                out[j + 1:j + 65] = bytes(vals[z] for z in _ZIGZAG)
                j += 65
        if marker == 0xDA:
            break
        i += 2 + seg
    return bytes(out)


class GroundStation:
    def __init__(self, out_dir: Path, verifier=None, fix_colour: bool = True, header_dir: Path | None = None):
        """verifier: optional callable(PIL.Image) -> person confidence, run on every rebuilt ROI.
        fix_colour: correct the camera's green cast (COLOUR_GAIN); False saves the pixels as received.
        header_dir: where JPEG headers are cached (default out_dir/headers); share it between runs so pictures
        decode even when the drone sent its headers before this program started."""
        self.out = Path(out_dir)
        self.verifier = verifier
        self.fix_colour = fix_colour
        self.out.mkdir(parents=True, exist_ok=True)
        self._hdr_dir = Path(header_dir) if header_dir else self.out / "headers"
        self._hdr_dir.mkdir(parents=True, exist_ok=True)
        self.headers: dict[tuple, bytes] = {}
        for f in self._hdr_dir.glob("q*_*x*_m*.bin"):  # headers survive a restart of this script
            q, size, m = f.stem.split("_")
            tw, th = size.split("x")
            self.headers[(int(q[1:]), int(tw), int(th), int(m[1:]))] = f.read_bytes()
        self._hdr_parts: dict[tuple, dict[int, bytes]] = {}
        self.infos: dict[tuple, P.RoiInfo] = {}
        self.buffers: dict[tuple, dict[int, bytes]] = {}  # tiles per (track, roi), kept even without ROI_INFO
        self.current: tuple | None = None
        self.done: set[tuple] = set()
        self.last_missing: list[int] = []
        self.last_path: Path | None = None
        self.origin: tuple[float, float] | None = None
        self._det = self._table("detections", "t_s,track,class,conf,east_m,north_m,vx,vy,w_m,h_m,rssi_dbm,snr_db,"
                                              "rx_time,delay_s\n")
        # When things arrived (laptop clock) and how late. The camera has no real clock, only seconds since it
        # started, so its clock is lined up with the laptop's on the fastest detection seen: delay_s is the extra
        # time a packet took compared with that fastest one, plus the fastest one's own airtime.
        self.now: float | None = None  # arrival time of the packet being handled
        self._cam_last = self._cam_wrap = self._offset = None
        self.first_seen: dict[int, float] = {}  # track -> laptop time of its first DETECT this session
        self._rx_first: dict[tuple, float] = {}
        self._rx_last: dict[tuple, float] = {}
        self.last_timing: dict = {}
        self.last_conf: float | None = None
        self.last_delay: float | None = None
        self.described: dict[int, str] = {}  # track -> "red, lying down"
        self.levels: dict[int, int] = {}  # track -> certainty level from DETECT (1 possible, 2 likely)
        self.session = 0  # +1 at every HELLO: a restarted drone reuses track and roi numbers
        self._people = self.out / "people.csv"
        if not self._people.exists():
            self._people.write_text("track,colour,rgb,pose\n")
        self._rois = self._table("rois", "track,roi,w,h,quality,n_tiles,missing,rule,reason,score,ground_conf,"
                                         "rx_first,rx_done,on_air_s,after_first_seen_s,taken,taken_to_done_s\n")

    def _table(self, name: str, header: str) -> Path:
        """name.csv, or name_v2.csv, name_v3.csv... when an older table with other columns is already there: rows of
        different versions are never mixed under one header."""
        path, n = self.out / f"{name}.csv", 1
        while path.exists() and path.open(encoding="utf8").readline() != header:
            n += 1
            path = self.out / f"{name}_v{n}.csv"
        if not path.exists():
            path.write_text(header)
        return path

    def delay(self, t_s: float) -> float | None:
        """Estimated seconds between the camera's time stamp t_s and arrival (self.now), see __init__."""
        if self.now is None:
            return None
        if self._cam_last is not None and t_s < self._cam_last - CAM_WRAP_S / 2:
            self._cam_wrap = (self._cam_wrap or 0.0) + CAM_WRAP_S
        self._cam_last = t_s
        off = self.now - (t_s + (self._cam_wrap or 0.0))
        self._offset = off if self._offset is None else min(self._offset, off)
        return off - self._offset + DETECT_AIR_S

    def laptop_time(self, t_s: float | None) -> float | None:
        """Laptop time of camera time t_s (e.g. when a picture was taken), on the clock line-up of delay(); None
        until a detection has set it. Does not move the line-up: t_s is usually a little older than the newest DETECT."""
        if t_s is None or self._offset is None:
            return None
        wrap = self._cam_wrap or 0.0
        if self._cam_last is not None and t_s > self._cam_last + CAM_WRAP_S / 2:
            wrap -= CAM_WRAP_S  # taken just before the camera's counter started again
        return t_s + wrap + self._offset - DETECT_AIR_S

    def _complete(self, key) -> bool:
        info = self.infos.get(key)
        return info is not None and len(self.buffers.get(key, {})) >= info.n_tiles

    def handle(self, p, rssi: float, snr: float, t_rx: float | None = None) -> None:
        """t_rx: laptop time the packet arrived (now if not given; from the recording when replaying)."""
        self.now = t_rx if t_rx is not None else time.time()
        if isinstance(p, P.Hello):
            # The drone restarted: its track and roi numbers start again at 1 and 0, so pictures already finished
            # under those numbers must not hide the new ones.
            self.finish_roi()
            self.session += 1
            self.done.clear()
            self.infos.clear()
            self.buffers.clear()
            self.described.clear()
            self.levels.clear()
            self.first_seen.clear()
            self._rx_first.clear()
            self._rx_last.clear()
            self._cam_last = self._cam_wrap = self._offset = None  # a restarted camera starts its clock at 0
            self.origin = (p.lat, p.lon)
            print(f"HELLO node {p.node}: origin {p.lat:.6f},{p.lon:.6f} SF{p.sf} frame {p.frame_w}x{p.frame_h}")
        elif isinstance(p, P.Hdr):
            key = (p.quality, p.tile_w, p.tile_h, p.mode)
            parts = self._hdr_parts.setdefault(key, {})
            parts[p.part] = p.data
            if len(parts) == p.n_parts and key not in self.headers:
                self.headers[key] = b"".join(parts[i] for i in range(p.n_parts))
                (self._hdr_dir / f"q{key[0]}_{key[1]}x{key[2]}_m{key[3]}.bin").write_bytes(self.headers[key])
                print(f"HDR cached q={p.quality} {p.tile_w}x{p.tile_h} ({len(self.headers[key])} B)")
        elif isinstance(p, P.RoiInfo):
            key = (p.track, p.roi)
            if key == self.current or key in self.done:
                return  # repeated in a resend round
            self.finish_roi()
            self._rx_first.setdefault(key, self.now)
            self.infos[key], self.current = p, key
            if self._complete(key):
                self.finish_roi()
        elif isinstance(p, P.RoiTile):
            key = (p.track, p.roi)
            if key in self.done:
                return
            self.buffers.setdefault(key, {})[p.index] = p.data
            self._rx_first.setdefault(key, self.now)
            self._rx_last[key] = self.now
            if key == self.current and self._complete(key):
                self.finish_roi()
        elif isinstance(p, P.Detect):
            d = self.last_delay = self.delay(p.t_s)
            with open(self._det, "a", newline="") as f:
                w = csv.writer(f)
                for q in p.people:
                    self.levels[q.track] = q.cls
                    self.first_seen.setdefault(q.track, self.now)
                    w.writerow([p.t_s, q.track, q.cls, round(q.conf, 3), q.east_m, q.north_m, q.vx, q.vy, q.w_m, q.h_m,
                                rssi, snr, clock(self.now), "" if d is None else round(d, 3)])
                    lvl = {1: " POSSIBLE", 2: " LIKELY"}.get(q.cls, "")
                    late = f", arrived {clock(self.now)} ~{d:.2f} s after the camera saw it" if d is not None else ""
                    print(f"DETECT{lvl} t={p.t_s:.1f}s track {q.track} conf {q.conf:.2f} at E{q.east_m:+.1f} N{q.north_m:+.1f} m "
                          f"(rssi {rssi:.0f} dBm, snr {snr:.1f} dB{late})")
        elif isinstance(p, P.Describe):
            colour = describe_colour(p.rgb) if self.fix_colour else P.colour_name(p.rgb)
            pose = {P.POSE_UPRIGHT: "upright", P.POSE_LYING: "lying down"}.get(p.pose, "posture unclear")
            self.described[p.track] = f"{colour}, {pose}"
            with open(self._people, "a", newline="") as f:
                csv.writer(f).writerow([p.track, colour, "#%02x%02x%02x" % p.rgb, pose])
            print(f"DESCRIBE track {p.track}: wearing {colour}, {pose}")
        elif isinstance(p, P.Lost):
            print(f"LOST track {p.track} last at E{p.east_m:+.1f} N{p.north_m:+.1f} m")

    def header_for(self, quality: int, tile_w: int, tile_h: int, mode: int) -> bytes | None:
        """The JPEG header for these settings: the one the drone sent, or else rebuilt from any cached header of the
        same tile size. Headers of different qualities differ only in their quantisation tables, which follow the
        standard IJG scaling (checked byte for byte on the camera's q30/q40 headers). This keeps pictures decodable
        when the gateway acknowledged a header that never reached the laptop (the drone then never resends it)."""
        key = (quality, tile_w, tile_h, mode)
        if key not in self.headers:
            base = next((h for (q, w, hh, m), h in self.headers.items() if (w, hh, m) == key[1:]), None)
            if base is not None:
                self.headers[key] = rescale_header(base, quality)
                print(f"HDR q={quality} {tile_w}x{tile_h} rebuilt from a cached header (the drone's copy was lost)")
        return self.headers.get(key)

    def roi_stem(self, track: int, roi: int) -> str:
        return (f"s{self.session}_" if self.session else "") + f"roi_t{track}_r{roi}"

    def finish_roi(self) -> Path | None:
        """Renders the current ROI (missing or undecodable tiles grey) and saves it. Returns the newest PNG path."""
        if self.current is None:
            return self.last_path
        key, self.current = self.current, None
        r = self.infos.pop(key)
        tiles = self.buffers.pop(key, {})
        self.done.add(key)
        canvas, self.last_missing, hdr = self.render(r, tiles)
        stem = f"{self.roi_stem(r.track, r.roi)}"
        path = self.out / f"{stem}.png"
        canvas.save(path)
        canvas.resize((r.w * 4, r.h * 4), Image.NEAREST).save(self.out / f"{stem}_x4.png")
        return self._finished(key, r, canvas, path, hdr)

    def render(self, r: P.RoiInfo, tiles: dict[int, bytes]):
        """The picture from the tiles there are so far (missing or undecodable ones grey).
        Returns (image, missing tile numbers, JPEG header or None)."""
        hdr = self.header_for(r.quality, r.tile, r.tile, 0)
        canvas = Image.new("RGB", (r.w, r.h), GREY)
        cols = r.w // r.tile
        missing = []
        boxes = []
        for i in range(r.n_tiles):
            body = tiles.get(i)
            if body is None or hdr is None:
                missing.append(i)
                continue
            try:
                # A truncated or corrupt tile must raise, so it is counted missing and re-requested.
                # PIL's LOAD_TRUNCATED_IMAGES is process-wide and something else in the same process
                # may have switched it on (detector/build_dataset.py does, for overnight runs), which
                # would silently turn a lost tile into garbage pixels reported as "complete".
                truncated_ok = ImageFile.LOAD_TRUNCATED_IMAGES
                ImageFile.LOAD_TRUNCATED_IMAGES = False
                try:
                    tile = Image.open(io.BytesIO(hdr + body + EOI))
                    tile.load()
                finally:
                    ImageFile.LOAD_TRUNCATED_IMAGES = truncated_ok
            except OSError:  # corrupted tile data
                missing.append(i)
                continue
            patch = tile.convert("RGB")
            if self.fix_colour:
                patch = colour_fix(patch)  # per tile: the grey filler for missing tiles must stay neutral
            x0, y0 = (i % cols) * r.tile, (i // cols) * r.tile
            canvas.paste(patch, (x0, y0))
            boxes.append((x0, y0, x0 + patch.width, y0 + patch.height))
        if self.fix_colour:
            canvas = picture_balance(canvas, boxes)
        return canvas, missing, hdr

    def _finished(self, key, r: P.RoiInfo, canvas, path: Path, hdr) -> Path:
        note = "no header yet" if hdr is None else f"missing tiles {self.last_missing}" if self.last_missing else "complete"
        conf = self.verifier(canvas) if self.verifier else float("nan")
        self.last_conf = conf if self.verifier else None
        first = self._rx_first.pop(key, None)
        done = self._rx_last.pop(key, first)
        seen = self.first_seen.get(r.track)
        taken = self.laptop_time(r.t_s)
        self.last_timing = dict(rx_first=first, rx_done=done,
                                on_air_s=done - first if first is not None and done is not None else None,
                                after_first_seen_s=done - seen if seen is not None and done is not None else None,
                                taken=taken, taken_to_done_s=done - taken if taken is not None and done is not None else None)
        if self.verifier:
            note += f", ground detector person conf {conf:.2f} ({'person' if conf >= VERIFY_PERSON_MIN else 'probably not'})"
        with open(self._rois, "a", newline="") as f:
            csv.writer(f).writerow([r.track, r.roi, r.w, r.h, r.quality, r.n_tiles, len(self.last_missing), r.rule, r.reason,
                                    round(r.score, 2), f"{conf:.3f}", clock(first), clock(done),
                                    *("" if v is None else round(v, 3) for v in (self.last_timing["on_air_s"],
                                                                                self.last_timing["after_first_seen_s"])),
                                    clock(taken), "" if self.last_timing["taken_to_done_s"] is None
                                    else round(self.last_timing["taken_to_done_s"], 3)])
        print(f"ROI track {r.track} roi {r.roi}: {r.w}x{r.h}, {r.n_tiles} tiles, q={r.quality} -> {path.name} ({note})")
        if P.why_sent(r):
            print(f"    sent because {P.why_sent(r)}")
        tm = self.last_timing
        if tm["on_air_s"] is not None:
            seen_txt = f", {tm['after_first_seen_s']:.1f} s after the person was first reported" if tm["after_first_seen_s"] is not None else ""
            print(f"    arrived {clock(done)}: {tm['on_air_s']:.1f} s from first to last piece{seen_txt}")
        if tm["taken_to_done_s"] is not None:
            print(f"    taken {clock(taken)} by the camera: complete {tm['taken_to_done_s']:.1f} s later")
        self.last_path = path
        return path


def yolo_verifier(weights: str):
    """Second opinion on the ground: person confidence of a YOLO model on the rebuilt ROI."""
    from ultralytics import RTDETR, YOLO

    model = (RTDETR if "rtdetr" in Path(weights).name.lower() else YOLO)(weights)

    def check(img: Image.Image) -> float:
        s = 256 / img.height
        up = img.resize((max(1, round(img.width * s)), 256), Image.BICUBIC)
        canvas = Image.new("RGB", (max(320, up.width), 320), (114, 114, 114))
        canvas.paste(up, ((canvas.width - up.width) // 2, 32))
        r = model.predict(canvas, imgsz=320, conf=0.001, classes=[0], verbose=False)[0]
        return float(r.boxes.conf.max()) if len(r.boxes) else 0.0

    return check


def _open_serial(port: str, baud: int):
    import serial  # pyserial

    # RTS/DTR released before opening: the ESP32-CAM-MB base board's auto-reset circuit holds the ESP32 in reset
    # (or in flashing mode) while they are asserted, so the board would never run.
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout = port, baud, 1
    ser.rts = False
    ser.dtr = False
    ser.open()
    return ser


def _lines(ser):
    while True:
        raw = ser.readline()
        if raw:
            yield raw.decode(errors="replace")


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--port", help="ground receiver's serial port (PKT lines)")
    src.add_argument("--direct", metavar="PORT", help="wired test: drone's serial port (TX lines); this script answers ACKs")
    src.add_argument("--lg01", metavar="HOST", nargs="?", const="10.130.1.1",
                     help="read the Dragino LG01-P gateway's receiver over its LAN cable (default 10.130.1.1)")
    src.add_argument("--replay", type=Path)
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "out")
    ap.add_argument("--verify", metavar="WEIGHTS",
                    help="run a YOLO model (yolo11n.pt or detector/runs/.../best.pt) on each rebuilt ROI")
    ap.add_argument("--raw-colour", action="store_true",
                    help="save the pixels exactly as received, without correcting the camera's green cast")
    a = ap.parse_args()
    global VERIFY_PERSON_MIN
    if a.verify:
        VERIFY_PERSON_MIN = verify_cutoff(a.verify)
    st = GroundStation(a.out, yolo_verifier(a.verify) if a.verify else None, fix_colour=not a.raw_colour)
    ser = _open_serial(a.port or a.direct, a.baud) if (a.port or a.direct) else None
    if ser:
        lines = _lines(ser)
    elif a.lg01:
        import lg01_link

        lines = lg01_link.lines(lg01_link.connect(a.lg01))
    else:
        lines = a.replay.open(encoding="utf8")
    acker = Acker() if a.direct else None
    log = (a.out / "session.log").open("a", encoding="utf8") if (ser or a.lg01) else None
    try:
        for line in lines:
            t_rx, line = split_arrival(line)
            if t_rx is None and log:
                t_rx = time.time()
            if log:
                log.write(f"@{t_rx:.3f} " + (line if line.endswith("\n") else line + "\n"))
                log.flush()
            try:
                parsed = parse_line(line)
            except ValueError as e:
                print(f"bad packet: {e}: {line.strip()[:80]}")
                continue
            if parsed is None:
                if line.strip():
                    print(f"[node] {line.strip()}")
                continue
            rssi, snr, pkt = parsed
            if acker:
                reply = acker.handle(pkt, rssi, snr)
                if reply:  # answer first: the drone is waiting
                    ser.write(f"RX {rssi:.1f} {snr:.2f} {reply.hex()}\n".encode())
            st.handle(pkt, rssi, snr, t_rx)
    except KeyboardInterrupt:
        pass
    finally:
        st.finish_roi()
        if log:
            log.close()
        print(time.strftime("stopped %H:%M:%S"))


if __name__ == "__main__":
    main()
