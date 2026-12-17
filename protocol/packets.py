"""Packet format v1 (see SPEC.md). Used by the ground station and the simulation."""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

HELLO, DETECT, ROI_INFO, ROI_TILE, ACK, LOST, HDR, DESCRIBE = range(8)
POSE_UNKNOWN, POSE_UPRIGHT, POSE_LYING = range(3)
RULE_NONE, RULE_POSSIBLE_MEAN, RULE_LIKELY_MEAN, RULE_LIKELY_STRONG = range(4)
REASON_NONE, REASON_NEW, REASON_NO_ACK, REASON_BETTER_VIEW, REASON_UPGRADE = range(5)
MAX_PAYLOAD = 255
MAX_TILE_DATA = MAX_PAYLOAD - 5
MAX_HDR_DATA = MAX_PAYLOAD - 8
MAX_PEOPLE = (MAX_PAYLOAD - 4) // 9


def _clamp(v: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, round(v)))


@dataclass
class Header:
    node: int
    seq: int
    ack_req: bool


@dataclass
class Hello(Header):
    lat: float
    lon: float
    sf: int
    frame_w: int
    frame_h: int


@dataclass
class Person:
    track: int
    cls: int
    conf: float
    east_m: float
    north_m: float
    vx: float
    vy: float
    w_m: float
    h_m: float


@dataclass
class Detect(Header):
    t_s: float
    people: list[Person] = field(default_factory=list)


@dataclass
class RoiInfo(Header):
    track: int
    roi: int
    w: int
    h: int
    tile: int
    codec: int
    quality: int
    n_tiles: int
    rule: int = RULE_NONE      # why it was sent: the sender rule, the occasion, and the score the rule saw
    reason: int = REASON_NONE
    score: float = 0.0
    t_s: float | None = 0.0    # camera time the picture was taken (same clock as DETECT); None from older cameras


@dataclass
class RoiTile(Header):
    track: int
    roi: int
    index: int
    data: bytes


@dataclass
class Hdr(Header):
    quality: int
    tile_w: int
    tile_h: int
    mode: int
    part: int
    n_parts: int
    data: bytes


@dataclass
class Ack(Header):
    acked_seq: int
    track: int
    roi: int
    bitmap: int
    rssi_dbm: int
    snr_db: float


@dataclass
class Lost(Header):
    track: int
    east_m: float
    north_m: float
    t_s: float


@dataclass
class Describe(Header):
    """What a person looks like, in 4 bytes: main clothing colour and posture (sent once per person)."""
    track: int
    rgb565: int
    pose: int

    @property
    def rgb(self) -> tuple[int, int, int]:
        v = self.rgb565
        return (v >> 11) * 255 // 31, (v >> 5 & 0x3F) * 255 // 63, (v & 0x1F) * 255 // 31


_TYPE = {Hello: HELLO, Detect: DETECT, RoiInfo: ROI_INFO, RoiTile: ROI_TILE, Ack: ACK, Lost: LOST, Hdr: HDR, Describe: DESCRIBE}


def _head(p: Header) -> bytes:
    return bytes([(_TYPE[type(p)] << 5) | (int(p.ack_req) << 4) | (p.node & 0x0F), p.seq & 0xFF])


def _pos(v: float) -> int:
    return _clamp(v * 2, -32768, 32767)


def _ds(t: float) -> int:
    return round(t * 10) & 0xFFFF


def encode(p: Header) -> bytes:
    h = _head(p)
    if isinstance(p, Hello):
        body = struct.pack(">iiBBB", round(p.lat * 1e7), round(p.lon * 1e7), p.sf, p.frame_w // 8, p.frame_h // 8)
    elif isinstance(p, Detect):
        if not 1 <= len(p.people) <= MAX_PEOPLE:
            raise ValueError(f"DETECT holds 1..{MAX_PEOPLE} people, got {len(p.people)}")
        body = struct.pack(">H", _ds(p.t_s)) + b"".join(
            struct.pack(">BBhhbbB", q.track, (q.cls & 0x0F) << 4 | _clamp(q.conf * 15, 0, 15),
                        _pos(q.east_m), _pos(q.north_m), _clamp(q.vx * 10, -128, 127), _clamp(q.vy * 10, -128, 127),
                        _clamp(q.w_m * 4, 0, 15) << 4 | _clamp(q.h_m * 4, 0, 15))
            for q in p.people)
    elif isinstance(p, RoiInfo):
        body = struct.pack(">BBHHBBBBBBH", p.track, p.roi, p.w, p.h, p.tile, p.codec, p.quality, p.n_tiles,
                           (p.rule & 0x0F) << 4 | (p.reason & 0x0F), _clamp(p.score * 100, 0, 100), _ds(p.t_s or 0.0))
    elif isinstance(p, RoiTile):
        if len(p.data) > MAX_TILE_DATA:
            raise ValueError(f"tile data {len(p.data)} B > {MAX_TILE_DATA} B")
        body = struct.pack(">BBB", p.track, p.roi, p.index) + p.data
    elif isinstance(p, Hdr):
        if len(p.data) > MAX_HDR_DATA:
            raise ValueError(f"header chunk {len(p.data)} B > {MAX_HDR_DATA} B")
        body = struct.pack(">BBBBBB", p.quality, p.tile_w, p.tile_h, p.mode, p.part, p.n_parts) + p.data
    elif isinstance(p, Ack):
        body = struct.pack(">BBBIBb", p.acked_seq, p.track, p.roi, p.bitmap, _clamp(-p.rssi_dbm, 0, 255),
                           _clamp(p.snr_db * 4, -128, 127))
    elif isinstance(p, Lost):
        body = struct.pack(">BhhH", p.track, _pos(p.east_m), _pos(p.north_m), _ds(p.t_s))
    elif isinstance(p, Describe):
        body = struct.pack(">BHB", p.track, p.rgb565 & 0xFFFF, p.pose)
    else:
        raise TypeError(type(p))
    return h + body


def decode(raw: bytes) -> Header:
    """Bytes -> packet. Any malformed packet raises ValueError (the ground station skips those)."""
    try:
        return _decode(raw)
    except struct.error as e:
        raise ValueError(f"bad packet body: {e}") from None


def _decode(raw: bytes) -> Header:
    if len(raw) < 2:
        raise ValueError("packet shorter than header")
    t, ack_req, node, seq, b = raw[0] >> 5, bool(raw[0] & 0x10), raw[0] & 0x0F, raw[1], raw[2:]
    hd = dict(node=node, seq=seq, ack_req=ack_req)
    if t == HELLO:
        lat, lon, sf, w8, h8 = struct.unpack(">iiBBB", b)
        return Hello(**hd, lat=lat / 1e7, lon=lon / 1e7, sf=sf, frame_w=w8 * 8, frame_h=h8 * 8)
    if t == DETECT:
        (ds,), rest = struct.unpack(">H", b[:2]), b[2:]
        if len(rest) == 0 or len(rest) % 9:
            raise ValueError("bad DETECT length")
        people = []
        for i in range(0, len(rest), 9):
            tr, cc, e, n, vx, vy, sz = struct.unpack(">BBhhbbB", rest[i:i + 9])
            people.append(Person(track=tr, cls=cc >> 4, conf=(cc & 0x0F) / 15, east_m=e / 2, north_m=n / 2,
                                 vx=vx / 10, vy=vy / 10, w_m=(sz >> 4) / 4, h_m=(sz & 0x0F) / 4))
        return Detect(**hd, t_s=ds / 10, people=people)
    if t == ROI_INFO:
        # 10 B: camera from before 17 Dec; 12 B: with why it was sent; 14 B: also when the picture was taken
        if len(b) not in (10, 12, 14):
            raise ValueError(f"ROI_INFO body of {len(b)} B")
        why, score = struct.unpack(">BB", b[10:12]) if len(b) >= 12 else (0, 0)
        t_s = struct.unpack(">H", b[12:14])[0] / 10 if len(b) == 14 else None
        return RoiInfo(**hd, **dict(zip(["track", "roi", "w", "h", "tile", "codec", "quality", "n_tiles"],
                                        struct.unpack(">BBHHBBBB", b[:10]))),
                       rule=why >> 4, reason=why & 0x0F, score=score / 100, t_s=t_s)
    if t == ROI_TILE:
        tr, roi, idx = struct.unpack(">BBB", b[:3])
        return RoiTile(**hd, track=tr, roi=roi, index=idx, data=bytes(b[3:]))
    if t == HDR:
        q, tw, th, mode, part, n = struct.unpack(">BBBBBB", b[:6])
        return Hdr(**hd, quality=q, tile_w=tw, tile_h=th, mode=mode, part=part, n_parts=n, data=bytes(b[6:]))
    if t == ACK:
        a, tr, roi, bm, rssi, snr = struct.unpack(">BBBIBb", b)
        return Ack(**hd, acked_seq=a, track=tr, roi=roi, bitmap=bm, rssi_dbm=-rssi, snr_db=snr / 4)
    if t == LOST:
        tr, e, n, ds = struct.unpack(">BhhH", b)
        return Lost(**hd, track=tr, east_m=e / 2, north_m=n / 2, t_s=ds / 10)
    if t == DESCRIBE:
        tr, c, pose = struct.unpack(">BHB", b)
        return Describe(**hd, track=tr, rgb565=c, pose=pose)
    raise ValueError(f"unknown packet type {t}")


def why_sent(p: RoiInfo) -> str:
    """Plain sentence: which sender rule triggered this picture. Empty for cameras that do not say."""
    rule = {RULE_POSSIBLE_MEAN: "possible: average {s} over recent frames",
            RULE_LIKELY_MEAN: "likely: average {s} over recent frames",
            RULE_LIKELY_STRONG: "likely: very sure more than once, {s}"}.get(p.rule)
    if rule is None:
        return ""
    occasion = {REASON_NO_ACK: " (sent again: not confirmed)", REASON_BETTER_VIEW: " (clearer view)",
                REASON_UPGRADE: " (raised from possible)"}.get(p.reason, "")
    return rule.format(s=f"{p.score:.0%}") + occasion


def missing_tiles(bitmap: int, n_tiles: int) -> list[int]:
    return [i for i in range(n_tiles) if not bitmap >> i & 1]


_COLOUR_NAMES = [(0, "red"), (25, "orange"), (50, "yellow"), (75, "lime"), (150, "green"), (185, "cyan"),
                 (215, "blue"), (265, "purple"), (300, "pink"), (340, "red")]


def colour_name(rgb: tuple[int, int, int]) -> str:
    """Plain colour word for a rescuer ("red", "dark blue", "white"...)."""
    r, g, b = (c / 255 for c in rgb)
    mx, mn = max(r, g, b), min(r, g, b)
    s = 0 if mx == 0 else (mx - mn) / mx
    if s < 0.25 or mx < 0.15:
        return "black" if mx < 0.2 else "grey" if mx < 0.75 else "white"
    if mx == r:
        h = 60 * ((g - b) / (mx - mn) % 6)
    elif mx == g:
        h = 60 * ((b - r) / (mx - mn) + 2)
    else:
        h = 60 * ((r - g) / (mx - mn) + 4)
    name = [n for start, n in _COLOUR_NAMES if h >= start][-1]
    if name in ("orange", "red") and mx < 0.55:
        name = "brown" if name == "orange" else "dark red"
    elif mx < 0.45:
        name = "dark " + name
    return name
