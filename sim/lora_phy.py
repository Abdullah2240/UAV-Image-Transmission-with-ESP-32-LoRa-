"""LoRa time-on-air (Semtech AN1200.13 / SX1276 datasheet formula) and fragmentation helpers."""
from __future__ import annotations

import math

MAX_PAYLOAD = 255


def symbol_time(sf: int, bw: float = 125e3) -> float:
    return (2**sf) / bw


def time_on_air(payload: int, sf: int, bw: float = 125e3, cr: int = 1, preamble: int = 8,
                explicit_header: bool = True, crc: bool = True) -> float:
    """Seconds on air for one packet. cr=1..4 means 4/5..4/8. LDRO on when T_sym > 16 ms."""
    if not 0 <= payload <= MAX_PAYLOAD:
        raise ValueError(f"payload {payload} outside 0..{MAX_PAYLOAD}")
    ts = symbol_time(sf, bw)
    de = 1 if ts > 0.016 else 0
    ih = 0 if explicit_header else 1
    num = 8 * payload - 4 * sf + 28 + 16 * int(crc) - 20 * ih
    n_payload = 8 + max(math.ceil(num / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (preamble + 4.25) * ts + n_payload * ts


def packets_for(nbytes: int, header: int = 5) -> list[int]:
    """Split nbytes of ROI data into LoRa payload sizes, each carrying `header` bytes of our ROI_TILE header."""
    room = MAX_PAYLOAD - header
    full, rest = divmod(nbytes, room)
    return [MAX_PAYLOAD] * full + ([rest + header] if rest else [])


def airtime_for(nbytes: int, sf: int, header: int = 5, **kw) -> float:
    return sum(time_on_air(p, sf, **kw) for p in packets_for(nbytes, header))
