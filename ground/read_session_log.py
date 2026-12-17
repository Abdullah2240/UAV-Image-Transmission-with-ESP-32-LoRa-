"""Prints what a recorded run contains, one line per packet: HELLO, DETECT (track, level, average, position), pictures, LOST.

    python ground/read_session_log.py ground/out                 # every demo_*/session.log under it
    python ground/read_session_log.py ground/out/demo_X/session.log
On 17 Dec this showed that tracks sat at about E+-8 N+-6 m (the centres of the four quarters at 30 m), so tracks followed
quarters, not people, and one person made several tracks.
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "protocol")]
import ground_station as G  # noqa: E402
import packets as P  # noqa: E402


def show(log: Path):
    print("=====", log.parent.name)
    for line in log.open(errors="replace"):
        try:
            r = G.parse_line(line)
        except ValueError:
            continue
        if not r:
            continue
        p = r[2]
        if isinstance(p, P.Hello):
            print("  HELLO")
        elif isinstance(p, P.Detect):
            for q in p.people:
                print(f"  DETECT t={p.t_s:.1f} track {q.track} level {q.cls} conf {q.conf:.2f} "
                      f"E{q.east_m:+.1f} N{q.north_m:+.1f} h{q.h_m}")
        elif isinstance(p, P.RoiInfo):
            why = P.why_sent(p) if hasattr(P, "why_sent") else ""
            why = f"  ({why})" if why else ""  # old recordings carry no reason
            print(f"  PICTURE track {p.track} roi {p.roi} {p.w}x{p.h} q{p.quality}{why}")
        elif isinstance(p, P.Lost):
            print(f"  LOST track {p.track} t={p.t_s:.1f}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for a in sys.argv[1:]:
        a = Path(a)
        for log in ([a] if a.is_file() else sorted(a.glob("**/session.log"))):
            show(log)


if __name__ == "__main__":
    main()
