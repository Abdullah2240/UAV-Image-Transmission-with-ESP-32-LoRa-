"""End-to-end simulation (fast "confidence model" mode, docs/05): drone lawnmower pass over a flooded area,
people stranded (some drifting), detections from a statistical detector model, sending policies, LoRa link.

Compares:  BL1 full JPEG frame every 2 s | BL2 ROI on every detection | BL3 ROI once (distance dedup, no ACK)
           OURS (tracking + confidence gating + pixels once + updates + ACK + adaptive SF)
Usage:  .venv/Scripts/python run_sim.py            -> results/sim_summary.md
"""
from __future__ import annotations

import math
import statistics as st
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from channel import Link
from lora_phy import packets_for, time_on_air
from policy import Policy, choose_sf
from tracker import Detection

OUT = Path(__file__).resolve().parent / "results"

# ---- scenario (assumptions, see docs/05 section 11) ----
AREA_M = 200.0
ALT_M = 30.0
SPEED = 10.0
FPS = 6.0
FOOT_ACROSS = 2 * ALT_M * math.tan(math.radians(27.5))   # 31.2 m
FOOT_ALONG = FOOT_ACROSS * 3 / 4                           # 23.4 m
STRIP = 25.0
N_PEOPLE = 8
P_DETECT = 0.8
FP_PER_FRAME = 0.03
ROI_BYTES = 520          # person ~48 px tall, codec B3, SSIM ~0.85-0.9 (docs/03)
ROI_BYTES_LEVEL = {1: 291, 2: 451}  # balanced mode (docs/11): possible q20, likely q40, person 48 px
FRAME_BYTES = 15000      # full QVGA JPEG (docs/01)
MATCH_M = 6.0


@dataclass
class Person:
    pos: np.ndarray
    vel: np.ndarray
    first_seen: float | None = None


@dataclass
class Report:
    t: float
    east: float
    north: float
    image: bool


@dataclass
class Result:
    reports: list[Report] = field(default_factory=list)
    airtime: float = 0.0
    pixel_bytes: int = 0
    end_t: float = 0.0


def drone_path():
    """Lawnmower: strips along x, spaced STRIP in y. Yields (t, x, y)."""
    t, y, k = 0.0, STRIP / 2, 0
    while y < AREA_M:
        xs = np.arange(0, AREA_M + 1e-9, SPEED / FPS)
        for x in (xs if k % 2 == 0 else xs[::-1]):
            yield t, float(x), y
            t += 1 / FPS
        y += STRIP
        k += 1
        t += 3.0  # turn


class Radio:
    """Serial channel: packets queue up behind each other in time."""

    def __init__(self, link: Link, dist_m: float, res: Result):
        self.link, self.dist, self.res, self.free_at = link, dist_m, res, 0.0

    def send(self, t: float, sizes: list[int], sf: int) -> tuple[list[bool], float, float]:
        """Sends packets back to back from max(t, free). Returns (delivered flags, finish time, last snr)."""
        start = max(t, self.free_at)
        ok, snr = [], 0.0
        for s in sizes:
            dur = time_on_air(s, sf)
            start += dur
            self.res.airtime += dur
            good, snr = self.link.deliver(self.dist, sf)
            ok.append(good)
        self.free_at = start
        return ok, start, snr


def make_people(rng):
    people = []
    for _ in range(N_PEOPLE):
        v = rng.normal(0, 0.4, 2) if rng.random() < 0.3 else np.zeros(2)  # 30% drifting
        people.append(Person(rng.uniform(10, AREA_M - 10, 2), v))
    return people


def frame_detections(rng, people, t, dx, dy):
    """Detector model on one frame centred at (dx, dy). Returns (dets, visible people indices)."""
    dets, vis = [], []
    bias = rng.normal(0, 1.0, 2)  # per-frame GPS/attitude error
    for i, p in enumerate(people):
        pos = p.pos + p.vel * t
        if abs(pos[0] - dx) <= FOOT_ALONG / 2 and abs(pos[1] - dy) <= FOOT_ACROSS / 2:
            vis.append(i)
            if p.first_seen is None:
                p.first_seen = t
            if rng.random() < P_DETECT:
                m = pos + bias + rng.normal(0, 0.5, 2)
                dets.append(Detection(m[0], m[1], float(np.clip(rng.normal(0.62, 0.15), 0.05, 0.99)),
                                      1.7 * rng.uniform(0.8, 1.2)))
    for _ in range(rng.poisson(FP_PER_FRAME)):
        dets.append(Detection(dx + rng.uniform(-FOOT_ALONG / 2, FOOT_ALONG / 2),
                              dy + rng.uniform(-FOOT_ACROSS / 2, FOOT_ACROSS / 2),
                              float(np.clip(rng.normal(0.42, 0.08), 0.05, 0.99)), 1.0))
    return dets, vis


def roi_sizes(nbytes: int = ROI_BYTES):
    return [12] + packets_for(nbytes)  # ROI_INFO + tiles


def run_one(method: str, dist_m: float, seed: int):
    rng = np.random.default_rng(seed)
    people = make_people(rng)
    res = Result()
    radio = Radio(Link(rng=np.random.default_rng(seed + 1000)), dist_m, res)
    pol = Policy()
    sf, sent_pos = 7, []
    last_frame_t = -99.0
    for t, dx, dy in drone_path():
        dets, vis = frame_detections(rng, people, t, dx, dy)
        if method == "BL1":
            if t - last_frame_t >= 2.0:
                last_frame_t = t
                ok, fin, _ = radio.send(t, packets_for(FRAME_BYTES), sf)
                res.pixel_bytes += FRAME_BYTES
                if all(ok):
                    for i in vis:
                        pos = people[i].pos + people[i].vel * t
                        res.reports.append(Report(fin, pos[0], pos[1], True))
        elif method == "BL2":
            for d in dets:
                if d.conf >= 0.5:
                    ok, fin, _ = radio.send(t, [13] + roi_sizes(), sf)
                    res.pixel_bytes += ROI_BYTES
                    if ok[0]:
                        res.reports.append(Report(fin, d.east_m, d.north_m, all(ok[1:])))
        elif method == "BL3":
            for d in dets:
                if d.conf >= 0.5 and all(math.hypot(d.east_m - e, d.north_m - n) > MATCH_M for e, n in sent_pos):
                    sent_pos.append((d.east_m, d.north_m))
                    ok, fin, _ = radio.send(t, [13] + roi_sizes(), sf)
                    res.pixel_bytes += ROI_BYTES
                    if ok[0]:
                        res.reports.append(Report(fin, d.east_m, d.north_m, all(ok[1:])))
        else:  # OURS, OURS_SF7
            for a in pol.step(t, dets):
                trks = {k.id: k for k in pol.tracker.tracks}
                if a.kind == "DETECT":
                    n = len(a.track_ids)
                    ok, fin, _ = radio.send(t, [4 + 9 * n], sf)
                    if ok[0]:
                        res.reports += [Report(fin, trks[i].east, trks[i].north, False) for i in a.track_ids if i in trks]
                elif a.kind == "ROI":
                    tid = a.track_ids[0]
                    nbytes = ROI_BYTES_LEVEL.get(a.level, ROI_BYTES)
                    sizes = roi_sizes(nbytes)
                    ok, fin, snr = radio.send(t, sizes, sf)
                    res.pixel_bytes += nbytes
                    missing = [s for s, g in zip(sizes[1:], ok[1:]) if not g]
                    if missing:  # one selective-repeat round after the ACK bitmap
                        ok2, fin, snr = radio.send(fin, missing, sf)
                        res.pixel_bytes += sum(missing) - 5 * len(missing)
                        missing = [s for s, g in zip(missing, ok2) if not g]
                    ack_ok, fin, ack_snr = radio.send(fin, [11], sf)  # ACK from ground (same channel)
                    if not missing and tid in trks:
                        res.reports.append(Report(fin, trks[tid].east, trks[tid].north, True))
                    if ack_ok[0] and not missing:
                        pol.on_roi_acked(tid)
                    if method == "OURS":  # OURS_SF7 = same policy, SF fixed (ablation)
                        sf = choose_sf(ack_snr) if ack_ok[0] else min(12, sf + 1)
        res.end_t = t
    return people, res


def score(people, res):
    found, found_img, lat, err = set(), set(), [], []
    false = 0
    for r in res.reports:
        best, bi = 1e9, None
        for i, p in enumerate(people):
            pos = p.pos + p.vel * r.t
            d = math.hypot(pos[0] - r.east, pos[1] - r.north)
            if d < best:
                best, bi = d, i
        if best > MATCH_M:
            false += 1
            continue
        if bi not in found and people[bi].first_seen is not None:
            lat.append(r.t - people[bi].first_seen)
        found.add(bi)
        err.append(best)
        if r.image:
            found_img.add(bi)
    seen = [i for i, p in enumerate(people) if p.first_seen is not None]
    n = max(1, len(seen))
    return dict(recall=len(found & set(seen)) / n, recall_img=len(found_img & set(seen)) / n,
                latency=st.median(lat) if lat else float("nan"), loc_err=st.median(err) if err else float("nan"),
                airtime=res.airtime, kb_pixels=res.pixel_bytes / 1000,
                kb_per_found=res.pixel_bytes / 1000 / max(1, len(found)), false=false)


def main(seeds=range(10), dists=(1000, 5000, 10000, 15000)):
    OUT.mkdir(exist_ok=True)
    lines = ["# Simulation summary (auto-generated by sim/run_sim.py)\n",
             f"Area {AREA_M:.0f}x{AREA_M:.0f} m, {N_PEOPLE} people (30% drifting), altitude {ALT_M:.0f} m, "
             f"{SPEED:.0f} m/s, {FPS:.0f} fps, P(detect)={P_DETECT}, {len(list(seeds))} seeds per cell. "
             f"Mission ≈ {max(t for t, _, _ in drone_path()):.0f} s. Baselines and OURS_SF7 use fixed SF7; "
             "OURS adapts SF from the ACK SNR. Medians over seeds; recall = share of people that entered the camera view.\n"]
    for dist in dists:
        lines.append(f"\n## Ground station at {dist / 1000:.0f} km (mean SNR {Link().mean_snr(dist):.1f} dB)\n")
        lines.append("| Method | Recall (any report) | Recall (with image) | Median time to first report (s) | "
                     "Median location error (m) | Airtime (s) | Pixel kB sent | Pixel kB per person found | False reports |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for m in ("BL1", "BL2", "BL3", "OURS_SF7", "OURS"):
            rows = [score(*run_one(m, dist, s)) for s in seeds]
            med = {k: st.median(r[k] for r in rows) for k in rows[0]}
            lines.append(f"| {m} | {med['recall']:.2f} | {med['recall_img']:.2f} | {med['latency']:.1f} | "
                         f"{med['loc_err']:.1f} | {med['airtime']:.0f} | {med['kb_pixels']:.1f} | "
                         f"{med['kb_per_found']:.2f} | {med['false']:.0f} |")
            print(lines[-1], flush=True)
    (OUT / "sim_summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
