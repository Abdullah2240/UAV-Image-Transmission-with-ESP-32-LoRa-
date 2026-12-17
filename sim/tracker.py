"""Multi-person tracker in ground coordinates (metres east/north of the mission origin).

Detections are converted to ground coordinates with the drone pose before they get here, so the drone's
own motion is already removed: a stationary person stays put and the Kalman velocity is the person's own.
Constant-velocity Kalman filter + Hungarian assignment with a distance gate (SORT idea, in metres).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Detection:
    east_m: float
    north_m: float
    conf: float
    size_m: float = 1.0  # box height on the ground; bigger = better view


@dataclass
class Track:
    id: int
    x: np.ndarray            # [east, north, vx, vy]
    P: np.ndarray
    last_t: float
    hits: int = 1
    misses: int = 0
    confs: deque = field(default_factory=lambda: deque(maxlen=10))  # one per frame; 0 = not seen in that frame
    last_det: Detection | None = None

    @property
    def east(self) -> float:
        return float(self.x[0])

    @property
    def north(self) -> float:
        return float(self.x[1])

    @property
    def vx(self) -> float:
        return float(self.x[2])

    @property
    def vy(self) -> float:
        return float(self.x[3])


class Tracker:
    def __init__(self, gate_m: float = 5.0, max_misses: int = 6, meas_sigma_m: float = 0.5, accel_sigma: float = 0.5):
        self.gate = gate_m
        self.max_misses = max_misses
        self.R = np.eye(2) * meas_sigma_m**2
        self.accel = accel_sigma
        self.tracks: list[Track] = []
        self._next_id = 1
        self.H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])

    def _predict(self, trk: Track, t: float) -> None:
        dt = t - trk.last_t
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        g = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        Q = g @ g.T * self.accel**2
        trk.x = F @ trk.x
        trk.P = F @ trk.P @ F.T + Q
        trk.last_t = t

    def _correct(self, trk: Track, d: Detection) -> None:
        z = np.array([d.east_m, d.north_m])
        S = self.H @ trk.P @ self.H.T + self.R
        K = trk.P @ self.H.T @ np.linalg.inv(S)
        trk.x = trk.x + K @ (z - self.H @ trk.x)
        trk.P = (np.eye(4) - K @ self.H) @ trk.P
        trk.hits += 1
        trk.misses = 0
        trk.confs.append(d.conf)
        trk.last_det = d

    def _new(self, t: float, d: Detection) -> Track:
        trk = Track(id=self._next_id, x=np.array([d.east_m, d.north_m, 0.0, 0.0]),
                    P=np.diag([1.0, 1.0, 4.0, 4.0]), last_t=t)
        trk.confs.append(d.conf)
        trk.last_det = d
        self._next_id += 1
        return trk

    def update(self, t: float, dets: list[Detection]) -> list[Track]:
        """Advances all tracks to time t, assigns detections. Returns tracks dropped this step."""
        for trk in self.tracks:
            self._predict(trk, t)
        matched_t, matched_d = set(), set()
        if self.tracks and dets:
            cost = np.array([[np.hypot(trk.east - d.east_m, trk.north - d.north_m) for d in dets] for trk in self.tracks])
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] <= self.gate:
                    self._correct(self.tracks[r], dets[c])
                    matched_t.add(r)
                    matched_d.add(c)
        for i, trk in enumerate(self.tracks):
            if i not in matched_t:
                trk.misses += 1
                trk.confs.append(0.0)
        for j, d in enumerate(dets):
            if j not in matched_d:
                self.tracks.append(self._new(t, d))
        dropped = [trk for trk in self.tracks if trk.misses > self.max_misses]
        self.tracks = [trk for trk in self.tracks if trk.misses <= self.max_misses]
        return dropped
