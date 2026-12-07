"""Air-to-ground LoRa link model (docs/05 section 5)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from policy import SF_FLOOR_DB


@dataclass
class LinkConfig:
    freq_mhz: float = 923.0
    tx_dbm: float = 17.0
    ant_gain_db: float = 4.0      # both antennas together
    path_exp: float = 2.5         # air-to-ground, mostly line of sight (assumption; replace with measured)
    misc_loss_db: float = 10.0    # cables, polarisation mismatch, Fresnel-zone and body losses (assumption)
    shadow_sigma_db: float = 4.0
    bw_hz: float = 125e3
    noise_figure_db: float = 6.0
    per_slope_db: float = 0.7     # how sharp the success curve is around the floor


class Link:
    def __init__(self, cfg: LinkConfig | None = None, rng: np.random.Generator | None = None):
        self.cfg = cfg or LinkConfig()
        self.rng = rng or np.random.default_rng(0)
        lam = 3e8 / (self.cfg.freq_mhz * 1e6)
        self._pl1m = 20 * math.log10(4 * math.pi / lam)
        self._noise = -174 + 10 * math.log10(self.cfg.bw_hz) + self.cfg.noise_figure_db

    def mean_snr(self, dist_m: float) -> float:
        c = self.cfg
        pl = self._pl1m + 10 * c.path_exp * math.log10(max(dist_m, 1.0))
        return c.tx_dbm + c.ant_gain_db - c.misc_loss_db - pl - self._noise

    def snr(self, dist_m: float) -> float:
        return self.mean_snr(dist_m) + self.rng.normal(0, self.cfg.shadow_sigma_db)

    def p_success(self, snr_db: float, sf: int) -> float:
        return 1.0 / (1.0 + math.exp(-(snr_db - SF_FLOOR_DB[sf]) / self.cfg.per_slope_db))

    def deliver(self, dist_m: float, sf: int) -> tuple[bool, float]:
        s = self.snr(dist_m)
        return bool(self.rng.random() < self.p_success(s, sf)), s
