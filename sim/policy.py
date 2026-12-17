"""Sender policy: what to transmit each frame (docs/01 section 6).

- Three levels of certainty (docs/11), from the detector's confidence over the last frames:
  POSSIBLE: seen in possible_seen of the last `window` frames, mean >= possible_mean -> DETECT + low-quality ROI
  LIKELY:   seen in likely_seen of them, mean >= likely_mean, or strong_hits of the last strong_window frames
            >= strong_conf -> a better ROI (once)
  The mean is over the frames with a sighting; missed frames count through the "seen in" part.
  Every ROI names the rule that triggered it and the score that rule saw (sent in ROI_INFO).
  A level is never lowered. The thresholds are placeholders until calibrated on the camera model's own scores.
- Afterwards: metadata update every `update_every` frames, batched for all visible confirmed people.
- Resend pixels only if the ROI was not acked in time, or a much better view appears.
- Report LOST once when a confirmed person's track is dropped.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from tracker import Detection, Track, Tracker

NONE, POSSIBLE, LIKELY = 0, 1, 2
RULE_NONE, RULE_POSSIBLE_MEAN, RULE_LIKELY_MEAN, RULE_LIKELY_STRONG = range(4)  # same codes in ROI_INFO

SF_FLOOR_DB = {7: -7.5, 8: -10.0, 9: -12.5, 10: -15.0, 11: -17.5, 12: -20.0}  # SX127x/SX126x demod floors


def choose_sf(snr_db: float, margin_db: float = 3.0) -> int:
    """Fastest spreading factor whose demodulation floor is at least margin_db below the measured SNR."""
    for sf, floor in SF_FLOOR_DB.items():
        if snr_db - floor >= margin_db:
            return sf
    return 12


@dataclass
class PolicyConfig:
    window: int = 5                # frames looked at for the two averages
    possible_mean: float = 0.5
    possible_seen: int = 3
    likely_mean: float = 0.65
    likely_seen: int = 4
    strong_conf: float = 0.85
    strong_hits: int = 2           # one very sure frame is not enough: false alarms spike too
    strong_window: int = 3
    update_every: int = 6          # frames between metadata updates per confirmed person
    roi_ack_timeout_s: float = 1.5
    max_roi_retries: int = 3       # NO_ACK resends per person before giving up on pixels
    better_conf_gain: float = 0.15
    better_size_ratio: float = 2.0
    max_misses: int = 6            # frames before a track is dropped
    gate_m: float = 5.0


@dataclass
class Action:
    kind: str                      # DETECT | ROI | LOST
    track_ids: list[int] = field(default_factory=list)
    reason: str = ""               # ROI: new | upgrade | no_ack | better_view
    level: int = NONE              # ROI: POSSIBLE or LIKELY (decides the picture quality)
    det: Detection | None = None   # for ROI: the view to crop
    rule: int = RULE_NONE          # ROI: the rule that triggered it
    score: float = 0.0             # ROI: the confidence that rule saw


@dataclass
class _State:
    level: int = NONE              # highest level reached (and sent)
    since_update: int = 0
    roi_sent_t: float | None = None
    roi_acked: bool = False
    rule: int = RULE_NONE          # rule that reached `level`, and its score
    score: float = 0.0
    sent_conf: float = 0.0
    sent_size: float = 0.0
    retries: int = 0


class Policy:
    def __init__(self, cfg: PolicyConfig | None = None):
        self.cfg = cfg or PolicyConfig()
        self.tracker = Tracker(gate_m=self.cfg.gate_m, max_misses=self.cfg.max_misses)
        self.state: dict[int, _State] = {}
        self.pending_roi: set[int] = set()

    def on_roi_sent(self, track_id: int, t_done: float) -> None:
        """Restarts the ACK timer when a (blocking) ROI transmission actually finishes."""
        st = self.state.get(track_id)
        if st and st.roi_sent_t is not None:
            st.roi_sent_t = t_done

    def on_roi_acked(self, track_id: int) -> None:
        st = self.state.get(track_id)
        if st:
            st.roi_acked = True
        self.pending_roi.discard(track_id)

    def evaluate(self, trk: Track) -> tuple[int, int, float]:
        """(level, rule, score) that the track's last frames support now."""
        c = self.cfg
        confs = list(trk.confs)
        strong = [x for x in confs[-c.strong_window:] if x >= c.strong_conf]
        if len(strong) >= c.strong_hits:
            return LIKELY, RULE_LIKELY_STRONG, sum(strong) / len(strong)
        seen = [x for x in confs[-c.window:] if x > 0]
        mean = sum(seen) / len(seen) if seen else 0.0
        if len(seen) >= c.likely_seen and mean >= c.likely_mean:
            return LIKELY, RULE_LIKELY_MEAN, mean
        if len(seen) >= c.possible_seen and mean >= c.possible_mean:
            return POSSIBLE, RULE_POSSIBLE_MEAN, mean
        return NONE, RULE_NONE, mean

    def level(self, trk: Track) -> int:
        return self.evaluate(trk)[0]

    def _roi(self, trk: Track, st: _State, t: float, reason: str) -> Action:
        st.roi_sent_t, st.roi_acked = t, False
        st.sent_conf, st.sent_size = trk.last_det.conf, trk.last_det.size_m
        self.pending_roi.add(trk.id)
        return Action("ROI", [trk.id], reason, level=st.level, det=trk.last_det, rule=st.rule, score=st.score)

    def step(self, t: float, dets: list[Detection]) -> list[Action]:
        c = self.cfg
        dropped = self.tracker.update(t, dets)
        report, rois = [], []
        for trk in self.tracker.tracks:
            if trk.misses:
                continue
            st = self.state.setdefault(trk.id, _State())
            lvl, rule, score = self.evaluate(trk)
            if lvl > st.level:  # first report, or possible -> likely: a (better) picture, sent with a DETECT
                reason = "new" if st.level == NONE else "upgrade"
                st.level, st.rule, st.score, st.since_update, st.retries = lvl, rule, score, 0, 0
                report.append(trk.id)
                rois.append(self._roi(trk, st, t, reason))
                continue
            if st.level == NONE:
                continue
            st.since_update += 1
            if st.since_update >= c.update_every:
                st.since_update = 0
                report.append(trk.id)
            d = trk.last_det
            if not st.roi_acked and st.roi_sent_t is not None and t - st.roi_sent_t >= c.roi_ack_timeout_s:
                if st.retries < c.max_roi_retries:
                    st.retries += 1
                    rois.append(self._roi(trk, st, t, "no_ack"))
            elif st.level == LIKELY and (d.conf >= st.sent_conf + c.better_conf_gain
                                         or d.size_m >= st.sent_size * c.better_size_ratio):
                rois.append(self._roi(trk, st, t, "better_view"))
        actions = [Action("DETECT", report)] if report else []
        actions += rois
        for trk in dropped:
            st = self.state.pop(trk.id, None)
            self.pending_roi.discard(trk.id)
            if st and st.level != NONE:
                actions.append(Action("LOST", [trk.id]))
        return actions
