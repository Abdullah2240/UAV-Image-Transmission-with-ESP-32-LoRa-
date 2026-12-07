import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy import Policy, PolicyConfig, choose_sf  # noqa: E402
from tracker import Detection, Tracker  # noqa: E402

DT = 1 / 6  # 6 fps


def det(e, n, conf=0.9, size=1.0):
    return Detection(east_m=e, north_m=n, conf=conf, size_m=size)


# ---------------------------------------------------------------- tracker

def test_one_moving_person_gives_one_track_with_velocity():
    tr = Tracker()
    for k in range(30):
        t = k * DT
        tr.update(t, [det(1.0 * t, 0.5 * t)])  # walking 1 m/s east, 0.5 m/s north
    assert len(tr.tracks) == 1
    trk = tr.tracks[0]
    assert trk.vx == pytest.approx(1.0, abs=0.15)
    assert trk.vy == pytest.approx(0.5, abs=0.15)


def test_two_people_apart_get_two_tracks():
    tr = Tracker()
    for k in range(5):
        tr.update(k * DT, [det(0, 0), det(20, 5)])
    assert len(tr.tracks) == 2
    assert {t.id for t in tr.tracks} == {1, 2}


def test_track_dropped_after_misses():
    tr = Tracker(max_misses=3)
    tr.update(0, [det(0, 0)])
    lost = []
    for k in range(1, 6):
        lost += tr.update(k * DT, [])
    assert [t.id for t in lost] == [1]
    assert tr.tracks == []


# ---------------------------------------------------------------- policy

def run(policy, frames, acks=()):
    """frames: list of detection lists, one per frame. acks: frame indices at which every pending ROI is acked."""
    actions = []
    for k, dets in enumerate(frames):
        if k in acks:
            for tid in list(policy.pending_roi):
                policy.on_roi_acked(tid)
        actions.append(policy.step(k * DT, dets))
    return actions


def kinds(actions, kind):
    return [a for frame in actions for a in frame if a.kind == kind]


def test_single_low_confidence_frame_is_not_sent():
    acts = run(Policy(), [[det(0, 0, conf=0.5)]] + [[]] * 3)
    assert kinds(acts, "ROI") == [] and kinds(acts, "DETECT") == []


def test_repeated_medium_confidence_confirms_once():
    acts = run(Policy(), [[det(0, 0, conf=0.45)]] * 4)
    rois = kinds(acts, "ROI")
    assert len(rois) == 1
    assert acts[2] and acts[2][0].kind == "DETECT"  # confirmed on 3rd hit


def test_high_confidence_confirms_immediately():
    acts = run(Policy(), [[det(0, 0, conf=0.8)]])
    assert [a.kind for a in acts[0]] == ["DETECT", "ROI"]


def test_pixels_sent_once_then_only_metadata_updates():
    cfg = PolicyConfig(update_every=6)
    frames = [[det(0.1 * k, 0, conf=0.8)] for k in range(30)]
    acts = run(Policy(cfg), frames, acks={2})
    assert len(kinds(acts, "ROI")) == 1
    updates = kinds(acts, "DETECT")
    assert 4 <= len(updates) <= 6  # first report + one update every 6 frames


def test_unacked_roi_is_resent_after_timeout():
    cfg = PolicyConfig(roi_ack_timeout_s=1.0)
    acts = run(Policy(cfg), [[det(0, 0, conf=0.8)]] * 12)  # 2 s, never acked
    assert len(kinds(acts, "ROI")) == 2


def test_much_better_view_triggers_resend():
    frames = [[det(0, 0, conf=0.62, size=1.0)]] * 3 + [[det(0, 0, conf=0.9, size=2.2)]]
    acts = run(Policy(), frames, acks={1})
    rois = kinds(acts, "ROI")
    assert len(rois) == 2 and rois[1].reason == "better_view"


def test_lost_track_is_reported_once():
    acts = run(Policy(PolicyConfig(max_misses=3)), [[det(0, 0, conf=0.8)]] + [[]] * 6, acks={1})
    assert len(kinds(acts, "LOST")) == 1


def test_unconfirmed_track_lost_silently():
    acts = run(Policy(PolicyConfig(max_misses=3)), [[det(0, 0, conf=0.45)]] + [[]] * 6)
    assert kinds(acts, "LOST") == []


def test_choose_sf_picks_fastest_with_margin():
    assert choose_sf(snr_db=5.0) == 7
    assert choose_sf(snr_db=-6.0) == 8    # SF7 floor -7.5 leaves 1.5 dB < 3 dB margin; SF8 floor -10 leaves 4 dB
    assert choose_sf(snr_db=-9.0) == 9
    assert choose_sf(snr_db=-30.0) == 12


def test_no_ack_retries_are_capped():
    cfg = PolicyConfig(roi_ack_timeout_s=0.5, max_roi_retries=2)
    acts = run(Policy(cfg), [[det(0, 0, conf=0.8)]] * 30)  # 5 s, never acked
    assert len(kinds(acts, "ROI")) == 3  # first send + 2 retries


def test_retry_timer_starts_when_sending_finishes():
    cfg = PolicyConfig(roi_ack_timeout_s=1.0)
    pol = Policy(cfg)
    first = pol.step(0.0, [det(0, 0, conf=0.8)])
    assert [a.kind for a in first] == ["DETECT", "ROI"]
    pol.on_roi_sent(1, 3.0)  # blocking send finished at t = 3 s, no ACK
    assert [a.kind for a in pol.step(3.5, [det(0, 0, conf=0.8)])] == []
    assert "ROI" in [a.kind for a in pol.step(4.1, [det(0, 0, conf=0.8)])]
