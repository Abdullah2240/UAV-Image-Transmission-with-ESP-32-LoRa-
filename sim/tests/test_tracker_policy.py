import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from policy import LIKELY, POSSIBLE, RULE_LIKELY_MEAN, RULE_LIKELY_STRONG, RULE_POSSIBLE_MEAN, Policy, PolicyConfig, choose_sf  # noqa: E402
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


# Three levels (docs/11): POSSIBLE = seen in 3 of 5 frames, mean >= 0.5 -> description + low-quality picture;
# LIKELY = seen in 4 of 5, mean >= 0.65, or 2 of 3 frames >= 0.85 -> a better picture once.

def levels(actions):
    return [(a.reason, a.level) for a in kinds(actions, "ROI")]


def test_one_frame_is_never_enough_unless_very_sure():
    acts = run(Policy(), [[det(0, 0, conf=0.8)]] + [[]] * 3)  # 80% once: the chair on 11 Dec scored that
    assert kinds(acts, "ROI") == [] and kinds(acts, "DETECT") == []


def test_steady_medium_confidence_is_possible_only():
    acts = run(Policy(), [[det(0, 0, conf=0.55)]] * 8, acks={3})
    assert levels(acts) == [("new", POSSIBLE)]
    assert acts[2] and acts[2][0].kind == "DETECT"  # possible on the 3rd frame


def test_possible_then_likely_sends_a_second_better_picture():
    frames = [[det(0, 0, conf=0.55)]] * 3 + [[det(0, 0, conf=0.75)]] * 6
    acts = run(Policy(), frames, acks={3, 4, 5, 6, 7, 8})
    assert levels(acts) == [("new", POSSIBLE), ("upgrade", LIKELY)]
    upgrade_frame = next(k for k, f in enumerate(acts) if any(a.reason == "upgrade" for a in f))
    assert acts[upgrade_frame][0].kind == "DETECT"  # the ground learns the new level with the picture


def test_one_very_sure_frame_waits_for_a_second():
    acts = run(Policy(), [[det(0, 0, conf=0.9)]] * 2)
    assert acts[0] == []
    assert [a.kind for a in acts[1]] == ["DETECT", "ROI"] and acts[1][1].level == LIKELY


def test_single_spike_among_weak_frames_is_not_likely():
    frames = [[det(0, 0, conf=c)] for c in (0.4, 0.95, 0.4, 0.4, 0.4, 0.4, 0.4)]
    assert LIKELY not in [lvl for _, lvl in levels(run(Policy(), frames))]


def test_scattered_sightings_do_not_add_up():
    seen = [[det(0, 0, conf=0.6)]]
    assert kinds(run(Policy(), (seen + [[]] * 3) * 5), "ROI") == []  # 1 frame in 4


def test_uncertain_frames_pull_the_average_down():
    frames = [[det(0, 0, conf=c)] for c in (0.54, 0.38, 0.54, 0.38, 0.54, 0.38)]
    assert kinds(run(Policy(), frames), "ROI") == []  # looked like three 54% sightings when 38% was hidden


def test_picture_names_the_rule_and_score_that_triggered_it():
    def first(conf, n=6):
        return kinds(run(Policy(), [[det(0, 0, conf=conf)]] * n), "ROI")[0]
    for conf, rule in ((0.55, RULE_POSSIBLE_MEAN), (0.9, RULE_LIKELY_STRONG)):
        a = first(conf)
        assert a.rule == rule and a.score == pytest.approx(conf)
    up = kinds(run(Policy(), [[det(0, 0, conf=0.75)]] * 6, acks={3, 4, 5}), "ROI")
    assert [a.rule for a in up] == [RULE_POSSIBLE_MEAN, RULE_LIKELY_MEAN]


def test_low_confidence_never_sends():
    acts = run(Policy(), [[det(0, 0, conf=0.45)]] * 10)
    assert kinds(acts, "ROI") == [] and kinds(acts, "DETECT") == []


def test_pixels_sent_once_then_only_metadata_updates():
    cfg = PolicyConfig(update_every=6)
    frames = [[det(0.1 * k, 0, conf=0.9)] for k in range(30)]
    acts = run(Policy(cfg), frames, acks={2})
    assert len(kinds(acts, "ROI")) == 1
    updates = kinds(acts, "DETECT")
    assert 4 <= len(updates) <= 6  # first report + one update every 6 frames


def test_unacked_roi_is_resent_after_timeout_at_the_same_level():
    cfg = PolicyConfig(roi_ack_timeout_s=1.0)
    acts = run(Policy(cfg), [[det(0, 0, conf=0.9)]] * 12)  # 2 s, never acked
    assert levels(acts) == [("new", LIKELY), ("no_ack", LIKELY)]


def test_much_better_view_triggers_resend_once_likely():
    frames = [[det(0, 0, conf=0.86, size=1.0)]] * 3 + [[det(0, 0, conf=0.99, size=2.2)]]
    acts = run(Policy(), frames, acks={2})
    assert levels(acts) == [("new", LIKELY), ("better_view", LIKELY)]


def test_lost_track_is_reported_once():
    acts = run(Policy(PolicyConfig(max_misses=3)), [[det(0, 0, conf=0.9)]] * 2 + [[]] * 6, acks={2})
    assert len(kinds(acts, "LOST")) == 1


def test_unconfirmed_track_lost_silently():
    acts = run(Policy(PolicyConfig(max_misses=3)), [[det(0, 0, conf=0.55)]] * 2 + [[]] * 6)
    assert kinds(acts, "LOST") == []


def test_choose_sf_picks_fastest_with_margin():
    assert choose_sf(snr_db=5.0) == 7
    assert choose_sf(snr_db=-6.0) == 8    # SF7 floor -7.5 leaves 1.5 dB < 3 dB margin; SF8 floor -10 leaves 4 dB
    assert choose_sf(snr_db=-9.0) == 9
    assert choose_sf(snr_db=-30.0) == 12


def test_no_ack_retries_are_capped():
    cfg = PolicyConfig(roi_ack_timeout_s=0.5, max_roi_retries=2)
    acts = run(Policy(cfg), [[det(0, 0, conf=0.9)]] * 30)  # 5 s, never acked
    assert len(kinds(acts, "ROI")) == 3  # first send + 2 retries


def test_retry_timer_starts_when_sending_finishes():
    cfg = PolicyConfig(roi_ack_timeout_s=1.0)
    pol = Policy(cfg)
    assert pol.step(-0.2, [det(0, 0, conf=0.9)]) == []
    first = pol.step(0.0, [det(0, 0, conf=0.9)])
    assert [a.kind for a in first] == ["DETECT", "ROI"]
    pol.on_roi_sent(1, 3.0)  # blocking send finished at t = 3 s, no ACK
    assert [a.kind for a in pol.step(3.5, [det(0, 0, conf=0.9)])] == []
    assert "ROI" in [a.kind for a in pol.step(4.1, [det(0, 0, conf=0.9)])]
