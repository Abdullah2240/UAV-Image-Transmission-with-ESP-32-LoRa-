import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import packets as P  # noqa: E402


def test_header_bit_layout():
    raw = P.encode(P.Ack(node=5, seq=200, ack_req=False, acked_seq=7, track=1, roi=2,
                         bitmap=0b1011, rssi_dbm=-97, snr_db=-3.25))
    assert raw[0] == (P.ACK << 5) | 5
    assert raw[1] == 200


def test_detect_one_person_is_13_bytes_and_roundtrips():
    det = P.Detect(node=1, seq=9, ack_req=True, t_s=123.4, people=[
        P.Person(track=7, cls=0, conf=0.8, east_m=12.5, north_m=-40.0, vx=0.3, vy=-1.1, w_m=0.5, h_m=1.75)])
    raw = P.encode(det)
    assert len(raw) == 13
    back = P.decode(raw)
    p = back.people[0]
    assert back.ack_req and back.node == 1 and back.seq == 9
    assert back.t_s == pytest.approx(123.4, abs=0.05)
    assert p.track == 7 and p.cls == 0
    assert p.conf == pytest.approx(0.8, abs=1 / 30)
    assert (p.east_m, p.north_m) == (12.5, -40.0)
    assert (p.vx, p.vy) == pytest.approx((0.3, -1.1))
    assert (p.w_m, p.h_m) == (0.5, 1.75)


def test_detect_three_people_is_31_bytes():
    people = [P.Person(track=i, cls=0, conf=0.9, east_m=0, north_m=0, vx=0, vy=0, w_m=0.5, h_m=1.5) for i in range(3)]
    assert len(P.encode(P.Detect(node=0, seq=0, ack_req=False, t_s=0, people=people))) == 31


def test_values_are_clamped_not_wrapped():
    p = P.Person(track=1, cls=0, conf=1.5, east_m=1e6, north_m=-1e6, vx=99, vy=-99, w_m=9, h_m=9)
    back = P.decode(P.encode(P.Detect(node=0, seq=0, ack_req=False, t_s=0, people=[p]))).people[0]
    assert back.conf == 1.0
    assert back.east_m == pytest.approx(16383.5) and back.north_m == -16384.0
    assert (back.vx, back.vy) == pytest.approx((12.7, -12.8))
    assert (back.w_m, back.h_m) == (3.75, 3.75)


@pytest.mark.parametrize("pkt", [
    P.Hello(node=1, seq=0, ack_req=True, lat=24.8607, lon=67.0011, sf=7, frame_w=640, frame_h=480),
    P.RoiInfo(node=1, seq=1, ack_req=False, track=3, roi=1, w=96, h=160, tile=32, codec=0, quality=30, n_tiles=15),
    P.RoiTile(node=1, seq=2, ack_req=False, track=3, roi=1, index=4, data=bytes(range(200))),
    P.Hdr(node=1, seq=3, ack_req=False, quality=30, tile_w=32, tile_h=32, mode=0, part=0, n_parts=3, data=b"\xff\xd8" * 50),
    P.Ack(node=0, seq=4, ack_req=False, acked_seq=2, track=3, roi=1, bitmap=0xFFFF0001, rssi_dbm=-120, snr_db=-12.5),
    P.Lost(node=1, seq=5, ack_req=False, track=3, east_m=-3.5, north_m=8.0, t_s=60.0),
    P.Describe(node=1, seq=6, ack_req=False, track=3, rgb565=0xF800, pose=P.POSE_LYING),
])
def test_every_type_roundtrips(pkt):
    raw = P.encode(pkt)
    assert len(raw) <= 255
    assert P.decode(raw) == pkt


def test_hello_coordinates_keep_1e7_precision():
    h = P.decode(P.encode(P.Hello(node=0, seq=0, ack_req=False, lat=33.6844202, lon=73.0478848, sf=9, frame_w=640, frame_h=480)))
    assert h.lat == pytest.approx(33.6844202, abs=1e-7)


def test_tile_data_limit_enforced():
    with pytest.raises(ValueError):
        P.encode(P.RoiTile(node=0, seq=0, ack_req=False, track=0, roi=0, index=0, data=bytes(251)))


def test_too_many_people_rejected():
    people = [P.Person(track=i, cls=0, conf=0.5, east_m=0, north_m=0, vx=0, vy=0, w_m=0, h_m=0) for i in range(28)]
    with pytest.raises(ValueError):
        P.encode(P.Detect(node=0, seq=0, ack_req=False, t_s=0, people=people))


def test_malformed_bodies_rejected_as_value_error():
    # all 8 types are now in use (7 = DESCRIBE), so a garbled body is what must be caught
    for t in range(8):
        with pytest.raises(ValueError):
            P.decode(bytes([t << 5, 0, 1]))


def test_ack_bitmap_helpers():
    assert P.missing_tiles(0b1011, 5) == [2, 4]


def test_describe_is_6_bytes_and_names_colours():
    raw = P.encode(P.Describe(node=1, seq=0, ack_req=False, track=2, rgb565=0x001F, pose=P.POSE_UPRIGHT))
    assert len(raw) == 6
    d = P.decode(raw)
    assert d.rgb == (0, 0, 255)
    assert P.colour_name(d.rgb) == "blue"
    assert P.colour_name((230, 40, 30)) == "red"
    assert P.colour_name((250, 140, 20)) == "orange"
    assert P.colour_name((240, 240, 240)) == "white"
    assert P.colour_name((20, 20, 20)) == "black"
    assert P.colour_name((128, 128, 128)) == "grey"
    assert P.colour_name((20, 40, 100)) == "dark blue"


def test_roi_info_says_why_and_old_cameras_still_decode():
    p = P.RoiInfo(node=1, seq=1, ack_req=False, track=3, roi=1, w=64, h=64, tile=32, codec=0, quality=40, n_tiles=4,
                  rule=P.RULE_LIKELY_MEAN, reason=P.REASON_UPGRADE, score=0.71, t_s=123.4)
    raw = P.encode(p)
    assert len(raw) == 16 and P.decode(raw) == p
    mid = P.decode(raw[:14])  # 17 Dec morning: why it was sent, no capture time
    assert (mid.rule, mid.t_s) == (P.RULE_LIKELY_MEAN, None)
    assert P.why_sent(p) == "likely: average 71% over recent frames (raised from possible)"
    old = P.decode(raw[:12])  # firmware from before the rule was sent
    assert (old.n_tiles, old.rule, old.t_s) == (4, P.RULE_NONE, None) and P.why_sent(old) == ""
    with pytest.raises(ValueError):
        P.decode(raw[:13])
