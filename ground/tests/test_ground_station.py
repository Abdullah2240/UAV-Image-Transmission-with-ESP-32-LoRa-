import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "protocol"), str(ROOT / "ground")]
import packets as P  # noqa: E402
import ground_station as G  # noqa: E402


def _jpeg_split(img, q):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=q, subsampling=2)
    d = buf.getvalue()
    i = 2
    while True:
        seg = int.from_bytes(d[i + 2:i + 4], "big")
        if d[i + 1] == 0xDA:
            end = i + 2 + seg
            return d[:end], d[end:-2]
        i += 2 + seg


def _roi_packets(img, q=40, track=3, roi=7):
    """What the drone would send for img (w, h multiples of 32)."""
    w, h = img.size
    tiles = [img.crop((x, y, x + 32, y + 32)) for y in range(0, h, 32) for x in range(0, w, 32)]
    hdr, _ = _jpeg_split(tiles[0], q)
    out, seq = [], 0
    parts = [hdr[i:i + P.MAX_HDR_DATA] for i in range(0, len(hdr), P.MAX_HDR_DATA)]
    for k, part in enumerate(parts):
        out.append(P.Hdr(node=1, seq=seq, ack_req=False, quality=q, tile_w=32, tile_h=32, mode=0, part=k,
                         n_parts=len(parts), data=part))
        seq += 1
    out.append(P.RoiInfo(node=1, seq=seq, ack_req=False, track=track, roi=roi, w=w, h=h, tile=32, codec=0,
                         quality=q, n_tiles=len(tiles)))
    for i, t in enumerate(tiles):
        seq += 1
        out.append(P.RoiTile(node=1, seq=seq, ack_req=i == len(tiles) - 1, track=track, roi=roi, index=i,
                             data=_jpeg_split(t, q)[1]))
    return out


def _test_image():
    yy, xx = np.mgrid[0:64, 0:32]
    return Image.fromarray(np.stack([xx * 8, yy * 4, 255 - yy * 4], -1).astype(np.uint8))


def test_parse_serial_line():
    raw = P.encode(P.Lost(node=1, seq=2, ack_req=False, track=4, east_m=1.0, north_m=2.0, t_s=3.0))
    rssi, snr, pkt = G.parse_line(f"PKT -97.5 6.25 {raw.hex()}")
    assert (rssi, snr) == (-97.5, 6.25)
    assert pkt.track == 4
    assert G.parse_line("ACK seq=3 bitmap=0000000f") is None


def test_roi_is_rebuilt_from_tiles(tmp_path):
    img = _test_image()
    st = G.GroundStation(tmp_path, fix_colour=False)  # checks reassembly, not colour
    for p in _roi_packets(img):
        st.handle(p, -90.0, 5.0)
    out = st.finish_roi()
    assert out is not None and out.exists()
    rebuilt = np.asarray(Image.open(out).convert("RGB")).astype(int)
    assert rebuilt.shape == (64, 32, 3)
    assert np.abs(rebuilt - np.asarray(img).astype(int)).mean() < 12


def test_missing_tile_is_grey_and_reported(tmp_path):
    img = _test_image()
    st = G.GroundStation(tmp_path)
    for p in _roi_packets(img):
        if isinstance(p, P.RoiTile) and p.index == 1:
            continue
        st.handle(p, -90.0, 5.0)
    out = st.finish_roi()
    rebuilt = np.asarray(Image.open(out).convert("RGB"))
    assert tuple(rebuilt[40, 16]) == G.GREY
    assert st.last_missing == [1]


def test_header_is_cached_across_rois(tmp_path):
    img = _test_image()
    st = G.GroundStation(tmp_path, fix_colour=False)
    for p in _roi_packets(img, roi=1):
        st.handle(p, -90.0, 5.0)
    second = [p for p in _roi_packets(img, roi=2) if not isinstance(p, P.Hdr)]
    for p in second:
        st.handle(p, -90.0, 5.0)
    out = st.finish_roi()
    assert np.abs(np.asarray(Image.open(out).convert("RGB")).astype(int) - np.asarray(img).astype(int)).mean() < 12


def test_detections_logged(tmp_path):
    st = G.GroundStation(tmp_path)
    st.handle(P.Detect(node=1, seq=0, ack_req=False, t_s=12.0, people=[
        P.Person(track=2, cls=0, conf=0.8, east_m=3.0, north_m=-4.5, vx=0, vy=0, w_m=0.5, h_m=1.75)]), -100.0, -2.0)
    rows = (tmp_path / "detections.csv").read_text().strip().splitlines()
    assert rows[0].startswith("t_s,track")
    assert rows[1].split(",")[:2] == ["12.0", "2"]


def test_rebuilt_roi_is_checked_by_verifier(tmp_path):
    seen = []
    st = G.GroundStation(tmp_path, verifier=lambda im: seen.append(im.size) or 0.73)
    for p in _roi_packets(_test_image()):
        st.handle(p, -90.0, 5.0)
    assert seen == [(32, 64)]
    rows = (tmp_path / "rois.csv").read_text().strip().splitlines()
    assert rows[0].startswith("track,roi")
    row = dict(zip(rows[0].split(","), rows[1].split(",")))
    assert (row["track"], row["roi"], row["ground_conf"]) == ("3", "7", "0.730")


def test_repeated_roi_info_keeps_tiles(tmp_path):
    pk = _roi_packets(_test_image())
    info = next(p for p in pk if isinstance(p, P.RoiInfo))
    st = G.GroundStation(tmp_path)
    for p in pk:
        st.handle(p, -90.0, 5.0)
        if isinstance(p, P.RoiTile) and p.index == 0:
            st.handle(info, -90.0, 5.0)  # resend round repeats ROI_INFO
    assert st.last_missing == []


def test_tiles_before_lost_roi_info_are_kept(tmp_path):
    pk = _roi_packets(_test_image())
    info = next(p for p in pk if isinstance(p, P.RoiInfo))
    st = G.GroundStation(tmp_path)
    for p in pk:
        if p is not info:
            st.handle(p, -90.0, 5.0)  # first ROI_INFO lost
    st.handle(info, -90.0, 5.0)       # arrives in the resend round
    out = st.finish_roi()
    assert out is not None and st.last_missing == []


def test_headers_survive_restart(tmp_path):
    img = _test_image()
    st = G.GroundStation(tmp_path)
    for p in _roi_packets(img, roi=1):
        st.handle(p, -90.0, 5.0)
    st2 = G.GroundStation(tmp_path)  # PC script restarted
    for p in _roi_packets(img, roi=2):
        if not isinstance(p, P.Hdr):
            st2.handle(p, -90.0, 5.0)
    assert st2.last_missing == []


def test_corrupt_tile_counts_as_missing(tmp_path):
    st = G.GroundStation(tmp_path)
    for p in _roi_packets(_test_image()):
        if isinstance(p, P.RoiTile) and p.index == 0:
            p = P.RoiTile(node=p.node, seq=p.seq, ack_req=p.ack_req, track=p.track, roi=p.roi, index=0,
                          data=b"\xff\xc0\x00\x11")  # bytes the JPEG decoder rejects
        st.handle(p, -90.0, 5.0)
    st.finish_roi()
    assert 0 in st.last_missing


def test_truncated_line_raises_value_error():
    import pytest
    with pytest.raises(ValueError):
        G.parse_line("PKT -90.0 5.0 4101")  # ROI_INFO cut short


def test_tx_line_is_parsed_as_packet():
    raw = P.encode(P.Lost(node=1, seq=2, ack_req=False, track=4, east_m=1.0, north_m=2.0, t_s=3.0))
    rssi, snr, pkt = G.parse_line(f"TX {raw.hex()}")
    assert (rssi, snr) == (0.0, 0.0) and pkt.track == 4
    assert G.parse_line("-> DETECT   13 B   46 ms st=0") is None


def test_acker_mirrors_ground_receiver():
    ack = G.Acker()
    info = P.RoiInfo(node=1, seq=10, ack_req=False, track=3, roi=1, w=32, h=64, tile=32, codec=0, quality=30, n_tiles=2)
    t0 = P.RoiTile(node=1, seq=11, ack_req=False, track=3, roi=1, index=0, data=b"a")
    t1 = P.RoiTile(node=1, seq=12, ack_req=True, track=3, roi=1, index=1, data=b"b")
    assert ack.handle(info, -80.0, 7.0) is None and ack.handle(t0, -80.0, 7.0) is None
    a = P.decode(ack.handle(t1, -80.0, 7.0))
    assert (a.acked_seq, a.track, a.roi, a.bitmap) == (12, 3, 1, 0b11)
    # next ROI's tiles reset the bitmap even if its ROI_INFO was lost
    t2 = P.RoiTile(node=1, seq=13, ack_req=True, track=3, roi=2, index=0, data=b"c")
    a = P.decode(ack.handle(t2, -80.0, 7.0))
    assert (a.roi, a.bitmap) == (2, 0b1)
    # HDR / HELLO acks carry no ROI
    h = P.Hdr(node=1, seq=14, ack_req=True, quality=30, tile_w=32, tile_h=32, mode=0, part=0, n_parts=1, data=b"x")
    a = P.decode(ack.handle(h, -80.0, 7.0))
    assert (a.acked_seq, a.track, a.roi, a.bitmap) == (14, 0xFF, 0xFF, 0)


def test_description_is_named_and_logged(tmp_path):
    gs = G.GroundStation(tmp_path)
    gs.handle(P.Describe(node=1, seq=0, ack_req=False, track=4, rgb565=0xF800, pose=P.POSE_LYING), -60, 9)
    assert gs.described[4] == "red, lying down"
    assert "4,red,#ff0000,lying down" in (tmp_path / "people.csv").read_text()


def test_demo_gallery_lists_picture_with_description(tmp_path):
    import demo

    st = demo.DemoStation(tmp_path)
    st.handle(P.Describe(node=1, seq=0, ack_req=False, track=3, rgb565=0x001F, pose=P.POSE_UPRIGHT), -60.0, 9.0)
    for p in _roi_packets(_test_image()):
        st.handle(p, -60.0, 9.0)
    page = (tmp_path / "gallery.html").read_text(encoding="utf8")
    assert "roi_t3_r7_x4.png" in page and "blue, upright" in page and "complete" in page
    assert st.info["rois"][0]["bytes"] > 0


def test_drone_restart_does_not_hide_new_pictures(tmp_path):
    st = G.GroundStation(tmp_path, fix_colour=False)
    hello = P.Hello(node=1, seq=0, ack_req=True, lat=33.0, lon=73.0, sf=7, frame_w=640, frame_h=480)
    first = _test_image()
    second = Image.fromarray(255 - np.asarray(first))
    st.handle(hello, -60.0, 9.0)
    for p in _roi_packets(first, track=1, roi=0):
        st.handle(p, -60.0, 9.0)
    a = st.finish_roi()
    st.handle(hello, -60.0, 9.0)  # camera RESET: same track and roi numbers again
    for p in _roi_packets(second, track=1, roi=0):
        st.handle(p, -60.0, 9.0)
    b = st.finish_roi()
    assert a != b and a.exists() and b.exists()
    assert np.abs(np.asarray(Image.open(b)).astype(int) - np.asarray(second).astype(int)).mean() < 12


def test_gallery_shows_certainty_level_and_headers_are_shared(tmp_path):
    import demo

    shared = tmp_path / "headers"
    st = demo.DemoStation(tmp_path / "run1", header_dir=shared)
    st.handle(P.Detect(node=1, seq=0, ack_req=False, t_s=1.0, people=[
        P.Person(track=3, cls=1, conf=0.6, east_m=0, north_m=0, vx=0, vy=0, w_m=0.5, h_m=1.75)]), -60.0, 9.0)
    for p in _roi_packets(_test_image()):
        st.handle(p, -60.0, 9.0)
    assert "possible person" in (tmp_path / "run1" / "gallery.html").read_text(encoding="utf8")
    # a relaunched ground station decodes new pictures with the headers the drone sent earlier
    st2 = demo.DemoStation(tmp_path / "run2", header_dir=shared)
    for p in _roi_packets(_test_image(), roi=8):
        if not isinstance(p, P.Hdr):
            st2.handle(p, -60.0, 9.0)
    assert st2.info["rois"] and not st2.info["rois"][0]["missing"]


def test_missing_header_is_rebuilt_from_another_quality(tmp_path):
    h30 = (Path(__file__).resolve().parents[1] / "out" / "headers" / "q30_32x32_m0.bin")
    h40 = h30.with_name("q40_32x32_m0.bin")
    if not (h30.exists() and h40.exists()):  # real camera headers, only on the lab laptop
        import pytest
        pytest.skip("camera headers not present")
    assert G.rescale_header(h40.read_bytes(), 30) == h30.read_bytes()
    st = G.GroundStation(tmp_path)
    st.headers[(40, 32, 32, 0)] = h40.read_bytes()
    assert st.header_for(30, 32, 32, 0) == h30.read_bytes()


def test_rescaled_header_decodes_a_tile_encoded_at_that_quality(tmp_path):
    img = _test_image().crop((0, 0, 32, 32))
    hdr40, _ = _jpeg_split(img, 40)
    hdr20, body20 = _jpeg_split(img, 20)
    rebuilt = G.rescale_header(hdr40, 20)
    tile = Image.open(io.BytesIO(rebuilt + body20 + b"\xff\xd9"))
    tile.load()
    assert np.abs(np.asarray(tile.convert("RGB")).astype(int) - np.asarray(img).astype(int)).mean() < 20


def test_gallery_says_which_rule_sent_the_picture(tmp_path):
    import demo

    st = demo.DemoStation(tmp_path)
    for p in _roi_packets(_test_image()):
        if isinstance(p, P.RoiInfo):
            p.rule, p.reason, p.score = P.RULE_POSSIBLE_MEAN, P.REASON_NEW, 0.58
        st.handle(p, -60.0, 9.0)
    page = (tmp_path / "gallery.html").read_text(encoding="utf8")
    assert "Sent because possible: average 58% over recent frames" in page and "possible person" in page


def test_arrival_stamp_is_split_off_and_old_lines_still_parse():
    t, rest = G.split_arrival("@1765960000.250 TX 00ff\n")
    assert t == 1765960000.25 and rest == "TX 00ff\n"
    assert G.split_arrival("TX 00ff\n") == (None, "TX 00ff\n")
    assert G.parse_line("@1765960000.250 HELLO-not-a-packet") is None


def test_detection_delay_is_measured_against_the_fastest_and_survives_the_camera_clock_wrap(tmp_path):
    st = G.GroundStation(tmp_path)
    st.now = 1000.0
    assert abs(st.delay(10.0) - G.DETECT_AIR_S) < 1e-9  # first one sets the reference
    st.now = 1001.5  # camera time +1 s, laptop +1.5 s: this one was 0.5 s slower
    assert abs(st.delay(11.0) - (0.5 + G.DETECT_AIR_S)) < 1e-9
    st.now = 1000.0 + (6550.0 - 10.0)  # near the end of the camera's 16-bit 0.1 s counter
    assert abs(st.delay(6550.0) - G.DETECT_AIR_S) < 1e-6
    st.now = 1000.0 + (G.CAM_WRAP_S + 2.0 - 10.0)  # the counter started again at 0: now 2.0
    assert abs(st.delay(2.0) - G.DETECT_AIR_S) < 1e-6


def test_picture_timing_from_first_to_last_piece(tmp_path):
    st = G.GroundStation(tmp_path)
    info = P.RoiInfo(node=1, seq=0, ack_req=False, track=4, roi=0, w=32, h=32, tile=32, codec=0, quality=30, n_tiles=1)
    st.handle(info, -80, 5, t_rx=100.0)
    st.handle(P.RoiTile(node=1, seq=1, ack_req=False, track=4, roi=0, index=0, data=b"x"), -80, 5, t_rx=100.8)
    st.finish_roi()
    assert abs(st.last_timing["on_air_s"] - 0.8) < 1e-9
    rows = st._rois.read_text().strip().splitlines()
    row = dict(zip(rows[0].split(","), rows[1].split(",")))
    assert row["on_air_s"] == "0.8"


def test_picture_capture_time_is_placed_on_the_laptop_clock(tmp_path):
    st = G.GroundStation(tmp_path)
    det = P.Detect(node=1, seq=0, ack_req=False, t_s=50.0, people=[P.Person(
        track=4, cls=1, conf=0.6, east_m=1.0, north_m=2.0, vx=0.0, vy=0.0, w_m=0.5, h_m=1.75)])
    st.handle(det, -80, 5, t_rx=1000.0)  # camera 50.0 s ~ laptop 1000.0 - 46 ms airtime
    info = P.RoiInfo(node=1, seq=1, ack_req=False, track=4, roi=0, w=32, h=32, tile=32, codec=0, quality=30,
                     n_tiles=1, t_s=51.0)
    st.handle(info, -80, 5, t_rx=1002.5)
    st.handle(P.RoiTile(node=1, seq=2, ack_req=False, track=4, roi=0, index=0, data=b"x"), -80, 5, t_rx=1003.0)
    st.finish_roi()
    assert abs(st.last_timing["taken_to_done_s"] - (1003.0 - (1001.0 - G.DETECT_AIR_S))) < 1e-6
    old = P.RoiInfo(node=1, seq=3, ack_req=False, track=4, roi=1, w=32, h=32, tile=32, codec=0, quality=30,
                    n_tiles=1, t_s=None)  # older camera: no capture time, no crash
    st.handle(old, -80, 5, t_rx=1004.0)
    st.finish_roi()
    assert st.last_timing["taken_to_done_s"] is None


def test_colour_fix_removes_the_green_cast():
    # A grey scene as the camera sees it: green raised by the measured cast (R 87.4 G 120.5 B 95.0)
    cast = Image.new("RGB", (32, 32), (87, 120, 95))
    r, g, b = np.asarray(G.colour_fix(cast)).reshape(-1, 3).mean(0)
    assert abs(g - (r + b) / 2) < 3


def test_colour_fix_keeps_blown_out_areas_neutral_and_vivid_colours_coloured():
    white = np.asarray(G.colour_fix(Image.new("RGB", (8, 8), (235, 255, 248)))).reshape(-1, 3)[0].astype(int)
    assert white.max() - white.min() <= 3  # a light or window stays white, not pink
    blue = np.asarray(G.colour_fix(Image.new("RGB", (8, 8), (10, 20, 250)))).reshape(-1, 3)[0].astype(int)
    assert blue[2] > 200 and blue[0] < 40  # a vivid blue is not greyed out


def test_picture_balance_leaves_missing_tile_grey(tmp_path):
    img = Image.new("RGB", (64, 32), G.GREY)
    img.paste(Image.new("RGB", (32, 32), (90, 140, 100)), (0, 0))  # only the left tile arrived
    out = np.asarray(G.picture_balance(img, [(0, 0, 32, 32)]))
    assert tuple(out[0, 40]) == G.GREY  # the filler for the missing tile is untouched
    r, g, b = out[0, 0].astype(int)
    assert g - (r + b) / 2 < 140 - 95  # the received tile got less green


def test_clothing_colour_ignores_the_camera_tint():
    assert G.describe_colour((60, 90, 62)) in ("grey", "black")  # a dark grey jacket through the green cast
    assert G.describe_colour((20, 160, 30)) in ("lime", "green", "dark green")  # really green clothes stay green
    assert "red" in G.describe_colour((200, 30, 30))
