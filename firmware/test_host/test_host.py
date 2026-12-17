"""Compiles firmware/test_host/host_tests.cpp with zig c++ (pip package `ziglang`), runs it, and checks that
the C encoder (protocol/packets.h) produces exactly the bytes protocol/packets.py expects."""
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FW = HERE.parent
ROOT = FW.parent
sys.path.insert(0, str(ROOT / "protocol"))
import packets as P  # noqa: E402


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    exe = tmp_path_factory.mktemp("host") / "host_tests.exe"
    compiler = [sys.executable, "-m", "ziglang", "c++"] if find_spec("ziglang") else ["c++"]
    cmd = [*compiler, "-std=c++17", "-O1", "-Wall",
           f"-I{ROOT / 'protocol'}", f"-I{FW / 'lib' / 'sar_policy'}", f"-I{FW / 'lib' / 'vision'}",
           str(HERE / "host_tests.cpp"), str(FW / "lib" / "sar_policy" / "sar_policy.cpp"),
           str(FW / "lib" / "vision" / "vision.cpp"), "-o", str(exe)]
    build = subprocess.run(cmd, capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(exe)], capture_output=True, text=True)
    return run.stdout


def test_cpp_unit_tests_pass(output):
    fails = [l for l in output.splitlines() if l.startswith("FAIL")]
    assert not fails, "\n".join(fails)
    assert "RESULT OK" in output


def _pkts(output):
    return {l.split()[1]: bytes.fromhex(l.split()[2]) for l in output.splitlines() if l.startswith("PKT ")}


def test_c_and_python_encoders_agree(output):
    got = _pkts(output)
    expected = {
        "detect": P.Detect(node=1, seq=9, ack_req=True, t_s=123.4, people=[P.Person(
            track=7, cls=0, conf=0.8, east_m=12.5, north_m=-40.0, vx=0.3, vy=-1.1, w_m=0.5, h_m=1.75)]),
        "hello": P.Hello(node=1, seq=0, ack_req=True, lat=33.6844202, lon=73.0478848, sf=9, frame_w=640, frame_h=480),
        "roi_info": P.RoiInfo(node=1, seq=1, ack_req=False, track=3, roi=1, w=96, h=160, tile=32, codec=0,
                              quality=30, n_tiles=15, rule=P.RULE_LIKELY_MEAN, reason=P.REASON_UPGRADE, score=0.71,
                              t_s=42.5),
        "roi_tile": P.RoiTile(node=1, seq=2, ack_req=False, track=3, roi=1, index=4, data=bytes(range(200))),
        "lost": P.Lost(node=1, seq=5, ack_req=False, track=3, east_m=-3.5, north_m=8.0, t_s=60.0),
        "describe": P.Describe(node=1, seq=6, ack_req=False, track=3, rgb565=0xF800, pose=P.POSE_LYING),
        "ack": P.Ack(node=0, seq=4, ack_req=False, acked_seq=2, track=3, roi=1, bitmap=0xFFFF0001, rssi_dbm=-120,
                     snr_db=-12.5),
    }
    for name, pkt in expected.items():
        assert got[name] == P.encode(pkt), name
