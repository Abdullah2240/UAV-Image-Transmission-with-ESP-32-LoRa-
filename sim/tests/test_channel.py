import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from channel import Link  # noqa: E402


def test_snr_falls_with_distance():
    link = Link()
    assert link.mean_snr(500) > link.mean_snr(2000) > link.mean_snr(8000)


def test_higher_sf_survives_lower_snr():
    link = Link()
    assert link.p_success(-12.0, 12) > 0.99
    assert link.p_success(-12.0, 7) < 0.01


def test_close_range_sf7_is_reliable():
    link = Link()
    ok = sum(link.deliver(500, 7)[0] for _ in range(500))
    assert ok > 480
