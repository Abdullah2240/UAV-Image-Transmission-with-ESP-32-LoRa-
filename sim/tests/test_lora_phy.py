import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lora_phy as L  # noqa: E402


def test_sf7_max_packet_matches_reference():
    # Semtech calculator reference: SF7, BW125, CR4/5, 8 preamble, 255 B -> ~399.6 ms
    assert L.time_on_air(255, 7) == pytest.approx(0.3996, abs=0.002)


def test_ldro_applies_at_sf12_bw125():
    # SF12/125k, 255 B -> ~9019 ms with LDRO
    assert L.time_on_air(255, 12) == pytest.approx(9.019, abs=0.02)


def test_fragmentation_counts_headers():
    assert L.packets_for(250) == [255]
    assert L.packets_for(251) == [255, 6]
    assert L.packets_for(0) == []


def test_rejects_oversize_payload():
    with pytest.raises(ValueError):
        L.time_on_air(256, 7)
