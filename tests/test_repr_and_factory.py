"""Tests for ``__repr__`` methods."""

from __future__ import annotations

import optixstuff as ox


class TestReprs:
    """Spot-checks: each leaf repr contains the class name + a key field."""

    def test_simple_pupil(self, simple_pupil):
        s = repr(simple_pupil)
        assert "SimplePupil" in s
        assert "D_circ=6" in s
        assert "area=" in s

    def test_simple_detector(self, simple_detector):
        s = repr(simple_detector)
        assert "IdealDetector" in s
        assert "100x100" in s
        assert "QE=1.00" in s

    def test_full_detector(self):
        det = ox.Detector(
            pixel_scale_arcsec=0.010,
            shape=(64, 64),
            qe=0.9,
            dark_current_e_per_pixel_s=1e-4,
            read_noise_e_rms=3.0,
            clock_induced_charge_e_per_pixel_frame=0.02,
        )
        s = repr(det)
        assert s.startswith("Detector(")
        assert "RN=3" in s
        assert "CIC=0.02" in s
        assert "F2=1" in s

    def test_constant_throughput_element(self, throughput_element):
        s = repr(throughput_element)
        assert "ConstantThroughput" in s
        assert "test_filter" in s
        assert "throughput=0.8" in s

    def test_optical_path_is_tree_shaped(self, simple_pupil, simple_detector):
        path = ox.Instrument(
            "imager",
            attenuating_elements=(
                ox.ConstantThroughput(throughput=0.9, name="m1"),
                ox.ConstantThroughput(throughput=0.8, name="m2"),
            ),
            detector=simple_detector,
        )
        s = repr(path)
        lines = s.split("\n")
        assert lines[0] == "Instrument 'imager'"
        # Each child indented.
        assert any(line.startswith("  attenuating_elements:") for line in lines)
        assert any(line.startswith("    [0]") for line in lines)
        assert any(line.startswith("    [1]") for line in lines)
        assert any(line.startswith("  detector:") for line in lines)

    def test_optical_path_empty_attenuating_chain(self, simple_pupil, simple_detector):
        path = ox.Instrument(
            "imager",
            attenuating_elements=(),
            detector=simple_detector,
        )
        s = repr(path)
        assert "attenuating_elements: ()" in s
