"""optical_model_jax.l2_pointing and the focal_pa keyword (synthetic pointings)."""

import sys

import numpy as np
import pytest

import roman_disperser.optical_model_jax as omj

WFI_CEN = {"target_aperture": "WFI_CEN", "target_ra": 150.1, "target_dec": 2.2,
           "pa_aperture": 33.0}
ATTITUDE = {"target_aperture": "WFI03_FULL", "target_ra": 150.4, "target_dec": 2.5,
            "pa_aperture": 40.0, "ra_v1": 150.0, "dec_v1": 2.0, "pa_v3": 30.0}


class _Node:
    """Attribute and item access, like a roman_datamodels node."""

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __getitem__(self, key):
        return self.__dict__[key]


def _sep_deg(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = np.radians([ra1, dec1, ra2, dec2])
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


class TestWFICenTarget:
    expected = {"pointing_ra": 150.1, "pointing_dec": 2.2, "pointing_pa": 33.0,
                "focal_pa": 0.0, "va_scale_factor": 1.0}

    @pytest.mark.parametrize("wrap", ["flat", "nested", "meta", "datamodel"])
    def test_reads_the_target_keywords(self, wrap):
        meta = {"flat": WFI_CEN, "nested": {"pointing": WFI_CEN},
                "meta": _Node(pointing=_Node(**WFI_CEN)),
                "datamodel": _Node(meta=_Node(pointing=_Node(**WFI_CEN)))}[wrap]
        assert omj.l2_pointing(meta, va_scale_factor=1.0) == self.expected

    def test_needs_no_optional_package(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "roman_gdps_optical_model", None)
        monkeypatch.setitem(sys.modules, "roman_gdps_optical_model.calc_pointing", None)
        assert omj.l2_pointing(WFI_CEN, va_scale_factor=1.0) == self.expected

    def test_velocity_aberration_scale(self):
        va = {"pointing": WFI_CEN, "velocity_aberration": {"scale_factor": 1.0000123}}
        assert omj.l2_pointing({**va, "calibration_software_version": "1.2.0"})["va_scale_factor"] == 1.0000123
        assert omj.l2_pointing({**va, "calibration_software_version": "1.0.4"})["va_scale_factor"] == 1.0
        assert omj.l2_pointing(va, va_scale_factor=1.00002)["va_scale_factor"] == 1.00002
        with pytest.warns(UserWarning, match="va_scale_factor=1.0"):
            assert omj.l2_pointing(WFI_CEN) == self.expected


def test_focal_pa_zero_with_aperture_pa_is_the_shifted_default():
    rng = np.random.default_rng(3)
    ra = 150.0 + rng.uniform(-0.3, 0.3, 50)
    dec = 2.0 + rng.uniform(-0.3, 0.3, 50)
    a = omj.get_fpa_pos(ra, dec, 150.0, 2.0, 33.0, focal_pa=0.0)
    b = omj.get_fpa_pos(ra, dec, 150.0, 2.0, 33.0 - omj.FOCAL_PA_DEG)
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-9)


class TestAttitude:
    @pytest.fixture
    def gdps(self):
        return pytest.importorskip("roman_gdps_optical_model.calc_pointing")

    def test_matches_the_gdps_prescription(self, gdps):
        meta = {"pointing": ATTITUDE, "calibration_software_version": "1.2.0",
                "velocity_aberration": {"scale_factor": 1.0000123}}
        p = omj.l2_pointing(meta)
        c = gdps.wfi_cen_pointing(150.0, 2.0, 30.0, 1.0000123)
        assert p == {"pointing_ra": c["target_ra"], "pointing_dec": c["target_dec"],
                     "pointing_pa": c["pa_aperture"], "focal_pa": 0.0, "va_scale_factor": 1.0000123}
        # WFI_CEN is about 0.55 deg from the boresight V1, not at the target
        assert abs(_sep_deg(p["pointing_ra"], p["pointing_dec"], 150.0, 2.0) - 0.547) < 0.01
        assert _sep_deg(p["pointing_ra"], p["pointing_dec"], 150.4, 2.5) > 0.01

    def test_velocity_aberration_scale(self, gdps):
        base = {"pointing": ATTITUDE, "velocity_aberration": {"scale_factor": 1.0000123}}
        cal10 = omj.l2_pointing({**base, "calibration_software_version": "1.0.4"})
        unit = gdps.wfi_cen_pointing(150.0, 2.0, 30.0, 1.0)
        assert cal10["pointing_ra"] == unit["target_ra"]                  # cal 1.0.x: k = 1
        explicit = omj.l2_pointing(ATTITUDE, va_scale_factor=1.0)
        assert explicit["pointing_dec"] == unit["target_dec"]
        datamodel = _Node(meta=_Node(pointing=_Node(**ATTITUDE), calibration_software_version="1.2.0",
                                     velocity_aberration=_Node(scale_factor=1.0000123)))
        assert omj.l2_pointing(datamodel) == omj.l2_pointing({**base, "calibration_software_version": "1.2.0"})

    def test_without_the_scale_it_asks_for_one(self, gdps):
        with pytest.raises(ValueError, match="va_scale_factor"):
            omj.l2_pointing(ATTITUDE)

    def test_without_the_package_it_says_how_to_install(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "roman_gdps_optical_model", None)
        monkeypatch.setitem(sys.modules, "roman_gdps_optical_model.calc_pointing", None)
        with pytest.raises(ImportError, match="GDPS_optical_model"):
            omj.l2_pointing(ATTITUDE, va_scale_factor=1.0)
