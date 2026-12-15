"""Per-SCA pixel distortion, the focal-plane angle and the L2 pointing.

The vendored model has no distortion, so these tests add a synthetic one to
it: a smooth polynomial (a few px at the SCA corners) with a fitted inverse,
or an affine map.
"""

import types

import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import roman_disperser.optical_model_jax as omj
from roman_disperser import paths
from roman_disperser.linear_operator import sky_dxy
from roman_disperser.optical_model import RomanOpticalModel

SCA = 5
DEG = 5          # degree of the synthetic forward polynomial
INV_DEG = 7      # degree of the fitted inverse
ATOL_PX = 2e-3   # float32 JAX vs float64 class
# float32 FPA degrees: rounding of the PA rotation angle and of ~0.3 deg
# positions, ~5e-3 px; checked at 1e-2 px (in degrees)
ATOL_FPA_DEG = 1e-2 * 0.11 / 3600


def _forward(sca):
    """Synthetic forward distortion of ``sca``: identity plus a smooth,
    SCA-dependent perturbation of up to a few px."""
    rng = np.random.default_rng(sca)
    cx = np.zeros((DEG + 1, DEG + 1))
    cy = np.zeros((DEG + 1, DEG + 1))
    cx[1, 0] = cy[0, 1] = 1.0
    for c in (cx, cy):
        c[0, 0] += rng.uniform(-1e-3, 1e-3)
        c[1, 0] += rng.uniform(-3e-4, 3e-4)
        c[0, 1] += rng.uniform(-3e-4, 3e-4)
        c[2, 0] += rng.uniform(-1e-3, 1e-3)
        c[1, 1] += rng.uniform(-1e-3, 1e-3)
        c[0, 2] += rng.uniform(-1e-3, 1e-3)
        c[3, 0] += rng.uniform(-5e-4, 5e-4)
        c[0, 3] += rng.uniform(-5e-4, 5e-4)
    return cx, cy


def _fit_inverse(cx, cy):
    """Least-squares inverse polynomial of a forward one, on a grid
    covering the SCA (normalised coordinates)."""
    u, v = np.meshgrid(np.linspace(-0.55, 0.55, 61), np.linspace(-0.55, 0.55, 61))
    u, v = u.ravel(), v.ravel()
    up = np.polynomial.polynomial.polyval2d(u, v, cx)
    vp = np.polynomial.polynomial.polyval2d(u, v, cy)
    A = np.polynomial.polynomial.polyvander2d(up, vp, [INV_DEG, INV_DEG])
    shape = (INV_DEG + 1, INV_DEG + 1)
    ix = np.linalg.lstsq(A, u, rcond=None)[0].reshape(shape)
    iy = np.linalg.lstsq(A, v, rcond=None)[0].reshape(shape)
    return ix, iy


def _write_model(tmp_path, distortion, key="chip_distortion"):
    with open(paths.optical_model_path(element="grism")) as f:
        config = yaml.safe_load(f)
    config["roman"]["detector_model"][key] = distortion
    path = tmp_path / "model_with_distortion.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def plain_model():
    return RomanOpticalModel(str(paths.optical_model_path(element="grism")))


@pytest.fixture(scope="module")
def model(tmp_path_factory, plain_model):
    distortion = {}
    for sca in plain_model.sca_list:
        cx, cy = _forward(int(sca))
        ix, iy = _fit_inverse(cx, cy)
        distortion[int(sca)] = {
            "xdist_ij_coeff": cx.tolist(), "ydist_ij_coeff": cy.tolist(),
            "xdist_inv_ij_coeff": ix.tolist(), "ydist_inv_ij_coeff": iy.tolist(),
        }
    return RomanOpticalModel(str(_write_model(tmp_path_factory.mktemp("dist"), distortion)))


@pytest.fixture(scope="module")
def affine_model(tmp_path_factory, plain_model):
    rng = np.random.default_rng(0)
    distortion = {
        int(sca): {
            "Aff_coeff": (np.eye(2) + rng.uniform(-5e-4, 5e-4, (2, 2))).tolist(),
            "dpx_coeff": rng.uniform(-3, 3, 2).tolist(),
        }
        for sca in plain_model.sca_list
    }
    return RomanOpticalModel(str(_write_model(tmp_path_factory.mktemp("aff"), distortion)))


def _pixels(n=50, seed=1):
    rng = np.random.default_rng(seed)
    return rng.uniform(10, 4078, n), rng.uniform(10, 4078, n)


def _sky(model, ra0=150.0, dec0=30.0, pa=40.0, focal_pa=omj.FOCAL_PA_DEG, n=50):
    """(ra, dec) of sources that land on SCA for this pointing: the exact
    inverse of ``calculate_fpa_pos`` applied to FPA positions on the SCA."""
    xs, ys = _pixels(n)
    xf, yf = model.coords.convert_sca_to_fpa(xs, ys, sca=SCA, distortion=False)
    a = np.deg2rad(-(pa + focal_pa))
    xf, yf = np.deg2rad(xf), np.deg2rad(yf)
    xi = np.cos(a) * xf - np.sin(a) * yf
    eta = np.sin(a) * xf + np.cos(a) * yf
    d0 = np.deg2rad(dec0)
    xr, yr, zr = -eta, xi, np.ones_like(xi)
    x = np.sin(d0) * xr + np.cos(d0) * zr
    z = -np.cos(d0) * xr + np.sin(d0) * zr
    norm = np.sqrt(x**2 + yr**2 + z**2)
    ra = ra0 + np.rad2deg(np.arctan2(yr, x))
    dec = np.rad2deg(np.arcsin(z / norm))
    return np.asarray(ra, np.float64), np.asarray(dec, np.float64)


class TestReader:
    def test_plain_model_has_no_distortion(self, plain_model):
        assert plain_model.coords.distortion_coeffs(SCA) is None
        assert "dist" not in omj.make_sca_payload(plain_model, sca=SCA, order="1")

    def test_payload_carries_distortion(self, model):
        payload = omj.make_sca_payload(model, sca=SCA, order="1")
        assert set(payload["dist"]) == {"fwd_x", "fwd_y", "inv_x", "inv_y"}

    def test_inverse_undoes_forward(self, model):
        xs, ys = _pixels()
        xd, yd = model.coords.apply_chip_distortion(xs, ys, sca=SCA)
        assert np.max(np.hypot(xd - xs, yd - ys)) > 1.0   # it does something
        xu, yu = model.coords.remove_chip_distortion(xd, yd, sca=SCA)
        np.testing.assert_allclose(xu, xs, atol=1e-4)
        np.testing.assert_allclose(yu, ys, atol=1e-4)

    def test_older_key_is_read(self, tmp_path, model):
        old = RomanOpticalModel(str(_write_model(
            tmp_path, model.coords.chip_distortion, key="distortion")))
        for a, b in zip(old.coords.distortion_coeffs(SCA)["fwd"],
                        model.coords.distortion_coeffs(SCA)["fwd"]):
            np.testing.assert_array_equal(a, b)

    def test_both_keys_are_refused(self, tmp_path, model):
        path = _write_model(tmp_path, model.coords.chip_distortion)
        config = yaml.safe_load(path.read_text())
        config["roman"]["detector_model"]["distortion"] = model.coords.chip_distortion
        path.write_text(yaml.safe_dump(config))
        with pytest.raises(ValueError, match="not both"):
            RomanOpticalModel(str(path))

    def test_polynomial_without_inverse_is_refused(self, tmp_path):
        cx, cy = _forward(SCA)
        with pytest.raises(ValueError, match="without its inverse"):
            RomanOpticalModel(str(_write_model(
                tmp_path, {SCA: {"xdist_ij_coeff": cx.tolist(),
                                 "ydist_ij_coeff": cy.tolist()}})))

    def test_affine_is_the_documented_map(self, affine_model):
        spec = affine_model.coords.chip_distortion[SCA]
        aff, d_px = np.asarray(spec["Aff_coeff"]), np.asarray(spec["dpx_coeff"])
        c = affine_model.coords.crpix1
        xs, ys = _pixels()
        xd, yd = affine_model.coords.apply_chip_distortion(xs, ys, sca=SCA)
        np.testing.assert_allclose(xd, c + aff[0, 0] * (xs - c) + aff[0, 1] * (ys - c) + d_px[0], atol=1e-9)
        np.testing.assert_allclose(yd, c + aff[1, 0] * (xs - c) + aff[1, 1] * (ys - c) + d_px[1], atol=1e-9)
        xu, yu = affine_model.coords.remove_chip_distortion(xd, yd, sca=SCA)
        np.testing.assert_allclose(xu, xs, atol=1e-9)
        np.testing.assert_allclose(yu, ys, atol=1e-9)


@pytest.mark.parametrize("which", ["model", "affine_model"])
class TestJAXMatchesClass:
    def test_sca_fpa_maps(self, which, request):
        m = request.getfixturevalue(which)
        payload = omj.make_sca_payload(m, sca=SCA, order="1")
        xs, ys = _pixels()
        xf, yf = m.coords.convert_sca_to_fpa(xs, ys, sca=SCA)
        xf_j, yf_j = omj.sca_to_fpa(payload, jnp.asarray(xs, jnp.float32), jnp.asarray(ys, jnp.float32))
        scale = 3600.0 / m.coords.pixel_scale          # deg -> px
        np.testing.assert_allclose(np.asarray(xf_j) * scale, xf * scale, atol=ATOL_PX)
        np.testing.assert_allclose(np.asarray(yf_j) * scale, yf * scale, atol=ATOL_PX)
        xs_j, ys_j = omj.fpa_to_sca(payload, jnp.asarray(xf, jnp.float32), jnp.asarray(yf, jnp.float32))
        np.testing.assert_allclose(np.asarray(xs_j), xs, atol=ATOL_PX)
        np.testing.assert_allclose(np.asarray(ys_j), ys, atol=ATOL_PX)

    def test_sca_mpa_maps(self, which, request):
        m = request.getfixturevalue(which)
        payload = omj.make_sca_payload(m, sca=SCA, order="1")
        xs, ys = _pixels()
        xm, ym = m.coords.convert_sca_to_mpa(xs, ys, sca=SCA)
        xm_j, ym_j = omj.sca_to_mpa(payload, jnp.asarray(xs, jnp.float32), jnp.asarray(ys, jnp.float32))
        ps = m.coords.plate_scale                       # mm -> px
        np.testing.assert_allclose(np.asarray(xm_j) * ps, np.asarray(xm) * ps, atol=ATOL_PX)
        np.testing.assert_allclose(np.asarray(ym_j) * ps, np.asarray(ym) * ps, atol=ATOL_PX)
        xs_j, ys_j = omj.mpa_to_sca(payload, jnp.asarray(xm, jnp.float32), jnp.asarray(ym, jnp.float32))
        np.testing.assert_allclose(np.asarray(xs_j), xs, atol=ATOL_PX)
        np.testing.assert_allclose(np.asarray(ys_j), ys, atol=ATOL_PX)

    @pytest.mark.parametrize("order", ["1", "0", "2"])
    @pytest.mark.parametrize("mode", ["local", "legacy"])
    def test_trace_sca(self, which, request, order, mode):
        m = request.getfixturevalue(which)
        if order not in m.beam_coeffs:
            pytest.skip(f"order {order} not in the model")
        payload = omj.make_sca_payload(m, sca=SCA, order=order)
        wl = np.linspace(m.wl_min, m.wl_max, 7)
        m.wl_grid = wl
        xs, ys = _pixels(20)
        xt, yt = [], []
        for x, y in zip(xs, ys):
            xf, yf = m.coords.convert_sca_to_fpa(x, y, sca=SCA)
            c = m._get_beam_trace(xf, yf, sca=SCA, width=1, order=order)
            xt.append(c["trace_sca_x"][0])
            yt.append(c["trace_sca_y"][0])
        xj, yj = omj.trace_sca(payload, jnp.asarray(xs, jnp.float32)[:, None],
                               jnp.asarray(ys, jnp.float32)[:, None],
                               jnp.asarray(wl, jnp.float32)[None, :], mode=mode)
        np.testing.assert_allclose(np.asarray(xj), np.array(xt), atol=ATOL_PX)
        np.testing.assert_allclose(np.asarray(yj), np.array(yt), atol=ATOL_PX)


def test_identity_distortion_changes_nothing(tmp_path, plain_model):
    eye = np.zeros((2, 2))
    ex, ey = eye.copy(), eye.copy()
    ex[1, 0] = ey[0, 1] = 1.0
    identity = {int(s): {"xdist_ij_coeff": ex.tolist(), "ydist_ij_coeff": ey.tolist(),
                         "xdist_inv_ij_coeff": ex.tolist(), "ydist_inv_ij_coeff": ey.tolist()}
                for s in plain_model.sca_list}
    m = RomanOpticalModel(str(_write_model(tmp_path, identity)))
    p0 = omj.make_sca_payload(plain_model, sca=SCA, order="1")
    p1 = omj.make_sca_payload(m, sca=SCA, order="1")
    xs, ys = (jnp.asarray(a, jnp.float32)[:, None] for a in _pixels())
    wl = jnp.linspace(1.0, 1.9, 5)[None, :]
    x0, y0 = omj.trace_sca(p0, xs, ys, wl)
    x1, y1 = omj.trace_sca(p1, xs, ys, wl)
    np.testing.assert_allclose(np.asarray(x1), np.asarray(x0), atol=1e-4)
    np.testing.assert_allclose(np.asarray(y1), np.asarray(y0), atol=1e-4)


class TestSkyToSCA:
    def test_float64_position_matches_class(self, model):
        payload = omj.make_sca_payload(model, sca=SCA, order="1")
        for focal_pa in (omj.FOCAL_PA_DEG, 0.0):
            ra, dec = _sky(model, focal_pa=focal_pa)
            xs, ys = omj.get_sca_pos_f64(ra, dec, 150.0, 30.0, 40.0, payload, focal_pa=focal_pa)
            xf, yf = model.coords.calculate_fpa_pos(ra, dec, 150.0, 30.0, 40.0, focal_pa=focal_pa)
            xc, yc = model.coords.convert_fpa_to_sca(xf, yf, sca=SCA)
            np.testing.assert_allclose(xs, xc, atol=1e-6)
            np.testing.assert_allclose(ys, yc, atol=1e-6)

    def test_float32_chain_matches_float64(self, model):
        payload = omj.make_sca_payload(model, sca=SCA, order="1")
        ra, dec = _sky(model)
        xf, yf = omj.get_fpa_pos(ra, dec, 150.0, 30.0, 40.0)
        xs, ys = omj.fpa_to_sca(payload, xf, yf)
        x64, y64 = omj.get_sca_pos_f64(ra, dec, 150.0, 30.0, 40.0, payload)
        np.testing.assert_allclose(np.asarray(xs), x64, atol=ATOL_PX)
        np.testing.assert_allclose(np.asarray(ys), y64, atol=ATOL_PX)

    def test_perturbed_positions(self, model):
        payload = omj.make_sca_payload(model, sca=SCA, order="1")
        ra, dec = _sky(model)
        ref = omj.make_sky_reference(ra, dec, 150.0, 30.0, 40.0, payload)
        x0, y0 = omj.get_sca_pos_f64(ra, dec, 150.0, 30.0, 40.0, payload)
        np.testing.assert_allclose(np.asarray(ref["xsca0"]), x0, atol=5e-4)
        d = dict(d_ra=2e-3, d_dec=-1.5e-3, d_pa=0.05)
        x1, y1 = omj.get_sca_pos_f64(ra, dec, 150.0 + d["d_ra"], 30.0 + d["d_dec"],
                                     40.0 + d["d_pa"], payload)
        xp, yp = omj.perturbed_sky_to_sca(ref, payload, **d)
        np.testing.assert_allclose(np.asarray(xp), x1, atol=ATOL_PX)
        np.testing.assert_allclose(np.asarray(yp), y1, atol=ATOL_PX)
        dxy = np.asarray(sky_dxy(ref, payload, **d))
        np.testing.assert_allclose(dxy[:, 0], x1 - x0, atol=ATOL_PX)
        np.testing.assert_allclose(dxy[:, 1], y1 - y0, atol=ATOL_PX)


class TestFocalPA:
    def test_focal_pa_adds_to_the_position_angle(self, plain_model):
        ra, dec = _sky(plain_model, pa=100.0)
        xa, ya = omj.get_fpa_pos(ra, dec, 150.0, 30.0, 100.0)
        xb, yb = omj.get_fpa_pos(ra, dec, 150.0, 30.0, 100.0 + omj.FOCAL_PA_DEG + 7.0, focal_pa=-7.0)
        np.testing.assert_allclose(np.asarray(xb), np.asarray(xa), atol=ATOL_FPA_DEG)
        np.testing.assert_allclose(np.asarray(yb), np.asarray(ya), atol=ATOL_FPA_DEG)

    @pytest.mark.parametrize("focal_pa", [omj.FOCAL_PA_DEG, 0.0, -60.14113])
    def test_class_and_jax_agree(self, plain_model, focal_pa):
        ra, dec = _sky(plain_model, pa=213.0, focal_pa=focal_pa)
        xj, yj = omj.get_fpa_pos(ra, dec, 150.0, 30.0, 213.0, focal_pa=focal_pa)
        xc, yc = plain_model.coords.calculate_fpa_pos(ra, dec, 150.0, 30.0, 213.0, focal_pa=focal_pa)
        np.testing.assert_allclose(np.asarray(xj), xc, atol=ATOL_FPA_DEG)
        np.testing.assert_allclose(np.asarray(yj), yc, atol=ATOL_FPA_DEG)


class TestL2Pointing:
    KEYS = dict(target_aperture="WFI_CEN", target_ra=150.0, target_dec=30.0, pa_aperture=40.0,
                ra_v1=150.2, dec_v1=29.6, pa_v3=100.1)
    EXPECTED = dict(pointing_ra=150.0, pointing_dec=30.0, pointing_pa=40.0, focal_pa=0.0,
                    va_scale_factor=1.0)

    def test_from_nested_and_flat_mappings(self):
        assert omj.l2_pointing({"pointing": self.KEYS}, va_scale_factor=1.0) == self.EXPECTED
        assert omj.l2_pointing(self.KEYS, va_scale_factor=1.0) == self.EXPECTED

    def test_from_a_datamodel_like_object(self):
        model = types.SimpleNamespace(meta=types.SimpleNamespace(
            pointing=self.KEYS, calibration_software_version="1.0.4"))
        assert omj.l2_pointing(model) == self.EXPECTED
        assert omj.l2_pointing(model.meta) == self.EXPECTED

    def test_feeds_get_fpa_pos(self, plain_model):
        ra, dec = _sky(plain_model, pa=40.0, focal_pa=0.0)
        p = omj.l2_pointing(self.KEYS, va_scale_factor=1.0)
        xj, yj = omj.get_fpa_pos(ra, dec, **p)
        xc, yc = plain_model.coords.calculate_fpa_pos(ra, dec, 150.0, 30.0, 40.0, focal_pa=0)
        np.testing.assert_allclose(np.asarray(xj), xc, atol=ATOL_FPA_DEG)
        np.testing.assert_allclose(np.asarray(yj), yc, atol=ATOL_FPA_DEG)


class TestVelocityAberration:
    """The FPA position is divided by the velocity-aberration scale k, as in
    GDPS ``calc_pointing.sky_to_field``; k = 1 changes nothing."""
    K = 1.0001                        # ~ the largest at Roman (v/c ~ 1e-4)

    def test_class_matches_gdps(self, plain_model):
        gdps = pytest.importorskip("roman_gdps_optical_model.calc_pointing")
        ra, dec = _sky(plain_model, pa=40.0, focal_pa=0.0)
        for k in (1.0, self.K):
            xc, yc = plain_model.coords.calculate_fpa_pos(ra, dec, 150.0, 30.0, 40.0,
                                                          va_scale_factor=k)
            xg, yg = gdps.sky_to_field(ra, dec, 150.0, 30.0, 40.0, k)
            np.testing.assert_allclose(xc, xg, atol=1e-12)
            np.testing.assert_allclose(yc, yg, atol=1e-12)

    def test_gdps_positional_call_is_refused(self, plain_model):
        with pytest.raises(TypeError):
            plain_model.coords.calculate_fpa_pos(150.0, 30.0, 150.0, 30.0, 40.0, self.K)

    def test_jax_matches_class(self, plain_model):
        ra, dec = _sky(plain_model, pa=40.0, focal_pa=0.0)
        xj, yj = omj.get_fpa_pos(ra, dec, 150.0, 30.0, 40.0, focal_pa=0.0, va_scale_factor=self.K)
        xc, yc = plain_model.coords.calculate_fpa_pos(ra, dec, 150.0, 30.0, 40.0,
                                                      va_scale_factor=self.K)
        np.testing.assert_allclose(np.asarray(xj), xc, atol=ATOL_FPA_DEG)
        np.testing.assert_allclose(np.asarray(yj), yc, atol=ATOL_FPA_DEG)

    def test_unit_scale_is_bit_identical(self, model):
        payload = omj.make_sca_payload(model, sca=SCA, order="1")
        ra, dec = _sky(model)
        a = omj.get_sca_pos_f64(ra, dec, 150.0, 30.0, 40.0, payload)
        b = omj.get_sca_pos_f64(ra, dec, 150.0, 30.0, 40.0, payload, va_scale_factor=1.0)
        np.testing.assert_array_equal(a, b)
        fa = omj.get_fpa_pos(ra, dec, 150.0, 30.0, 40.0)
        fb = omj.get_fpa_pos(ra, dec, 150.0, 30.0, 40.0, va_scale_factor=1.0)
        np.testing.assert_array_equal(np.asarray(fa), np.asarray(fb))

    def test_sca_position_and_perturbations(self, model):
        payload = omj.make_sca_payload(model, sca=SCA, order="1")
        ra, dec = _sky(model, focal_pa=0.0)
        kw = dict(focal_pa=0.0, va_scale_factor=self.K)
        x0, y0 = omj.get_sca_pos_f64(ra, dec, 150.0, 30.0, 40.0, payload, **kw)
        xf, yf = model.coords.calculate_fpa_pos(ra, dec, 150.0, 30.0, 40.0, **kw)
        xc, yc = model.coords.convert_fpa_to_sca(xf, yf, sca=SCA)
        np.testing.assert_allclose(x0, xc, atol=1e-6)
        np.testing.assert_allclose(y0, yc, atol=1e-6)
        xu, yu = omj.get_sca_pos_f64(ra, dec, 150.0, 30.0, 40.0, payload, focal_pa=0.0)
        assert np.max(np.hypot(x0 - xu, y0 - yu)) > 0.5          # it matters at the field edge
        ref = omj.make_sky_reference(ra, dec, 150.0, 30.0, 40.0, payload, **kw)
        np.testing.assert_allclose(np.asarray(ref["xsca0"]), x0, atol=5e-4)
        d = dict(d_ra=2e-3, d_dec=-1.5e-3, d_pa=0.05)
        x1, y1 = omj.get_sca_pos_f64(ra, dec, 150.0 + d["d_ra"], 30.0 + d["d_dec"],
                                     40.0 + d["d_pa"], payload, **kw)
        xp, yp = omj.perturbed_sky_to_sca(ref, payload, **d)
        np.testing.assert_allclose(np.asarray(xp), x1, atol=ATOL_PX)
        np.testing.assert_allclose(np.asarray(yp), y1, atol=ATOL_PX)
        dxy = np.asarray(sky_dxy(ref, payload, **d))
        np.testing.assert_allclose(dxy[:, 0], x1 - x0, atol=ATOL_PX)
        np.testing.assert_allclose(dxy[:, 1], y1 - y0, atol=ATOL_PX)
