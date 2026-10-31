"""Tests for pipeline utilities: per-SCA RNG keys and FITS provenance.

These cover the v0.13.0 reproducibility changes (issue #20 and the
CODEVER/GITSHA provenance cards). Before v0.13.0 nothing exercised the RNG
path at all, which is how the list-position key bug shipped unnoticed.
"""

import re
import warnings

import jax
import numpy as np
import pytest
from astropy.io import fits

from roman_disperser.pipeline import (
    draw_isim,
    get_code_version,
    get_git_sha,
    load_sensitivities,
    make_sca_keys,
    write_fits,
)


def _key_bits(key):
    return tuple(np.asarray(jax.random.key_data(key)).tolist())


class TestMakeScaKeys:
    def test_subset_invariance(self):
        """A subset run must reproduce the full run's key for shared SCAs.

        This is the issue #20 fix: keys depend on the SCA number, never on
        the position in (or the contents of) the SCA list.
        """
        pk = jax.random.key(42)
        full = make_sca_keys(pk, range(1, 19))
        for subset in ([5], [18], [3, 9, 15], [9, 3, 15]):
            keys = make_sca_keys(pk, subset)
            for sca in subset:
                assert _key_bits(keys[sca]) == _key_bits(full[sca])

    def test_keys_distinct_across_scas(self):
        pk = jax.random.key(42)
        keys = make_sca_keys(pk, range(1, 19))
        assert len({_key_bits(k) for k in keys.values()}) == 18

    def test_keys_distinct_across_pointings(self):
        a = make_sca_keys(jax.random.key(1), [5])
        b = make_sca_keys(jax.random.key(2), [5])
        assert _key_bits(a[5]) != _key_bits(b[5])

    def test_matches_fold_in(self):
        """Pin the derivation: fold_in(pointing_key, sca_num), nothing else."""
        pk = jax.random.key(7)
        keys = make_sca_keys(pk, [11])
        assert _key_bits(keys[11]) == _key_bits(jax.random.fold_in(pk, 11))


class TestProvenance:
    def test_code_version_matches_package(self):
        import importlib.metadata

        assert get_code_version() == importlib.metadata.version(
            "roman_disperser"
        )

    def test_dunder_version_matches_code_version(self):
        # __version__, get_code_version() and the CODEVER FITS card must be
        # one number; all three read the installed metadata.
        import roman_disperser

        assert roman_disperser.__version__ == get_code_version()

    def test_pipeline_module_is_exported(self):
        # The docs and notebooks tell users to reach for rd.pipeline; it
        # must be importable off the package like every other module.
        import roman_disperser

        assert hasattr(roman_disperser, "pipeline")
        assert "pipeline" in roman_disperser.__all__

    def test_git_sha_format(self):
        """40-hex SHA, optionally -dirty; or 'unknown' outside a checkout."""
        sha = get_git_sha()
        assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?|unknown", sha)


class TestWriteFitsHeaders:
    @pytest.fixture()
    def written(self, tmp_path):
        img = np.zeros((4, 4), dtype=np.float32)
        path = tmp_path / "out.fits"
        write_fits(
            img, img, str(path),
            pointing_ra=9.5, pointing_dec=0.95, pointing_pa=0.0,
            sca=5, exptime=190.22,
            rng_key_data=np.array([123, 456], dtype=np.uint32), seed=42,
            extra_headers={"MA_TABLE": (1036, "MA table number")},
        )
        with fits.open(path) as hdul:
            yield hdul[0].header

    def test_provenance_cards_present(self, written):
        """CODEVER/GITSHA are written unconditionally, in every mode."""
        assert written["CODEVER"] == get_code_version()
        assert written["GITSHA"] == get_git_sha()

    def test_rng_cards_roundtrip(self, written):
        assert written["SEED"] == 42
        assert written["RNDSEED0"] == 123
        assert written["RNDSEED1"] == 456

    def test_extra_headers_still_applied(self, written):
        assert written["MA_TABLE"] == 1036

    def test_content_cards(self, tmp_path):
        """BKGINCL/DETEFF/BUNIT/NOISE say what the products contain."""
        img = np.zeros((4, 4), dtype=np.float32)
        for poisson, noise in ((True, "POISSON-SRC"), (False, "NONE")):
            path = tmp_path / f"out_{poisson}.fits"
            write_fits(
                img, img, str(path),
                pointing_ra=9.5, pointing_dec=0.95, pointing_pa=0.0,
                sca=5, exptime=190.22,
                rng_key_data=np.zeros(2, dtype=np.uint32), seed=42,
                poisson=poisson,
            )
            with fits.open(path) as hdul:
                assert hdul[0].header["BKGINCL"] is False
                assert hdul[0].header["DETEFF"] is False
                assert hdul["MODEL"].header["BUNIT"] == "counts/s"
                assert hdul["ISIM"].header["BUNIT"] == "counts"
                assert hdul["ISIM"].header["NOISE"] == noise


class TestDrawIsim:
    """ISIM draw: no -1 counts from negative or NaN MODEL pixels."""

    KEY = jax.random.key(7)

    def test_jax_poisson_gives_minus_one(self):
        """The JAX behaviour draw_isim guards against (NumPy raises instead).

        If a JAX release changes this, the clipping is still right, but
        this test says the docstring needs updating.
        """
        lam = jax.numpy.array([-1e-3, -1e-7, np.nan, 0.0], dtype=np.float32)
        out = np.asarray(jax.random.poisson(self.KEY, lam))
        assert out.tolist()[:3] == [-1, -1, -1]
        with pytest.raises(ValueError):
            np.random.default_rng(0).poisson(-1e-3)

    def test_negative_and_nonfinite_rates(self):
        model = jax.numpy.array(
            [[-1e-7, -1e-3, np.nan], [np.inf, 0.0, 50.0]], dtype=np.float32)
        with pytest.warns(RuntimeWarning, match="2 MODEL pixels are NaN"):
            isim, key_data, n_neg, n_nonfinite = draw_isim(
                model, 190.0, self.KEY, sca=5)
        isim = np.asarray(isim)
        assert (n_neg, n_nonfinite) == (2, 2)
        assert np.all(isim >= 0)
        assert isim[0, 0] == isim[0, 1] == isim[0, 2] == isim[1, 0] == 0
        assert isim.dtype == np.float32
        assert key_data.tolist() == np.asarray(
            jax.random.key_data(self.KEY)).tolist()

    def test_valid_model_draw_unchanged(self):
        """Without negative pixels the draw is the plain Poisson draw."""
        model = jax.numpy.asarray(
            np.random.default_rng(1).uniform(0, 3, (16, 16)), dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            isim, _, n_neg, n_nonfinite = draw_isim(model, 190.0, self.KEY)
        expected = jax.random.poisson(self.KEY, model * 190.0).astype(
            np.float32)
        assert (n_neg, n_nonfinite) == (0, 0)
        np.testing.assert_array_equal(np.asarray(isim), np.asarray(expected))

    def test_no_key_is_noiseless_and_warns(self):
        model = jax.numpy.array([[-1e-7, 2.0]], dtype=np.float32)
        with pytest.warns(RuntimeWarning, match="SCA 3: no pointing_key"):
            isim, key_data, n_neg, _ = draw_isim(model, 10.0, None, sca=3)
        np.testing.assert_array_equal(np.asarray(isim),
                                      np.asarray(model) * 10.0)
        assert key_data.tolist() == [0, 0]
        assert n_neg == 0      # no draw, so nothing was set to 0


class TestDisperseBatchedSersicGalaxies:
    """Per-batch Sersic generation (the A10G OOM fix) passes the same inputs.

    Spectra and positions must match exactly. Images are generated by a
    jitted (fused) kernel, so they match the all-at-once un-jitted call only
    to float32 rounding; each still sums to 1.
    """

    def test_matches_all_at_once(self):
        import jax.numpy as jnp
        from roman_disperser import sersic
        from roman_disperser.pipeline import (
            disperse_batched_galaxies, disperse_batched_sersic_galaxies)

        rng = np.random.default_rng(7)
        n, n_wl, npix, batch = 23, 11, 40, 5  # 23 = 4 full batches + 3
        spectra = rng.random((n, n_wl), dtype=np.float32)
        x = rng.uniform(0, 4088, n).astype(np.float32)
        y = rng.uniform(0, 4088, n).astype(np.float32)
        params = (rng.uniform(0.5, 15, n).astype(np.float32),
                  rng.uniform(0.3, 4, n).astype(np.float32),
                  rng.uniform(0.1, 1, n).astype(np.float32),
                  rng.uniform(-3, 3, n).astype(np.float32))

        def recorder():
            # Stand-in fori_fn: record exactly what each batch passes in
            # for its first n_actual rows; returns output unchanged.
            seen = []
            def fori_fn(n_actual, spec, xs, ys, imgs, out):
                seen.append((np.asarray(spec[:n_actual]), np.asarray(xs[:n_actual]),
                             np.asarray(ys[:n_actual]), np.asarray(imgs[:n_actual])))
                return out
            return fori_fn, seen

        out0 = jnp.zeros((4, 4), dtype=jnp.float32)
        f_old, seen_old = recorder()
        images = sersic.make_sersic_images(*(jnp.asarray(p) for p in params), npix)
        disperse_batched_galaxies(f_old, spectra, x, y, images, out0, batch)
        f_new, seen_new = recorder()
        disperse_batched_sersic_galaxies(f_new, spectra, x, y, params, npix, out0, batch)

        assert len(seen_old) == len(seen_new) == 5
        for a, b in zip(seen_old, seen_new):
            for u, v in zip(a[:3], b[:3]):
                np.testing.assert_array_equal(u, v)  # spectra, x, y: bitwise
            img_old, img_new = a[3], b[3]
            np.testing.assert_allclose(img_new, img_old, rtol=1e-4,
                                       atol=1e-6 * img_old.max())
            np.testing.assert_allclose(img_new.sum(axis=(1, 2)), 1.0, rtol=1e-5)


def _write_sensitivity_dir(tmp_path, wl_angstrom, sens, sca=5, order="1"):
    """A one-table sensitivity directory: sensitivity_map.yaml + one FITS."""
    fname = f"sens_SCA{sca}_order{order}.fits"
    cols = [
        fits.Column(name="WAVELENGTH", format="D",
                    array=np.asarray(wl_angstrom, dtype=float)),
        fits.Column(name="SENSITIVITY", format="D",
                    array=np.asarray(sens, dtype=float)),
    ]
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)]
                 ).writeto(tmp_path / fname)
    (tmp_path / "sensitivity_map.yaml").write_text(
        f"SCA{sca}:\n  '{order}': {fname}\n")
    return fname


class TestLoadSensitivities:
    """The table checks in load_sensitivities (finite, increasing, covering).

    Before them, np.interp quietly extended a short table flat beyond its
    end and returned garbage for a descending or NaN table.
    """

    WL_A = np.linspace(8000.0, 22000.0, 15)      # 0.8-2.2 um, in Angstrom
    SENS = np.linspace(1.0, 2.0, 15)
    GRID = np.arange(0.9, 2.01, 0.02)            # microns

    def test_valid_table_matches_np_interp(self, tmp_path):
        _write_sensitivity_dir(tmp_path, self.WL_A, self.SENS)
        out = load_sensitivities(tmp_path, 5, self.GRID, ["1"])
        expected = np.interp(self.GRID, self.WL_A / 1e4, self.SENS)
        np.testing.assert_array_equal(
            np.asarray(out["1"]), expected.astype(np.float32))

    def test_grid_equal_to_table_range_is_accepted(self, tmp_path):
        """Coverage is inclusive: a grid on exactly the table ends passes."""
        _write_sensitivity_dir(tmp_path, self.WL_A, self.SENS)
        grid = np.linspace(0.8, 2.2, 8)
        out = load_sensitivities(tmp_path, 5, grid, ["1"])
        assert np.asarray(out["1"])[0] == pytest.approx(1.0)
        assert np.asarray(out["1"])[-1] == pytest.approx(2.0)

    @pytest.mark.parametrize("grid", [
        np.arange(0.3, 2.01, 0.02),    # starts below the table
        np.arange(0.9, 2.51, 0.02),    # ends above the table
    ], ids=["below", "above"])
    def test_grid_outside_table_raises(self, tmp_path, grid):
        fname = _write_sensitivity_dir(tmp_path, self.WL_A, self.SENS)
        with pytest.raises(ValueError, match=re.escape(fname)
                           + r".*covers 0\.8000-2\.2000 um"):
            load_sensitivities(tmp_path, 5, grid, ["1"])

    def test_descending_wavelength_raises(self, tmp_path):
        _write_sensitivity_dir(tmp_path, self.WL_A[::-1], self.SENS[::-1])
        with pytest.raises(ValueError, match="not strictly increasing"):
            load_sensitivities(tmp_path, 5, self.GRID, ["1"])

    def test_repeated_wavelength_raises(self, tmp_path):
        wl = self.WL_A.copy()
        wl[5] = wl[4]
        _write_sensitivity_dir(tmp_path, wl, self.SENS)
        with pytest.raises(ValueError, match="not strictly increasing"):
            load_sensitivities(tmp_path, 5, self.GRID, ["1"])

    @pytest.mark.parametrize("column", ["wavelength", "sensitivity"])
    def test_non_finite_values_raise(self, tmp_path, column):
        wl, sens = self.WL_A.copy(), self.SENS.copy()
        (wl if column == "wavelength" else sens)[7] = np.nan
        _write_sensitivity_dir(tmp_path, wl, sens)
        with pytest.raises(ValueError, match="non-finite"):
            load_sensitivities(tmp_path, 5, self.GRID, ["1"])
