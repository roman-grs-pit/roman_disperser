"""Resuming over existing products: incomplete FITS are re-rendered.

``process_pointing`` and quick mode skip an existing product only if it is
complete (``pipeline.fits_product_problem``); ``write_fits`` writes through a
``.part`` file so an interrupted write never leaves a truncated product.
"""

import os
import warnings

import numpy as np
import pytest
from astropy.io import fits

from roman_disperser.pipeline import fits_product_problem, write_fits
from tests.test_force_rerender import (  # noqa: F401
    SIZE, _Rendered, _existing_fits, _pipeline, bdi, no_render,
)


def _write(path, shape=(8, 8)):
    img = np.ones(shape, np.float32)
    write_fits(img, img, str(path), pointing_ra=1.0, pointing_dec=2.0,
               pointing_pa=0.0, sca=5, exptime=100.0,
               rng_key_data=np.array([1, 2], np.uint32), seed=1)


class TestProductCheck:
    def test_complete(self, tmp_path):
        p = tmp_path / "a.fits"
        _write(p)
        assert fits_product_problem(p, (8, 8)) is None
        assert not list(tmp_path.glob("*.part"))

    def test_wrong_shape(self, tmp_path):
        p = tmp_path / "a.fits"
        _write(p)
        assert "shape" in fits_product_problem(p, (16, 16))

    @pytest.mark.parametrize("cut", [2880, 4000, 0.5, 0.9, -1])
    def test_truncated(self, tmp_path, cut):
        """Cut in a header, in a data block, or by the last byte."""
        p = tmp_path / "a.fits"
        _write(p, (64, 64))
        size = os.path.getsize(p)
        keep = (size + cut if cut < 0 else int(size * cut) if cut < 1
                else cut)
        os.truncate(p, keep)
        assert fits_product_problem(p, (64, 64)) is not None

    def test_not_fits(self, tmp_path):
        p = tmp_path / "a.fits"
        p.write_bytes(b"")
        assert fits_product_problem(p, (8, 8)) is not None

    def test_missing_isim(self, tmp_path):
        p = tmp_path / "a.fits"
        fits.HDUList([fits.PrimaryHDU(),
                      fits.ImageHDU(np.ones((8, 8), np.float32), name="MODEL")]
                     ).writeto(p)
        assert "ISIM" in fits_product_problem(p, (8, 8))


class TestProcessPointingResume:
    """process_pointing skips a complete SCA FITS and re-renders an
    incomplete one (the PSF-loader stub raises ``_Rendered`` once rendering
    starts; the detector is patched to SIZE x SIZE pixels)."""

    def test_complete_product_skipped(self, bdi, no_render, tmp_path):
        out = tmp_path / "pointing"
        path = _existing_fits(out)
        before = path.read_bytes()
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            bdi.process_pointing(_pipeline(), 0.0, 0.0, 0.0, out,
                                 verbose=False)
        assert path.read_bytes() == before

    @pytest.mark.parametrize("damage", ["truncate", "no_isim", "shape"])
    def test_incomplete_product_rerendered(self, bdi, no_render, tmp_path,
                                           damage):
        out = tmp_path / "pointing"
        path = _existing_fits(out)
        if damage == "truncate":
            os.truncate(path, os.path.getsize(path) - 100)
        else:
            img = np.ones((SIZE, SIZE) if damage == "no_isim"
                          else (SIZE + 1, SIZE), np.float32)
            hdus = [fits.PrimaryHDU(), fits.ImageHDU(img, name="MODEL")]
            if damage == "shape":
                hdus.append(fits.ImageHDU(img, name="ISIM"))
            fits.HDUList(hdus).writeto(path, overwrite=True)
        with pytest.warns(RuntimeWarning, match="incomplete"):
            with pytest.raises(_Rendered):
                bdi.process_pointing(_pipeline(), 0.0, 0.0, 0.0, out,
                                     verbose=False)
        assert not path.exists()               # removed before re-rendering


class TestQuickModeResume:
    """build_dispersed_image (quick mode) does the same check."""

    @pytest.fixture
    def no_setup(self, bdi, monkeypatch):
        def setup(*args, **kwargs):
            raise _Rendered
        monkeypatch.setattr(bdi, "setup_pipeline", setup)

    def _run(self, bdi, path):
        return bdi.build_dispersed_image(0.0, 0.0, 0.0, 5, str(path), seed=1,
                                         verbose=False)

    def test_complete_product_skipped(self, bdi, no_render, no_setup,
                                      tmp_path):
        path = _existing_fits(tmp_path / "pointing")
        assert self._run(bdi, path) is None

    def test_truncated_product_rerendered(self, bdi, no_render, no_setup,
                                          tmp_path):
        path = _existing_fits(tmp_path / "pointing")
        os.truncate(path, os.path.getsize(path) - 100)
        with pytest.warns(RuntimeWarning, match="incomplete"):
            with pytest.raises(_Rendered):
                self._run(bdi, path)
