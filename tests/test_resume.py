"""Resuming over existing products: incomplete FITS are re-rendered.

``process_pointing`` and quick mode skip an existing product only if it is
complete (``pipeline.fits_product_problem``); ``write_fits`` writes through a
``.part`` file so an interrupted write never leaves a truncated product.
``run_batch`` takes a pointing as finished only once its meta YAML (written
last) exists, and resumes one without it; an SCA kept on resume still goes
into the source manifest and the meta YAML.
"""

import os
import warnings

import numpy as np
import pandas as pd
import pytest
import yaml
from astropy.io import fits
from astropy.table import Table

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


class TestRunBatchResume:
    """run_batch skips a pointing only once its meta YAML exists."""

    ROW = {"PLAN": 1, "PASS": 1, "SEGMENT": 1, "OBSERVATION": 1,
           "VISIT": 1, "EXPOSURE": 1, "RA": 10.0, "DEC": -20.0,
           "PA": 30.0, "EXPOSURE_TIME": 190.22, "MA_TABLE_NUMBER": 1036}

    def _run(self, bdi, tmp_path, monkeypatch, meta_prefix=None, cfg=None):
        """Run a one-pointing batch whose directory exists, with a meta YAML
        named with ``meta_prefix`` (none if None); return the
        process_pointing calls."""
        cfg = {"output_dir": str(tmp_path / "out"), "seed": 1, "scas": [5],
               **(cfg or {})}
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg))
        pointings = tmp_path / "pointings.ecsv"
        Table(rows=[self.ROW]).write(pointings, format="ascii.ecsv")
        name = bdi._pointing_dir_name("pointings", self.ROW)
        (tmp_path / "out" / name).mkdir(parents=True)
        if meta_prefix is not None:
            (tmp_path / "out" / name / f"{meta_prefix}_{name}_meta.yaml"
             ).write_text("{}")
        calls = []
        monkeypatch.setattr(bdi, "setup_pipeline", lambda *a, **k: {
            "timings": {"setup_total": 0.0}})
        monkeypatch.setattr(bdi, "process_pointing",
                            lambda *a, **k: calls.append(k))
        bdi.run_batch(str(cfg_path), str(pointings), verbose=False)
        return calls

    def test_finished_pointing_skipped(self, bdi, tmp_path, monkeypatch):
        assert self._run(bdi, tmp_path, monkeypatch, "grism") == []

    def test_interrupted_pointing_resumed(self, bdi, tmp_path, monkeypatch):
        calls = self._run(bdi, tmp_path, monkeypatch)
        assert len(calls) == 1
        assert not calls[0].get("force")      # complete SCAs are kept

    def test_output_prefix(self, bdi, tmp_path, monkeypatch):
        """The meta YAML is looked for under the configured prefix."""
        assert self._run(bdi, tmp_path, monkeypatch, "custom",
                         {"output_prefix": "custom"}) == []

    def test_other_prefix_not_finished(self, bdi, tmp_path, monkeypatch):
        calls = self._run(bdi, tmp_path, monkeypatch, "grism",
                          {"output_prefix": "custom"})
        assert len(calls) == 1


class TestKeptScaRecords:
    """An SCA kept on resume still has its sources in the manifest and its
    counts in the meta YAML. Selection and SCA coordinates are stubbed:
    galaxy 0 is on the detector in order 1, galaxy 1 in orders 0 and 1,
    galaxy 2 nowhere."""

    def _pipeline(self):
        pipe = _pipeline()
        pipe["meta"] = pd.DataFrame({
            "ra": [0.0, 0.001, 0.002], "dec": [0.0, 0.001, 0.002],
            "type": ["SER"] * 3, "flux_scale": [1.0, 2.0, 3.0],
            "F158": [20.0, 21.0, 22.0],
        }, index=[10, 11, 12])
        pipe["n_catalog_rows"] = 3
        pipe["sca_data"] = {5: {"optical_payloads": {"1": None}}}
        return pipe

    def test_kept_sca_in_manifest_and_meta(self, bdi, no_render, tmp_path,
                                           monkeypatch):
        def select(payloads, xfpa, yfpa, orders, wl_min, wl_max):
            masks = {o: np.zeros(3, bool) for o in orders}
            masks["1"][[0, 1]] = True
            masks["0"][1] = True
            return masks, masks["0"] | masks["1"]

        monkeypatch.setattr(bdi, "select_sources_per_order", select)
        monkeypatch.setattr(bdi.omj, "fpa_to_sca",
                            lambda payload, x, y: (np.asarray(x) * 0 + 1.5,
                                                   np.asarray(y) * 0 + 2.5))
        out = tmp_path / "pointing"
        _existing_fits(out)
        bdi.process_pointing(self._pipeline(), 0.0, 0.0, 0.0, out,
                             verbose=False)

        prefix = f"grism_{out.name}"
        man = pd.read_parquet(out / f"{prefix}_sources.parquet")
        got = sorted(zip(man["catalog_index"], man["order"], man["sca"]))
        assert got == [(10, "1", 5), (11, "0", 5), (11, "1", 5)]
        assert set(man["xsca"]) == {1.5} and set(man["ysca"]) == {2.5}
        meta = yaml.safe_load((out / f"{prefix}_meta.yaml").read_text())
        counts = meta["source_counts"]["SCA5"]
        assert counts["1"] == {"stars": 0, "galaxies": 2}
        assert counts["0"] == {"stars": 0, "galaxies": 1}
        assert counts["2"] == {"stars": 0, "galaxies": 0}
        assert not list(out.glob("*.part"))
