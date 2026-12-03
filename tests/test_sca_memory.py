"""process_pointing keeps no per-SCA device buffers.

The per-SCA MODEL comes back as the host array the mosaic uses (or not at
all in batch mode), and each SCA's device buffers and PSF payloads are
released before the next SCA. The disperser, PSF and trace calls are
replaced by light fakes on a 16 x 16 detector.
"""

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest

from roman_disperser import elements

SCRIPTS = Path(__file__).parent.parent / "scripts"
SIZE, N_WL, N_SRC = 16, 8, 3


@pytest.fixture(scope="module")
def bdi():
    spec = importlib.util.spec_from_file_location(
        "build_dispersed_image_memory", SCRIPTS / "build_dispersed_image.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _pipeline(scas=(5,)):
    el = elements.get_element("grism")
    wl = np.linspace(0.9, 2.0, N_WL).astype(np.float32)
    meta = pd.DataFrame({
        "ra": np.full(N_SRC, 10.0), "dec": np.full(N_SRC, 0.1),
        "type": ["PSF"] * N_SRC, "F158": np.ones(N_SRC),
        "flux_scale": np.ones(N_SRC), "sed_index": np.zeros(N_SRC, int),
    })
    sca_data = {s: {"optical_payloads": {o: {} for o in el.orders},
                    "sensitivities": {o: None for o in el.orders}}
                for s in scas}
    return {
        "model": None, "element": el, "meta": meta, "store": None,
        "star_seds_all": np.ones((1, N_WL), np.float32), "wl_mask": None,
        "wavelengths_um": wl, "wavelengths_ang": wl * 1e4,
        "wavelengths_jax": jnp.asarray(wl), "dlam_angstroms": 2.0,
        "sca_list": list(scas), "sca_data": sca_data,
        "psf_cache_dir": "unused", "optical_model_file": "fake.yaml",
        "star_batch_size": 4, "galaxy_batch_size": 4, "galaxy_npix": 2,
        "galaxy_npix_os": 8, "oversample": 4, "n_catalog_rows": N_SRC,
        "source_cuts": [], "timings": {},
    }


def _fori(*args):
    return args[-1]               # batched fns return their accumulator


@pytest.fixture
def fake_render(bdi, monkeypatch):
    monkeypatch.setattr(bdi, "DETECTOR_SIZE", SIZE)
    # A minimal payload: only its grid geometry is read outside the
    # stubbed dispersers.
    monkeypatch.setattr(bdi.psf_model, "get_or_make_psf_payload",
                        lambda **kw: {"psf_grid": np.zeros((1, 1, 1, 4, 4)),
                                      "oversample": 4})
    for fac in ("make_batched_star_fori", "make_batched_galaxy_fori"):
        monkeypatch.setattr(bdi, fac, lambda *a, **k: _fori)
    monkeypatch.setattr(bdi.star_disperser, "make_star_disperser",
                        lambda *a, **k: None)
    monkeypatch.setattr(bdi.galaxy_disperser, "make_galaxy_disperser",
                        lambda *a, **k: None)
    monkeypatch.setattr(bdi.omj, "get_fpa_pos",
                        lambda ra, dec, *a: (jnp.zeros(len(ra)),
                                             jnp.zeros(len(ra))))
    monkeypatch.setattr(bdi.omj, "fpa_to_sca",
                        lambda p, x, y: (jnp.full(x.shape, 8.0),
                                         jnp.full(x.shape, 8.0)))
    monkeypatch.setattr(
        bdi, "select_sources_per_order",
        lambda p, x, y, orders, lo, hi: (
            {o: np.ones(N_SRC, bool) for o in orders}, np.ones(N_SRC, bool)))
    monkeypatch.setattr(bdi, "disperse_batched_stars",
                        lambda fn, spec, x, y, out, bs: out + len(x))
    monkeypatch.setattr(bdi, "write_png", lambda *a, **kw: None)
    monkeypatch.setattr(bdi, "write_mosaic_png", lambda *a, **kw: None)


def test_outputs_are_host_arrays(bdi, fake_render, tmp_path):
    out = bdi.process_pointing(_pipeline(), 10.0, 0.1, 0.0,
                               str(tmp_path / "a"), cone_radius=1.0,
                               verbose=False, pointing_key=jax.random.key(0))
    assert set(out) == {5} and isinstance(out[5], np.ndarray)
    assert out[5].shape == (SIZE, SIZE) and out[5].sum() > 0


def test_batch_mode_keeps_no_outputs(bdi, fake_render, tmp_path):
    assert bdi.process_pointing(
        _pipeline(), 10.0, 0.1, 0.0, str(tmp_path / "b"), cone_radius=1.0,
        verbose=False, pointing_key=jax.random.key(0),
        return_outputs=False) is None


def test_no_device_buffers_left_per_sca(bdi, fake_render, tmp_path):
    """Device arrays of detector size alive after a run do not grow with
    the number of SCAs (before: one MODEL per SCA was kept)."""
    def n_detector_arrays():
        return sum(a.shape == (SIZE, SIZE) for a in jax.live_arrays())

    before = n_detector_arrays()
    out = bdi.process_pointing(_pipeline((5, 6, 7)), 10.0, 0.1, 0.0,
                               str(tmp_path / "c"), cone_radius=1.0,
                               verbose=False, pointing_key=jax.random.key(0))
    assert n_detector_arrays() - before == 0
    assert set(out) == {5, 6, 7}
    assert all(isinstance(v, np.ndarray) for v in out.values())
