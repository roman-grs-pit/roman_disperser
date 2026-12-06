"""Shared pipeline utilities for Roman grism simulation scripts.

Originally extracted from the star-only pipeline so that it and the unified
simulation script could share the same I/O, batching, and source-selection
helpers. The star-only script was removed in the sky->FPA precision work; this
module is now used solely by ``scripts/build_dispersed_image.py``
(and its deprecated ``build_grism_image.py`` alias).

Not added to ``__init__.py`` — scripts import directly::

    from roman_disperser.pipeline import write_fits, load_sensitivities, ...
"""

import os
import re
import subprocess
import warnings
from functools import lru_cache, partial
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from pathlib import Path

import yaml
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from matplotlib.colors import AsinhNorm
from PIL import Image

from roman_disperser import catalog
from roman_disperser import elements
from roman_disperser import paths
from roman_disperser import sersic
from roman_disperser.optical_model import RomanOpticalModel
import roman_disperser.optical_model_jax as omj
from roman_disperser import galaxy_disperser
from roman_disperser import jit_payload
from roman_disperser import star_disperser

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# The former module-level grism constants ORDERS / LAM_MIN / LAM_MAX were
# removed when prism support landed: orders and band are per-element now and
# live on a DispersingElement (see roman_disperser.elements). Anything that
# still imports them fails loudly here rather than silently simulating the
# wrong element.
DETECTOR_SIZE = 4088
SENSITIVITY_MAP_FILE = "sensitivity_map.yaml"


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
# Every product must be identifiable by inspection (FITS header / meta YAML),
# not by which directory it sits in: shipped packages get copied around, and
# the placement fixes of v0.11-v0.13 mean visually similar products can differ
# by pixels. CODEVER identifies the release; GITSHA the exact commit (plus
# dirty state, since a SHA over uncommitted changes identifies nothing).

@lru_cache(maxsize=1)
def get_code_version():
    """Return the installed ``roman_disperser`` package version.

    Note: under an editable install this is the version recorded at the last
    ``pixi install``, not necessarily the live ``pyproject.toml`` — the
    release process reinstalls at every version bump, which keeps them equal.
    """
    try:
        return _pkg_version("roman_disperser")
    except PackageNotFoundError:
        return "unknown"


@lru_cache(maxsize=1)
def get_git_sha():
    """Return the pipeline code's git commit SHA for provenance.

    The full 40-char SHA of HEAD in the checkout containing this module,
    with ``-dirty`` appended when the working tree has uncommitted changes.
    Returns ``"unknown"`` outside a git checkout (e.g. a non-editable
    install). Cached, so git runs once per process (~0.1 s on NFS).
    """
    try:
        cwd = Path(__file__).resolve().parent
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, cwd=cwd,
        )
        if head.returncode != 0:
            return "unknown"
        sha = head.stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True, text=True, timeout=30, cwd=cwd,
        )
        if status.returncode == 0 and status.stdout.strip():
            sha += "-dirty"
        return sha
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# RNG keys
# ---------------------------------------------------------------------------

def make_sca_keys(pointing_key, sca_list):
    """Derive per-SCA RNG keys by folding the SCA number into the pointing key.

    Each SCA's key depends only on ``(pointing_key, sca_number)`` — never on
    which other SCAs are in the run or their order — so a subset run draws
    from the same key as the full run for the SCAs they share. This removes
    the RNG obstacle to using a 1-SCA run as a regression gate for a full
    18-SCA production run.

    Caveat (measured 2026-07-31, a10g): identical keys do *not* imply
    bit-identical ISIM on GPU. Scatter-add accumulation is
    non-deterministic run-to-run at the float32-epsilon level (~1e-7
    relative in MODEL), which flips a handful of Poisson draws (~88 of 2.9M
    nonzero pixels in a 1-SCA test). ``--xla_gpu_deterministic_ops=true``
    restores determinism but was measured >100x slower — impractical here.
    Gates on GPU products should therefore compare MODEL with
    ``np.allclose`` / relative-sum tolerances (the existing acceptance
    gates' ~1e-9 ``rel_sum_diff`` is exactly this noise floor), not
    bitwise; exact ISIM bit-identity requires a deterministic backend.

    History: before v0.13.0 keys came from ``jax.random.split`` indexed by
    *position* in ``sca_list``, so ``scas: [5]`` gave SCA 5 the key an
    18-SCA run gave SCA 1 (issue #20). ISIM realisations from earlier
    versions therefore differ from v0.13.0+ by construction; the noiseless
    MODEL extension is unaffected.

    Parameters
    ----------
    pointing_key : jax.random.key
        Per-pointing key (see ``make_pointing_key`` in
        ``scripts/build_dispersed_image.py``).
    sca_list : iterable of int
        SCA numbers (1-18).

    Returns
    -------
    dict mapping sca number (int) -> jax.random.key
    """
    return {
        int(sca): jax.random.fold_in(pointing_key, int(sca))
        for sca in sca_list
    }


def draw_isim(model, exptime, key, sca=None):
    """Draw the source-only ISIM counts image from a MODEL count-rate image.

    ``jax.random.poisson`` does not raise for a negative or NaN rate (NumPy
    does) but returns -1, which its documentation leaves unspecified. FFT
    round-off leaves small negative values in MODEL along galaxy swaths, so
    the rate is set to 0 where MODEL is negative or not finite, for the draw
    only; MODEL itself is not changed.

    Parameters
    ----------
    model : jax.Array
        Noiseless count-rate image (counts/s).
    exptime : float
        Exposure time in seconds.
    key : jax.random.key or None
        Key for this SCA's draw. None gives the noiseless ``model * exptime``
        (unchanged, so both counts below are 0) and a ``RuntimeWarning``.
    sca : int, optional
        SCA number, only used in warning messages.

    Returns
    -------
    isim : jax.Array
        Counts, float32.
    key_data : ndarray [2] of uint32
        The key's data for the FITS header, zeros without a key.
    n_negative : int
        Finite MODEL pixels below 0 (round-off), set to 0 for the draw.
    n_nonfinite : int
        NaN or infinite MODEL pixels, set to 0 for the draw. Anything
        non-zero here is a bug upstream, so it also gives a ``RuntimeWarning``.
    """
    label = f"SCA {sca}: " if sca is not None else ""
    if key is None:
        warnings.warn(
            f"{label}no pointing_key, so ISIM is the noiseless "
            f"MODEL*exptime, not a Poisson draw (RNDSEED0/1 = 0).",
            RuntimeWarning, stacklevel=2,
        )
        return model * exptime, np.zeros(2, dtype=np.uint32), 0, 0
    finite = jnp.isfinite(model)
    n_negative, n_nonfinite = (int(n) for n in np.asarray(jnp.stack([
        jnp.sum(finite & (model < 0)), jnp.sum(~finite)])))
    if n_nonfinite:
        warnings.warn(
            f"{label}{n_nonfinite} MODEL pixels are NaN or infinite; their "
            f"rate is set to 0 for the Poisson draw.",
            RuntimeWarning, stacklevel=2,
        )
    rate = jnp.where(finite, jnp.maximum(model, 0.0), 0.0)
    isim = jax.random.poisson(key, rate * exptime).astype(jnp.float32)
    return (isim, np.array(jax.random.key_data(key)),
            n_negative, n_nonfinite)


# ---------------------------------------------------------------------------
# Path resolution
# ---------------------------------------------------------------------------

def resolve_paths(catalog_dir=None, sensitivity_dir=None,
                  optical_model_path=None, psf_cache_dir=None,
                  element=None, optical_model_version=None):
    """Resolve default reference-data paths for a dispersing element.

    Each ``None`` argument falls back to its default location under the
    vendored data directory (see :mod:`roman_disperser.paths` for how that
    directory is resolved — ``$ROMAN_DISPERSER_DATA``, then
    ``$PIXI_PROJECT_ROOT/data``, then ``./data``). The element picks the
    optical-model YAML and sensitivity subdirectory; the catalog and PSF
    cache are shared (PSF cache filenames carry the STPSF filter name, so
    both elements coexist in one directory).

    Parameters
    ----------
    catalog_dir : str or Path, optional
        Default: ``<data>/catalogs``.
    sensitivity_dir : str or Path, optional
        Default: ``<data>/<element.sensitivities_subdir>``.
    optical_model_path : str or Path, optional
        Explicit YAML path; wins over everything. Default: resolved by
        :func:`roman_disperser.paths.optical_model_path` (explicit version,
        else the delivery recorded in the data dir's ``data-versions.lock``,
        else a loud failure — never inferred from directory contents).
    psf_cache_dir : str or Path, optional
        Default: ``<data>/psf_cache``.
    element : str or DispersingElement, optional
        Default: grism.
    optical_model_version : str, optional
        Delivery version (e.g. ``"v0.8"``) to select when several deliveries
        are hydrated side by side. Ignored if ``optical_model_path`` is given.
    """
    element = elements.get_element(element)
    optical_model_path = paths.optical_model_path(
        optical_model_path, element=element, version=optical_model_version)
    return (paths.catalog_dir(catalog_dir),
            paths.sensitivity_dir(sensitivity_dir, element=element),
            Path(optical_model_path),
            paths.psf_cache_dir(psf_cache_dir))


# ---------------------------------------------------------------------------
# Source selection
# ---------------------------------------------------------------------------

def cone_search(ra, dec, pointing_ra, pointing_dec, radius_deg):
    """Return boolean mask for sources within radius of pointing center.

    Uses the Haversine formula for accurate spherical distances.
    """
    d2r = np.pi / 180.0
    ra1, dec1 = pointing_ra * d2r, pointing_dec * d2r
    ra2, dec2 = ra * d2r, dec * d2r
    dra = ra2 - ra1
    ddec = dec2 - dec1
    a = np.sin(ddec / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin(dra / 2) ** 2
    dist = 2 * np.arcsin(np.sqrt(a)) / d2r
    return dist <= radius_deg


def select_sources_per_order(optical_payloads, xfpa, yfpa, orders,
                             wl_min, wl_max):
    """For each order, determine which sources have traces on the detector.

    Parameters
    ----------
    optical_payloads : dict mapping order str -> payload
    xfpa, yfpa : jnp.ndarray [N]
    orders : iterable of str
        The active element's orders (``element.orders``).
    wl_min, wl_max : float
        Wavelength range (microns) for the trace bbox cull — the active
        element's band (``element.lam_min`` / ``element.lam_max``). Required
        (no default): a default band silently under-culls whenever the active
        element differs from it, which is exactly the single-element
        assumption this signature exists to prevent.

    Returns
    -------
    masks : dict mapping order str -> bool ndarray [N]
    any_mask : bool ndarray [N] - True if source is on detector for any order
    """
    n = len(xfpa)
    masks = {}
    any_mask = np.zeros(n, dtype=bool)
    if n == 0:
        for order in orders:
            masks[order] = any_mask.copy()
        return masks, any_mask
    for order in orders:
        mask = catalog.select_sources(
            optical_payloads[order], xfpa, yfpa,
            wl_min=wl_min, wl_max=wl_max,
        )
        masks[order] = np.asarray(mask)
        any_mask |= masks[order]
    return masks, any_mask


# ---------------------------------------------------------------------------
# Sensitivity curves
# ---------------------------------------------------------------------------

def load_sensitivities(sensitivity_dir, sca, wavelengths, orders):
    """Load and interpolate sensitivity curves for each order.

    Reads the sensitivity_map.yaml in the sensitivity directory to find
    the correct file for each SCA and order.

    Parameters
    ----------
    sensitivity_dir : str or Path
        Directory containing sensitivity FITS files and sensitivity_map.yaml
        (per-element: ``resolve_paths(element=...)`` picks the right one).
    sca : int
        SCA number (1-18).
    wavelengths : ndarray [N_wl] in microns.
    orders : iterable of str
        The active element's orders (``element.orders``).

    Returns
    -------
    sensitivities : dict mapping order str -> jnp.ndarray [N_wl]
    """
    sensitivity_dir = Path(sensitivity_dir)
    with open(sensitivity_dir / SENSITIVITY_MAP_FILE) as f:
        sens_map = yaml.safe_load(f)

    sca_key = f"SCA{sca}"
    if sca_key not in sens_map:
        raise ValueError(
            f"{sca_key} not found in {SENSITIVITY_MAP_FILE}. "
            f"Available: {sorted(sens_map.keys())}"
        )

    sensitivities = {}
    for order in orders:
        fname = sens_map[sca_key][order]
        with fits.open(sensitivity_dir / fname) as hdul:
            wl_sens = hdul[1].data["WAVELENGTH"] / 1e4  # Angstrom -> micron
            sens_vals = hdul[1].data["SENSITIVITY"]
            if not (np.all(np.isfinite(wl_sens)) and np.all(np.isfinite(sens_vals))):
                raise ValueError(f"{fname}: non-finite WAVELENGTH/SENSITIVITY")
            if np.any(np.diff(wl_sens) <= 0):
                raise ValueError(f"{fname}: WAVELENGTH not strictly increasing")
            wl_req = np.asarray(wavelengths)
            if wl_req.min() < wl_sens[0] or wl_req.max() > wl_sens[-1]:
                raise ValueError(
                    f"{fname}: table covers {wl_sens[0]:.4f}-{wl_sens[-1]:.4f} um, "
                    f"requested grid {wl_req.min():.4f}-{wl_req.max():.4f} um"
                )
            sens_interp = np.interp(wavelengths, wl_sens, sens_vals,
                                    left=0.0, right=0.0)
            sensitivities[order] = jnp.array(sens_interp.astype(np.float32))
    return sensitivities


# ---------------------------------------------------------------------------
# Per-order brightness cut (F158)
# ---------------------------------------------------------------------------

def order_mag_limits_by_order(limits, orders):
    """Normalise ``order_mag_limits`` to ``{order: float}`` (limited orders only).

    ``limits`` is None (no cut) or a mapping ``{order: AB mag or None}``;
    order keys may be str or int, orders missing from the mapping or set to
    None are not cut. A source is dispersed in a limited order only if its
    F158 AB magnitude is at most the limit (see :func:`apply_order_mag_limits`).
    Meant for the faint orders (grism 0 and 2 carry ~0.4 % and ~0.2 % of the
    order-1 flux), where the faintest sources add light far below the noise.
    """
    if limits is None:
        return {}
    if not isinstance(limits, dict):
        raise TypeError("order_mag_limits must be a mapping {order: mag}, "
                        f"got {type(limits).__name__}")
    by_order = {str(k): v for k, v in limits.items()}
    unknown = sorted(set(by_order) - {str(o) for o in orders})
    if unknown:
        raise ValueError(f"order_mag_limits has orders {unknown} "
                         f"not in {list(orders)}")
    out = {}
    for order in orders:
        value = by_order.get(str(order))
        if value is None:
            continue
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f"order_mag_limits[{order!r}] must be finite, "
                             f"got {value}")
        out[order] = value
    return out


def parse_order_mag_limits(text):
    """Parse ``--order-mag-limits``: per order ``"0:24,2:24"`` (AB mag)."""
    if text is None:
        return None
    out = {}
    for item in text.split(","):
        order, sep, value = item.partition(":")
        if not sep or not order.strip():
            raise ValueError(f"--order-mag-limits wants ORDER:MAG items "
                             f"(e.g. 0:24,2:24), got {item!r}")
        out[order.strip()] = float(value)
    return out


def flux_to_ab_mag(flux_maggies):
    """AB magnitude of a flux in maggies; non-positive or NaN flux gives +inf."""
    f = np.asarray(flux_maggies, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = -2.5 * np.log10(f)
    return np.where(f > 0, mag, np.inf)


def apply_order_mag_limits(order_masks, mag, limits):
    """AND ``mag <= limit`` into the masks of the limited orders.

    Parameters
    ----------
    order_masks : dict mapping order str -> bool ndarray [N]
        From :func:`select_sources_per_order`.
    mag : ndarray [N]
        Per-source AB magnitude (``flux_to_ab_mag(F158)``). NaN or +inf
        (non-positive flux) fails every limit.
    limits : dict mapping order str -> float
        From :func:`order_mag_limits_by_order`; orders not in it are kept.

    Returns
    -------
    masks : dict mapping order str -> bool ndarray [N] (new arrays)
    skipped : dict mapping order str -> bool ndarray [N]
        Sources on the detector in that order but removed by the limit.
    """
    mag = np.asarray(mag)
    masks, skipped = {}, {}
    for order, mask in order_masks.items():
        mask = np.asarray(mask, dtype=bool)
        if order in limits:
            keep = mag <= limits[order]          # False for NaN
            masks[order] = mask & keep
            skipped[order] = mask & ~keep
        else:
            masks[order] = mask.copy()
            skipped[order] = np.zeros_like(mask)
    return masks, skipped


# ---------------------------------------------------------------------------
# SED rebinning (before the deposit)
# ---------------------------------------------------------------------------

def rebin_counts(counts, wavelengths, factor):
    """Flux-conserving rebinning of per-sample counts by an integer factor.

    Sums each run of ``factor`` consecutive samples (the last bin may hold
    fewer) and places the bin at the mean wavelength of its members, i.e.
    the bin centre on a uniform grid. Applied to *counts*
    (``spectrum * sens * dlam``), so each bin carries exactly the counts of
    its fine samples, including the variation of the sensitivity across the
    bin; rebinning the SED first and multiplying by the sensitivity at the
    bin centre would bias every bin by the covariance of SED and
    sensitivity within it (e.g. a narrow line on a sloped throughput).
    Linear in ``counts``, so superposition of sources and spectra is kept.

    Moving each sample by at most ``(factor - 1) * dlam / 2`` to its bin
    centre is accurate as long as the bin stays well below a native pixel
    along dispersion (4 A = 0.38 px for the grism at ~10.5 A/px); with the
    interpolating deposit the PSF is then sampled finely enough that no
    ripple appears. See ``deposit`` in ``make_star_disperser``.

    Parameters
    ----------
    counts : jnp.ndarray [..., N_wl]
    wavelengths : jnp.ndarray [N_wl]
    factor : int
        Samples per bin (1 returns the inputs unchanged).

    Returns
    -------
    counts_binned : jnp.ndarray [..., ceil(N_wl / factor)]
    wavelengths_binned : jnp.ndarray [ceil(N_wl / factor)]
    """
    factor = int(factor)
    if factor < 1:
        raise ValueError(f"rebin factor must be >= 1, got {factor}")
    if factor == 1:
        return counts, wavelengths
    n_wl = wavelengths.shape[-1]
    n_bins = -(-n_wl // factor)
    pad = n_bins * factor - n_wl
    lead = counts.shape[:-1]
    pad_c = [(0, 0)] * len(lead) + [(0, pad)]
    counts_binned = jnp.pad(counts, pad_c).reshape(
        lead + (n_bins, factor)).sum(axis=-1)
    members = jnp.pad(jnp.ones(n_wl, wavelengths.dtype), (0, pad)
                      ).reshape(n_bins, factor).sum(axis=-1)
    wavelengths_binned = jnp.pad(wavelengths, (0, pad)).reshape(
        n_bins, factor).sum(axis=-1) / members
    return counts_binned, wavelengths_binned


def sed_rebin_factor(dlam_angstroms, rebin_dlam_angstroms):
    """Integer rebin factor taking a ``dlam`` grid to ``rebin_dlam``.

    ``rebin_dlam_angstroms=None`` (or equal to ``dlam``) gives 1. Raises
    ValueError unless ``rebin_dlam`` is an integer multiple of ``dlam``.
    """
    if rebin_dlam_angstroms is None:
        return 1
    ratio = float(rebin_dlam_angstroms) / float(dlam_angstroms)
    factor = int(round(ratio))
    if factor < 1 or abs(ratio - factor) > 1e-6 * max(ratio, 1.0):
        raise ValueError(
            f"rebin_dlam {rebin_dlam_angstroms} A must be a positive integer "
            f"multiple of the catalog spacing {dlam_angstroms} A")
    return factor


def sed_rebin_factors(dlam_angstroms, rebin_dlam_angstroms, orders):
    """Per-order rebin factors, ``{order: int}``, for :func:`rebin_counts`.

    ``rebin_dlam_angstroms`` is None (no rebinning), one spacing in A for
    every order, or a mapping ``{order: spacing or None}``; orders missing
    from the mapping are not rebinned. Order keys may be str or int. The
    dispersion differs a lot between orders (grism: ~270, ~10.5 and
    ~5.4 A/px in orders 0, 1, 2), so a bin that is well below a pixel in
    order 1 can be most of a pixel in order 2.
    """
    if not isinstance(rebin_dlam_angstroms, dict):
        return {order: sed_rebin_factor(dlam_angstroms, rebin_dlam_angstroms)
                for order in orders}
    by_order = {str(k): v for k, v in rebin_dlam_angstroms.items()}
    unknown = sorted(set(by_order) - {str(o) for o in orders})
    if unknown:
        raise ValueError(f"rebin_dlam has orders {unknown} not in {list(orders)}")
    return {order: sed_rebin_factor(dlam_angstroms, by_order.get(str(order)))
            for order in orders}


def parse_rebin_dlam(text):
    """Parse ``--rebin-dlam``: ``"4"``, per order ``"0:40,1:4,2:2"``, or
    ``"none"`` (no rebinning; returned as the string ``"none"``). A per-order
    value of ``none`` leaves that order unrebinned (``None``)."""
    if text is None:
        return None
    if text.strip().lower() == "none":
        return "none"
    if ":" not in text:
        return float(text)
    out = {}
    for item in text.split(","):
        order, _, value = item.partition(":")
        value = value.strip()
        out[order.strip()] = None if value.lower() == "none" else float(value)
    return out


# ---------------------------------------------------------------------------
# Star batching
# ---------------------------------------------------------------------------

def make_batched_star_fori(disperser_fn, sens, wavelengths_jax, dlam_angstroms,
                           sed_rebin=1):
    """Build a JIT-compiled loop that processes a fixed-size batch of stars.

    The compiled function takes padded arrays of shape [batch_size, ...]
    and a dynamic n_sources argument controlling how many are actually
    processed. JAX traces the array shapes at the first call and reuses
    the compiled code for all subsequent calls with the same shapes.

    Parameters
    ----------
    disperser_fn : callable from make_star_disperser
    sens : jnp.ndarray [N_wl]
    wavelengths_jax : jnp.ndarray [N_wl]
    dlam_angstroms : float
    sed_rebin : int, optional
        Rebin the counts by this integer factor before the deposit
        (:func:`rebin_counts`; default 1 = no rebinning). Inputs stay on
        the ``wavelengths_jax`` grid.

    Returns
    -------
    run : callable(n_sources, spectra, xsca, ysca, output) -> output
        spectra: [batch_size, N_wl], xsca/ysca: [batch_size]. ``output``
        is donated (see :func:`run_star_batch`): rebind the result.

    Raises
    ------
    TypeError
        If ``disperser_fn`` lacks ``.payload_args``, i.e. was not built by
        ``star_disperser.make_star_disperser``.

    Notes
    -----
    ``run`` calls :func:`run_star_batch`, which takes the payload arrays,
    ``sens``, the wavelengths and ``dlam`` as jit arguments, so one compile
    serves every SCA. Until v0.16.0 any other callable silently fell back to
    capturing everything in a closure (one compile per SCA, ~30-70 s each on
    an A10G); that path was removed so a non-factory disperser fails loudly
    instead of running slowly. To loop a custom disperser, write the
    ``jax.jit(fori_loop)`` yourself (``benchmarks/bench_deposit.py`` does).
    """
    arrays, static, chunk_size, deposit = _payload_args(
        disperser_fn, "make_star_disperser")
    dlam = jnp.float32(dlam_angstroms)

    def run(n_sources, spectra, xsca, ysca, output):
        return run_star_batch(
            arrays, sens, wavelengths_jax, dlam,
            n_sources, spectra, xsca, ysca, output,
            static=static, chunk_size=chunk_size, deposit=deposit,
            sed_rebin=int(sed_rebin),
        )
    return run


def _payload_args(disperser_fn, factory):
    """Return ``disperser_fn.payload_args``; TypeError if it has none."""
    payload_args = getattr(disperser_fn, "payload_args", None)
    if payload_args is None:
        raise TypeError(
            f"disperser_fn has no .payload_args; build it with {factory}() "
            "(a custom callable would be closure-captured, one compile per SCA)"
        )
    return payload_args


def _source_loop(geometry_fn, body_fn, n_sources, batch_size, output):
    """Disperse rows ``i < n_sources`` of a padded batch of static length
    ``batch_size``: ``output = body_fn(i, geometry_fn(i), output)``.

    A ``lax.scan`` over the static batch length, so the loop has a reverse
    mode (``jax.grad`` / ``jax.vjp``); a ``fori_loop`` with the traced
    ``n_sources`` as trip count lowers to a ``while_loop``, which has none.
    Padded rows take the identity branch of a ``lax.cond`` and cost only
    their ``geometry_fn`` (the trace positions, a small fraction of a
    source). The step is ``jax.checkpoint``-ed, so the transpose recomputes
    each source's intermediates (PSF/galaxy stacks, deposit indices) instead
    of storing them for the whole batch.

    ``geometry_fn`` (the trace positions and, for galaxies, Jacobians) runs
    outside the ``lax.cond``: inside a conditional branch XLA:CPU compiles
    the trace polynomials differently at the float32 rounding level, which
    the deposit turns into pixel differences (~1e-3 of the peak with
    interp; flipped phases with floor). Split this way the images are
    bit-identical to the earlier ``fori_loop`` (checked for stars and
    galaxies, floor and interp, on the production PSF).
    """
    def step(output, i):
        geometry = geometry_fn(i)
        output = jax.lax.cond(
            i < n_sources,
            lambda output: body_fn(i, geometry, output),
            lambda output: output, output)
        return output, None

    output, _ = jax.lax.scan(jax.checkpoint(step), output,
                             jnp.arange(batch_size))
    return output


@partial(jax.jit, static_argnames=("static", "chunk_size", "deposit",
                                   "sed_rebin"),
         donate_argnames=("output",))
def run_star_batch(arrays, sens, wavelengths, dlam_angstroms,
                   n_sources, spectra, xsca, ysca, output, *,
                   static, chunk_size=None, deposit="interp", sed_rebin=1):
    """Disperse the first ``n_sources`` stars of a padded batch (jitted).

    Every per-SCA input is an argument, so the compiled program depends only
    on shapes and ``static`` and is reused across SCAs and pointings.

    Parameters
    ----------
    arrays, static
        ``jit_payload.split_payloads(psf_payload, optical_payload)``.
    sens : jnp.ndarray [N_wl]
        Sensitivity curve on ``wavelengths``.
    wavelengths : jnp.ndarray [N_wl]
        Microns.
    dlam_angstroms : scalar
        Wavelength step in Å (counts = spectrum * sens * dlam).
    n_sources : int
        Number of valid rows (traced; does not trigger recompiles). Rows
        ``>= n_sources`` are skipped (see :func:`_source_loop`), so the
        call is reverse-differentiable w.r.t. ``spectra``, ``xsca``,
        ``ysca`` (and ``images`` for galaxies); position gradients need
        ``deposit="interp"``.
    spectra : [batch_size, N_wl]; xsca, ysca : [batch_size]
    output : [H, W] detector accumulator
        Donated (``donate_argnames``): XLA updates it in place, and the
        array passed in is deleted by the call. Use the returned array;
        reusing the old one raises ``RuntimeError: Array has been
        deleted``. Pass a fresh accumulator to start a new image.
    static : hashable, chunk_size : int, deposit : str, sed_rebin : int
        Compile-time constants (``deposit``: see
        ``star_disperser.deposit_binned``; ``sed_rebin``: see
        :func:`rebin_counts`).
    """
    psf_payload, optical_payload = jit_payload.merge_payloads(arrays, static)
    _, wl_deposit = rebin_counts(sens, wavelengths, sed_rebin)

    def geometry_fn(i):
        return star_disperser._compute_dispersed_positions(
            optical_payload, xsca[i], ysca[i], wl_deposit)

    def body_fn(i, dispersed, output):
        counts = spectra[i] * sens * dlam_angstroms
        counts, _ = rebin_counts(counts, wavelengths, sed_rebin)
        return star_disperser.disperse_star_psf(
            psf_payload, optical_payload, xsca[i], ysca[i],
            wl_deposit, counts, output, chunk_size=chunk_size,
            deposit=deposit, dispersed=dispersed,
        )
    return _source_loop(geometry_fn, body_fn, n_sources, xsca.shape[0],
                        output)


def disperse_batched_stars(fori_fn, spectra, xsca, ysca, output, batch_size):
    """Disperse sources in fixed-size batches, reusing compiled code.

    Parameters
    ----------
    fori_fn : compiled fori_loop from make_batched_star_fori
    spectra : ndarray [N, N_wl]
    xsca, ysca : ndarray [N]
    output : jnp.ndarray [4088, 4088]
        Donated to ``fori_fn`` (see :func:`run_star_batch`): the array passed
        in is deleted; use the returned one.
    batch_size : int

    Returns
    -------
    output : jnp.ndarray [4088, 4088]
    """
    n_sources = len(xsca)
    n_wl = spectra.shape[1]
    n_batches = (n_sources + batch_size - 1) // batch_size

    for b in range(n_batches):
        start = b * batch_size
        end = min(start + batch_size, n_sources)
        n_actual = end - start

        # Pad to batch_size with zeros
        spec_batch = np.zeros((batch_size, n_wl), dtype=np.float32)
        x_batch = np.zeros(batch_size, dtype=np.float32)
        y_batch = np.zeros(batch_size, dtype=np.float32)
        spec_batch[:n_actual] = spectra[start:end]
        x_batch[:n_actual] = xsca[start:end]
        y_batch[:n_actual] = ysca[start:end]

        output = fori_fn(
            n_actual,
            jnp.array(spec_batch),
            jnp.array(x_batch),
            jnp.array(y_batch),
            output,
        )

    output.block_until_ready()
    return output


# ---------------------------------------------------------------------------
# Galaxy batching
# ---------------------------------------------------------------------------

def make_batched_galaxy_fori(disperser_fn, sens, wavelengths_jax,
                             dlam_angstroms, sed_rebin=1):
    """Build a JIT-compiled batch loop for galaxy dispersion.

    Like the star version but the loop body also indexes into a galaxy
    images array.

    Parameters
    ----------
    disperser_fn : callable from make_galaxy_disperser
        Signature: (image, x0, y0, spectrum, wavelengths, output) -> output
    sens : jnp.ndarray [N_wl]
    wavelengths_jax : jnp.ndarray [N_wl]
    dlam_angstroms : float
    sed_rebin : int, optional
        As in :func:`make_batched_star_fori`.

    Returns
    -------
    run : callable(n_sources, spectra, xsca, ysca, images, output) -> output
        spectra: [batch_size, N_wl], xsca/ysca: [batch_size],
        images: [batch_size, npix, npix]. ``output`` is donated (see
        :func:`run_star_batch`): rebind the result.

    Raises
    ------
    TypeError
        If ``disperser_fn`` lacks ``.payload_args``, i.e. was not built by
        ``galaxy_disperser.make_galaxy_disperser``.

    Notes
    -----
    Like :func:`make_batched_star_fori`: routes to :func:`run_galaxy_batch`
    (payloads as arguments, one compile for all SCAs). The closure fallback
    for other callables was removed in v0.16.0.
    """
    arrays, static, chunk_size, deposit = _payload_args(
        disperser_fn, "make_galaxy_disperser")
    dlam = jnp.float32(dlam_angstroms)

    def run(n_sources, spectra, xsca, ysca, images, output):
        return run_galaxy_batch(
            arrays, sens, wavelengths_jax, dlam,
            n_sources, spectra, xsca, ysca, images, output,
            static=static, chunk_size=chunk_size, deposit=deposit,
            sed_rebin=int(sed_rebin),
        )
    return run


@partial(jax.jit, static_argnames=("static", "chunk_size", "deposit",
                                   "sed_rebin"),
         donate_argnames=("output",))
def run_galaxy_batch(arrays, sens, wavelengths, dlam_angstroms,
                     n_sources, spectra, xsca, ysca, images, output, *,
                     static, chunk_size=None, deposit="interp", sed_rebin=1):
    """Disperse the first ``n_sources`` galaxies of a padded batch (jitted).

    Same contract as :func:`run_star_batch`, plus ``images``
    [batch_size, npix, npix] at the PSF oversampling. ``output`` is
    donated here too: the array passed in is deleted, use the returned one.
    """
    psf_payload, optical_payload = jit_payload.merge_payloads(arrays, static)
    _, wl_deposit = rebin_counts(sens, wavelengths, sed_rebin)

    def geometry_fn(i):
        return (galaxy_disperser.galaxy_trace_geometry(
                    optical_payload, xsca[i], ysca[i],
                    psf_payload['wavelengths']),
                star_disperser._compute_dispersed_positions(
                    optical_payload, xsca[i], ysca[i], wl_deposit))

    def body_fn(i, geom, output):
        counts = spectra[i] * sens * dlam_angstroms
        counts, _ = rebin_counts(counts, wavelengths, sed_rebin)
        return galaxy_disperser.disperse_galaxy(
            optical_payload, psf_payload, images[i], xsca[i], ysca[i],
            counts, wl_deposit, output, chunk_size, deposit,
            geometry=geom[0], dispersed=geom[1],
        )
    return _source_loop(geometry_fn, body_fn, n_sources, xsca.shape[0],
                        output)


def disperse_batched_galaxies(fori_fn, spectra, xsca, ysca, images, output,
                              batch_size):
    """Disperse galaxies in fixed-size batches, reusing compiled code.

    The generic primitive: it takes any precomputed per-galaxy images, so it
    serves non-Sersic morphologies, tutorials and benchmarks. All ``N``
    images must already sit on the device ([N, npix, npix] float32, ~2.1 GB
    for 36.5k galaxies at npix = 120), which is what OOMed the A10G on dense
    XMM-LSS SCAs. Production (``build_dispersed_image.py``) therefore uses
    :func:`disperse_batched_sersic_galaxies`, which generates the Sersic
    images one batch at a time.

    Parameters
    ----------
    fori_fn : compiled fori_loop from make_batched_galaxy_fori
    spectra : ndarray [N, N_wl]
    xsca, ysca : ndarray [N]
    images : jnp.ndarray [N, npix, npix]
        Galaxy images (already on GPU).
    output : jnp.ndarray [4088, 4088]
        Donated to ``fori_fn`` (see :func:`run_star_batch`): the array passed
        in is deleted; use the returned one.
    batch_size : int

    Returns
    -------
    output : jnp.ndarray [4088, 4088]
    """
    n_sources = len(xsca)
    n_wl = spectra.shape[1]
    npix = images.shape[1]
    n_batches = (n_sources + batch_size - 1) // batch_size

    for b in range(n_batches):
        start = b * batch_size
        end = min(start + batch_size, n_sources)
        n_actual = end - start

        # Pad spectra and positions (CPU -> GPU)
        spec_batch = np.zeros((batch_size, n_wl), dtype=np.float32)
        x_batch = np.zeros(batch_size, dtype=np.float32)
        y_batch = np.zeros(batch_size, dtype=np.float32)
        spec_batch[:n_actual] = spectra[start:end]
        x_batch[:n_actual] = xsca[start:end]
        y_batch[:n_actual] = ysca[start:end]

        # Pad images (already on GPU, slice + pad)
        img_batch = jnp.zeros((batch_size, npix, npix), dtype=jnp.float32)
        img_batch = img_batch.at[:n_actual].set(images[start:end])

        output = fori_fn(
            n_actual,
            jnp.array(spec_batch),
            jnp.array(x_batch),
            jnp.array(y_batch),
            img_batch,
            output,
        )

    output.block_until_ready()
    return output


# Padding values for unused rows of a partial Sersic batch: a benign round
# profile, so the padded images are finite. They are never deposited, because
# the batch loop skips rows >= n_actual.
_SERSIC_PAD = (1.0, 1.0, 1.0, 0.0)  # r_eff_pix, n, ba, theta

# Jitted Sersic generator for one batch. Fusing the kernel means one GPU launch
# per batch instead of ~10 op-by-op launches, and no full-size intermediates.
# It changes images at the float32-rounding level relative to the un-jitted
# vmap (<= ~5e-5 relative per pixel on CPU; each image still sums to 1), so
# adopting it was a results change, made together with the golden-v3 re-bless.
# One compile per (batch_size, npix).
_make_sersic_images_jit = jax.jit(sersic.make_sersic_images, static_argnames="npix")


def disperse_batched_sersic_galaxies(fori_fn, spectra, xsca, ysca,
                                     sersic_params, npix, output, batch_size):
    """Disperse galaxies in batches, generating each batch's Sersic images.

    Same result as building all images with ``sersic.make_sersic_images``
    and calling :func:`disperse_batched_galaxies`, but GPU memory scales
    with ``batch_size`` instead of the number of galaxies.

    Why: ``make_sersic_images`` is an un-jitted ``vmap``, so it runs op by
    op and materializes every intermediate (rotated coordinates, radius,
    profile, sum, quotient) at the full ``[N, npix, npix]`` size -- ~2.1 GB
    each for N = 36.5k galaxies at npix = 120 (float32), ~5 alive at once.
    On an A10G (16.55 GiB JAX limit) that OOMed the densest XMM-LSS SCAs
    (34-37k galaxies) at the final divide (``jit_true_divide``).

    Each batch is generated with a jitted ``make_sersic_images``. The
    un-jitted, per-batch version was bit-identical to the old all-at-once
    call and was used to verify this function as a pure memory fix on GPU
    (thread xmm-scale-perf, 2026-10-12: 18-SCA XMM pointing, peak GPU
    12 -> 4.3 GiB, MODEL within GPU tolerance). Jitting then removed its
    ~0.1 ms/galaxy/order op-by-op overhead, at the cost of float32-rounding
    image differences (<= ~5e-5 relative per pixel).

    Parameters
    ----------
    fori_fn : compiled fori_loop from make_batched_galaxy_fori
    spectra : ndarray [N, N_wl]
    xsca, ysca : ndarray [N]
    sersic_params : tuple of 4 array-likes [N]
        ``(r_eff_pix, n, ba, theta)`` as taken by
        ``sersic.make_sersic_images``: half-light radius in oversampled
        pixels, Sersic index, axis ratio, SCA-frame angle in radians.
    npix : int
        Oversampled image size (``galaxy_npix * oversample``).
    output : jnp.ndarray [4088, 4088]
        Donated to ``fori_fn`` (see :func:`run_star_batch`): the array passed
        in is deleted; use the returned one.
    batch_size : int

    Returns
    -------
    output : jnp.ndarray [4088, 4088]
    """
    n_sources = len(xsca)
    n_wl = spectra.shape[1]
    params = [np.asarray(p, dtype=np.float32) for p in sersic_params]
    n_batches = (n_sources + batch_size - 1) // batch_size

    for b in range(n_batches):
        start = b * batch_size
        end = min(start + batch_size, n_sources)
        n_actual = end - start

        spec_batch = np.zeros((batch_size, n_wl), dtype=np.float32)
        x_batch = np.zeros(batch_size, dtype=np.float32)
        y_batch = np.zeros(batch_size, dtype=np.float32)
        spec_batch[:n_actual] = spectra[start:end]
        x_batch[:n_actual] = xsca[start:end]
        y_batch[:n_actual] = ysca[start:end]

        p_batch = []
        for p, pad in zip(params, _SERSIC_PAD):
            pb = np.full(batch_size, pad, dtype=np.float32)
            pb[:n_actual] = p[start:end]
            p_batch.append(jnp.asarray(pb))
        img_batch = _make_sersic_images_jit(*p_batch, npix=npix)

        output = fori_fn(
            n_actual,
            jnp.array(spec_batch),
            jnp.array(x_batch),
            jnp.array(y_batch),
            img_batch,
            output,
        )

    output.block_until_ready()
    return output


# ---------------------------------------------------------------------------
# Output: FITS, PNG, Mosaic
# ---------------------------------------------------------------------------

def write_fits(model_np, isim_np, output_file, pointing_ra, pointing_dec,
               pointing_pa, sca, exptime, rng_key_data, seed,
               extra_headers=None, poisson=True):
    """Write the grism image to a FITS file.

    Primary HDU contains pointing/simulation metadata.  MODEL extension
    contains the noiseless count-rate image (counts/s).  ISIM extension
    contains the Poisson-sampled image (counts).

    ``CODEVER`` and ``GITSHA`` provenance cards are written unconditionally
    (see the Provenance section above) — callers must not pass them via
    ``extra_headers``.

    Parameters
    ----------
    model_np : ndarray
        Noiseless count-rate image (counts/s).
    isim_np : ndarray
        Poisson-sampled image (counts).
    output_file : str
    pointing_ra, pointing_dec, pointing_pa : float
    sca : int
    exptime : float
        Exposure time in seconds.
    rng_key_data : ndarray [2] of uint32
        JAX RNG key data used for this SCA's Poisson draw.
    seed : int
        Top-level seed for the full run.
    extra_headers : dict, optional
        Additional FITS header cards as ``{keyword: (value, comment)}``.
    poisson : bool, optional
        True (default): ISIM is a Poisson draw, ``NOISE = 'POISSON-SRC'``.
        False: ISIM is the noiseless MODEL x exptime, ``NOISE = 'NONE'``.
    """
    primary = fits.PrimaryHDU()
    primary.header["WFICENRA"] = (pointing_ra, "Pointing RA [deg]")
    primary.header["WFICENDEC"] = (pointing_dec, "Pointing Dec [deg]")
    primary.header["WFICENPA"] = (pointing_pa, "Position angle [deg]")
    primary.header["DETNUM"] = (sca, "SCA number")
    primary.header["EXPTIME"] = (exptime, "Exposure time [s]")
    primary.header["SEED"] = (seed, "Top-level RNG seed")
    primary.header["RNDSEED0"] = (int(rng_key_data[0]), "JAX RNG key word 0")
    primary.header["RNDSEED1"] = (int(rng_key_data[1]), "JAX RNG key word 1")
    primary.header["CODEVER"] = (get_code_version(),
                                 "roman_disperser package version")
    # Comment kept short: a 40-char SHA (+ '-dirty') leaves only ~19 chars
    # of comment inside the 80-char card before astropy truncates.
    primary.header["GITSHA"] = (get_git_sha(), "pipeline git commit")
    # What the products do NOT contain: source light only.
    primary.header["BKGINCL"] = (False, "Sky/zodi background included")
    primary.header["DETEFF"] = (False, "Dark/read/IPC/CR/nonlin included")

    if extra_headers:
        for key, val in extra_headers.items():
            primary.header[key] = val

    model_hdu = fits.ImageHDU(data=model_np, name="MODEL")
    isim_hdu = fits.ImageHDU(data=isim_np, name="ISIM")
    # Units follow the SENSITIVITY tables, whose unit is not declared.
    model_hdu.header["BUNIT"] = ("counts/s", "SENSITIVITY counts per s")
    isim_hdu.header["BUNIT"] = ("counts", "source-only Poisson draw")
    if poisson:
        isim_hdu.header["NOISE"] = ("POISSON-SRC",
                                    "no background/detector noise")
    else:
        isim_hdu.header["NOISE"] = ("NONE", "noiseless MODEL*exptime, no draw")

    hdul = fits.HDUList([primary, model_hdu, isim_hdu])
    # Write beside the target and rename: an interrupted write leaves a
    # .part file, never a truncated product that a resume would take as done.
    output_file = Path(output_file)
    part = output_file.with_name(output_file.name + ".part")
    hdul.writeto(part, overwrite=True)
    os.replace(part, output_file)


def fits_product_problem(path, shape=(DETECTOR_SIZE, DETECTOR_SIZE)):
    """Why the FITS product at ``path`` is not a complete one, or None.

    Complete: it opens, has MODEL and ISIM image extensions of ``shape``,
    and all their data can be read (a truncated file fails here). Used
    before skipping an existing product on resume.
    """
    try:
        with warnings.catch_warnings():
            # astropy reports a short file as a warning ("File may have been
            # truncated") and pads the data; treat it as an error.
            warnings.simplefilter("error")
            with fits.open(path, memmap=False) as hdul:
                names = [h.name for h in hdul]
                # A file cut inside a data block can still open, with the
                # missing data silently padded: compare the extents.
                size = os.path.getsize(path)
                for i in range(len(hdul)):
                    info = hdul.fileinfo(i)
                    end = info["datLoc"] + info["datSpan"]
                    if end > size:
                        return (f"truncated: HDU {i} ends at byte {end}, "
                                f"file has {size}")
                for ext in ("MODEL", "ISIM"):
                    if ext not in names:
                        return f"no {ext} extension (has {names})"
                    data = hdul[ext].data
                    if data is None or tuple(data.shape) != tuple(shape):
                        got = None if data is None else tuple(data.shape)
                        return f"{ext} has shape {got}, expected {tuple(shape)}"
    except Exception as exc:  # noqa: BLE001 - any read failure means redo
        return f"cannot be read ({type(exc).__name__}: {exc})"
    return None


def write_png(output_np, png_file, linear_width=0.01):
    """Write an asinh-stretched quicklook PNG.

    Parameters
    ----------
    output_np : ndarray
        Numpy array (not JAX).  Caller converts before calling.
    """
    # Downsample for quicklook: 4088 -> 1022 pixels (4x block-average).
    bf = 4
    ny, nx = output_np.shape
    ny_trim = (ny // bf) * bf
    nx_trim = (nx // bf) * bf
    small = output_np[:ny_trim, :nx_trim].reshape(
        ny_trim // bf, bf, nx_trim // bf, bf
    ).mean(axis=(1, 3))

    # Asinh stretch + inferno colormap via matplotlib's normalizer and cmap.
    # Guard against non-finite pixels (a single NaN/Inf would propagate through
    # `.max()` and crash AsinhNorm with "Invalid vmin or vmax").  Replace
    # non-finite with 0 for display; the upstream disperser should never
    # produce these, but matplotlib must not be the thing that fails.
    if not np.isfinite(small).all():
        small = np.where(np.isfinite(small), small, 0.0)
    vmax = float(small.max()) if small.size else 0.0
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = 1.0
    norm = AsinhNorm(linear_width=linear_width, vmin=0, vmax=vmax)
    cmap = matplotlib.colormaps["inferno"]
    rgba = cmap(norm(small))
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)

    # Flip vertically for origin="lower" convention
    rgb = rgb[::-1]

    Image.fromarray(rgb).save(png_file)


def write_mosaic_png(sca_images, sca_list, model, png_file,
                     linear_width=0.01):
    """Write a mosaic PNG showing all SCAs in their WFI focal plane layout.

    Parameters
    ----------
    sca_images : dict mapping sca (int) -> ndarray [4088, 4088]
    sca_list : list of int
    model : RomanOpticalModel
    png_file : str
    linear_width : float
    """
    # Get FPA center for each SCA
    sca_centers = {}
    for sca_num in sca_list:
        payload = omj.make_sca_payload(model, sca=sca_num, order="1")
        xfpa, yfpa = omj.sca_to_fpa(payload, 2044.5, 2044.5)
        sca_centers[sca_num] = (float(xfpa), float(yfpa))

    # Compute layout: map FPA degrees to figure coordinates
    all_x = [c[0] for c in sca_centers.values()]
    all_y = [c[1] for c in sca_centers.values()]
    x_range = max(all_x) - min(all_x)
    y_range = max(all_y) - min(all_y)

    # Each SCA thumbnail size relative to spacing
    thumb_size = 0.12  # degrees, slightly smaller than actual for gaps

    fig_width = 16
    fig_height = fig_width * (y_range + 2 * thumb_size) / (x_range + 2 * thumb_size)
    fig = plt.figure(figsize=(fig_width, fig_height))

    # Global vmax across all images for consistent scaling. Guard against
    # any single SCA that contains non-finite pixels — see write_png.
    def _finite_max(a):
        a = np.asarray(a)
        if a.size == 0:
            return 0.0
        finite = a[np.isfinite(a)]
        return float(finite.max()) if finite.size else 0.0

    global_max = max(
        (_finite_max(sca_images[s]) for s in sca_list if s in sca_images),
        default=1.0,
    )
    if not np.isfinite(global_max) or global_max <= 0:
        global_max = 1.0
    norm = AsinhNorm(linear_width=linear_width, vmin=0, vmax=global_max)

    x_min = min(all_x) - thumb_size
    x_max = max(all_x) + thumb_size
    y_min = min(all_y) - thumb_size
    y_max = max(all_y) + thumb_size

    for sca_num in sca_list:
        cx, cy = sca_centers[sca_num]

        # Convert FPA position to figure fraction (x-axis reversed per
        # standard Roman convention: FPA x runs ~0.4 to -0.4 left-to-right)
        left = (x_max - cx - thumb_size / 2) / (x_max - x_min)
        bottom = (cy - thumb_size / 2 - y_min) / (y_max - y_min)
        width = thumb_size / (x_max - x_min)
        height = thumb_size / (y_max - y_min)

        ax = fig.add_axes([left, bottom, width, height])

        if sca_num in sca_images:
            img = np.array(sca_images[sca_num])
            if not np.isfinite(img).all():
                img = np.where(np.isfinite(img), img, 0.0)
            # Downsample for thumbnails: block-average by 8x -> 511x511
            bf = 8
            ny, nx = img.shape
            ny_trim = (ny // bf) * bf
            nx_trim = (nx // bf) * bf
            img = img[:ny_trim, :nx_trim].reshape(
                ny_trim // bf, bf, nx_trim // bf, bf
            ).mean(axis=(1, 3))
            ax.imshow(img, origin="lower", cmap="inferno", norm=norm,
                      aspect="equal")
        else:
            ax.set_facecolor("#eeeeee")

        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"SCA{sca_num}", fontsize=8, pad=2, color="black")

    fig.suptitle("WFI Focal Plane Mosaic", fontsize=14, y=0.98, color="black")
    fig.savefig(png_file, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_mosaic_from_directory(pointing_dir, optical_model_path=None,
                                linear_width=0.01):
    """Generate a focal-plane mosaic PNG from per-SCA FITS files in a directory.

    Scans ``pointing_dir`` for files matching ``*_detSCA*.fits`` (any
    output prefix — ``grism_``, ``prism_``, or a custom one; falls back to
    the legacy ``SCA*.fits`` pattern) and reads the MODEL extension from
    each.  This can be run standalone after the main pipeline without
    reprocessing any sources.

    Parameters
    ----------
    pointing_dir : str or Path
        Directory containing per-SCA FITS files.
    optical_model_path : str or Path, optional
        Path to the optical model YAML.  Defaults to the standard location.
    linear_width : float
        Asinh normalization parameter forwarded to ``write_mosaic_png``.
    """
    pointing_dir = Path(pointing_dir)
    optical_model_path = paths.optical_model_path(optical_model_path)
    model = RomanOpticalModel(str(optical_model_path))

    # Discover SCA FITS files (try new naming first, fall back to legacy)
    sca_images = {}
    sca_list = []
    fits_files = sorted(pointing_dir.glob("*_detSCA*.fits"))
    if not fits_files:
        fits_files = sorted(pointing_dir.glob("SCA*.fits"))
    for fpath in fits_files:
        # Extract SCA number from _detSCA05.fits or SCA05.fits
        m = re.search(r"SCA(\d+)", fpath.stem)
        if m is None:
            continue
        sca_num = int(m.group(1))
        with fits.open(fpath) as hdul:
            if "MODEL" in hdul:
                sca_images[sca_num] = hdul["MODEL"].data.astype(np.float32)
                sca_list.append(sca_num)

    if not sca_list:
        print(f"No per-SCA FITS files with MODEL extension found in "
              f"{pointing_dir}")
        return

    sca_list.sort()
    # Name the mosaic after the discovered files' own prefix (the part
    # before "_detSCA"); legacy SCA*.fits inputs get the historical name.
    m = re.match(r"(.+)_detSCA\d+$", fits_files[0].stem)
    prefix = m.group(1) if m else f"grism_{pointing_dir.name}"
    png_file = str(pointing_dir / f"{prefix}_mosaic.png")
    write_mosaic_png(sca_images, sca_list, model, png_file,
                     linear_width=linear_width)
    print(f"Mosaic written to {png_file}")
