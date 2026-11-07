#!/usr/bin/env python
"""
Build simulated Roman dispersed images (grism or prism) from a unified
source catalog.

Disperses both stars (via star_disperser) and galaxies (via galaxy_disperser
with per-source Sersic morphologies) from the unified Parquet+Zarr catalog.
The dispersing element defaults to the G150 grism; select the P127 prism
with ``element: prism`` in the config (batch mode) or ``--element prism``
(quick mode). This script was named ``build_grism_image.py`` before prism
support; that name remains as a deprecated forwarding wrapper.

Supports two modes:

1. **Quick mode** --- single pointing, single SCA:

    pixi run -e cuda python scripts/build_dispersed_image.py \
        --pointing-ra 9.5 --pointing-dec 0.95 --pointing-pa 0.0 \
        --sca 5 --output my_field.fits --seed 42

2. **Batch mode** --- YAML config + ECSV pointing table (APT format):

    pixi run -e cuda python scripts/build_dispersed_image.py \
        --config my_config.yaml --pointings pointings.ecsv

   The config YAML contains simulation parameters and data paths.
   The ECSV file contains the pointing list in APT format (RA, Dec, PA,
   exposure time, and APT identifiers).  See ``--generate-config`` for
   a documented template config.

Can also be imported as a module:

    from scripts.build_dispersed_image import setup_pipeline, process_pointing

**Memory note:** PSF payloads, dispersers, and JIT-compiled functions are built
per-SCA and released after processing, so only one SCA's compiled code lives
in memory at a time (~2-3 GB vs ~18+ GB for all 18 SCAs).  The on-disk JAX
compilation cache (``/tmp/jax-cache-grism``) makes subsequent runs fast
(~2.5s/fn vs ~10s first compile).  Galaxy SEDs are also loaded per-SCA
(~200 MB vs ~7 GB for all cone galaxies).
"""

import argparse
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

# -- Early CLI pre-parse for flags that must be set before JAX import --------
# --gpu sets CUDA_VISIBLE_DEVICES; --cache-dir sets JAX_COMPILATION_CACHE_DIR.
# We parse these before importing JAX so the env vars take effect.
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--gpu", type=int, default=None)
_pre.add_argument("--cache-dir", type=str, default=None)
_pre_args, _ = _pre.parse_known_args()
if _pre_args.gpu is not None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(_pre_args.gpu)
# Cache dir precedence: CLI --cache-dir > env var > default
if _pre_args.cache_dir is not None:
    os.environ["JAX_COMPILATION_CACHE_DIR"] = _pre_args.cache_dir
else:
    os.environ.setdefault(
        "JAX_COMPILATION_CACHE_DIR",
        os.path.join(tempfile.gettempdir(), "jax-cache-grism"),
    )

import hashlib

import yaml
import jax
import jax.numpy as jnp
from jax.experimental.compilation_cache import compilation_cache as _jax_cc
import numpy as np
import pyarrow.parquet as pq
import zarr

# Galaxy SEDs are decoded in a background thread while the main thread feeds
# the GPU (process_pointing prefetches the next SCA). Blosc's own pool (8
# threads, ignoring the Slurm CPU allocation) and zarr's default decode pool
# would take every core and starve that main thread: galaxies ran ~7 % slower
# on a 4-vCPU L40S node. One decode thread is enough to read the next SCA's
# SEDs (~5 s) well inside the current SCA's GPU time (~40 s).
try:
    zarr.config.set({"threading.max_workers": 1})
except AttributeError:  # zarr 2 has no config; it decodes in the caller
    pass
try:
    from numcodecs import blosc as _blosc
    _blosc.set_nthreads(1)
except ImportError:  # numcodecs without the Blosc extension
    pass

from roman_disperser import (
    elements, galaxy_disperser, psf_model, sersic, star_disperser,
)
import roman_disperser.segment_render as segrender
import roman_disperser.accumulate as accum
import roman_disperser.render_strategy as render_strategy
from roman_disperser.optical_model import RomanOpticalModel
from roman_disperser.pipeline import (
    DETECTOR_SIZE,
    resolve_paths, cone_search, select_sources_per_order,
    load_sensitivities,
    make_batched_star_fori, disperse_batched_stars,
    make_batched_galaxy_fori, disperse_batched_sersic_galaxies,
    parse_rebin_dlam,
    sed_rebin_factors, rebin_counts,
    parse_order_mag_limits, order_mag_limits_by_order,
    apply_order_mag_limits, flux_to_ab_mag,
    write_fits, fits_product_problem, write_png, write_mosaic_png, write_mosaic_from_directory,
    get_code_version, get_git_sha, make_sca_keys, draw_isim,
)
import roman_disperser.optical_model_jax as omj


# Deposit options when neither the config nor the CLI names them: the
# recommended production setting. The interpolating deposit with per-order
# count rebinning (40 / 4 / 2 A in grism orders 0 / 1 / 2, i.e. ~0.15 / 0.38 /
# 0.37 px) is ~100x more accurate than the floor deposit at 2 A and about as
# fast; the star PSF hoist makes stars ~1.35x faster for one extra PSF grid of
# device memory per order. The historical setting (golden frames, outputs up
# to v0.16) is deposit "floor", no rebinning, no hoist: ``--deposit floor
# --rebin-dlam none --no-hoist-star-psf``.
DEFAULT_DEPOSIT = "interp"
DEFAULT_REBIN_DLAM = {"0": 40.0, "1": 4.0, "2": 2.0}
DEFAULT_HOIST_STAR_PSF = True


def resolve_rebin_dlam(rebin_dlam, orders, dlam_angstroms):
    """Resolve the user's ``rebin_dlam`` for ``sed_rebin_factors``.

    ``None`` selects :data:`DEFAULT_REBIN_DLAM` for the element's orders
    (orders without a default are not rebinned). Each default spacing is
    rounded down to a multiple of the catalog spacing (at least one sample),
    so a catalog on a coarser or odd grid still runs; explicit values must
    be exact multiples (``sed_rebin_factor`` raises otherwise). The string
    ``"none"`` (any case) or ``False`` switches rebinning off. Anything else
    is passed through unchanged.
    """
    if rebin_dlam is None:
        out = {}
        for order in orders:
            target = DEFAULT_REBIN_DLAM.get(str(order))
            if target is None:
                continue
            factor = max(1, int(np.floor(target / dlam_angstroms + 1e-6)))
            out[str(order)] = factor * float(dlam_angstroms)
        return out
    if rebin_dlam is False or (isinstance(rebin_dlam, str)
                               and rebin_dlam.strip().lower() == "none"):
        return None
    return rebin_dlam


# Source kinds the driver renders in separate batches; the render options
# can differ per kind. Accepted spellings in --segment-render/--accumulate.
_KIND_NAMES = {"star": "star", "stars": "star",
               "galaxy": "galaxy", "galaxies": "galaxy"}


def _split_kinds(text, parse_one):
    """``"galaxy=12;star=none"`` -> ``{"galaxy": .., "star": ..}`` (parsed
    with ``parse_one``), or None if ``text`` names no kind."""
    if "=" not in text:
        return None
    out = {}
    for item in text.split(";"):
        if not item.strip():
            continue
        kind, _, value = item.partition("=")
        name = _KIND_NAMES.get(kind.strip().lower())
        if name is None:
            raise ValueError(f"unknown source kind {kind.strip()!r} in "
                             f"{text!r}; use star or galaxy")
        out[name] = parse_one(value)
    return out


def _parse_segment_one(text):
    if text is None or text.strip().lower() == "none":
        return None
    if text.strip().lower() == "auto":
        return "auto"
    if ":" not in text:
        return int(text)
    out = {}
    for item in text.split(","):
        order, _, value = item.partition(":")
        value = value.strip()
        out[order.strip()] = None if value.lower() == "none" else int(value)
    return out


def parse_segment_render(text):
    """Parse ``--segment-render``: node count for every order (``"12"``),
    per order (``"0:6,1:12,2:28"``; ``none`` or a missing order keeps the
    production deposit for that order), ``auto``, or any of these per source
    kind, ``"galaxy=12;star=none"`` (a kind left out keeps the deposit).
    Returns None, ``"auto"``, an int, ``{order: n}`` or ``{kind: ...}``."""
    if text is None:
        return None
    by_kind = _split_kinds(text, _parse_segment_one)
    return _parse_segment_one(text) if by_kind is None else by_kind


def _parse_accumulate_one(text):
    t = (text or "").strip().lower()
    if t in ("", "none"):
        return None
    if t not in (*accum.ACCUMULATE_MODES, "auto"):
        raise ValueError(f"accumulate must be one of "
                         f"{(*accum.ACCUMULATE_MODES, 'auto', 'none')}, "
                         f"got {text!r}")
    return t


def parse_accumulate(text):
    """Parse ``--accumulate``: ``window``, ``tiled``, ``auto``, ``none``, or
    per source kind, ``"star=window;galaxy=none"`` (a kind left out keeps
    the sequential loop)."""
    if text is None:
        return None
    by_kind = _split_kinds(text, _parse_accumulate_one)
    return _parse_accumulate_one(text) if by_kind is None else by_kind


def _argparse_type(parse):
    def wrapped(text):
        try:
            return parse(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from None
    wrapped.__name__ = parse.__name__
    return wrapped


# ``auto``: the fastest measured choice per (backend, source kind, order),
# from the table in ``roman_disperser.render_strategy`` (measurements are in
# its docstring). ``auto`` asks for speed, not determinism: pass ``window``
# or ``tiled`` for a GPU frame sum that does not change from run to run.
#
# End to end, BDI SCA 5 quick mode (cluster T85b/T91, 2026-11-06,
# jax 0.11.2), before the per-kind table:
#
#   ===============================  ==============  =================
#   setting                          CPU, 16 cores   GPU, 1 x L40S
#   ===============================  ==============  =================
#   default (deposit, loop)          51 s            7.7 s
#   --segment-render 12              22 s            10.4 s
#   --segment-render 56 (CPU auto)   30 s            --
#   --accumulate window              --              13.6-17.8 s
#   seg 12 + window                  --              20.3 s
#   seg 56 + window (old GPU auto)   --              21-24 s
#   --accumulate tiled               113 s           30-45 s
#   ===============================  ==============  =================
AUTO_SEGMENT_NODES = render_strategy.EXACT_SEGMENT_NODES

# GPU run-to-run determinism (cluster T85b, newrd det_e2e, L40S, BDI SCA 5,
# 3 repeats): the production loop's scatter-adds are atomics, MODEL differs
# by <= 5e-7 of peak and ~35 ISIM pixels flip; window mode fixes the frame
# sum, leaving only the galaxy shape warp (galaxy_disperser bilinear forward
# scatter, duplicate indices): <= 2e-10 of peak, ISIM identical. With
# XLA_FLAGS=--xla_gpu_deterministic_ops=true (set before jax starts) both are
# bit-identical: default 11.6 -> 18.8 s, window 15.1 -> 14.5 s. The flag
# also moves MODEL by 1.5e-4 of peak against a run without it (both modes).
GPU_DETERMINISTIC_FLAG = "--xla_gpu_deterministic_ops=true"


def _is_by_kind(value):
    return isinstance(value, dict) and value and all(
        k in render_strategy.KINDS for k in value)


def _per_kind(value):
    """``{kind: value}``: a kind-keyed dict as is (absent kinds None),
    anything else the same for both kinds."""
    if _is_by_kind(value):
        return {k: value.get(k) for k in render_strategy.KINDS}
    return {k: value for k in render_strategy.KINDS}


def _nodes_by_order(spec, orders, kind):
    if spec is None:
        return {str(o): None for o in orders}
    if isinstance(spec, dict):
        by_order = {str(k): v for k, v in spec.items()}
        unknown = sorted(set(by_order) - {str(o) for o in orders})
        if unknown:
            raise ValueError(f"segment_render ({kind}) has orders {unknown} "
                             f"not in {list(orders)}")
        nodes = {str(o): (None if by_order.get(str(o)) is None
                          else int(by_order[str(o)])) for o in orders}
    else:
        nodes = {str(o): int(spec) for o in orders}
    for o, m in nodes.items():
        if m is not None and m < 2:
            raise ValueError(f"segment_render ({kind}) order {o}: need >= 2 "
                             f"nodes")
    return nodes


def resolve_segment_render(segment_render, orders, psf_at="source",
                           backend=None):
    """``{"nodes": {kind: {order: n_nodes or None}}, "psf_at": ...}`` or None.

    ``segment_render`` is None (production deposit everywhere), one node
    count for every order, ``{order: n_nodes or None}``, ``"auto"`` (the
    ``render_strategy`` table for ``backend``, default this machine's), or
    ``{kind: any of these}`` per source kind (``"star"``, ``"galaxy"``; a
    kind left out keeps the deposit). See ``roman_disperser.segment_render``.
    """
    if segment_render is None:
        return None
    if psf_at not in segrender.PSF_AT_MODES:
        raise ValueError(f"segment psf_at must be one of "
                         f"{segrender.PSF_AT_MODES}, got {psf_at!r}")
    backend = jax.default_backend() if backend is None else backend
    nodes = {}
    for kind, spec in _per_kind(segment_render).items():
        if spec == "auto":
            spec = {str(o): render_strategy.strategy(
                backend, kind, o).segment_nodes for o in orders}
        nodes[kind] = _nodes_by_order(spec, orders, kind)
    if all(m is None for by in nodes.values() for m in by.values()):
        return None
    return {"nodes": nodes, "psf_at": psf_at}


def resolve_accumulate(accumulate, orders, backend=None):
    """``{kind: mode or None}`` or None (the sequential loop everywhere).

    ``accumulate`` is None, ``"window"``, ``"tiled"``, ``"auto"`` (the
    ``render_strategy`` table) or ``{kind: any of these}``.
    """
    if accumulate is None:
        return None
    backend = jax.default_backend() if backend is None else backend
    out = {}
    for kind, mode in _per_kind(accumulate).items():
        if mode == "auto":
            modes = {render_strategy.strategy(backend, kind, o).accumulate
                     for o in orders}
            if len(modes) != 1:
                raise ValueError(f"render_strategy table gives {kind} "
                                 f"different accumulate modes per order "
                                 f"{sorted(map(str, modes))}; the driver "
                                 f"takes one per kind")
            mode = modes.pop()
        if mode is not None and mode not in accum.ACCUMULATE_MODES:
            raise ValueError(f"accumulate must be one of "
                             f"{accum.ACCUMULATE_MODES}, got {mode!r}")
        out[kind] = mode
    return out if any(m is not None for m in out.values()) else None


def segment_nodes_for(segment, kind, order):
    """Node count for one (kind, order) from a resolved ``segment`` (also
    the older ``{"nodes": {order: n}}`` form, same for both kinds)."""
    if segment is None:
        return None
    nodes = segment["nodes"]
    if _is_by_kind(nodes):
        nodes = nodes.get(kind) or {}
    return nodes.get(str(order))


def accumulate_for(accumulate, kind):
    """Mode for one kind from a resolved ``accumulate`` (or a plain mode)."""
    if isinstance(accumulate, dict):
        return accumulate.get(kind)
    return accumulate


def segment_header_cards(segment, orders):
    """``SEGNODE<o>`` when stars and galaxies use the same node count in an
    order, else ``SEGSTR<o>`` / ``SEGGAL<o>``; absent = the deposit."""
    cards = {}
    for o in orders:
        star = segment_nodes_for(segment, "star", o)
        gal = segment_nodes_for(segment, "galaxy", o)
        if star == gal:
            if star is not None:
                cards[f"SEGNODE{o}"] = (star, f"Segment render nodes, order {o}")
            continue
        if star is not None:
            cards[f"SEGSTR{o}"] = (star, f"Segment render nodes, stars, order {o}")
        if gal is not None:
            cards[f"SEGGAL{o}"] = (gal, f"Segment render nodes, galaxies, order {o}")
    return cards


def accumulate_card(accumulate):
    """``ACCUM`` value: the mode, or ``star:window,galaxy:none`` if per kind."""
    if not isinstance(accumulate, dict):
        return accumulate
    modes = set(accumulate.values())
    if len(modes) == 1:
        return modes.pop()
    return ",".join(f"{k}:{m or 'none'}" for k, m in accumulate.items())


def describe_render(segment, accumulate, orders):
    """One line per kind: ``star: deposit+loop (0,1,2); galaxy: seg 12 ...``."""
    parts = []
    for kind in render_strategy.KINDS:
        nodes = [segment_nodes_for(segment, kind, o) for o in orders]
        seg = ("deposit" if all(m is None for m in nodes) else
               "segment " + "/".join("-" if m is None else str(m)
                                     for m in nodes))
        acc = accumulate_for(accumulate, kind) or "loop"
        parts.append(f"{kind}: {seg}, {acc}")
    return "; ".join(parts) + f" (orders {'/'.join(map(str, orders))})"


def render_options_from_config(cfg):
    """``segment_render``, ``segment_psf_at`` and ``accumulate`` from a config.

    The values are those of the CLI flags: ``segment_render`` is a node
    count, ``{order: n_nodes}``, ``"auto"``, ``"none"`` or the flag's string
    form (``"0:6,1:12"``); ``accumulate`` is ``window``, ``tiled``, ``auto``
    or ``none``. Both also take a mapping per source kind,
    ``{star: none, galaxy: auto}``. ``segment_psf_at`` is ``source`` or
    ``landing``. Absent keys keep the production defaults.
    """
    def one_seg(v):
        if isinstance(v, str):
            return parse_segment_render(v)
        if isinstance(v, bool):
            raise ValueError(f"segment_render must be a node count, a "
                             f"per-order mapping, 'auto' or 'none', got {v!r}")
        return v

    seg = cfg.get("segment_render")
    if isinstance(seg, dict) and seg and all(
            str(k).lower() in _KIND_NAMES for k in seg):
        seg = {_KIND_NAMES[str(k).lower()]: one_seg(v) for k, v in seg.items()}
    else:
        seg = one_seg(seg)
    acc = cfg.get("accumulate")
    if isinstance(acc, dict):
        acc = {_KIND_NAMES.get(str(k).lower(), str(k)):
               _parse_accumulate_one(None if v is None else str(v))
               for k, v in acc.items()}
        bad = sorted(set(acc) - set(render_strategy.KINDS))
        if bad:
            raise ValueError(f"accumulate has unknown source kinds {bad}")
    elif isinstance(acc, str):
        acc = parse_accumulate(acc)
    elif acc is not None:
        raise ValueError(f"accumulate must be a mode or a per-kind mapping, "
                         f"got {acc!r}")
    psf_at = cfg.get("segment_psf_at") or "source"
    if psf_at not in segrender.PSF_AT_MODES:
        raise ValueError(f"segment_psf_at must be one of "
                         f"{segrender.PSF_AT_MODES}, got {psf_at!r}")
    return dict(segment_render=seg, segment_psf_at=psf_at, accumulate=acc)


def resolve_hoist_star_psf(hoist_star_psf):
    """``None`` -> :data:`DEFAULT_HOIST_STAR_PSF`, else ``bool(value)``."""
    return DEFAULT_HOIST_STAR_PSF if hoist_star_psf is None \
        else bool(hoist_star_psf)


def make_pointing_key(seed, pointing_filename, plan, pass_, segment,
                      observation, visit, exposure):
    """Derive a deterministic JAX RNG key for a pointing.

    The key is derived from the seed, pointing filename (as salt), and the
    APT identifiers.  This ensures:
    - Same seed + same pointing file + same exposure → same key
    - Slicing or reordering the ECSV does not change keys
    - Different pointing files get different keys (filename salt)

    Per-SCA keys are folded from this key and the SCA *number* (see
    ``pipeline.make_sca_keys``), so as of v0.13.0 the invariance extends to
    SCAs: slicing the SCA list does not change any SCA's key either.

    Parameters
    ----------
    seed : int
        Top-level RNG seed.
    pointing_filename : str
        Basename of the ECSV pointing file (used as salt).
    plan, pass_, segment, observation, visit, exposure : int
        APT identifiers for this pointing.

    Returns
    -------
    key : jax.random.key
    """
    # Build a deterministic hash from filename + APT identifiers
    tag = f"{pointing_filename}:{plan}.{pass_}.{segment}.{observation}.{visit}.{exposure}"
    h = hashlib.sha256(tag.encode()).digest()
    # Use first 4 bytes as an offset, combined with the user seed
    offset = int.from_bytes(h[:4], "big")
    return jax.random.key(seed ^ offset)


# ---------------------------------------------------------------------------
# Catalog I/O
# ---------------------------------------------------------------------------

def load_catalog(catalog_dir):
    """Load the unified source catalog (Parquet metadata + Zarr SEDs).

    Parameters
    ----------
    catalog_dir : str or Path
        Directory containing ``metadata.parquet`` and ``seds.zarr/``.

    Returns
    -------
    meta : pandas.DataFrame
        Source metadata (one row per source).
    store : zarr.Group
        Opened Zarr v3 store with wavelengths, star_seds, galaxy_seds.
    wavelengths : ndarray [N_wl]
        Wavelength grid in Angstroms.
    """
    catalog_dir = Path(catalog_dir)
    meta = pq.read_table(catalog_dir / "metadata.parquet").to_pandas()
    store = zarr.open(str(catalog_dir / "seds.zarr"), mode="r")
    wavelengths = np.array(store["wavelengths"])
    return meta, store, wavelengths


# Source cuts: declarative row selection applied right after the catalog is
# loaded (config key ``source_cuts``). One HEALPix/sim store then serves every
# depth or quality selection, instead of a filtered copy of metadata.parquet
# per selection. Each rule is a dict:
#
#   {column: <metadata column>, op: <name in _CUT_OPS>, value: <...>,
#    types: [PSF|SER, ...]}          # types optional; default = all types
#
# A row survives a rule if the rule does not apply to its type, or if
# ``op(row[column], value)`` is True. Rules are ANDed. NaN fails every
# comparison, so a NaN in a cut column removes the row (for the types the
# rule applies to). The op table is deliberately small and explicit: adding
# an operation is a one-line, reviewable change, and no code is evaluated
# from the config.
#
# Magnitude ops: catalog fluxes (F158, F106, F129) are in maggies,
# mag = -2.5 log10(F), so  mag <= m  <=>  F >= 10**(-0.4 m)  (and F <= 0,
# i.e. no flux, fails mag_le and passes mag_ge).
_CUT_OPS = {
    "lt": lambda x, v: x < v,
    "le": lambda x, v: x <= v,
    "gt": lambda x, v: x > v,
    "ge": lambda x, v: x >= v,
    "between": lambda x, v: (x >= v[0]) & (x <= v[1]),
    "isin": lambda x, v: np.isin(x, v),
    # float64 so the threshold is not rounded to the column's float32 (which
    # would move the boundary by an ulp, ~6 rows of the XMM catalog at H=27).
    "mag_le": lambda x, v: np.asarray(x, np.float64) >= 10.0 ** (-0.4 * v),
    "mag_ge": lambda x, v: np.asarray(x, np.float64) <= 10.0 ** (-0.4 * v),
}


def validate_source_cuts(cuts, columns=None):
    """Check a ``source_cuts`` list; raise ValueError on the first bad rule.

    ``columns`` (optional) is the set of metadata columns; when given, an
    unknown column is an error too.
    """
    if cuts is None:
        return
    if not isinstance(cuts, list):
        raise ValueError(f"source_cuts must be a list of rules, got {type(cuts).__name__}")
    for rule in cuts:
        if not isinstance(rule, dict) or not {"column", "op", "value"} <= set(rule):
            raise ValueError(f"source cut needs column/op/value: {rule!r}")
        extra = set(rule) - {"column", "op", "value", "types"}
        if extra:
            raise ValueError(f"source cut has unknown keys {sorted(extra)}: {rule!r}")
        if rule["op"] not in _CUT_OPS:
            raise ValueError(f"source cut op {rule['op']!r} not in {sorted(_CUT_OPS)}")
        if rule["op"] == "between" and len(rule["value"]) != 2:
            raise ValueError(f"'between' needs [lo, hi]: {rule!r}")
        if "types" in rule:
            t = rule["types"]
            if not isinstance(t, list) or not set(t) <= {"PSF", "SER"}:
                raise ValueError(f"source cut 'types' must be a list drawn "
                                 f"from ['PSF', 'SER']: {rule!r}")
        if columns is not None and rule["column"] not in columns:
            raise ValueError(f"source cut column {rule['column']!r} not in catalog")


def describe_source_cut(rule):
    """Short human-readable form of one rule, e.g. 'F158 mag_le 27.0 [SER]'."""
    types = f" [{','.join(rule['types'])}]" if rule.get("types") else ""
    return f"{rule['column']} {rule['op']} {rule['value']}{types}"


def apply_source_cuts(meta, cuts, log=print):
    """Apply ``source_cuts`` rules to catalog metadata.

    Parameters
    ----------
    meta : pandas.DataFrame
        Full catalog metadata (needs ``type`` and every cut column).
    cuts : list of dict or None
        Rules as documented at ``_CUT_OPS``. None or [] keeps everything.
    log : callable

    Returns
    -------
    meta_cut : pandas.DataFrame
        Surviving rows, **original index kept** (the index is the catalog
        row number reported as ``catalog_index`` in the source manifest).
    summary : list of dict
        Per rule: the rule plus ``removed`` (rows removed by this rule that
        no earlier rule had removed). For provenance.
    """
    if not cuts:
        return meta, []
    validate_source_cuts(cuts, columns=set(meta.columns))
    keep = np.ones(len(meta), dtype=bool)
    types = meta["type"].to_numpy()
    summary = []
    for rule in cuts:
        applies = (np.isin(types, rule["types"]) if rule.get("types")
                   else np.ones(len(meta), dtype=bool))
        with np.errstate(invalid="ignore"):
            passed = np.asarray(_CUT_OPS[rule["op"]](meta[rule["column"]].to_numpy(),
                                                     rule["value"]), dtype=bool)
        rule_keep = ~applies | passed
        removed = int((keep & ~rule_keep).sum())
        keep &= rule_keep
        summary.append({**rule, "removed": removed})
        log(f"  cut {describe_source_cut(rule)}: removes {removed}")
    meta_cut = meta[keep]
    log(f"  source cuts keep {len(meta_cut)} of {len(meta)} rows "
        f"({int((meta_cut['type'] == 'PSF').sum())} stars, "
        f"{int((meta_cut['type'] == 'SER').sum())} galaxies)")
    return meta_cut, summary


def validate_catalog(meta, store, wavelengths, element):
    """Validate catalog consistency.

    Checks wavelength coverage/spacing, required columns and types,
    sed_index bounds, NaN/Inf in critical columns, morphology ranges,
    and sim partition existence.

    Raises ValueError on hard errors; prints warnings for soft issues.
    """
    # Wavelength coverage: the catalog must span the active element's band.
    # This is a hard error, not a warning — a catalog that opens redward of
    # lam_min would silently disperse nothing in the missing range (the
    # grism-grid catalog-v2 vs the 7500 A prism band is the real case).
    wl_min_ang = element.lam_min * 1e4
    wl_max_ang = element.lam_max * 1e4
    if wavelengths[0] > wl_min_ang or wavelengths[-1] < wl_max_ang:
        raise ValueError(
            f"Catalog wavelengths [{wavelengths[0]:.0f}, {wavelengths[-1]:.0f}] A "
            f"do not cover required range [{wl_min_ang:.0f}, {wl_max_ang:.0f}] A"
        )

    # Wavelength spacing: should be uniform
    dlam = np.diff(wavelengths)
    if not np.allclose(dlam, dlam[0], rtol=1e-4):
        raise ValueError("Catalog wavelength grid is not uniformly spaced")

    # SED array width must match the shared wavelength grid. All SED arrays
    # (star_seds and every galaxy partition) are indexed by the same wavelength
    # mask at load time, so a width mismatch is a hard error. Catching it here
    # gives a clear message instead of a cryptic IndexError deep in dispersion
    # (see GitHub issue #11: an off-by-one wavelength grid in a custom catalog).
    n_wl = len(wavelengths)
    if "star_seds" in store and store["star_seds"].shape[1] != n_wl:
        raise ValueError(
            f"star_seds has {store['star_seds'].shape[1]} wavelength bins but "
            f"the catalog wavelength grid has {n_wl}. All SED arrays must share "
            f"the 'wavelengths' grid (see data/catalogs/README.md)."
        )

    # Required columns
    required = ["ra", "dec", "type", "n", "half_light_radius", "pa", "ba",
                "sed_index", "flux_scale", "sim"]
    missing = [c for c in required if c not in meta.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Type values
    valid_types = {"PSF", "SER"}
    actual_types = set(meta["type"].unique())
    bad_types = actual_types - valid_types
    if bad_types:
        raise ValueError(f"Invalid type values: {bad_types}")

    # NaN/Inf in critical columns
    for col in ["ra", "dec", "sed_index", "flux_scale"]:
        arr = meta[col].values
        if np.any(~np.isfinite(arr.astype(float))):
            raise ValueError(f"NaN or Inf found in column '{col}'")
    # Boolean masks and column arrays rather than meta[...] row copies: the
    # full catalog is ~16 M rows, and each DataFrame copy cost seconds.
    is_ser = (meta["type"] == "SER").to_numpy()
    is_psf = (meta["type"] == "PSF").to_numpy()
    n_gal = int(is_ser.sum())

    def gcol(col):
        return meta[col].to_numpy()[is_ser]

    for col in ["n", "half_light_radius", "pa", "ba"]:
        if np.any(~np.isfinite(gcol(col).astype(float))):
            raise ValueError(f"NaN or Inf in galaxy column '{col}'")
    if n_gal and (np.any(gcol("n") <= 0)
                  or np.any(gcol("ba") <= 0)
                  or np.any(gcol("half_light_radius") < 0)):
        raise ValueError("Galaxy morphology out of range (n<=0, ba<=0 or r_e<0)")
    if np.any(meta["sed_index"].values < 0):
        raise ValueError("Negative sed_index found")

    # sed_index bounds for stars
    if is_psf.any():
        star_seds = store["star_seds"]
        max_star_idx = int(meta["sed_index"].to_numpy()[is_psf].max())
        if max_star_idx >= star_seds.shape[0]:
            raise ValueError(
                f"Star sed_index {max_star_idx} exceeds star_seds size "
                f"{star_seds.shape[0]}"
            )

    # Galaxy SED array existence (sim partitions, or HEALPix pixels)
    if n_gal > 0:
        layout = galaxy_sed_layout(store)
        if layout == "healpix":
            missing = [c for c in ("hp_uniq", "hp_row") if c not in meta.columns]
            if missing:
                raise ValueError(
                    f"galaxy_seds layout is 'healpix' but metadata lacks "
                    f"{missing}; use the metadata.parquet written with the store")
        group_col, array_key, _ = _GALAXY_SED_LAYOUTS[layout]

        def array_width(key):
            # One open per array (the metadata read); None if it is missing.
            try:
                return store[key].shape[1]
            except KeyError:
                return None

        import pandas as pd
        keys = [array_key(v) for v in pd.unique(gcol(group_col))]
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=16) as pool:
            widths = list(pool.map(array_width, keys))
        for key, width in zip(keys, widths):   # first problem in key order
            if width is None:
                raise ValueError(f"Missing Zarr array for partition: {key}")
            if width != n_wl:
                raise ValueError(
                    f"{key} has {width} wavelength bins but the "
                    f"catalog wavelength grid has {n_wl}. All SED arrays must "
                    f"share the 'wavelengths' grid (see data/catalogs/README.md)."
                )

    # Morphology warnings
    if n_gal > 0:
        large = gcol("half_light_radius") > 1.0
        if large.any():
            n_large = int(large.sum())
            print(f"  WARNING: {n_large} galaxies have half_light_radius > 1 arcsec")


def memory_report():
    """One-line device + host memory summary, logged after each SCA.

    GPU: JAX allocator stats for device 0 in GiB -- ``in_use`` now,
    ``peak`` since process start (so it is a running max across SCAs),
    ``limit`` = the allocator's cap (by default 75% of card memory, with or
    without preallocation), ``largest_free`` = largest contiguous free block
    (fragmentation indicator; 0 when the allocator does not report it).
    Absent on CPU backends. Host: ``VmHWM`` (peak RSS) from /proc, in GiB.
    Ported from Keith Buckholz's XMM fork, which used it to diagnose OOMs.
    """
    parts = []
    try:
        s = jax.devices()[0].memory_stats() or {}
    except Exception:  # backend without memory_stats
        s = {}
    if "bytes_in_use" in s:
        g = 2**30
        parts.append(f"GPU: in_use={s['bytes_in_use'] / g:.2f} "
                     f"peak={s.get('peak_bytes_in_use', 0) / g:.2f} "
                     f"limit={s.get('bytes_limit', 0) / g:.2f} "
                     f"largest_free={s.get('largest_free_block_bytes', 0) / g:.2f} GiB")
    try:
        with open("/proc/self/status") as f:
            hwm = next(int(l.split()[1]) for l in f if l.startswith("VmHWM:"))
        parts.append(f"host VmHWM={hwm / 2**20:.2f} GiB")
    except (OSError, StopIteration):
        pass
    return "; ".join(parts)


def trim_wavelength_grid(wavelengths, element):
    """Trim the catalog wavelength grid to the element's band.

    Parameters
    ----------
    wavelengths : ndarray [N_wl]
        Full catalog wavelength grid in Angstroms.
    element : DispersingElement
        Sets the band: [9000, 20000] A grism, [7500, 18500] A prism.

    Returns
    -------
    wavelengths_trimmed : ndarray [N_trim]
        Trimmed wavelengths in Angstroms.
    wl_mask : ndarray [N_wl] bool
        Boolean mask into the original wavelength array.
    dlam_angstroms : float
        Wavelength spacing in Angstroms.
    """
    wl_min_ang = element.lam_min * 1e4
    wl_max_ang = element.lam_max * 1e4
    wl_mask = (wavelengths >= wl_min_ang) & (wavelengths <= wl_max_ang)
    wavelengths_trimmed = wavelengths[wl_mask]
    dlam_angstroms = float(wavelengths_trimmed[1] - wavelengths_trimmed[0])
    return wavelengths_trimmed, wl_mask, dlam_angstroms


# Catalog SED sanity limit. Empirically, the Galacticus catalog
# `catalogs_padded` has p99.999 max(SED) ~ 9e-15, with a 31-order-of-magnitude
# gap to a handful of pathological SEDs containing isolated single-bin spikes
# (e.g. sim_071/sed[555] = 3.5e28). Those spikes overflow float32 during the
# galaxy disperser's FFT convolution and produce NaN/Inf along the source's
# spectral trace. This threshold is far above any plausible physical SED in
# the existing catalog and below the smallest known pathological value.
_GALAXY_SED_VALUE_LIMIT = 1e-12


def check_psf_payloads(psf_payloads, expected=None, detector=""):
    """Require one PSF grid geometry for every order (and SCA) of a run.

    ``expected`` is ``(psf_grid.shape, oversample)`` of the run's first PSF
    payload (``setup_pipeline`` records it as ``pipeline["psf_geometry"]``);
    None takes the first payload in ``psf_payloads``. The run relies on it:
    the galaxy stamp size (``galaxy_npix * oversample``) and the warmup
    shapes are fixed from the first payload, and one compiled program per
    order serves every SCA only while the shapes agree. A cache with another
    stamp size, node count or wavelength grid (e.g. regenerated with a
    different STPSF version or FOV) would otherwise recompile per SCA and
    silently change the FFT size of the galaxy convolution.

    Returns the geometry; raises ValueError naming the offending payload.
    """
    for order, payload in psf_payloads.items():
        geometry = (tuple(int(n) for n in payload["psf_grid"].shape),
                    int(payload["oversample"]))
        if expected is None:
            expected = geometry
        elif geometry != expected:
            raise ValueError(
                f"PSF payload for {detector or 'this SCA'} order {order} has "
                f"psf_grid shape {geometry[0]}, oversample {geometry[1]}; the "
                f"run was set up with shape {expected[0]}, oversample "
                f"{expected[1]}. All PSF caches of one run must share the "
                f"grid geometry (stamp size, spatial nodes, wavelengths, "
                f"oversampling): regenerate the odd cache with the same "
                f"settings or run it separately.")
    return expected


def make_order_fori_fns(psf_payloads, optical_payloads, sensitivities,
                        wavelengths_jax, dlam_angstroms, orders, *,
                        deposit=DEFAULT_DEPOSIT, sed_rebin=1,
                        hoist_star_psf=DEFAULT_HOIST_STAR_PSF,
                        psf_geometry=None, detector="",
                        segment=None, galaxy_npix_os=None,
                        accumulate=None):
    """Build the batched star and galaxy fori functions for every order.

    ``accumulate`` (opt-in, ``roman_disperser.accumulate``): ``"window"``
    returns batch functions with the same interface that render per-source
    windows and add them in a fixed order; ``"tiled"`` returns
    ``accumulate.TiledDisperser`` objects instead (one per kind and order;
    driven by :func:`disperse_order_sources`). Both combine with
    ``segment`` (segment renderer) or the deposit; ``galaxy_npix_os`` is
    required. A mode, or ``{kind: mode}`` (:func:`resolve_accumulate`).

    ``segment`` (from :func:`resolve_segment_render`; nodes per kind and
    order, or the older per-order form for both kinds) switches the
    (kind, order) pairs it lists to the trace-aligned segment render
    (``roman_disperser.segment_render``; ``deposit`` and ``hoist_star_psf``
    then do not apply to those orders); ``galaxy_npix_os`` is required with
    it. The segment plans are built per (SCA, order) from the trace
    geometry, so SCAs whose plans differ compile separately.

    Shared by ``process_pointing`` and ``run_warmup`` so both compile the
    same programs. ``deposit``, ``sed_rebin`` and ``hoist_star_psf`` are
    the deposit options (see ``setup_pipeline``); ``sed_rebin`` is one
    factor for every order or ``{order: factor}``.

    Returns
    -------
    star_fori_fns, galaxy_fori_fns : dict order -> callable
    """
    fns = {"star": {}, "galaxy": {}}
    wl_np = np.asarray(wavelengths_jax)
    for order in orders:
        rebin = sed_rebin[order] if isinstance(sed_rebin, dict) else sed_rebin
        for kind in ("star", "galaxy"):
            n_nodes = segment_nodes_for(segment, kind, order)
            mode = accumulate_for(accumulate, kind)
            if mode is not None:
                (fns[kind][order],) = _accumulate_fns(
                    mode, psf_payloads[order], optical_payloads[order],
                    sensitivities[order], wavelengths_jax, dlam_angstroms,
                    rebin, deposit=deposit, hoist_star_psf=hoist_star_psf,
                    n_nodes=n_nodes,
                    psf_at=None if segment is None else segment["psf_at"],
                    galaxy_npix_os=galaxy_npix_os, kinds=(kind,))
            elif n_nodes is not None:
                plan = segrender.make_segment_plan(
                    psf_payloads[order], optical_payloads[order], n_nodes,
                    kind, galaxy_npix=galaxy_npix_os,
                    psf_at=segment["psf_at"],
                    wl_range=(float(wl_np.min()), float(wl_np.max())))
                make = (segrender.make_batched_star_segment if kind == "star"
                        else segrender.make_batched_galaxy_segment)
                fns[kind][order] = make(
                    psf_payloads[order], optical_payloads[order],
                    sensitivities[order], wavelengths_jax, dlam_angstroms,
                    plan, sed_rebin=rebin)
            elif kind == "star":
                sd_fn = star_disperser.make_star_disperser(
                    psf_payloads[order], optical_payloads[order],
                    deposit=deposit, hoist_psf=hoist_star_psf,
                )
                fns[kind][order] = make_batched_star_fori(
                    sd_fn, sensitivities[order],
                    wavelengths_jax, dlam_angstroms, sed_rebin=rebin,
                )
            else:
                gd_fn = galaxy_disperser.make_galaxy_disperser(
                    psf_payloads[order], optical_payloads[order],
                    deposit=deposit,
                )
                fns[kind][order] = make_batched_galaxy_fori(
                    gd_fn, sensitivities[order],
                    wavelengths_jax, dlam_angstroms, sed_rebin=rebin,
                )
    return fns["star"], fns["galaxy"]


def _accumulate_fns(mode, psf_payload, optical_payload, sens, wavelengths_jax,
                    dlam_angstroms, rebin, *, deposit, hoist_star_psf,
                    n_nodes, psf_at, galaxy_npix_os,
                    kinds=("star", "galaxy")):
    """Dispersers of one order for ``--accumulate``, one per kind in
    ``kinds`` (default: star, galaxy)."""
    if mode not in accum.ACCUMULATE_MODES:
        raise ValueError(f"accumulate must be one of {accum.ACCUMULATE_MODES}"
                         f", got {mode!r}")
    wl_dep = np.asarray(rebin_counts(wavelengths_jax, wavelengths_jax,
                                     rebin)[1])
    # vmap the sources of a group on accelerators; on CPU lax.map is
    # faster (XLA:CPU gains nothing from the vectorised program).
    vectorize = jax.default_backend() != "cpu"
    fns = []
    for kind in kinds:
        plan = accum.make_window_plan(
            psf_payload, optical_payload, kind, wl_dep,
            renderer="deposit" if n_nodes is None else "segment",
            deposit=deposit, n_nodes=n_nodes, galaxy_npix=galaxy_npix_os,
            psf_at=psf_at or "source", vectorize=vectorize)
        if mode == "tiled":
            fns.append(accum.TiledDisperser(
                psf_payload, optical_payload, sens, wavelengths_jax,
                dlam_angstroms, plan, sed_rebin=rebin,
                hoist_psf=hoist_star_psf))
        elif kind == "star":
            fns.append(accum.make_batched_star_window(
                psf_payload, optical_payload, sens, wavelengths_jax,
                dlam_angstroms, plan, sed_rebin=rebin,
                hoist_psf=hoist_star_psf))
        else:
            fns.append(accum.make_batched_galaxy_window(
                psf_payload, optical_payload, sens, wavelengths_jax,
                dlam_angstroms, plan, sed_rebin=rebin))
    return tuple(fns)


def disperse_order_sources(fn, kind, spectra, xsca, ysca, output, batch_size,
                           sersic_params=None, npix=None, accumulate=None):
    """Add one order's stars or galaxies to ``output`` with ``fn`` from
    :func:`make_order_fori_fns`. With ``accumulate`` set the sources are
    first sorted by :func:`roman_disperser.accumulate.canonical_order`, so
    the frame does not depend on the catalogue order."""
    if isinstance(fn, accum.TiledDisperser):
        if kind == "star":
            return fn.stars(spectra, xsca, ysca, output)
        return fn.galaxies(spectra, xsca, ysca, sersic_params, npix, output)
    if accumulate is not None:
        c = accum.canonical_order(xsca, ysca, spectra,
                                  sersic_params if kind == "galaxy" else ())
        spectra, xsca, ysca = spectra[c], xsca[c], ysca[c]
        if sersic_params is not None:
            sersic_params = tuple(np.asarray(p)[c] for p in sersic_params)
    if kind == "star":
        return disperse_batched_stars(fn, spectra, xsca, ysca, output,
                                      batch_size)
    return disperse_batched_sersic_galaxies(fn, spectra, xsca, ysca,
                                            sersic_params, npix, output,
                                            batch_size)


def sim_array_key(sim):
    """Zarr key of the galaxy-SED array for one ``sim`` metadata value.

    Two naming schemes exist in the wild:

    - integer ``sim`` (catalogs from ``build_source_catalog.py``, e.g.
      ``catalogs_padded``): ``galaxy_seds/sim_NNN``, zero-padded to 3 digits;
    - string ``sim`` (newer upstream catalogs, e.g. ``20260917-xmm_lss``,
      where ``sim`` is a Galacticus file name such as
      ``romanUNIT-d601_625_16sqDeg.hdf5``): ``galaxy_seds/sim_<name>``
      verbatim.
    """
    if isinstance(sim, (int, np.integer)):
        return f"galaxy_seds/sim_{int(sim):03d}"
    return f"galaxy_seds/sim_{sim}"


# Galaxy SED store layouts: metadata column that names the array, function
# from that column's value to the array key, and metadata column giving the
# row inside that array.
#   "sim"     -- build_source_catalog.py: galaxy_seds/sim_NNN, one per
#                Galacticus sim; every array spans the whole field. Upstream
#                catalogs name them by string instead (see sim_array_key).
#   "healpix" -- scripts/healpix_repartition_seds.py: galaxy_seds/hp_<uniq>,
#                one per NESTED HEALPix pixel (MOC UNIQ key), so a cone
#                touches only a few arrays. Declared by the galaxy_seds
#                group attribute layout="healpix"; absent means "sim".
_GALAXY_SED_LAYOUTS = {
    "sim": ("sim", sim_array_key, "sed_index"),
    "healpix": ("hp_uniq", lambda uniq: f"galaxy_seds/hp_{int(uniq)}", "hp_row"),
}


def galaxy_sed_layout(store):
    """Return the galaxy SED layout of an opened catalog store ("sim"/"healpix")."""
    layout = store["galaxy_seds"].attrs.get("layout", "sim")
    if layout not in _GALAXY_SED_LAYOUTS:
        raise ValueError(f"Unknown galaxy_seds layout {layout!r}")
    return layout


def _place_group_seds(spectra, galaxy_meta, group, seds_trimmed,
                      bad_galaxies):
    """Scrub one group's trimmed SEDs and place them, scaled, into
    ``spectra`` at the group's rows of ``galaxy_meta``."""
    scales = group["flux_scale"].values.astype(np.float32)

    # Scrub catalog SED corruption: zero any non-finite or out-of-range
    # bins. Only flagged bins are zeroed; the rest of the SED is preserved.
    # Reported by (sim, sed_index), the source-template identity, which
    # both layouts carry in the metadata.
    bad_mask = ~np.isfinite(seds_trimmed) | (
        np.abs(seds_trimmed) > _GALAXY_SED_VALUE_LIMIT
    )
    if bad_mask.any():
        sims = group["sim"].values
        sed_idx = group["sed_index"].values
        for j in range(len(group)):
            row_bad = bad_mask[j]
            if row_bad.any():
                bad_galaxies.append((
                    sims[j], int(sed_idx[j]), int(row_bad.sum()),
                    float(np.abs(seds_trimmed[j, row_bad]).max()),
                ))
        seds_trimmed = np.where(bad_mask, 0.0, seds_trimmed)

    # Scale and place into output array (preserving original row order)
    iloc_positions = [galaxy_meta.index.get_loc(idx) for idx in group.index]
    for j, pos in enumerate(iloc_positions):
        spectra[pos] = seds_trimmed[j] * scales[j]


def _n_cpus():
    """CPUs this process may use: the affinity mask (the Slurm allocation)
    on Linux, the CPU count where there is no affinity call (macOS)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def load_galaxy_seds(store, galaxy_meta, wl_mask, n_threads=1):
    """Load galaxy SEDs from Zarr, grouping by array for efficient I/O.

    Two store layouts are supported (see ``_GALAXY_SED_LAYOUTS``):

    - ``sim``: group by ``sim`` and read the needed ``sed_index`` rows of
      each ``galaxy_seds/sim_NNN`` array (scattered inner-chunk reads).
    - ``healpix``: group by ``hp_uniq`` and read each needed
      ``galaxy_seds/hp_<uniq>`` pixel **whole**, then select ``hp_row``.
      One large sequential read per pixel is much faster on the S3-backed
      mount than many ~50 ms per-chunk requests, and pixels are sized
      (~0.5 GB compressed) so that whole reads stay cheap. Re-reads from
      other SCAs of the same pointing hit the OS page cache.

    Parameters
    ----------
    store : zarr.Group
        Opened Zarr store.
    galaxy_meta : pandas.DataFrame
        Subset of metadata for galaxies only (must have 'sim', 'sed_index',
        'flux_scale' columns, plus 'hp_uniq', 'hp_row' for the healpix
        layout). Row order is preserved.
    wl_mask : ndarray bool
        Boolean mask for trimming wavelengths.

    Returns
    -------
    spectra : ndarray [N_galaxies, N_wl_trimmed] float32
        Galaxy SEDs scaled by flux_scale, in row order matching galaxy_meta.
    """
    n_galaxies = len(galaxy_meta)
    n_wl = int(wl_mask.sum())
    spectra = np.zeros((n_galaxies, n_wl), dtype=np.float32)

    layout = galaxy_sed_layout(store)
    group_col, array_key, row_col = _GALAXY_SED_LAYOUTS[layout]

    bad_galaxies = []  # (sim, sed_index, n_bins, max_val)

    groups = list(galaxy_meta.groupby(group_col))

    def read_group(item):
        key_val, group = item
        arr = store[array_key(key_val)]
        indices = group[row_col].values
        if layout == "healpix":
            seds_full = np.asarray(arr[:])[indices]  # whole-pixel read
        else:
            seds_full = np.array(arr[indices])  # [N_group, N_wl_full]
        return seds_full[:, wl_mask]

    # Read and decompress the arrays in parallel threads (the Blosc decode
    # releases the GIL); the results are consumed in group order, so the
    # output is identical to a sequential read.
    from concurrent.futures import ThreadPoolExecutor
    # Default 1: process_pointing calls this from a background thread while
    # the main thread feeds the GPU, and more decode threads starve it (see
    # the zarr/Blosc thread limits at the top of this script).
    if n_threads is None:
        n_threads = _n_cpus()
    n_threads = max(1, min(len(groups), int(n_threads), 8))
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        trimmed = pool.map(read_group, groups)
        for (key_val, group), seds_trimmed in zip(groups, trimmed):
            _place_group_seds(spectra, galaxy_meta, group, seds_trimmed,
                              bad_galaxies)

    if bad_galaxies:
        bad_total = sum(n for _, _, n, _ in bad_galaxies)
        # Deduplicate by (sim, sed_index) — same SED may appear multiple times
        # via RA padding replication.
        unique = {(s, i): (s, i, n, m) for s, i, n, m in bad_galaxies}
        print(f"  WARNING: scrubbed {bad_total} pathological SED bins in "
              f"{len(unique)} unique catalog SED template(s):")
        for s, i, n, m in sorted(unique.values()):
            print(f"    {sim_array_key(s).removeprefix('galaxy_seds/')}/sed[{i}]: {n} bin(s) zeroed, "
                  f"max abs value was {m:.3e}")

    return spectra


# ---------------------------------------------------------------------------
# Pipeline setup
# ---------------------------------------------------------------------------

def check_psf_caches_exist(sca_list, element, psf_cache_dir, spatial_grid):
    """Raise now, not after the catalog and compiles, if a PSF cache is missing."""
    for sca in sca_list:
        for fname in dict.fromkeys(element.stpsf_filters.values()):
            psf_model.find_psf_cache_file(
                psf_cache_dir, f"WFI{sca:02d}", fname,
                wavelengths=elements.psf_cache_wavelengths(element),
                spatial_grid=spatial_grid, warn=False)


def setup_pipeline(
    sca_list,
    *,
    catalog_dir=None,
    sensitivity_dir=None,
    optical_model_path=None,
    psf_cache_dir=None,
    psf_grid=None,
    psf_grid_bounds=None,
    element=None,
    optical_model_version=None,
    star_batch_size=1000,
    galaxy_batch_size=100,
    galaxy_npix=30,
    source_cuts=None,
    deposit=None,
    rebin_dlam=None,
    hoist_star_psf=None,
    order_mag_limits=None,
    segment_render=None,
    segment_psf_at="source",
    accumulate=None,
    verbose=True,
):
    """One-time setup: load model, catalog, optical payloads, sensitivities.

    Loads lightweight data that can be shared across pointings.  PSF loading,
    disperser construction, and JIT compilation are deferred to
    ``process_pointing`` (per-SCA) to keep memory bounded.  The JAX
    compilation cache (set at module level) avoids recompilation across
    pointings.

    Parameters
    ----------
    sca_list : list of int
        SCA numbers to prepare (1-18).
    catalog_dir, sensitivity_dir, optical_model_path, psf_cache_dir : str, optional
        Override default data paths.
    element : str or DispersingElement, optional
        Dispersing element to simulate (default: grism). Picks the orders,
        band, default data paths, and STPSF filters; the loaded optical
        model is validated against it.
    star_batch_size : int
        Number of stars per JIT batch (default: 1000).
    galaxy_batch_size : int
        Number of galaxies per JIT batch (default: 100).
    galaxy_npix : int
        Sersic image size in native pixels (default: 30).
        Oversampled size is ``galaxy_npix * oversample``.
    source_cuts : list of dict, optional
        Declarative row selection applied right after loading the catalog
        (see ``_CUT_OPS``). None keeps every row.
    deposit : {"floor", "interp"}, optional
        Deposit scheme (``star_disperser.deposit_binned``); None gives
        ``DEFAULT_DEPOSIT`` ("interp"). "interp" is the exact box-overlap
        deposit: no sub-pixel quantisation of positions, no continuum
        ripple, nonzero position gradients, at ~1.7x the deposit cost for
        the same wavelength sampling. "floor" is the historical deposit
        (the scheme the golden frames are blessed with).
    rebin_dlam : float, dict or "none", optional
        Rebin the counts to this spacing in A before the deposit
        (``pipeline.rebin_counts``; must be an integer multiple of the
        catalog spacing), either for every order or per order as
        ``{order: spacing}`` (orders left out are not rebinned). None gives
        ``DEFAULT_REBIN_DLAM`` (``{"0": 40, "1": 4, "2": 2}``, see
        :func:`resolve_rebin_dlam`); ``"none"`` keeps the catalog spacing
        (the historical setting). With ``deposit="interp"``, ``{"0": 4, "1": 4,
        "2": 2}`` costs about the same as the floor deposit at 2 A and is
        ~100x more accurate; 4 A in order 2 is 0.73 px and blurs narrow
        lines by up to 5 % of their peak. Order 0 (~270 A/px) can take
        40 A with interp: continuum within 1e-3 of peak, narrow-line
        centroids within 0.06 px, star cost ~1/6 of 4 A (galaxies ~1/2.5,
        bounded by the per-galaxy PSF convolution).
    hoist_star_psf : bool, optional
        Phase-bin the PSF grid once per (SCA, order) for the star path
        (``make_star_disperser(hoist_psf=True)``): ~1.35x faster stars,
        +1 PSF grid of device memory per order. None gives
        ``DEFAULT_HOIST_STAR_PSF`` (True).
    order_mag_limits : dict, optional
        Per-order brightness cut ``{order: AB mag}`` on the F158 column
        (maggies, for stars and galaxies alike): in a limited order only
        sources with F158 AB mag <= limit are dispersed (non-positive or NaN
        flux is cut). Orders left out are not cut; None cuts nothing. Applied
        per SCA after the on-detector selection; recorded as ``ORDMAG<o>``
        header cards, ``order_mag_limits`` in the meta YAML and the skipped
        counts in ``source_counts``. Meant for the faint grism orders 0 and 2.
    segment_render : int or dict, optional
        Opt-in trace-aligned segment render (``roman_disperser.segment_render``):
        number of wavelength nodes for every order, or ``{order: n_nodes}``
        (orders left out or None keep the deposit), ``"auto"`` (the
        ``roman_disperser.render_strategy`` table per backend, source kind
        and order), or ``{"star": ..., "galaxy": ...}`` with any of these per
        source kind. None (default) = the production deposit everywhere.
        Recorded as ``SEGNODE<o>`` (``SEGSTR<o>`` / ``SEGGAL<o>`` when the
        kinds differ) / ``SEGPSFAT`` header cards and ``segment_render`` in
        the meta YAML.
    accumulate : {None, "window", "tiled", "auto"} or dict
        Opt-in per-source windows with a deterministic frame sum
        (``roman_disperser.accumulate``), or ``{kind: mode}``; None
        (default) = the production loop. Header card ``ACCUM``, meta
        ``accumulate``.
    segment_psf_at : {"source", "landing"}
        PSF lookup position of the segment render (default "source", as
        the deposit; "landing" = each node's trace position).
    verbose : bool
        Print progress information.

    Returns
    -------
    pipeline : dict
        Contains all shared state for ``process_pointing``.
    """
    timings = {}
    t_total = time.time()

    def log(msg):
        if verbose:
            print(msg)

    element = elements.get_element(element)
    log(f"Dispersing element: {element.name} "
        f"(orders {list(element.orders)}, "
        f"{element.lam_min}-{element.lam_max} um)")

    catalog_dir, sensitivity_dir, optical_model_path, psf_cache_dir = \
        resolve_paths(catalog_dir, sensitivity_dir,
                      optical_model_path, psf_cache_dir, element=element,
                      optical_model_version=optical_model_version)
    psf_spatial_grid = psf_model.make_spatial_grid(psf_grid, psf_grid_bounds)
    check_psf_caches_exist(sca_list, element, psf_cache_dir, psf_spatial_grid)

    # -- Load & validate catalog ---------------------------------------------
    log("Loading catalog...")
    t0 = time.time()
    meta, store, wavelengths_full = load_catalog(catalog_dir)
    timings["load_catalog"] = time.time() - t0
    n_stars = int((meta["type"] == "PSF").sum())
    n_galaxies = int((meta["type"] == "SER").sum())
    log(f"  {len(meta)} sources ({n_stars} stars, {n_galaxies} galaxies) "
        f"in {timings['load_catalog']:.2f}s")
    n_catalog_rows = len(meta)
    if source_cuts:
        log("Applying source cuts...")
    meta, source_cuts_summary = apply_source_cuts(meta, source_cuts, log=log)

    log("Validating catalog...")
    validate_catalog(meta, store, wavelengths_full, element)

    # -- Trim wavelength grid ------------------------------------------------
    wavelengths_ang, wl_mask, dlam_angstroms = trim_wavelength_grid(
        wavelengths_full, element
    )
    wavelengths_um = (wavelengths_ang / 1e4).astype(np.float32)
    wavelengths_jax = jnp.array(wavelengths_um)
    n_wavelength = len(wavelengths_um)
    log(f"Wavelength grid: {element.lam_min}-{element.lam_max} um, "
        f"{dlam_angstroms:.1f} A spacing, {n_wavelength} samples")
    deposit = DEFAULT_DEPOSIT if deposit is None else deposit
    if deposit not in star_disperser.DEPOSIT_MODES:
        raise ValueError(f"deposit must be one of "
                         f"{star_disperser.DEPOSIT_MODES}, got {deposit!r}")
    hoist_star_psf = resolve_hoist_star_psf(hoist_star_psf)
    sed_rebin = sed_rebin_factors(
        dlam_angstroms,
        resolve_rebin_dlam(rebin_dlam, element.orders, dlam_angstroms),
        element.orders)
    log(f"Deposit: {deposit}, count rebinning "
        + ", ".join(f"order {o}: {f * dlam_angstroms:.1f} A"
                    for o, f in sed_rebin.items())
        + f", star PSF hoist: {bool(hoist_star_psf)}")
    def _has_auto(v):
        return v == "auto" or (isinstance(v, dict) and "auto" in v.values())
    auto_selection = None
    if _has_auto(segment_render) or _has_auto(accumulate):
        auto_selection = f"{jax.default_backend()} x{jax.device_count()}"
    segment = resolve_segment_render(segment_render, element.orders,
                                     segment_psf_at)
    accumulate = resolve_accumulate(accumulate, element.orders)
    if auto_selection or segment is not None or accumulate is not None:
        log(("Auto selection for " + auto_selection + ": "
             if auto_selection else "Render: ")
            + describe_render(segment, accumulate, element.orders)
            + (f", segment PSF at {segment['psf_at']}" if segment else ""))
    if accumulate is not None:
        log("Accumulation: per-source windows for "
            + ", ".join(f"{k} ({m})" for k, m in accumulate.items() if m)
            + " (deterministic frame sum)")
        if (jax.default_backend() != "cpu" and GPU_DETERMINISTIC_FLAG
                not in os.environ.get("XLA_FLAGS", "")):
            log(f"  Note: on GPU the frame sum is fixed, but the galaxy shape "
                f"warp is still a duplicate-index scatter (atomics; ~2e-10 "
                f"of peak run to run). For bit-identical frames set "
                f"XLA_FLAGS={GPU_DETERMINISTIC_FLAG} (no cost in window "
                f"mode on an L40S).")
    order_mag_limits = order_mag_limits_by_order(order_mag_limits,
                                                 element.orders)
    if order_mag_limits:
        log("Per-order brightness cut (F158 AB mag <= limit): "
            + ", ".join(f"order {o}: {m:g}"
                        for o, m in order_mag_limits.items()))

    # -- Load full star SED array (trimmed) ----------------------------------
    log("Loading star SED templates...")
    t0 = time.time()
    star_seds_all = np.array(store["star_seds"])[:, wl_mask].astype(np.float32)
    timings["load_star_seds"] = time.time() - t0
    log(f"  {star_seds_all.shape[0]} templates, "
        f"{star_seds_all.nbytes / 1e6:.1f} MB "
        f"in {timings['load_star_seds']:.2f}s")

    # -- Optical model -------------------------------------------------------
    log("Loading optical model...")
    model = RomanOpticalModel(config_file=str(optical_model_path))
    elements.validate_against_model(element, model)

    # -- Per-SCA setup: optical payloads and sensitivity curves ---------------
    # PSFs, dispersers, and JIT compilation are deferred to process_pointing
    # so that only one SCA's compiled functions live in memory at a time.
    log(f"Setting up {len(sca_list)} SCAs...")
    sca_data = {}

    # Determine oversample from first PSF payload
    # (all PSF payloads use the same oversample)
    first_psf = psf_model.get_or_make_psf_payload(
        detector=f"WFI{sca_list[0]:02d}", order="1",
        wavelengths=elements.psf_cache_wavelengths(element),
        stpsf_filter=element.stpsf_filters["1"],
        spatial_grid=psf_spatial_grid,
        cache_dir=str(psf_cache_dir), verbose=False,
    )
    oversample = int(first_psf["oversample"])
    psf_geometry = check_psf_payloads({"1": first_psf})
    galaxy_npix_os = galaxy_npix * oversample
    log(f"  PSF oversample: {oversample}x, "
        f"galaxy image: {galaxy_npix}px native = {galaxy_npix_os}px oversampled")

    for sca_num in sca_list:
        detector_name = f"WFI{sca_num:02d}"
        log(f"\n  SCA {sca_num} ({detector_name}):")

        # Optical payloads (small — polynomial coefficients)
        optical_payloads = {
            order: omj.make_sca_payload(model, sca=sca_num, order=order)
            for order in element.orders
        }

        # Sensitivity curves (tiny — one array per order)
        sensitivities = load_sensitivities(
            sensitivity_dir, sca_num, wavelengths_um, element.orders,
        )

        sca_data[sca_num] = {
            "optical_payloads": optical_payloads,
            "sensitivities": sensitivities,
        }

    timings["setup_total"] = time.time() - t_total
    log(f"\nSetup complete in {timings['setup_total']:.1f}s")

    return {
        "model": model,
        "element": element,
        "meta": meta,
        "store": store,
        "star_seds_all": star_seds_all,
        "wl_mask": wl_mask,
        "wavelengths_um": wavelengths_um,
        "wavelengths_ang": wavelengths_ang,
        "wavelengths_jax": wavelengths_jax,
        "dlam_angstroms": dlam_angstroms,
        "sca_list": sca_list,
        "sca_data": sca_data,
        "psf_cache_dir": str(psf_cache_dir),
        "psf_spatial_grid": psf_spatial_grid,
        # Which delivery actually loaded -- provenance for header + meta
        "optical_model_file": Path(optical_model_path).name,
        "star_batch_size": star_batch_size,
        "galaxy_batch_size": galaxy_batch_size,
        "galaxy_npix": galaxy_npix,
        "galaxy_npix_os": galaxy_npix_os,
        "deposit": deposit,
        "sed_rebin": sed_rebin,
        "hoist_star_psf": bool(hoist_star_psf),
        "order_mag_limits": order_mag_limits,
        "segment_render": segment,
        "accumulate": accumulate,
        "auto_selection": auto_selection,
        "oversample": oversample,
        "psf_geometry": psf_geometry,
        "n_catalog_rows": n_catalog_rows,
        "source_cuts": source_cuts_summary,
        "timings": timings,
    }


# ---------------------------------------------------------------------------
# Per-pointing processing
# ---------------------------------------------------------------------------

def _manifest_rows(sca_num, orders, order_masks_sel, cone_indices,
                   is_star_sel, xsca_np, ysca_np, meta_cone, meta_cone_reset):
    """Source-manifest rows of one SCA, one per source and order on it.

    Returned as column chunks (one dict of arrays per order with sources),
    which ``process_pointing`` concatenates into the manifest table. Built
    column-wise: a per-row ``.iloc`` loop cost ~10 s per dense SCA.
    """
    chunks = []
    for order in orders:
        omask = order_masks_sel[order]
        if not omask.any():
            continue
        sel_cone_idx = cone_indices[omask]
        n_rows = len(sel_cone_idx)
        rows = meta_cone_reset.iloc[sel_cone_idx]
        chunks.append({
            "catalog_index": np.asarray(
                meta_cone.index[sel_cone_idx], dtype=np.int64),
            "sca": np.full(n_rows, sca_num, dtype=np.int64),
            "order": np.full(n_rows, order, dtype=object),
            "type": np.where(is_star_sel[omask], "PSF", "SER").astype(object),
            "xsca": np.asarray(xsca_np)[omask].astype(np.float64),
            "ysca": np.asarray(ysca_np)[omask].astype(np.float64),
            **{c: rows[c].to_numpy(dtype=np.float64)
               for c in ("ra", "dec", "flux_scale", "F158")},
        })
    return chunks


def _select_sca_sources(optical_payloads, xfpa, yfpa, element,
                        order_mag_limits=None, mag_cone=None):
    """Per-order on-detector selection of one SCA, then the brightness cut.

    Shared by the render path (``select_and_load`` in ``process_pointing``)
    and ``_kept_sca_records``, so a kept SCA's records use the same sources.
    ``order_mag_limits`` ({order: AB mag}) ANDs ``mag_cone <= limit`` into
    the limited orders' masks; a source cut from every order leaves
    ``any_mask``.

    Returns ``order_masks, any_mask, mag_skipped``; ``mag_skipped`` is None
    without a cut (or with no source on the detector), else
    {order: bool [N]} of the sources the cut removed.
    """
    order_masks, any_mask = select_sources_per_order(
        optical_payloads, xfpa, yfpa,
        element.orders, element.lam_min, element.lam_max,
    )
    mag_skipped = None
    if order_mag_limits and np.asarray(any_mask).any():
        order_masks, mag_skipped = apply_order_mag_limits(
            order_masks, mag_cone, order_mag_limits)
        any_mask = np.zeros(len(mag_cone), dtype=bool)
        for order in element.orders:
            any_mask |= order_masks[order]
    return order_masks, any_mask, mag_skipped


def _add_mag_cut_counts(counts, mag_skipped, order_mag_limits, is_star,
                        is_galaxy):
    """Add ``stars_mag_cut`` / ``galaxies_mag_cut`` to each limited order."""
    if mag_skipped is None:
        return
    for order in order_mag_limits:
        sk = mag_skipped[order]
        counts[order]["stars_mag_cut"] = int((sk & is_star).sum())
        counts[order]["galaxies_mag_cut"] = int((sk & is_galaxy).sum())


def _kept_sca_records(sca_num, optical_payloads, element, xfpa, yfpa,
                      is_star, meta_cone, meta_cone_reset,
                      order_mag_limits=None, mag_cone=None):
    """Source counts and manifest rows of an SCA whose FITS is kept.

    Same selection (including any per-order brightness cut) and SCA
    coordinates as the render path in ``process_pointing``, without
    rendering.
    """
    counts = {order: {"stars": 0, "galaxies": 0} for order in element.orders}
    order_masks, any_mask, mag_skipped = _select_sca_sources(
        optical_payloads, xfpa, yfpa, element, order_mag_limits, mag_cone)
    is_galaxy = (meta_cone_reset["type"] == "SER").values
    _add_mag_cut_counts(counts, mag_skipped, order_mag_limits, is_star,
                        is_galaxy)
    any_mask_np = np.asarray(any_mask)
    if not any_mask_np.any():
        return counts, []
    xsca_all, ysca_all = omj.fpa_to_sca(
        optical_payloads["1"], xfpa[any_mask], yfpa[any_mask],
    )
    is_star_sel = is_star[any_mask_np]
    is_galaxy_sel = is_galaxy[any_mask_np]
    order_masks_sel = {
        order: np.asarray(order_masks[order])[any_mask_np]
        for order in element.orders
    }
    for order in element.orders:
        omask = order_masks_sel[order]
        counts[order]["stars"] = int((omask & is_star_sel).sum())
        counts[order]["galaxies"] = int((omask & is_galaxy_sel).sum())
    rows = _manifest_rows(
        sca_num, element.orders, order_masks_sel, np.where(any_mask_np)[0],
        is_star_sel, np.asarray(xsca_all), np.asarray(ysca_all),
        meta_cone, meta_cone_reset,
    )
    return counts, rows


def process_pointing(
    pipeline,
    pointing_ra,
    pointing_dec,
    pointing_pa,
    output_dir,
    *,
    cone_radius=0.6,
    exptime=190.22,
    pointing_key=None,
    seed=0,
    verbose=True,
    extra_headers=None,
    extra_meta=None,
    output_prefix=None,
    force=False,
    return_outputs=True,
):
    """Process a single pointing: select sources, generate spectra, disperse.

    Parameters
    ----------
    pipeline : dict
        From ``setup_pipeline``.
    pointing_ra, pointing_dec, pointing_pa : float
        Telescope pointing in degrees.
    output_dir : str or Path
        Output directory for this pointing.  Created if needed.
    cone_radius : float
        Cone search radius in degrees (default: 0.6).
    exptime : float
        Exposure time in seconds (default: 190.22).
    pointing_key : jax.random.key or None
        JAX RNG key for this pointing.  Split into per-SCA keys.
    seed : int
        Top-level seed (stored in FITS header for provenance).
    verbose : bool
        Print progress information.
    extra_headers : dict, optional
        Additional FITS header cards as ``{keyword: (value, comment)}``.
        Written to the primary HDU of each per-SCA FITS file.
    extra_meta : dict, optional
        Additional fields to include in the per-pointing metadata YAML.
    output_prefix : str, optional
        Leading tag on every output filename
        (``<prefix>_<dirname>_detSCA05.fits`` etc.). Default: the element
        name — ``grism`` for grism runs (unchanged historical naming),
        ``prism`` for prism runs.

    return_outputs : bool
        Return the per-SCA MODEL arrays (default True; quick mode uses
        them). Batch mode passes False, so nothing beyond the mosaic's host
        copies is kept across SCAs.

    Returns
    -------
    sca_outputs : dict mapping sca (int) -> np.ndarray [4088, 4088], or None
        The MODEL of each SCA rendered in this call, as host (NumPy)
        arrays; None with ``return_outputs=False``.
    """
    t_total = time.time()

    def log(msg):
        if verbose:
            print(msg)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meta = pipeline["meta"]
    element = pipeline["element"]
    prefix = f"{output_prefix or element.name}_{output_dir.name}"

    sca_list = pipeline["sca_list"]
    star_batch_size = pipeline["star_batch_size"]
    # Deposit options (setup_pipeline sets them; a hand-built pipeline dict
    # without them gets the defaults: floor, no rebinning, no hoist).
    deposit = pipeline.get("deposit", DEFAULT_DEPOSIT)
    sed_rebin = pipeline.get("sed_rebin") or {o: 1 for o in element.orders}
    hoist_star_psf = bool(pipeline.get("hoist_star_psf", False))

    # Element + delivery provenance goes on every product (header + meta YAML)
    extra_headers = {
        "OPTELEM": (element.name, "Dispersing element"),
        "OPTMODEL": (pipeline["optical_model_file"],
                     "Optical-model delivery file"),
        "SRCCUTN": (len(pipeline["source_cuts"]),
                    "Number of source_cuts rules applied"),
        "DEPOSIT": (deposit, "Deposit scheme (floor/interp)"),
        **{f"DEPDLAM{o}": (f * pipeline["dlam_angstroms"],
                           f"[A] Count rebinning, order {o}")
           for o, f in sed_rebin.items()},
        **{f"ORDMAG{o}": (m, f"F158 AB mag limit, order {o}")
           for o, m in pipeline.get("order_mag_limits", {}).items()},
        **segment_header_cards(pipeline.get("segment_render"),
                               element.orders),
        **({"SEGPSFAT": (pipeline["segment_render"]["psf_at"],
                         "Segment render PSF lookup position")}
           if pipeline.get("segment_render") else {}),
        **({"ACCUM": (accumulate_card(pipeline["accumulate"]),
                      "Per-source windows, deterministic sum mode")}
           if pipeline.get("accumulate") else {}),
        **({"AUTOSEL": (pipeline["auto_selection"],
                        "Backend behind the auto choices")}
           if pipeline.get("auto_selection") else {}),
        **{f"SRCCUT{i + 1}": (describe_source_cut(r)[:68], "source_cuts rule")
           for i, r in enumerate(pipeline["source_cuts"])},
        **(extra_headers or {}),
    }
    galaxy_batch_size = pipeline["galaxy_batch_size"]
    galaxy_npix_os = pipeline["galaxy_npix_os"]
    oversample = pipeline["oversample"]

    # Per-SCA keys folded from the SCA number (list-independent; issue #20)
    sca_keys = {}
    if pointing_key is not None:
        sca_keys = make_sca_keys(pointing_key, sca_list)

    log(f"\nPointing: RA={pointing_ra}, Dec={pointing_dec}, PA={pointing_pa}")
    log(f"Output:   {output_dir}")

    # -- Step 1: Cone search -------------------------------------------------
    log("  Cone search...")
    t0 = time.time()
    ra_all = meta["ra"].values
    dec_all = meta["dec"].values
    cone_mask = cone_search(ra_all, dec_all, pointing_ra, pointing_dec,
                            cone_radius)
    n_cone = int(cone_mask.sum())
    log(f"    {n_cone} sources within {cone_radius} deg "
        f"in {time.time() - t0:.2f}s")

    if n_cone == 0:
        log("    WARNING: No sources in cone.")

    meta_cone = meta[cone_mask].copy()
    meta_cone_reset = meta_cone.reset_index(drop=True)

    # Separate types
    is_star = (meta_cone_reset["type"] == "PSF").values
    is_galaxy = (meta_cone_reset["type"] == "SER").values
    n_stars_cone = int(is_star.sum())
    n_galaxies_cone = int(is_galaxy.sum())
    log(f"    {n_stars_cone} stars, {n_galaxies_cone} galaxies")

    # -- Step 2: Sky -> FPA --------------------------------------------------
    if n_cone > 0:
        log("  Sky -> FPA conversion...")
        t0 = time.time()
        ra_cone = meta_cone_reset["ra"].values
        dec_cone = meta_cone_reset["dec"].values
        # Pass the float64 arrays straight through: get_fpa_pos differences
        # them on the host before handing JAX the (small) tangent-plane
        # offsets. Wrapping them in jnp.array() here would silently downcast
        # absolute RA to float32 first, which costs up to 0.5 px depending on
        # the pointing -- see the precision convention in optical_model_jax.
        xfpa, yfpa = omj.get_fpa_pos(
            ra_cone, dec_cone,
            pointing_ra, pointing_dec, pointing_pa,
        )
        log(f"    Done in {time.time() - t0:.2f}s")
    else:
        xfpa = jnp.array([], dtype=jnp.float32)
        yfpa = jnp.array([], dtype=jnp.float32)

    # Per-source F158 AB magnitude for the per-order brightness cut
    order_mag_limits = pipeline.get("order_mag_limits") or {}
    mag_cone = None
    if order_mag_limits:
        mag_cone = flux_to_ab_mag(meta_cone_reset["F158"].values)

    # -- Step 3: Load star SEDs into CPU memory ------------------------------
    # Galaxy SEDs are loaded per-SCA below to avoid holding all cone galaxies
    # in memory at once (~7 GB for dense fields).
    star_spectra_all = None

    if n_stars_cone > 0:
        log("  Loading star spectra...")
        t0 = time.time()
        star_meta = meta_cone_reset[is_star]
        sed_indices = star_meta["sed_index"].values
        flux_scales = star_meta["flux_scale"].values.astype(np.float32)
        star_spectra_all = (
            pipeline["star_seds_all"][sed_indices] *
            flux_scales[:, np.newaxis]
        )
        log(f"    {n_stars_cone} star spectra "
            f"({star_spectra_all.nbytes / 1e6:.1f} MB) "
            f"in {time.time() - t0:.2f}s")

    # -- Step 4: Per-SCA loop ------------------------------------------------
    sca_outputs = {} if return_outputs else None
    sca_model_np = {}
    source_counts = {}
    manifest_rows = []

    n_wavelength = len(pipeline["wavelengths_um"])
    wavelengths_jax = pipeline["wavelengths_jax"]
    dlam_angstroms = pipeline["dlam_angstroms"]
    psf_cache_dir = pipeline["psf_cache_dir"]

    def load_sca_psf_payloads(sca_num):
        """One PSF payload per distinct STPSF filter of this SCA; orders
        sharing a filter (grism order "2" -> GRISM1) share it."""
        by_filter, per_order = {}, {}
        for order in element.orders:
            fname = element.stpsf_filters[order]
            if fname not in by_filter:
                by_filter[fname] = psf_model.get_or_make_psf_payload(
                    detector=f"WFI{sca_num:02d}", order=order,
                    wavelengths=elements.psf_cache_wavelengths(element),
                    stpsf_filter=fname,
                    spatial_grid=pipeline.get("psf_spatial_grid"),
                    cache_dir=psf_cache_dir, verbose=False,
                )
            per_order[order] = by_filter[fname]
        return by_filter, per_order

    # Which SCAs are rendered: an existing complete FITS is kept unless
    # force. Decided up front, so the background loads below only fetch
    # data for SCAs that are rendered.
    fits_problems = {}
    render_scas = []
    for s in sca_list:
        fp = output_dir / f"{prefix}_detSCA{s:02d}.fits"
        exists = fp.exists()
        fits_problems[s] = (
            fits_product_problem(str(fp), (DETECTOR_SIZE, DETECTOR_SIZE))
            if exists and not force else None)
        if force or not exists or fits_problems[s] is not None:
            render_scas.append(s)

    # Load the next rendered SCA's PSF caches in a background thread while
    # this SCA runs (np.load releases the GIL). Holds at most one extra
    # SCA's payloads.
    from concurrent.futures import ThreadPoolExecutor
    psf_prefetch = ThreadPoolExecutor(max_workers=1)
    psf_futures = {}

    def prefetch_psf(i):
        if i < len(render_scas) and render_scas[i] not in psf_futures:
            psf_futures[render_scas[i]] = psf_prefetch.submit(
                load_sca_psf_payloads, render_scas[i])

    def select_and_load(sca_num):
        """Source selection (with the per-order brightness cut) and the
        galaxy-SED read of one SCA. Runs in a background thread one rendered
        SCA ahead, so the SED read (~3-4 s per dense SCA) overlaps the
        previous SCA's GPU work. The cut comes before the SED read, so only
        the galaxies that are rendered are read."""
        t0 = time.time()
        order_masks, any_mask, mag_skipped = _select_sca_sources(
            pipeline["sca_data"][sca_num]["optical_payloads"], xfpa, yfpa,
            element, order_mag_limits, mag_cone,
        )
        n_any = int(any_mask.sum())
        t_select = time.time() - t0
        spectra, t_sed = None, 0.0
        if n_any > 0:
            any_np = np.asarray(any_mask)
            gal_rows = np.where(any_np)[0][is_galaxy[any_np]]
            if len(gal_rows):
                t1 = time.time()
                spectra = load_galaxy_seds(
                    pipeline["store"], meta_cone_reset.iloc[gal_rows],
                    pipeline["wl_mask"])
                t_sed = time.time() - t1
        return dict(order_masks=order_masks, any_mask=any_mask, n_any=n_any,
                    mag_skipped=mag_skipped, t_select=t_select,
                    galaxy_spectra=spectra, t_sed=t_sed)

    sel_prefetch = ThreadPoolExecutor(max_workers=1)
    sel_futures = {}

    def prefetch_sel(i):
        if i < len(render_scas) and render_scas[i] not in sel_futures:
            sel_futures[render_scas[i]] = sel_prefetch.submit(
                select_and_load, render_scas[i])

    # Per-SCA FITS and PNG writes run in a background thread; all are
    # joined (and any error raised) before the pointing's mosaic/manifest.
    io_pool = ThreadPoolExecutor(max_workers=1)
    io_futures = []

    prefetch_psf(0)
    prefetch_sel(0)
    for sca_num in sca_list:
        log(f"\n  SCA {sca_num}:")
        t_sca = time.time()
        sd = pipeline["sca_data"][sca_num]

        # Skip if FITS already exists
        stem = f"{prefix}_detSCA{sca_num:02d}"
        fits_path = str(output_dir / f"{stem}.fits")
        png_path = str(output_dir / f"{stem}.png")
        problem = fits_problems[sca_num]
        if Path(fits_path).exists() and force:
            log(f"    FITS exists, --force: re-rendering.")
            Path(fits_path).unlink()
        elif problem is not None:
            warnings.warn(f"{fits_path} exists but is incomplete ({problem}); "
                          f"re-rendering it.", RuntimeWarning, stacklevel=2)
            log(f"    FITS incomplete ({problem}): re-rendering.")
            Path(fits_path).unlink()
        elif Path(fits_path).exists():
            log(f"    FITS exists, skipping.")
            # Load existing model for mosaic
            from astropy.io import fits as afits
            with afits.open(fits_path) as hdul:
                sca_model_np[sca_num] = hdul["MODEL"].data.copy()
            # Its sources still go into the manifest and the meta YAML, so a
            # resumed pointing's records cover every SCA.
            source_counts[sca_num], rows = _kept_sca_records(
                sca_num, sd["optical_payloads"], element, xfpa, yfpa,
                is_star, meta_cone, meta_cone_reset,
                order_mag_limits, mag_cone,
            )
            manifest_rows.extend(rows)
            continue

        # -- Build dispersers and JIT-compile for this SCA -------------------
        # Built fresh per-SCA and released after processing to bound memory.
        # The on-disk JAX compilation cache (/tmp/jax-cache-grism) makes
        # subsequent runs fast (~2.5s/fn vs ~10s without cache).
        t_jit = time.time()
        detector_name = f"WFI{sca_num:02d}"

        i_render = render_scas.index(sca_num)
        prefetch_psf(i_render)
        t_psfload = time.time()
        payloads_by_filter, psf_payloads = psf_futures.pop(sca_num).result()
        prefetch_psf(i_render + 1)
        prefetch_sel(i_render)
        log(f"    PSF caches ({detector_name}): {time.time() - t_psfload:.2f}s "
            f"(prefetched)")

        check_psf_payloads(psf_payloads, pipeline.get("psf_geometry"), detector_name)
        star_fori_fns, galaxy_fori_fns = make_order_fori_fns(
            psf_payloads, sd["optical_payloads"], sd["sensitivities"],
            wavelengths_jax, dlam_angstroms, element.orders,
            deposit=deposit, sed_rebin=sed_rebin,
            hoist_star_psf=hoist_star_psf,
            psf_geometry=pipeline.get("psf_geometry"),
            detector=detector_name,
            segment=pipeline.get("segment_render"),
            galaxy_npix_os=pipeline["galaxy_npix_os"],
            accumulate=pipeline.get("accumulate"),
        )

        # JIT warmup (hits disk cache after first run)
        warmup_output = jnp.zeros(
            (DETECTOR_SIZE, DETECTOR_SIZE), dtype=jnp.float32,
        )
        warmup_spec = jnp.zeros(
            (star_batch_size, n_wavelength), dtype=jnp.float32,
        )
        warmup_x = jnp.zeros(star_batch_size, dtype=jnp.float32)
        warmup_y = jnp.zeros(star_batch_size, dtype=jnp.float32)
        warmup_gspec = jnp.zeros(
            (galaxy_batch_size, n_wavelength), dtype=jnp.float32,
        )
        warmup_gx = jnp.zeros(galaxy_batch_size, dtype=jnp.float32)
        warmup_gy = jnp.zeros(galaxy_batch_size, dtype=jnp.float32)
        warmup_imgs = jnp.zeros(
            (galaxy_batch_size, galaxy_npix_os, galaxy_npix_os),
            dtype=jnp.float32,
        )
        for order in element.orders:
            # Tiled programs compile on first use.
            # run_*_batch donate `output`: rebind the accumulator.
            if not isinstance(star_fori_fns[order], accum.TiledDisperser):
                warmup_output = star_fori_fns[order](
                    1, warmup_spec, warmup_x, warmup_y, warmup_output,
                ).block_until_ready()
            if not isinstance(galaxy_fori_fns[order], accum.TiledDisperser):
                warmup_output = galaxy_fori_fns[order](
                    1, warmup_gspec, warmup_gx, warmup_gy,
                    warmup_imgs, warmup_output,
                ).block_until_ready()
        del warmup_output, warmup_spec, warmup_x, warmup_y
        del warmup_gspec, warmup_gx, warmup_gy, warmup_imgs
        log(f"    JIT compile: {time.time() - t_jit:.1f}s")

        # -- Select sources for this SCA (per order) -------------------------
        # Computed by select_and_load, one rendered SCA ahead.
        t_wait = time.time()
        sel = sel_futures.pop(sca_num).result()
        t_wait = time.time() - t_wait
        prefetch_sel(i_render + 1)
        order_masks, any_mask = sel["order_masks"], sel["any_mask"]
        n_any = sel["n_any"]

        sca_counts = {order: {"stars": 0, "galaxies": 0} for order in element.orders}
        source_counts[sca_num] = sca_counts

        # Per-order brightness cut (applied in select_and_load).
        if sel["mag_skipped"] is not None:
            _add_mag_cut_counts(sca_counts, sel["mag_skipped"],
                                order_mag_limits, is_star, is_galaxy)
            for order in order_mag_limits:
                log(f"    Order {order}: brightness cut F158 <= "
                    f"{order_mag_limits[order]:g} skips "
                    f"{sca_counts[order]['stars_mag_cut']} stars, "
                    f"{sca_counts[order]['galaxies_mag_cut']} galaxies")

        # Disperse sources
        output = jnp.zeros(
            (DETECTOR_SIZE, DETECTOR_SIZE), dtype=jnp.float32,
        )

        if n_any > 0:
            # Nominal SCA coordinates from the linear label map (no
            # distortion). Not the order-1 landing point of any wavelength.
            xfpa_sel = xfpa[any_mask]
            yfpa_sel = yfpa[any_mask]
            pay1 = sd["optical_payloads"]["1"]
            if omj.position_mode() == "legacy" or "host" not in pay1:
                xsca_all, ysca_all = omj.fpa_to_sca(
                    sd["optical_payloads"]["1"], xfpa_sel, yfpa_sel,
                )
                xsca_all_np = np.asarray(xsca_all)
                ysca_all_np = np.asarray(ysca_all)
            else:
                # float64 host sky -> SCA (the float32 FPA route above
                # rounds absolute FPA degrees to ~1e-3 px), cast at the end.
                xs64, ys64 = omj.get_sca_pos_f64(
                    ra_cone[any_mask], dec_cone[any_mask],
                    pointing_ra, pointing_dec, pointing_pa, pay1,
                )
                xsca_all_np = xs64.astype(np.float32)
                ysca_all_np = ys64.astype(np.float32)

            # -- Index mapping overview --
            # We have three nested subsets of cone sources:
            #
            #   cone (n_cone)  →  on-detector (n_any)  →  per-order
            #          ↓                   ↓
            #   star_spectra_all    xsca_all / ysca_all
            #                       galaxy_spectra_sel (loaded per SCA)
            #                       galaxy_sersic      (Sersic params per SCA;
            #                                           images made per batch)
            #
            # star_spectra_all is a dense [n_stars_cone, N_wl] array indexed
            # by rank among stars in the cone.  To look up star spectra for
            # a given order, we map:
            #
            #   per-order index  →  on-detector index  →  cone index
            #                                           →  rank within stars
            #
            # cone_indices maps on-detector → cone position.
            # searchsorted(star_cone_indices, cone_pos) gives the rank within
            # the star-only array.
            #
            # Galaxy spectra and Sersic params are both built per SCA
            # from is_galaxy_sel, so they share the same indexing: rank
            # among selected galaxies on this SCA.

            any_mask_np = np.asarray(any_mask) if not isinstance(any_mask, np.ndarray) else any_mask
            is_star_sel = is_star[any_mask_np]
            is_galaxy_sel = is_galaxy[any_mask_np]
            n_stars_sel = int(is_star_sel.sum())
            n_galaxies_sel = int(is_galaxy_sel.sum())
            log(f"    Selected: {n_stars_sel} stars, {n_galaxies_sel} galaxies "
                f"in {sel['t_select']:.2f}s (prefetched; waited {t_wait:.2f}s)")

            cone_indices = np.where(any_mask_np)[0]
            star_cone_indices = np.where(is_star)[0]

            order_masks_sel = {
                order: order_masks[order][any_mask_np] for order in element.orders
            }

            # --- Load galaxy SEDs and generate images per SCA ---
            galaxy_sersic = None
            galaxy_spectra_sel = None
            if n_galaxies_sel > 0:
                gal_sel_meta = meta_cone_reset.iloc[
                    cone_indices[is_galaxy_sel]
                ]
                galaxy_spectra_sel = sel["galaxy_spectra"]
                log(f"    Galaxy SEDs: {n_galaxies_sel} spectra "
                    f"({galaxy_spectra_sel.nbytes / 1e6:.1f} MB) "
                    f"in {sel['t_sed']:.2f}s (prefetched)")
                # Per-galaxy Sersic parameters only. The images themselves
                # are generated per dispersion batch inside
                # disperse_batched_sersic_galaxies, so GPU memory does not
                # scale with the galaxy count (a full [N, npix, npix] cube
                # OOMed the densest XMM-LSS SCAs on A10G).
                r_eff_pix = np.asarray(sersic.catalog_r_eff_to_pixels(
                    jnp.array(gal_sel_meta["half_light_radius"].values,
                              dtype=jnp.float32),
                    oversample=oversample,
                ))
                n_sersic = np.asarray(
                    gal_sel_meta["n"].values, dtype=np.float32
                )
                ba = np.asarray(
                    gal_sel_meta["ba"].values, dtype=np.float32
                )
                theta = np.asarray(sersic.sky_pa_to_sca_theta(
                    jnp.array(gal_sel_meta["pa"].values, dtype=jnp.float32),
                    pointing_pa,
                ))
                galaxy_sersic = (r_eff_pix, n_sersic, ba, theta)

            # --- Disperse per order ---
            for order in element.orders:
                omask = order_masks_sel[order]
                n_order = int(omask.sum())
                if n_order == 0:
                    continue

                # Stars in this order
                star_omask = omask & is_star_sel
                n_star_order = int(star_omask.sum())
                sca_counts[order]["stars"] = n_star_order
                if n_star_order > 0:
                    # on-detector index → cone index → rank in star_spectra_all
                    star_order_in_sel = np.where(star_omask)[0]
                    star_cone_pos = cone_indices[star_order_in_sel]
                    star_rank = np.searchsorted(star_cone_indices, star_cone_pos)

                    x_star = xsca_all_np[star_omask]
                    y_star = ysca_all_np[star_omask]
                    spec_star = star_spectra_all[star_rank]

                    t_order = time.time()
                    output = disperse_order_sources(
                        star_fori_fns[order], "star",
                        spec_star, x_star, y_star,
                        output, star_batch_size,
                        accumulate=accumulate_for(pipeline.get("accumulate"),
                                                  "star"),
                    )
                    elapsed = time.time() - t_order
                    ms_per = elapsed / n_star_order * 1e3
                    log(f"    Order {order}: {n_star_order} stars in "
                        f"{elapsed:.2f}s ({ms_per:.1f} ms/star)")

                # Galaxies in this order
                gal_omask = omask & is_galaxy_sel
                n_gal_order = int(gal_omask.sum())
                sca_counts[order]["galaxies"] = n_gal_order
                if n_gal_order > 0:
                    # on-detector index → rank in per-SCA arrays
                    gal_sel_positions = np.where(is_galaxy_sel)[0]
                    gal_order_in_sel = np.where(gal_omask)[0]
                    gal_rank_in_sel = np.searchsorted(
                        gal_sel_positions, gal_order_in_sel
                    )

                    x_gal = xsca_all_np[gal_omask]
                    y_gal = ysca_all_np[gal_omask]
                    spec_gal = galaxy_spectra_sel[gal_rank_in_sel]
                    sersic_gal = tuple(p[gal_rank_in_sel] for p in galaxy_sersic)

                    t_order = time.time()
                    output = disperse_order_sources(
                        galaxy_fori_fns[order], "galaxy",
                        spec_gal, x_gal, y_gal, output, galaxy_batch_size,
                        sersic_params=sersic_gal, npix=galaxy_npix_os,
                        accumulate=accumulate_for(pipeline.get("accumulate"),
                                                  "galaxy"),
                    )
                    elapsed = time.time() - t_order
                    ms_per = elapsed / n_gal_order * 1e3
                    log(f"    Order {order}: {n_gal_order} galaxies in "
                        f"{elapsed:.2f}s ({ms_per:.1f} ms/galaxy)")

            t_manifest = time.time()
            manifest_rows.extend(_manifest_rows(
                sca_num, element.orders, order_masks_sel, cone_indices,
                is_star_sel, xsca_all_np, ysca_all_np,
                meta_cone, meta_cone_reset,
            ))
            log(f"    Manifest rows: {time.time() - t_manifest:.2f}s")

        else:
            log(f"    No sources on detector.")

        # Release compiled functions and PSF payloads for this SCA
        del star_fori_fns, galaxy_fori_fns, psf_payloads, payloads_by_filter

        # Log per-order counts
        for order in element.orders:
            c = sca_counts[order]
            log(f"    Order {order}: {c['stars']} stars, "
                f"{c['galaxies']} galaxies")

        # Poisson sample on GPU (negative/NaN rates set to 0, see draw_isim)
        sca_key = sca_keys.get(sca_num)
        isim, key_data, n_neg_model, _ = draw_isim(
            output, exptime, sca_key, sca=sca_num)
        if n_neg_model:
            log(f"    NOTE: {n_neg_model} MODEL pixels < 0 set to 0 for the "
                f"Poisson draw (MODEL itself is unchanged)")

        # Single GPU->CPU transfer
        t0 = time.time()
        output_np = np.array(output)
        isim_np = np.array(isim)
        t_transfer = time.time() - t0
        sca_model_np[sca_num] = output_np
        if return_outputs:
            sca_outputs[sca_num] = output_np   # host array, shared
        # Drop this SCA's device buffers (MODEL and ISIM, ~67 MB each)
        # before the next SCA loads its PSFs.
        del output, isim

        # Safety net: warn if any non-finite pixels slipped through. The
        # disperser should produce only finite values when fed sane SEDs;
        # the load-time scrubber in load_galaxy_seds enforces that. A non-zero
        # count here means either a new pathological input the scrubber didn't
        # catch, or a numerical regression in the disperser itself.
        n_nan = int(np.isnan(output_np).sum())
        n_inf = int(np.isinf(output_np).sum())
        if n_nan or n_inf:
            ys, xs = np.where(~np.isfinite(output_np))
            log(f"    WARNING: SCA {sca_num} MODEL has {n_nan} NaN + "
                f"{n_inf} Inf pixels in bbox "
                f"x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}]")

        # Statistics for the log line, taken before the write is queued:
        # astropy byteswaps a little-endian array in place while writing it,
        # so output_np must not be read while its write is in flight.
        flux, peak = float(output_np.sum()), float(output_np.max())

        # Write per-SCA outputs (background thread; joined after the loop)
        def write_outputs(output_np=output_np, isim_np=isim_np,
                          fits_path=fits_path, png_path=png_path,
                          sca_num=sca_num, key_data=key_data,
                          poisson=sca_key is not None):
            write_fits(output_np, isim_np, fits_path,
                       pointing_ra, pointing_dec, pointing_pa, sca_num,
                       exptime, key_data, seed,
                       extra_headers=extra_headers, poisson=poisson)
            write_png(output_np, png_path)
        io_futures.append(io_pool.submit(write_outputs))

        elapsed_sca = time.time() - t_sca
        log(f"    I/O: transfer {t_transfer:.2f}s, FITS + PNG queued")
        log(f"    Total: {elapsed_sca:.2f}s, flux={flux:.4e}, "
            f"peak={peak:.4e}")
        log(f"    Memory: {memory_report()}")

    # Join the background writers (re-raises any write error) and stop the
    # prefetch threads.
    t0 = time.time()
    for fut in io_futures:
        fut.result()
    io_pool.shutdown()
    sel_prefetch.shutdown(cancel_futures=True)
    psf_prefetch.shutdown(cancel_futures=True)
    if io_futures:
        log(f"\n  Per-SCA FITS/PNG writes finished (waited {time.time() - t0:.2f}s)")

    # -- Mosaic PNG ----------------------------------------------------------
    if len(sca_list) > 1:
        log("\n  Writing mosaic PNG...")
        mosaic_path = str(output_dir / f"{prefix}_mosaic.png")
        write_mosaic_png(
            sca_model_np, sca_list, pipeline["model"], mosaic_path,
        )
        log(f"    {mosaic_path}")

    # -- Source manifest Parquet ----------------------------------------------
    if manifest_rows:
        import pyarrow as pa
        manifest_path = output_dir / f"{prefix}_sources.parquet"
        manifest_table = pa.table({
            col: np.concatenate([chunk[col] for chunk in manifest_rows])
            for col in ("catalog_index", "sca", "order", "type", "xsca",
                        "ysca", "ra", "dec", "flux_scale", "F158")
        })
        pq.write_table(manifest_table, str(manifest_path))
        log(f"\n  Source manifest: {manifest_table.num_rows} rows -> {manifest_path}")

    # -- Metadata YAML -------------------------------------------------------
    pointing_key_data = jax.random.key_data(pointing_key).tolist() \
        if pointing_key is not None else None
    meta_yaml = {
        "pointing": {
            "ra": pointing_ra,
            "dec": pointing_dec,
            "pa": pointing_pa,
        },
        "exptime": exptime,
        "element": element.name,
        "optical_model": pipeline["optical_model_file"],
        "codever": get_code_version(),
        "git_sha": get_git_sha(),
        "seed": seed,
        "pointing_key": pointing_key_data,
        "sca_keys": {
            sca_num: jax.random.key_data(sca_keys[sca_num]).tolist()
            for sca_num in sca_keys
        },
        "dlam_angstroms": pipeline["dlam_angstroms"],
        "cone_radius": cone_radius,
        "star_batch_size": pipeline["star_batch_size"],
        "galaxy_batch_size": pipeline["galaxy_batch_size"],
        "galaxy_npix": pipeline["galaxy_npix"],
        "deposit": deposit,
        "deposit_dlam_angstroms": {
            o: f * pipeline["dlam_angstroms"]
            for o, f in sed_rebin.items()
        },
        "hoist_star_psf": hoist_star_psf,
        "order_mag_limits": dict(pipeline.get("order_mag_limits") or {}),
        "segment_render": pipeline.get("segment_render"),
        "accumulate": pipeline.get("accumulate"),
        "auto_selection": pipeline.get("auto_selection"),
        "oversample": pipeline["oversample"],
        "catalog_rows": pipeline["n_catalog_rows"],
        "source_cuts": pipeline["source_cuts"],
        "source_counts": {
            f"SCA{sca_num}": counts
            for sca_num, counts in sorted(source_counts.items())
        },
    }
    if extra_meta:
        meta_yaml.update(extra_meta)
    # Written last, and via a .part file, since run_batch takes it as the
    # sign that the pointing is finished.
    meta_path = output_dir / f"{prefix}_meta.yaml"
    meta_part = meta_path.with_name(meta_path.name + ".part")
    with open(meta_part, "w") as f:
        yaml.dump(meta_yaml, f, default_flow_style=False, sort_keys=False)
    os.replace(meta_part, meta_path)

    log(f"\n  Pointing complete in {time.time() - t_total:.1f}s")

    return sca_outputs


# ---------------------------------------------------------------------------
# Single-SCA convenience wrapper
# ---------------------------------------------------------------------------

def build_dispersed_image(
    pointing_ra,
    pointing_dec,
    pointing_pa,
    sca,
    output_file,
    *,
    seed,
    exptime=190.22,
    catalog_dir=None,
    sensitivity_dir=None,
    optical_model_path=None,
    psf_cache_dir=None,
    psf_grid=None,
    psf_grid_bounds=None,
    element=None,
    optical_model_version=None,
    cone_radius=0.6,
    star_batch_size=1000,
    galaxy_batch_size=100,
    galaxy_npix=30,
    source_cuts=None,
    deposit=None,
    rebin_dlam=None,
    hoist_star_psf=None,
    order_mag_limits=None,
    segment_render=None,
    segment_psf_at="source",
    accumulate=None,
    verbose=True,
    force=False,
):
    """Build a simulated grism image for a single SCA.

    Convenience wrapper around setup_pipeline + process_pointing.

    Parameters
    ----------
    pointing_ra, pointing_dec, pointing_pa : float
        Telescope pointing in degrees.
    sca : int
        SCA (detector) number, 1-18.
    output_file : str
        Output FITS filename.  A PNG with the same stem is also produced.
    seed : int
        RNG seed (required).
    exptime : float
        Exposure time in seconds (default: 190.22).
    catalog_dir, sensitivity_dir, optical_model_path, psf_cache_dir : str, optional
        Override default data paths.
    element : str, optional
        Dispersing element, "grism" (default) or "prism".
    cone_radius : float
        Cone search radius in degrees (default: 0.6).
    star_batch_size : int
        Stars per JIT batch (default: 1000).
    galaxy_batch_size : int
        Galaxies per JIT batch (default: 100).
    galaxy_npix : int
        Sersic image size in native pixels (default: 30).
    source_cuts : list of dict, optional
        Declarative row selection (see ``_CUT_OPS``); None keeps every row.
    deposit, rebin_dlam, hoist_star_psf : optional
        Deposit options, see ``setup_pipeline``.
    order_mag_limits : dict, optional
        Per-order F158 brightness cut, see ``setup_pipeline``.
    segment_render, segment_psf_at : optional
        Opt-in segment render, see ``setup_pipeline``.
    accumulate : {None, "window", "tiled"}
        Opt-in deterministic accumulation, see ``setup_pipeline``.
    verbose : bool
        Print progress information (default: True).
    force : bool
        Overwrite existing output file (default: skip).

    Returns
    -------
    output : np.ndarray [4088, 4088] (MODEL, host), or None if skipped
    """
    output_file = Path(output_file)
    if not force and output_file.exists():
        problem = fits_product_problem(output_file,
                                       (DETECTOR_SIZE, DETECTOR_SIZE))
        if problem is None:
            if verbose:
                print(f"Skipping {output_file} (already exists, "
                      f"use --force to overwrite)")
            return None
        warnings.warn(f"{output_file} exists but is incomplete ({problem}); "
                      f"re-rendering it.", RuntimeWarning, stacklevel=2)

    pipeline = setup_pipeline(
        [sca],
        catalog_dir=catalog_dir,
        sensitivity_dir=sensitivity_dir,
        optical_model_path=optical_model_path,
        optical_model_version=optical_model_version,
        psf_cache_dir=psf_cache_dir,
        psf_grid=psf_grid,
        psf_grid_bounds=psf_grid_bounds,
        element=element,
        star_batch_size=star_batch_size,
        galaxy_batch_size=galaxy_batch_size,
        galaxy_npix=galaxy_npix,
        source_cuts=source_cuts,
        deposit=deposit,
        rebin_dlam=rebin_dlam,
        hoist_star_psf=hoist_star_psf,
        order_mag_limits=order_mag_limits,
        segment_render=segment_render,
        segment_psf_at=segment_psf_at,
        accumulate=accumulate,
        verbose=verbose,
    )

    # Use a temp directory, then move the files to match the requested output
    tmp_dir = output_file.parent / f".tmp_sca{sca}"
    pointing_key = jax.random.key(seed)
    sca_outputs = process_pointing(
        pipeline, pointing_ra, pointing_dec, pointing_pa,
        str(tmp_dir), cone_radius=cone_radius,
        exptime=exptime, pointing_key=pointing_key, seed=seed,
        verbose=verbose,
    )
    element_name = pipeline["element"].name

    # Move from tmp layout to single-file output, renaming to match
    # the user-specified output stem (e.g. test_sca5.fits → test_sca5_*)
    tmp_prefix = f"{element_name}_{tmp_dir.name}"
    out_stem = output_file.stem
    out_dir = output_file.parent

    tmp_fits = tmp_dir / f"{tmp_prefix}_detSCA{sca:02d}.fits"
    tmp_png = tmp_dir / f"{tmp_prefix}_detSCA{sca:02d}.png"
    tmp_manifest = tmp_dir / f"{tmp_prefix}_sources.parquet"
    tmp_meta = tmp_dir / f"{tmp_prefix}_meta.yaml"

    if tmp_fits.exists():
        tmp_fits.rename(output_file)
    if tmp_png.exists():
        tmp_png.rename(out_dir / f"{out_stem}.png")
    if tmp_manifest.exists():
        tmp_manifest.rename(out_dir / f"{out_stem}_sources.parquet")
    if tmp_meta.exists():
        tmp_meta.rename(out_dir / f"{out_stem}_meta.yaml")

    # Clean up temp dir
    for f in tmp_dir.iterdir():
        f.unlink()
    tmp_dir.rmdir()

    return sca_outputs[sca]


# ---------------------------------------------------------------------------
# Batch mode: YAML config
# ---------------------------------------------------------------------------

EXAMPLE_CONFIG = """\
# Unified grism image builder configuration
#
# Disperses both stars and galaxies from the unified Parquet+Zarr catalog.
#
# Usage (batch mode):
#   pixi run -e cuda python scripts/build_dispersed_image.py \\
#       --config this_file.yaml --pointings pointings.ecsv
#
# The pointing list is supplied separately as an ECSV file (APT format).
# This config file contains simulation parameters and data paths only.

# -- Output -----------------------------------------------------------------
# Top-level output directory.  Each pointing creates a subdirectory named
# {ecsv_basename}_{plan}.{pass}.{segment}.{observation}.{visit}.{exposure}/
output_dir: output/grism-fields

# -- RNG seed (required) ----------------------------------------------------
# Integer seed for reproducible Poisson noise.  Combined with the pointing
# filename and APT identifiers to derive per-pointing keys, so results are
# deterministic and independent of pointing order or slicing.
seed: 42

# -- Dispersing element -------------------------------------------------------
# "grism" (G150, orders 0/1/2, 0.9-2.0 um — the default) or
# "prism" (P127, order 1, 0.75-1.85 um).  Also selects the default
# optical-model YAML and sensitivity directory, and which BANDPASS rows of
# the pointing ECSV are processed (GRISM / PRISM).  The optical model is
# validated against the element at load time; a mismatch raises.
element: grism

# -- Output filename prefix (optional) ---------------------------------------
# Leading tag on every product filename: <prefix>_<dirname>_detSCA05.fits.
# Default: the element name ("grism" / "prism"). Set explicitly to pin a
# different tag (e.g. output_prefix: grism to mimic historical prism-branch
# naming). wrap_with_romanisim.py globs both element prefixes by default;
# pass it --prefix when overriding this.
# output_prefix: grism

# -- Detectors ---------------------------------------------------------------
# Which SCAs to simulate.  Use "all" for 1-18, or list specific numbers.
scas: all
# scas: [1, 5, 12]

# -- Source selection --------------------------------------------------------
# Initial cone search radius around the pointing center (degrees).
cone_radius: 0.6

# -- Batching ----------------------------------------------------------------
# Stars per JIT batch (larger = more GPU memory, less loop overhead).
star_batch_size: 1000

# Galaxies per JIT batch (smaller than stars due to larger per-source memory).
galaxy_batch_size: 100

# Sersic image size in native pixels.  Oversampled size = galaxy_npix * oversample.
# 30 native pixels = 120 oversampled pixels at 4x oversampling.
galaxy_npix: 30

# -- Deposit -------------------------------------------------------------------
# interp (default): exact sub-pixel box-overlap deposit (~1.7x the deposit
# cost at the same sampling).  floor: historical 16-phase floor deposit
# (positions quantised to 1/4 px; the golden frames are blessed with it).
# rebin_dlam: sum the counts into bins of this width (A, a multiple of the
# catalog spacing) before the deposit; interp at 4 A costs about the same as
# floor at 2 A.  rebin_dlam is one width for all orders, a per-order mapping
# (orders left out are not rebinned), or none (no rebinning).  Default
# {"0": 40, "1": 4, "2": 2}: keep order 2 at 2 A (4 A is 0.73 px there);
# order 0 (~270 A/px) takes 40 A with interp (continuum within 1e-3 of peak;
# narrow lines move <= 0.06 px) at ~1/6 of the 4 A star cost.
# hoist_star_psf (default true): bin the star PSF grid once per SCA (faster
# stars, +1 PSF grid of memory per order).  The historical setting is
# deposit: floor, rebin_dlam: none, hoist_star_psf: false.
# deposit: interp
# rebin_dlam: {"0": 40, "1": 4, "2": 2}
# hoist_star_psf: true

# -- Render modes (optional; opt-in, same values as the CLI flags) -------------
# segment_render: trace-aligned segment render, node count for every order
# (56 reproduces the deposit to ~1e-6 of peak), per order {"0": 6, "1": 12}
# (orders left out keep the deposit), "auto" or none (default).
# segment_psf_at: source (default) or landing (PSF at each node's position).
# accumulate: window | tiled | auto | none (default: the production loop).
# "auto" picks the fastest measured choice per backend, source kind and
# order (the table in roman_disperser/render_strategy.py; on GPU: segment
# render for galaxies, the deposit for stars, the sequential loop for both).
# Both keys also take a mapping per source kind, e.g.
# segment_render: {galaxy: auto, star: none}, accumulate: {star: window}.
# segment_render: 12
# segment_psf_at: source
# accumulate: none

# -- Per-order brightness cut (optional) ---------------------------------------
# Disperse a source in a listed order only if its F158 AB magnitude (catalog
# column F158, maggies; stars and galaxies) is <= the limit. Orders left out
# are not cut. Grism orders 0 and 2 carry ~0.4 % and ~0.2 % of the order-1
# flux, so faint sources add light there far below the noise. Recorded as
# ORDMAG<o> header cards and in the meta YAML (with the skipped counts).
# order_mag_limits: {"0": 24, "2": 24}

# -- Source cuts (optional) ----------------------------------------------------
# Declarative row selection applied right after loading the catalog, so one
# catalog store serves any depth. Rules are ANDed; `types` (optional) limits a
# rule to PSF (stars) and/or SER (galaxies). Ops: lt le gt ge between isin,
# and mag_le / mag_ge for flux columns in maggies (mag = -2.5 log10 F).
# Rows with NaN in a cut column are removed. The rules and per-rule removed
# counts are recorded in each product's FITS header and meta YAML.
# source_cuts:
#   - {column: F158, op: mag_le, value: 27.0}
#   - {column: half_light_radius, op: gt, value: 0.0, types: [SER]}

# -- JAX compilation cache (optional) ----------------------------------------
# Directory for JAX's persistent compilation cache.  Defaults to
# /tmp/jax-cache-grism (cleared on reboot).  Set to a persistent path to
# keep compiled functions across reboots.  CLI --cache-dir overrides this.
# cache_dir: /tmp/jax-cache-grism

# -- Optical-model delivery (optional) ----------------------------------------
# Which upstream delivery to load. Default: the delivery recorded in the data
# directory's data-versions.lock (written by `pixi run hydrate`) -- you get
# exactly what you hydrated. Set this to select among several hydrated
# deliveries (e.g. a delivery comparison); `optical_model:` below wins over it.
# optical_model_version: v0.8

# -- Data paths (optional, defaults shown) -----------------------------------
# Uncomment to override:
# catalog_dir: data/catalogs
# sensitivity_dir: data/sensitivities
# optical_model: data/Roman_grism_OpticalModel_v0.8.yaml
# psf_cache_dir: data/psf_cache

# -- PSF node grid (optional; defaults shown) ----------------------------------
# Runs load the exact cache for this grid; see scripts/generate_psf_caches.py.
# psf_grid: 4x4                         # NXxNY
# psf_grid_bounds: [50, 4050, 202, 4088]   # XMIN, XMAX, YMIN, YMAX, FITS SCA coordinates
"""


# Keys a batch config may have (``--generate-config`` documents them).
BATCH_CONFIG_KEYS = frozenset({
    "output_dir", "seed", "element", "scas", "catalog_dir",
    "sensitivity_dir", "optical_model", "optical_model_version",
    "psf_cache_dir", "psf_grid", "psf_grid_bounds", "cone_radius",
    "star_batch_size",
    "galaxy_batch_size", "galaxy_npix", "source_cuts",
    "output_prefix", "cache_dir", "deposit", "rebin_dlam",
    "hoist_star_psf", "order_mag_limits",
    "segment_render", "segment_psf_at", "accumulate",
})


def check_config_keys(cfg, config_path):
    """Raise ValueError on a key not in :data:`BATCH_CONFIG_KEYS`.

    ``batch_size`` (the deprecated name of ``star_batch_size``) is accepted.
    """
    unknown = sorted(set(cfg) - BATCH_CONFIG_KEYS - {"batch_size"})
    if unknown:
        raise ValueError(
            f"Unknown config keys {unknown} in {config_path}; "
            f"known keys: {sorted(BATCH_CONFIG_KEYS)}"
        )


def _pointing_dir_name(prefix, row):
    """Build the output directory name for an ECSV pointing row."""
    return (f"{prefix}"
            f"_{int(row['PLAN']):03d}"
            f".{int(row['PASS']):03d}"
            f".{int(row['SEGMENT']):03d}"
            f".{int(row['OBSERVATION']):03d}"
            f".{int(row['VISIT']):03d}"
            f".{int(row['EXPOSURE']):03d}")


def run_warmup(config_path, verbose=True, worker_index=None, num_workers=None):
    """Compile JIT functions for all SCAs and exit (no catalog needed).

    Populates the JAX compilation cache so subsequent batch runs start fast.
    Can be parallelized across GPUs by partitioning SCAs with
    ``--worker-index`` / ``--num-workers``.

    Parameters
    ----------
    config_path : str
        Path to YAML config file (for batch sizes, data paths, SCA list).
    verbose : bool
        Print progress.
    worker_index : int, optional
        This worker's index for SCA partitioning.
    num_workers : int, optional
        Total number of workers.  SCAs are assigned round-robin.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    check_config_keys(cfg, config_path)

    # Cache dir from config (CLI already wins via pre-parse)
    if _pre_args.cache_dir is None and "cache_dir" in cfg:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cfg["cache_dir"]
        # JAX read the env var at import, and the import-time eager ops have
        # already initialised the cache at the default path, so the env
        # assignment alone has no effect: update the live option and reset
        # the (already initialised) cache so the next compile re-reads it.
        jax.config.update("jax_compilation_cache_dir", cfg["cache_dir"])
        _jax_cc.reset_cache()

    def log(msg):
        if verbose:
            print(msg)

    render = render_options_from_config(cfg)
    if render["segment_render"] is not None or render["accumulate"] is not None:
        log("Note: warm-up compiles the production loop only; the segment "
            "render and accumulate modes compile on the first pointing.")

    # Parse SCA list and apply worker partitioning
    scas = cfg.get("scas", "all")
    if scas == "all":
        sca_list = list(range(1, 19))
    else:
        sca_list = [int(s) for s in scas]

    if num_workers is not None:
        sca_list = [s for i, s in enumerate(sca_list)
                    if i % num_workers == worker_index]

    if not sca_list:
        log("No SCAs assigned to this worker.")
        return

    log(f"Warmup: compiling JIT functions for SCAs {sca_list}")
    log(f"Cache dir: {os.environ.get('JAX_COMPILATION_CACHE_DIR', '(default)')}")

    # Batch sizes (affect compiled function shapes)
    star_batch_size = cfg.get("star_batch_size", 1000)
    galaxy_batch_size = cfg.get("galaxy_batch_size", 100)
    galaxy_npix = cfg.get("galaxy_npix", 30)
    # Deposit options (also compile-time; must match run_batch)
    deposit = cfg.get("deposit") or DEFAULT_DEPOSIT
    hoist_star_psf = resolve_hoist_star_psf(cfg.get("hoist_star_psf"))

    element = elements.get_element(cfg.get("element"))
    log(f"Dispersing element: {element.name}")

    # Resolve data paths (catalog_dir needed for wavelength grid)
    catalog_dir, sensitivity_dir, optical_model_path, psf_cache_dir = \
        resolve_paths(cfg.get("catalog_dir"), cfg.get("sensitivity_dir"),
                      cfg.get("optical_model"),
                      cfg.get("psf_cache_dir"), element=element,
                      optical_model_version=cfg.get("optical_model_version"))
    psf_spatial_grid = psf_model.make_spatial_grid(
        cfg.get("psf_grid"), cfg.get("psf_grid_bounds"))
    check_psf_caches_exist(sca_list, element, psf_cache_dir, psf_spatial_grid)

    # Read wavelength grid from catalog (must match what setup_pipeline uses)
    store = zarr.open(str(Path(catalog_dir) / "seds.zarr"), mode="r")
    wavelengths_full = np.array(store["wavelengths"])
    wavelengths_ang, _, dlam_angstroms = trim_wavelength_grid(
        wavelengths_full, element)
    sed_rebin = sed_rebin_factors(
        dlam_angstroms,
        resolve_rebin_dlam(cfg.get("rebin_dlam"), element.orders,
                           dlam_angstroms),
        element.orders)
    wavelengths_um = (wavelengths_ang / 1e4).astype(np.float32)
    wavelengths_jax = jnp.array(wavelengths_um)
    n_wavelength = len(wavelengths_um)
    log(f"Wavelength grid: {element.lam_min}-{element.lam_max} um, "
        f"{dlam_angstroms:.1f} A spacing, {n_wavelength} samples")

    # Load optical model
    model = RomanOpticalModel(config_file=str(optical_model_path))
    elements.validate_against_model(element, model)

    # Determine oversample from first PSF payload
    first_psf = psf_model.get_or_make_psf_payload(
        detector=f"WFI{sca_list[0]:02d}", order="1",
        wavelengths=elements.psf_cache_wavelengths(element),
        stpsf_filter=element.stpsf_filters["1"],
        spatial_grid=psf_spatial_grid,
        cache_dir=str(psf_cache_dir), verbose=False,
    )
    oversample = int(first_psf["oversample"])
    psf_geometry = check_psf_payloads({"1": first_psf})
    galaxy_npix_os = galaxy_npix * oversample

    t_total = time.time()
    for sca_num in sca_list:
        t_sca = time.time()
        detector_name = f"WFI{sca_num:02d}"
        log(f"\n  SCA {sca_num} ({detector_name}):")

        # Load PSF payloads (one per distinct STPSF filter, shared across
        # orders that reuse a filter — grism order "2" -> GRISM1)
        payloads_by_filter = {}
        psf_payloads = {}
        for order in element.orders:
            fname = element.stpsf_filters[order]
            if fname not in payloads_by_filter:
                payloads_by_filter[fname] = psf_model.get_or_make_psf_payload(
                    detector=detector_name, order=order,
                    wavelengths=elements.psf_cache_wavelengths(element),
                    stpsf_filter=fname,
                    spatial_grid=psf_spatial_grid,
                    cache_dir=str(psf_cache_dir), verbose=False,
                )
            psf_payloads[order] = payloads_by_filter[fname]

        # Build optical payloads and sensitivities
        optical_payloads = {
            order: omj.make_sca_payload(model, sca=sca_num, order=order)
            for order in element.orders
        }
        sensitivities = load_sensitivities(
            sensitivity_dir, sca_num, wavelengths_um, element.orders,
        )

        # Build dispersers and JIT-compile
        check_psf_payloads(psf_payloads, psf_geometry, detector_name)
        star_fori_fns, galaxy_fori_fns = make_order_fori_fns(
            psf_payloads, optical_payloads, sensitivities,
            wavelengths_jax, dlam_angstroms, element.orders,
            deposit=deposit, sed_rebin=sed_rebin,
            hoist_star_psf=hoist_star_psf,
        )

        t_jit = time.time()
        log(f"    Build dispersers: {t_jit - t_sca:.1f}s")

        # JIT warmup calls
        warmup_output = jnp.zeros(
            (DETECTOR_SIZE, DETECTOR_SIZE), dtype=jnp.float32,
        )
        warmup_spec = jnp.zeros(
            (star_batch_size, n_wavelength), dtype=jnp.float32,
        )
        warmup_x = jnp.zeros(star_batch_size, dtype=jnp.float32)
        warmup_y = jnp.zeros(star_batch_size, dtype=jnp.float32)
        warmup_gspec = jnp.zeros(
            (galaxy_batch_size, n_wavelength), dtype=jnp.float32,
        )
        warmup_gx = jnp.zeros(galaxy_batch_size, dtype=jnp.float32)
        warmup_gy = jnp.zeros(galaxy_batch_size, dtype=jnp.float32)
        warmup_imgs = jnp.zeros(
            (galaxy_batch_size, galaxy_npix_os, galaxy_npix_os),
            dtype=jnp.float32,
        )
        for order in element.orders:
            # run_*_batch donate `output`: rebind the accumulator.
            warmup_output = star_fori_fns[order](
                1, warmup_spec, warmup_x, warmup_y, warmup_output,
            ).block_until_ready()
            warmup_output = galaxy_fori_fns[order](
                1, warmup_gspec, warmup_gx, warmup_gy,
                warmup_imgs, warmup_output,
            ).block_until_ready()

        # Release compiled functions and PSF payloads
        del star_fori_fns, galaxy_fori_fns, psf_payloads
        del warmup_output, warmup_spec, warmup_x, warmup_y
        del warmup_gspec, warmup_gx, warmup_gy, warmup_imgs
        log(f"    JIT warmup: {time.time() - t_jit:.1f}s")

    log(f"\nWarmup complete: {len(sca_list)} SCAs in {time.time() - t_total:.1f}s")
    log(f"Cache dir: {os.environ.get('JAX_COMPILATION_CACHE_DIR')}")


def run_batch(config_path, pointings_path, verbose=True, force=False,
              worker_index=None, num_workers=None):
    """Run the pipeline from a YAML config + ECSV pointing table.

    Parameters
    ----------
    config_path : str
        Path to YAML config file (simulation parameters and data paths).
    pointings_path : str
        Path to ECSV pointing table (APT format).
    verbose : bool
        Print progress.
    force : bool
        Re-render existing pointings. By default a pointing is skipped if
        its meta YAML exists (it is written last); a pointing directory
        without one was interrupted and is resumed, keeping its complete
        SCA products.
    worker_index : int, optional
        This worker's index (0-based) for parallel runs.
    num_workers : int, optional
        Total number of parallel workers.  When set, this worker processes
        only pointings where ``index % num_workers == worker_index``.
    """
    from astropy.table import Table

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    def log(msg):
        if verbose:
            print(msg)

    # Cache dir from config (CLI already wins via pre-parse)
    if _pre_args.cache_dir is None and "cache_dir" in cfg:
        os.environ["JAX_COMPILATION_CACHE_DIR"] = cfg["cache_dir"]
        # JAX read the env var at import, and the import-time eager ops have
        # already initialised the cache at the default path, so the env
        # assignment alone has no effect: update the live option and reset
        # the (already initialised) cache so the next compile re-reads it.
        jax.config.update("jax_compilation_cache_dir", cfg["cache_dir"])
        _jax_cc.reset_cache()

    # Deprecation: batch_size → star_batch_size
    if "batch_size" in cfg and "star_batch_size" not in cfg:
        warnings.warn(
            "Config key 'batch_size' is deprecated, use 'star_batch_size' instead.",
            FutureWarning,
            stacklevel=2,
        )
        cfg["star_batch_size"] = cfg.pop("batch_size")
    elif "batch_size" in cfg and "star_batch_size" in cfg:
        warnings.warn(
            "Config contains both 'batch_size' and 'star_batch_size'; "
            "using 'star_batch_size' (ignoring deprecated 'batch_size').",
            FutureWarning,
            stacklevel=2,
        )
        cfg.pop("batch_size")

    check_config_keys(cfg, config_path)

    # Load pointing table
    ptable = Table.read(pointings_path, format="ascii.ecsv")

    element = elements.get_element(cfg.get("element"))

    # Filter to this element's pointings only (BANDPASS: GRISM or PRISM)
    if "BANDPASS" in ptable.colnames:
        band_mask = ptable["BANDPASS"] == element.bandpass
        n_filtered = len(ptable) - band_mask.sum()
        if n_filtered > 0:
            log(f"Filtered {n_filtered} non-{element.bandpass} rows "
                f"from pointing table")
        ptable = ptable[band_mask]

    if len(ptable) == 0:
        log(f"No {element.bandpass} pointings found in pointing table.")
        return

    id_cols = ["PLAN", "PASS", "SEGMENT", "OBSERVATION", "VISIT", "EXPOSURE"]
    ids = [tuple(int(r[c]) for c in id_cols) for r in ptable]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(
            f"Pointing table has repeated APT id tuples {dup[:5]}; output "
            f"directories and RNG keys would collide."
        )

    # Parse SCA list
    scas = cfg.get("scas", "all")
    if scas == "all":
        sca_list = list(range(1, 19))
    else:
        sca_list = [int(s) for s in scas]

    seed = cfg["seed"]
    git_sha = get_git_sha()

    # Directory prefix from pointing filename
    pointing_filename = Path(pointings_path).stem
    output_dir = Path(cfg["output_dir"])

    # Check which pointings need processing before expensive setup.
    output_prefix = cfg.get("output_prefix")
    pointings_todo = []
    n_resumed = 0
    for idx, row in enumerate(ptable):
        # Worker partitioning: round-robin over filtered pointing list
        if num_workers is not None and idx % num_workers != worker_index:
            continue
        name = _pointing_dir_name(pointing_filename, row)
        pointing_dir = output_dir / name
        # The meta YAML is written last, so a directory without it is an
        # interrupted pointing: process it, keeping its complete SCAs.
        meta_path = pointing_dir / f"{output_prefix or element.name}_{name}_meta.yaml"
        if force or not meta_path.exists():
            pointings_todo.append(row)
            if not force and pointing_dir.exists():
                n_resumed += 1

    log(f"Config: {config_path}")
    log(f"Pointings: {pointings_path}")
    log(f"Element: {element.name}")
    log(f"SCAs: {sca_list}")
    log(f"Seed: {seed}")
    log(f"Git SHA: {git_sha}")
    if num_workers is not None:
        log(f"Worker: {worker_index}/{num_workers}")
    log(f"Pointings: {len(ptable)} total, "
        f"{len(pointings_todo)} to process")
    if n_resumed:
        log(f"  {n_resumed} of them interrupted earlier (no meta YAML): "
            f"resuming, complete SCAs are kept")

    if not pointings_todo:
        log("Nothing to do (all pointings are finished, use --force to overwrite).")
        return

    # Setup pipeline (one-time)
    pipeline = setup_pipeline(
        sca_list,
        catalog_dir=cfg.get("catalog_dir"),
        sensitivity_dir=cfg.get("sensitivity_dir"),
        optical_model_path=cfg.get("optical_model"),
        optical_model_version=cfg.get("optical_model_version"),
        psf_cache_dir=cfg.get("psf_cache_dir"),
        psf_grid=cfg.get("psf_grid"),
        psf_grid_bounds=cfg.get("psf_grid_bounds"),
        element=element,
        star_batch_size=cfg.get("star_batch_size", 1000),
        galaxy_batch_size=cfg.get("galaxy_batch_size", 100),
        galaxy_npix=cfg.get("galaxy_npix", 30),
        source_cuts=cfg.get("source_cuts"),
        deposit=cfg.get("deposit"),
        rebin_dlam=cfg.get("rebin_dlam"),
        hoist_star_psf=cfg.get("hoist_star_psf"),
        order_mag_limits=cfg.get("order_mag_limits"),
        **render_options_from_config(cfg),
        verbose=verbose,
    )

    # Process pointings
    cone_radius = cfg.get("cone_radius", 0.6)
    n_skipped = len(ptable) - len(pointings_todo)

    t_all = time.time()
    for i, row in enumerate(pointings_todo):
        name = _pointing_dir_name(pointing_filename, row)
        exptime = float(row["EXPOSURE_TIME"])

        # Derive deterministic RNG key
        pointing_key = make_pointing_key(
            seed, pointing_filename,
            int(row["PLAN"]), int(row["PASS"]), int(row["SEGMENT"]),
            int(row["OBSERVATION"]), int(row["VISIT"]),
            int(row["EXPOSURE"]),
        )

        log(f"\n{'='*60}")
        log(f"Pointing {i+1}/{len(pointings_todo)}: {name}")
        log(f"  RA={row['RA']:.6f}, Dec={row['DEC']:.6f}, "
            f"PA={row['PA']:.1f}, exptime={exptime:.2f}s")
        log(f"{'='*60}")

        # Extra FITS header fields for this pointing (CODEVER/GITSHA are
        # written by write_fits itself)
        extra_headers = {
            "MA_TABLE": (int(row["MA_TABLE_NUMBER"]),
                         "MA table number"),
            "PLAN": (int(row["PLAN"]), "APT plan number"),
            "PASS": (int(row["PASS"]), "APT pass number"),
            "SEGMENT": (int(row["SEGMENT"]), "APT segment number"),
            "OBS": (int(row["OBSERVATION"]), "APT observation number"),
            "VISIT": (int(row["VISIT"]), "APT visit number"),
            "EXPOSURE": (int(row["EXPOSURE"]), "APT exposure number"),
        }

        # Extra metadata for the YAML file (git_sha/codever are written by
        # process_pointing itself)
        extra_meta = {
            "pointing_file": str(Path(pointings_path).name),
            "apt": {
                "plan": int(row["PLAN"]),
                "pass": int(row["PASS"]),
                "segment": int(row["SEGMENT"]),
                "observation": int(row["OBSERVATION"]),
                "visit": int(row["VISIT"]),
                "exposure": int(row["EXPOSURE"]),
                "ma_table_number": int(row["MA_TABLE_NUMBER"]),
            },
        }

        pointing_dir = output_dir / name
        process_pointing(
            pipeline,
            float(row["RA"]), float(row["DEC"]), float(row["PA"]),
            str(pointing_dir),
            cone_radius=cone_radius,
            exptime=exptime,
            pointing_key=pointing_key,
            seed=seed,
            verbose=verbose,
            extra_headers=extra_headers,
            extra_meta=extra_meta,
            output_prefix=output_prefix,
            force=force,
            return_outputs=False,
        )

    total = time.time() - t_all
    setup_time = pipeline["timings"]["setup_total"]
    log(f"\n{'='*60}")
    log(f"All pointings complete "
        f"({len(pointings_todo)} processed, {n_skipped} skipped)")
    log(f"  Setup:      {setup_time:.1f}s")
    log(f"  Processing: {total:.1f}s")
    log(f"  Total:      {setup_time + total:.1f}s")
    log(f"{'='*60}")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Build simulated Roman grism images from a unified "
                    "source catalog (stars + galaxies).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Use --generate-config to create a documented template "
               "config file.",
    )

    # Mode selection
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=str,
                      help="YAML config file for batch mode")
    mode.add_argument("--pointing-ra", type=float,
                      help="Pointing RA in degrees (quick mode)")
    mode.add_argument("--generate-config", type=str, metavar="FILE",
                      help="Write a documented template config file and exit")
    mode.add_argument("--mosaic", type=str, metavar="DIR",
                      help="Generate mosaic PNG from a pointing directory "
                           "containing *_detSCA*.fits files (any output "
                           "prefix; either element)")

    # Batch mode: ECSV pointing table
    parser.add_argument("--pointings", type=str,
                        help="ECSV pointing table (required for batch mode)")

    # Quick mode arguments
    parser.add_argument("--pointing-dec", type=float,
                        help="Pointing Dec in degrees (quick mode)")
    parser.add_argument("--pointing-pa", type=float,
                        help="Position angle in degrees (quick mode)")
    parser.add_argument("--sca", type=int,
                        help="SCA number, 1-18 (quick mode)")
    parser.add_argument("--output", type=str,
                        help="Output FITS filename (quick mode)")

    # Shared optional arguments
    parser.add_argument("--catalog-dir", type=str, default=None,
                        help="Path to catalog directory")
    parser.add_argument("--sensitivity-dir", type=str, default=None,
                        help="Path to sensitivity FITS files")
    parser.add_argument("--optical-model", type=str, default=None,
                        help="Path to optical model YAML (wins over "
                             "--optical-model-version)")
    parser.add_argument("--optical-model-version", type=str, default=None,
                        help="Optical-model delivery version, e.g. v0.8 "
                             "(default: the delivery recorded in the data "
                             "dir's data-versions.lock)")
    parser.add_argument("--element", type=str, default=None,
                        choices=["grism", "prism"],
                        help="Dispersing element (default: grism). "
                             "Batch mode reads it from the config instead.")
    parser.add_argument("--psf-cache-dir", type=str, default=None,
                        help="Path to PSF cache directory")
    parser.add_argument("--psf-grid", type=str, default=None, metavar="NXxNY",
                        help="PSF nodes per axis, X then Y (default: 4x4). Batch "
                             "mode reads psf_grid from the config instead.")
    parser.add_argument("--psf-grid-bounds", type=str, default=None,
                        metavar="XMIN,XMAX,YMIN,YMAX",
                        help="PSF node range, FITS SCA coordinates (default: "
                             "50,4050,202,4088). Batch mode reads psf_grid_bounds "
                             "from the config instead.")
    parser.add_argument("--cone-radius", type=float, default=0.6,
                        help="Cone search radius in degrees (default: 0.6)")
    parser.add_argument("--star-batch-size", type=int, default=1000,
                        help="Stars per JIT batch (default: 1000)")
    parser.add_argument("--galaxy-batch-size", type=int, default=100,
                        help="Galaxies per JIT batch (default: 100)")
    parser.add_argument("--galaxy-npix", type=int, default=30,
                        help="Sersic image size in native pixels (default: 30)")
    parser.add_argument("--deposit", choices=("floor", "interp", "interp_gather"),
                        default=None,
                        help="Deposit scheme (default: interp, the exact "
                             "box-overlap deposit; floor is the historical "
                             "deposit; interp_gather is interp computed the "
                             "pre-2026-11 way, for comparison) (quick mode)")
    parser.add_argument("--rebin-dlam", type=parse_rebin_dlam, default=None,
                        help="Rebin counts to this spacing in A before the "
                             "deposit: one value (e.g. 4), per order "
                             "(e.g. 0:40,1:4,2:2; orders left out are not "
                             "rebinned), or 'none' for no rebinning "
                             "(quick mode; default: 0:40,1:4,2:2)")
    parser.add_argument("--hoist-star-psf",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Phase-bin the PSF grid once per SCA for stars "
                             "(faster, +1 PSF grid of memory per order; "
                             "default: on, --no-hoist-star-psf to switch "
                             "off)")
    parser.add_argument("--order-mag-limits", type=parse_order_mag_limits,
                        default=None,
                        help="Per-order brightness cut on F158 AB mag, e.g. "
                             "0:24,2:24: in those orders only sources with "
                             "F158 <= limit are dispersed (quick mode; "
                             "default: none)")
    parser.add_argument("--segment-render",
                        type=_argparse_type(parse_segment_render),
                        default=None,
                        help="Opt-in trace-aligned segment render "
                             "(prototype): wavelength nodes for every order "
                             "(e.g. 12) or per order (e.g. 0:6,1:12,2:28; "
                             "orders left out keep the deposit), auto (the "
                             "fastest measured per backend, source kind and "
                             "order: roman_disperser/render_strategy.py), or "
                             "per source kind, e.g. 'galaxy=auto;star=none' "
                             "(batch key segment_render; default: off)")
    parser.add_argument("--segment-psf-at", choices=("source", "landing"),
                        default="source",
                        help="PSF lookup position of the segment render: "
                             "the direct-image position (default) or each "
                             "node's landing position on the trace (batch "
                             "key segment_psf_at)")
    parser.add_argument("--accumulate",
                        type=_argparse_type(parse_accumulate),
                        default=None,
                        help="Opt-in (prototype): render each source into "
                             "its own window and add the windows in a fixed "
                             "order ('window': batches, vmapped; 'tiled': "
                             "8x8 detector tiles), deterministic on GPU; "
                             "'auto': the fastest (the sequential loop on "
                             "CPU and GPU); per source kind, e.g. "
                             "'star=window' (batch key accumulate; default: "
                             "none = sequential scatter-add)")
    parser.add_argument("--seed", type=int, default=None,
                        help="RNG seed (required for quick mode)")
    parser.add_argument("--exptime", type=float, default=190.22,
                        help="Exposure time in seconds (quick mode)")
    parser.add_argument("--quiet", action="store_true",
                        help="Suppress progress output")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing output directories/files")

    # Multi-GPU / parallel worker arguments
    parser.add_argument("--gpu", type=int, default=None,
                        help="GPU device index (sets CUDA_VISIBLE_DEVICES)")
    parser.add_argument("--cache-dir", type=str, default=None,
                        help="JAX compilation cache directory "
                             "(default: /tmp/jax-cache-grism)")
    parser.add_argument("--worker-index", type=int, default=None,
                        help="This worker's index (0-based) for parallel runs")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Total number of parallel workers")
    parser.add_argument("--warmup-only", action="store_true",
                        help="Compile JIT functions for all SCAs and exit "
                             "(no catalog or pointings needed)")
    parser.add_argument("--log-file", type=str, default=None,
                        help="Redirect all output to this file "
                             "(useful for parallel workers)")

    args = parser.parse_args()

    # Validate worker flags
    if (args.worker_index is None) != (args.num_workers is None):
        parser.error("--worker-index and --num-workers must be used together")
    if args.num_workers is not None and args.num_workers < 1:
        parser.error("--num-workers must be >= 1")
    if args.worker_index is not None and (
        args.worker_index < 0 or args.worker_index >= args.num_workers
    ):
        parser.error("--worker-index must be in [0, num-workers)")

    # Redirect output to log file if requested
    if args.log_file:
        log_path = Path(args.log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fh = open(log_path, "w", buffering=1)  # line-buffered
        sys.stdout = log_fh
        sys.stderr = log_fh

    # Generate config mode
    if args.generate_config:
        with open(args.generate_config, "w") as f:
            f.write(EXAMPLE_CONFIG)
        print(f"Wrote template config to {args.generate_config}")
        return

    # Mosaic mode
    if args.mosaic:
        write_mosaic_from_directory(
            args.mosaic,
            optical_model_path=args.optical_model,
        )
        return

    try:
        psf_model.make_spatial_grid(args.psf_grid, args.psf_grid_bounds)
    except ValueError as e:
        parser.error(str(e))

    # Warmup-only mode (requires --config)
    if args.warmup_only:
        if args.config is None:
            parser.error("--warmup-only requires --config")
        run_warmup(args.config, verbose=not args.quiet,
                   worker_index=args.worker_index,
                   num_workers=args.num_workers)
        return

    # Batch mode
    if args.config:
        if args.pointings is None:
            parser.error("--pointings required with --config (batch mode)")
        run_batch(args.config, args.pointings,
                  verbose=not args.quiet, force=args.force,
                  worker_index=args.worker_index,
                  num_workers=args.num_workers)
        return

    # Quick mode --- validate required arguments
    if args.pointing_dec is None or args.pointing_pa is None:
        parser.error("--pointing-dec and --pointing-pa required in quick mode")
    if args.sca is None:
        parser.error("--sca required in quick mode")
    if args.output is None:
        parser.error("--output required in quick mode")
    if args.seed is None:
        parser.error("--seed required in quick mode")

    build_dispersed_image(
        pointing_ra=args.pointing_ra,
        pointing_dec=args.pointing_dec,
        pointing_pa=args.pointing_pa,
        sca=args.sca,
        output_file=args.output,
        seed=args.seed,
        exptime=args.exptime,
        catalog_dir=args.catalog_dir,
        sensitivity_dir=args.sensitivity_dir,
        optical_model_path=args.optical_model,
        optical_model_version=args.optical_model_version,
        psf_cache_dir=args.psf_cache_dir,
        psf_grid=args.psf_grid,
        psf_grid_bounds=args.psf_grid_bounds,
        element=args.element,
        cone_radius=args.cone_radius,
        star_batch_size=args.star_batch_size,
        galaxy_batch_size=args.galaxy_batch_size,
        galaxy_npix=args.galaxy_npix,
        deposit=args.deposit,
        rebin_dlam=args.rebin_dlam,
        hoist_star_psf=args.hoist_star_psf,
        order_mag_limits=args.order_mag_limits,
        segment_render=args.segment_render,
        segment_psf_at=args.segment_psf_at,
        accumulate=args.accumulate,
        verbose=not args.quiet,
        force=args.force,
    )


if __name__ == "__main__":
    main()
