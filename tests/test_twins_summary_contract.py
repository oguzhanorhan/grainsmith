"""B1-class contract: everything ``pipeline._summary_rows`` and the METHODS writer read from the
tessellation object that FOLLOWS the twin stage must exist on the twin wrapper (and must be the
envelope's own value).  B1 (n_colors / reassigned_fraction) and its sibling (reference_wavelength,
kappa, amplitude_total_rms under ``amplitude_convention: reference_wavelength``) both crashed only
after all gates had passed, because the wrapper did not expose what the envelope does.  The test
runs the full pipeline (summary rows + METHODS.md) for geometry x amplitude_convention x twins.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("skimage")

from grainsmith.config.resolve import resolve_config  # noqa: E402
from grainsmith.pipeline import run  # noqa: E402
from tests.test_twins_pipeline import raw_config, read_csv  # noqa: E402

REF_WL = 20.0
ENVELOPE_KEYS = ("reference_wavelength_A", "kappa", "amplitude_total_rms_A", "n_colors",
                 "reassigned_fraction")
# (case id, family passed to raw_config, curved block or None, amplitude_convention)
CASES = [
    ("flat", "flat", None, None),
    ("power", "power", None, None),
    ("warp", "power", {"method": "warp", "base": "power", "amplitude": 2.0,
                       "correlation_length": 40.0}, None),
    ("additive", "additive", {"method": "additive_weights", "weight_sigma": 3.0}, None),
    ("anisotropic", "flat", {"method": "anisotropic", "aspect_ratio_range": [1.0, 2.0]}, None),
    ("pd_gaussian", "flat", {"method": "perturbed_distance", "spectrum": "gaussian",
                              "amplitude": 1.0, "correlation_length": 20.0}, None),
    ("pd_selfaffine_total_rms", "flat",
     {"method": "perturbed_distance", "spectrum": "self_affine", "amplitude": 1.0,
      "hurst": 0.8, "l_min": 12.0, "l_max": 40.0}, "total_rms"),
    ("pd_selfaffine_reference_wavelength", "flat",
     {"method": "perturbed_distance", "spectrum": "self_affine", "amplitude": 0.6,
      "hurst": 0.8, "l_min": 12.0, "l_max": 40.0,
      "reference_wavelength": REF_WL}, "reference_wavelength"),
]
_CACHE: dict = {}


def _run(tmp_path_factory, case, twins):
    key = (case[0], twins)
    if key not in _CACHE:
        cid, family, curved, conv = case
        out = tmp_path_factory.mktemp(f"{cid}_{'tw' if twins else 'plain'}")
        raw = raw_config(out, family, f3_target=0.25)
        if curved is not None:
            raw["boundaries"] = dict(raw["boundaries"], geometry="curved",
                                     curved=dict(curved, **({"amplitude_convention": conv}
                                                            if conv else {})))
            raw["analysis"] = {"gb_character": False, "csl": False}
        if not twins:
            raw.pop("twins")
        res = run(resolve_config(raw))
        rows = {(r["section"], r["key"]): r["value"]
                for r in read_csv(Path(res.outdir) / "summary.csv")}
        methods = (Path(res.outdir) / "METHODS.md").read_text(encoding="utf-8")
        _CACHE[key] = (res, rows, methods)
    return _CACHE[key]


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_summary_rows_and_methods_complete_under_twins(tmp_path_factory, case):
    cid, _family, curved, conv = case
    res, rows, methods = _run(tmp_path_factory, case, True)
    assert res.gates.all_passed()
    assert methods.strip()
    plain = _run(tmp_path_factory, case, False)
    # every tessellation row of the no-twins run is also reported with the twin wrapper
    # (identical value for the envelope quantities: twin cuts do not change the envelope)
    for (sec, key), val in plain[1].items():
        if sec != "tessellation":
            continue
        assert (sec, key) in rows, (cid, key)
        if key in ENVELOPE_KEYS:
            assert rows[(sec, key)] == val, (cid, key, rows[(sec, key)], val)
    if conv == "reference_wavelength":
        # the value comes from the envelope, not from the config-level fallback l_max (= 40)
        assert float(rows[("tessellation", "reference_wavelength_A")]) == REF_WL
        assert float(rows[("tessellation", "kappa")]) == pytest.approx(
            float(plain[1][("tessellation", "kappa")]), rel=0, abs=0)
        assert f"at the {REF_WL:g} Å reference wavelength" in methods
        assert f"{float(rows[('tessellation', 'amplitude_total_rms_A')]):g} Å, κ = " in methods
    if curved is not None and curved["method"] == "perturbed_distance":
        for k in ("n_colors", "reassigned_fraction"):
            assert ("tessellation", k) in rows
        assert "periodic connectivity was repaired" in methods


def test_wrapper_envelope_properties_are_named_and_not_a_catch_all():
    """The wrapper delegates exactly the envelope quantities the reports read, by name."""
    from grainsmith.tessellation.twins.sampled import TwinSampledTessellation as T
    for name in ("n_colors", "reassigned_fraction", "reference_wavelength", "kappa",
                 "amplitude_total_rms", "grad_max", "field", "is_warp_geometry"):
        assert isinstance(getattr(T, name), property), name
    assert "__getattr__" not in vars(T)


# --------------------------------------------------------------------------------------
# O1: warp-field reporting under twins.  The warp reports (summary row max_grad_u, the METHODS
# sentence, diagnostics/warp_field_stats.dat) describe the warp field u(x); the twin stage
# replaces the pipeline's tess by a wrapper that is not a WarpTessellation but leaves u(x)
# untouched, so every value must equal that of the same config (same seed) without twins.
WARP_CURVED = {"method": "warp", "base": "power", "amplitude": 2.0, "correlation_length": 40.0}
GUARD_RE = re.compile(r"max‖∇u‖ = (\S+) < ")


def _run_warp(tmp_path_factory, twins: bool, curved=WARP_CURVED, family="power"):
    key = ("warp_o1", twins, family, curved["method"])
    if key not in _CACHE:
        out = tmp_path_factory.mktemp(f"o1_{curved['method']}_{'tw' if twins else 'plain'}")
        raw = raw_config(out, family, f3_target=0.25)
        raw["meta"]["verbose"] = 3                      # warp_field_stats.dat is a verbose>=3 dump
        raw["boundaries"] = dict(raw["boundaries"], geometry="curved", curved=dict(curved))
        raw["analysis"] = {"gb_character": False, "csl": False}
        if not twins:
            raw.pop("twins")
        res = run(resolve_config(raw))
        o = Path(res.outdir)
        rows = {(r["section"], r["key"]): r["value"] for r in read_csv(o / "summary.csv")}
        methods = (o / "METHODS.md").read_text(encoding="utf-8")
        stats = o / "diagnostics" / "warp_field_stats.dat"
        # first line of the dump is the provenance/timestamp header
        stats_body = (stats.read_text(encoding="utf-8").splitlines()[1:]
                      if stats.is_file() else None)
        _CACHE[key] = (res, rows, methods, stats_body)
    return _CACHE[key]


def test_warp_field_reports_under_twins_equal_the_untwinned_ones(tmp_path_factory):
    res_t, rows_t, meth_t, stats_t = _run_warp(tmp_path_factory, True)
    res_p, rows_p, meth_p, stats_p = _run_warp(tmp_path_factory, False)
    assert res_t.gates.all_passed() and res_p.gates.all_passed()
    # summary.csv row
    assert ("tessellation", "max_grad_u") in rows_t
    assert rows_t[("tessellation", "max_grad_u")] == rows_p[("tessellation", "max_grad_u")]
    g6 = {r.gate: r for r in res_t.gates.results()}["G6"]
    assert float(rows_t[("tessellation", "max_grad_u")]) == pytest.approx(g6.measured, rel=1e-6)
    # METHODS sentence (no "n/a" placeholder), numerically identical to the untwinned run
    gt, gp = GUARD_RE.search(meth_t), GUARD_RE.search(meth_p)
    assert gt and gp and gt.group(1) != "n/a"
    assert gt.group(1) == gp.group(1)
    # diagnostics/warp_field_stats.dat: written, body identical (max_grad_u, rms_u_x/y/z, max_norm_u)
    assert stats_t is not None and stats_p is not None
    assert [ln.split()[0] for ln in stats_t] == ["max_grad_u", "rms_u_x", "rms_u_y", "rms_u_z",
                                                 "max_norm_u"]
    assert stats_t == stats_p


@pytest.mark.parametrize("curved,family", [
    (None, "power"),
    ({"method": "additive_weights", "weight_sigma": 3.0}, "additive"),
])
def test_no_warp_reports_without_a_warp_geometry_under_twins(tmp_path_factory, curved, family):
    """The test is True exactly for warp geometry: a twinned non-warp model gets no warp row/file."""
    key = ("o1_nowarp", family)
    if key not in _CACHE:
        out = tmp_path_factory.mktemp(f"o1_nowarp_{family}")
        raw = raw_config(out, family, f3_target=0.25)
        raw["meta"]["verbose"] = 3
        res = run(resolve_config(raw))
        o = Path(res.outdir)
        _CACHE[key] = ({(r["section"], r["key"]) for r in read_csv(o / "summary.csv")}, o)
    rows, o = _CACHE[key]
    assert ("tessellation", "max_grad_u") not in rows
    assert not (o / "diagnostics" / "warp_field_stats.dat").exists()


def test_is_warp_geometry_discriminates_wrapper_levels():
    from grainsmith.tessellation.flat import FlatTessellation
    from grainsmith.tessellation.twins.sampled import TwinSampledTessellation as T
    from grainsmith.tessellation.warp import WarpTessellation, is_warp_geometry

    def wrapper(parent):
        w = object.__new__(T)
        w._parent = parent
        return w

    warp = object.__new__(WarpTessellation)
    flat = object.__new__(FlatTessellation)
    assert is_warp_geometry(warp) is True and is_warp_geometry(wrapper(warp)) is True
    assert is_warp_geometry(flat) is False and is_warp_geometry(wrapper(flat)) is False
    # delegation is by name and read-only
    warp._grad_max, warp._field = 0.25, "u"
    w = wrapper(warp)
    assert (w.grad_max, w.field) == (0.25, "u")
    for name in ("grad_max", "field", "is_warp_geometry"):
        with pytest.raises(AttributeError):
            setattr(w, name, 1.0)
