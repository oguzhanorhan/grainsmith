"""B1-class contract: everything ``pipeline._summary_rows`` and the METHODS writer read from the
tessellation object that FOLLOWS the twin stage must exist on the twin wrapper (and must be the
envelope's own value).  B1 (n_colors / reassigned_fraction) and its sibling (reference_wavelength,
kappa, amplitude_total_rms under ``amplitude_convention: reference_wavelength``) both crashed only
after all gates had passed, because the wrapper did not expose what the envelope does.  The test
runs the full pipeline (summary rows + METHODS.md) for geometry x amplitude_convention x twins.
"""
from __future__ import annotations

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
# Known open item (STATUS_b1class_b3.md, "open items"): a warp envelope under twins reports no
# max_grad_u row (the row is gated by isinstance(tess, WarpTessellation)); not part of B1-class.
KNOWN_ABSENT_UNDER_TWINS = {("warp", "max_grad_u")}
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
        if sec != "tessellation" or (cid, key) in KNOWN_ABSENT_UNDER_TWINS:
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
                 "amplitude_total_rms"):
        assert isinstance(getattr(T, name), property), name
    assert "__getattr__" not in vars(T)
