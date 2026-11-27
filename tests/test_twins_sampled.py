"""Sample-based engine (non-convex envelopes) and the twin tessellation ownership."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("skimage")

from grainsmith.config.resolve import resolve_config  # noqa: E402
from grainsmith.pipeline import run  # noqa: E402
from tests.test_twins_pipeline import EXAMPLE, raw_config  # noqa: E402


def test_sampled_engine_on_additive_weights_envelopes(tmp_path):
    raw = raw_config(tmp_path, "additive", box=80.0, n=6, f3_target=0.25)
    res = run(resolve_config(raw))
    rep = res.twins.report
    assert rep["engine"] == "sampled"
    assert rep["build_stop_reason"] == "tolerance" and abs(rep["f3_coherent"] - 0.25) <= 2e-3
    assert rep["n_registry_failures"] == 0 and rep["n_separation_below_smin"] == 0
    assert rep["n_creation_below_mmin"] == 0 and rep["n_new_misfit_contacts"] == 0
    assert 0.9 < rep["crofton_kappa"] < 1.1 and rep["crofton_n_lines"] == 16000
    g = {r.gate: r for r in res.gates.results()}
    assert g["G7"].passed and g["G28"].passed and "0 atoms deleted" in g["G28"].message
    assert "G27" in g and "n/a" in g["G27"].message         # no exact closure on the sample path


def test_twin_tessellation_ownership_tiles_the_box_exactly_once():
    from tests.twins_common import make_flat, params
    from grainsmith.tessellation.twins.builder import build_exact
    tess, q, L, rng = make_flat(6, 90.0, 3, True)
    res = build_exact(tess, q, params(f3_target=0.3), rng)
    tt = res.tess
    X = np.random.default_rng(0).random((8000, 3)) * L
    shifts = [np.array(t) * L for t in np.ndindex(3, 3, 3)]
    shifts = [s - L for s in shifts]                              # -L, 0, +L per axis
    cnt = np.zeros(len(X), int)
    for i in range(tt.n_grains):
        for s in shifts:
            cnt += tt.owns(X + s, i)
    assert (cnt == 1).all()          # the home cells (with their periodic images) tile the torus exactly once
    lab = tt.grain_of(X)
    own_lab = np.full(len(X), -1)
    for i in range(tt.n_grains):
        for s in shifts:
            own_lab[tt.owns(X + s, i)] = i
    assert np.array_equal(lab, own_lab)      # grain_of agrees with the ownership predicate
    vols = np.array([c.volume for c in tt.cells])
    assert vols.sum() == pytest.approx(float(np.prod(L)), rel=1e-12)
