"""Sample-based engine (non-convex envelopes) and the twin tessellation ownership."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("skimage")

from grainsmith.config.resolve import resolve_config  # noqa: E402
from grainsmith.pipeline import run  # noqa: E402
from tests.test_twins_pipeline import EXAMPLE, raw_config, read_csv  # noqa: E402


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


# --------------------------------------------------------------------------
# perturbed_distance envelopes (self-affine / G5 connectivity repair) + twins
# --------------------------------------------------------------------------

def _perturbed_twin_tessellation(L=80.0, n=6):
    """Small perturbed_distance parent (8 voxels touched by G5 repair) cut into twin pieces."""
    from scipy.spatial.transform import Rotation

    from grainsmith.orientation.quaternion import matrix_to_quat
    from grainsmith.tessellation.twins.sampled import build_sampled
    from tests.test_perturbed import _make
    from tests.twins_common import params

    parent, _seeds, box, _msd, _amax = _make(n=n, L=L, amplitude_frac=1.0, hurst=0.5,
                                             grid_size=24, geom_seed=4, field_seed=104)
    assert parent._override_labels is not None and parent._touched_mask.sum() > 0
    R = Rotation.random(n, rng=np.random.default_rng(3)).as_matrix()
    q = np.array([matrix_to_quat(r) for r in R])
    res = build_sampled(parent, q, params(f3_target=0.3), np.random.default_rng(5), box)
    return parent, res.tess, box


def test_sampled_twin_tessellation_forwards_envelope_summary_values():
    """B1: the summary reads n_colors / reassigned_fraction of the twin wrapper; both are the
    envelope's own (parent) values, exposed by name -- and absent for envelopes without them."""
    parent, tt, _box = _perturbed_twin_tessellation()
    assert tt.n_colors == parent.n_colors and isinstance(tt.n_colors, int)
    assert tt.reassigned_fraction == parent.reassigned_fraction > 0.0
    assert getattr(tt, "no_such_envelope_attribute", None) is None      # no blanket forwarding
    with pytest.raises(AttributeError):
        tt.no_such_envelope_attribute
    from tests.twins_common import make_flat
    assert not hasattr(make_flat(4, 60.0, 1)[0], "n_colors")             # a flat parent has none


def test_perturbed_twin_ownership_tiles_the_torus_inside_g5_repaired_voxels():
    """B2: pieces own each wrapped point in exactly ONE periodic image.

    G5 repair relabels voxels in the wrapped box, so ``PerturbedDistanceTessellation.owns`` is
    True for every image of a repaired voxel; the cut-plane half-spaces of the twin pieces live
    in the home frame, so different images were assigned to different (twin-related) pieces and
    their lattices overlapped without registry (G28 failures)."""
    parent, tt, box = _perturbed_twin_tessellation()
    h = np.asarray(parent._override_h)
    vox = np.argwhere(parent._touched_mask)
    X = np.vstack([(vox + 0.5) * h,                                  # centres of the repaired voxels
                   (vox + np.random.default_rng(1).random(vox.shape)) * h,
                   np.random.default_rng(2).random((4000, 3)) * box])
    shifts = [np.array(t) * box - box for t in np.ndindex(3, 3, 3)]
    cnt = np.zeros(len(X), int)
    own_lab = np.full(len(X), -1)
    for i in range(tt.n_grains):
        for s in shifts:
            o = tt.owns(X + s, i)
            cnt += o
            own_lab[o] = i
    assert (cnt == 1).all()
    assert np.array_equal(tt.grain_of(X), own_lab)                   # grain_of == ownership predicate


def test_pipeline_selfaffine_twins_runs_and_writes_summary(tmp_path):
    """B1 end to end: self-affine envelope + twins used to crash in _summary_rows after all gates."""
    raw = raw_config(tmp_path, "additive", box=80.0, n=6, f3_target=0.25)
    raw["boundaries"]["curved"] = {"method": "perturbed_distance", "spectrum": "self_affine",
                                   "amplitude": 2.0, "hurst": 0.8, "l_min": 12.0, "l_max": 40.0}
    res = run(resolve_config(raw))
    g = {r.gate: r for r in res.gates.results()}
    assert g["G7"].passed and g["G28"].passed
    rows = {(r["section"], r["key"]): r["value"] for r in read_csv(Path(res.outdir) / "summary.csv")}
    assert int(rows[("tessellation", "n_colors")]) >= 1
    assert float(rows[("tessellation", "reassigned_fraction")]) >= 0.0
