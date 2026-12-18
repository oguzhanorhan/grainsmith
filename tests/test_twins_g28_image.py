"""G28 deletion count is image-aware.

The overlap ledger books every deletion on its piece pair; a pair of twin pieces can touch
through a listed coherent plane AND, elsewhere, through a periodic seam of the same two pieces
(another periodic image, e.g. a TRD that touches its own image).  Only a deletion at the listed
coherent contact -- same pair, same image -- is a coherent-plane overlap.  The regression is the
120 A anisotropic seed-0 run (a seam deletion booked on the coherent pair 12/13 tripped G28
although the model was clean); here the same bookkeeping is pinned on constructed cases whose
stored positions follow the contact convention  x_a = y_b + shift.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from grainsmith.atoms.fill import AtomBlock
from grainsmith.atoms.overlap import OverlapLedger, remove_overlaps
from grainsmith.io.twins_report import n_deleted_coherent
from grainsmith.qa import gate_g28_twin_registry
from grainsmith.tessellation.flat import FlatTessellation

L = np.array([20.0, 20.0, 20.0])
PER = [True, True, True]


def _tess():
    return FlatTessellation(np.array([[5.0, 10.0, 10.0], [15.0, 10.0, 10.0]]), L, PER)


def _atoms(pos, grain):
    return AtomBlock(pos=np.asarray(pos, dtype=np.float64),
                     species=np.array(["Cu"] * len(grain), dtype="U2"),
                     grain=np.asarray(grain, dtype=np.int32))


def _res(contacts):
    """contacts: list of (a, b, shift, area, label)."""
    return SimpleNamespace(contacts=dict(
        a=np.array([c[0] for c in contacts]), b=np.array([c[1] for c in contacts]),
        shift=np.array([c[2] for c in contacts], dtype=float),
        area=np.array([c[3] for c in contacts], dtype=float),
        label=np.array([c[4] for c in contacts], dtype="U20"),
        strict_code=np.full(len(contacts), 0)))


def _reports(ledger):
    return [SimpleNamespace(grain_i=i, grain_j=j, n_overlap_deleted=n)
            for (i, j), n in ledger.deletions_by_pair.items()]


def _run(pos, grain, policy="keep_lower_id"):
    return remove_overlaps(_atoms(pos, grain), _tess(), cutoff=2.0, policy=policy,
                           periodic=PER, box_lengths=L, record_images=True)


def test_ledger_image_is_the_stored_minus_minimum_image_separation():
    # grain 0 atom at x = 0.5, grain 1 atom stored at x = 19.5: they touch across the x face
    _, led = _run([[0.5, 10, 10], [19.5, 10, 10]], [0, 1])
    assert led.images_recorded and led.deletions_by_pair == {(0, 1): 1}
    assert led.deletions_by_pair_image == {(0, 1): {(20.0, 0.0, 0.0): 1}}
    # inside the box: image (0, 0, 0)
    _, led = _run([[9.5, 10, 10], [10.5, 10, 10]], [0, 1])
    assert led.deletions_by_pair_image == {(0, 1): {(0.0, 0.0, 0.0): 1}}
    # the image is oriented lower -> higher grain id whatever the atom order
    _, led = _run([[19.5, 10, 10], [0.5, 10, 10]], [1, 0])
    assert led.deletions_by_pair_image == {(0, 1): {(20.0, 0.0, 0.0): 1}}


def test_recording_images_changes_no_deletion():
    pos = [[0.5, 10, 10], [19.5, 10, 10], [9.5, 3, 3], [10.5, 3, 3], [5, 15, 15]]
    grain = [0, 1, 0, 1, 0]
    for policy in ("delete_shallower", "keep_lower_id", "midpoint_merge"):
        r1, l1 = remove_overlaps(_atoms(pos, grain), _tess(), cutoff=2.0, policy=policy,
                                 periodic=PER, box_lengths=L)
        r2, l2 = _run(pos, grain, policy)
        assert np.array_equal(r1.pos, r2.pos) and np.array_equal(r1.grain, r2.grain)
        assert l1.deletions_by_pair == l2.deletions_by_pair and not l1.deletions_by_pair_image
        assert sum(sum(v.values()) for v in l2.deletions_by_pair_image.values()) == l2.total_deleted


def test_coherent_overlap_at_the_listed_contact_is_still_caught():
    # contact (0, 1, shift 0): x_0 = y_1.  Atoms touch inside the box.
    _, led = _run([[9.5, 10, 10], [10.5, 10, 10]], [0, 1])
    res = _res([(0, 1, (0, 0, 0), 100.0, "coherent_twin")])
    n = n_deleted_coherent(res, _reports(led), led)
    assert n == 1
    assert not gate_g28_twin_registry(dict(n_registry_failures=0, n_coherent_contacts=1), n).passed


def test_coherent_contact_across_a_periodic_face_is_caught_with_its_shift():
    # contact (0, 1, shift (-20, 0, 0)): x_0 = y_1 - 20 -> 0.5 = 19.5 - 20  (the pair above)
    _, led = _run([[0.5, 10, 10], [19.5, 10, 10]], [0, 1])
    assert n_deleted_coherent(_res([(0, 1, (-20, 0, 0), 100.0, "coherent_twin")]),
                              _reports(led), led) == 1
    # the same contact listed in the reverse order is (1, 0, shift (+20, 0, 0))
    assert n_deleted_coherent(_res([(1, 0, (20, 0, 0), 100.0, "coherent_twin")]),
                              _reports(led), led) == 1
    # a contact at the wrong image (shift 0, or the opposite face) does not own this deletion
    for s in ((0, 0, 0), (20, 0, 0), (0, -20, 0)):
        assert n_deleted_coherent(_res([(0, 1, s, 100.0, "coherent_twin")]),
                                  _reports(led), led) == 0


def test_seam_deletion_of_a_coherent_pair_is_not_a_coherent_overlap():
    """The 120 A aniso seed-0 case: the pair's only listed contact is the coherent plane (shift 0),
    the deleted atoms touch across the periodic face of the same two pieces."""
    _, led = _run([[0.5, 10, 10], [19.5, 10, 10]], [0, 1])
    res = _res([(0, 1, (0, 0, 0), 2948.0, "coherent_twin")])
    assert led.deletions_by_pair == {(0, 1): 1}
    assert n_deleted_coherent(res, _reports(led), led) == 0
    # image-blind accounting (no image bookkeeping) is the old pair-level count
    led_blind = OverlapLedger()
    led_blind.record("Cu", 0, 1)
    assert n_deleted_coherent(res, _reports(led_blind), led_blind) == 1
    assert n_deleted_coherent(res, _reports(led_blind)) == 1


def test_pair_with_a_non_coherent_contact_is_never_counted():
    _, led = _run([[9.5, 10, 10], [10.5, 10, 10]], [0, 1])
    res = _res([(0, 1, (0, 0, 0), 100.0, "coherent_twin"), (0, 1, (0, 0, 0), 5.0, "incoherent_S3")])
    assert n_deleted_coherent(res, _reports(led), led) == 0


def test_both_images_of_one_pair_are_counted_separately():
    # one deletion inside the box (image 0) and one across the x face (image (20, 0, 0)) of the
    # SAME pair; only the one at the listed coherent contact (shift 0) is booked.
    _, led = _run([[9.5, 3, 3], [10.5, 3, 3], [0.5, 15, 15], [19.5, 15, 15]], [0, 1, 0, 1])
    assert led.deletions_by_pair == {(0, 1): 2}
    res = _res([(0, 1, (0, 0, 0), 100.0, "coherent_twin")])
    assert n_deleted_coherent(res, _reports(led), led) == 1
