"""The shipped examples/amorphous group: the CIF is the generator's output and the
provenance numbers quoted in its README / YAML header are what the CIF measures."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ase")

from grainsmith.atoms import amorphous as am
from grainsmith.config.resolve import load_config

EX = Path(__file__).resolve().parents[1] / "examples" / "amorphous"
CIF = EX / "glass_Cu_synthetic_3000.cif"
CIF_SHA256 = "788a507e2a5d6667db4ad32c151cc8e6f54452337406d9f6306066bd9523b14e"


def test_example_cif_provenance_matches_the_readme():
    assert hashlib.sha256(CIF.read_bytes()).hexdigest() == CIF_SHA256
    assert CIF_SHA256 in (EX / "README.md").read_text()
    from ase.io import read
    at = read(str(CIF))
    A = np.array(at.cell).T
    assert len(at) == 3000 and A[0, 0] == pytest.approx(32.840715823708194)
    from grainsmith.atoms.fill import _compute_d_nn
    d_min = _compute_d_nn(np.linalg.solve(A, at.positions.T).T, A)
    info = am.glass_cell_info(at.positions, A, d_min, d_ref_user=None,
                              random_rotation=True, label="example")
    assert info.r1_A == pytest.approx(2.47, abs=1e-9)             # README / CIF header
    assert info.d_min_A == pytest.approx(2.3114, abs=5e-5)
    assert info.rho_per_A3 == pytest.approx(0.0847, abs=1e-6)
    assert info.l_min_A == pytest.approx(32.840716, abs=1e-6)


def test_example_config_loads_as_a_two_phase_amorphous_composite():
    cfg = load_config(EX / "cu_amorphous_nanocomposite.yaml")
    assert [p.name for p in cfg.phases] == ["cu", "glass"]
    assert cfg.phases[1].crystal.phase_kind == "amorphous"
    assert cfg.phases[0].crystal.phase_kind is None
    assert cfg.phases[1].crystal.space_group.number == 1
    assert cfg.orientation.scheme == "random_uniform" and not cfg.analysis.csl
