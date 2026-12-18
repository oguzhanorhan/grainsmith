"""Regression tests for w13-d-c6: the G29 texts name a missing value instead of printing it.

``creation_thickness`` returns ``creation_min_extent_layers = nan`` when no split was recorded (no
lamella was created, e.g. a plain commensurate bicrystal), ``audit`` returns ``min_mirror_separation
= -1`` when there is no lamella separation, and ``min_coherent_slab_layers = nan`` without a
coherent contact.  The twins report (both modes) and the G29 gate message used to print ``nan`` and
``-1``; now they say that no lamella was created.  Text only: ``GateResult.passed``,
``GateResult.measured``, the report CSV values and every text of a run with lamellae are unchanged.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import pytest
import yaml

from grainsmith.config.resolve import resolve_config
from grainsmith.io.twins_report import _final_slab_clause
from grainsmith.pipeline import run
from grainsmith.qa import gate_g29_twin_thickness

_ROOT = Path(__file__).resolve().parent.parent
_NAN = float("nan")


def _run_example(name: str, tmp_path: Path):
    raw = yaml.safe_load((_ROOT / "examples" / "twins" / name).read_text(encoding="utf-8"))
    raw["output"]["directory"] = str(tmp_path / "out")
    return run(resolve_config(raw))


def _g29(res):
    return next(g for g in res.gates.results() if g.gate == "G29")


def _g29_report_line(res) -> str:
    text = (Path(res.outdir) / "twins_report.md").read_text(encoding="utf-8")
    return next(s for s in text.splitlines() if s.startswith("* G29 lamella separations:"))


def _audit(**kw) -> dict:
    """A hand-built audit dict with the keys ``gate_g29_twin_thickness`` reads."""
    a = dict(n_separation_below_smin=0, n_creation_below_mmin=0, n_lamella_separations=2,
             min_mirror_separation=6, min_coherent_slab_layers=6.0,
             coherent_area_share_below_mmin_layers=0.25, creation_min_extent_layers=6.0)
    a.update(kw)
    return a


@pytest.fixture(scope="module")
def s13_run(tmp_path_factory: pytest.TempPathFactory):
    """The twinless Sigma13 bicrystal example: no lamella is created."""
    return _run_example("cu_commensurate_bicrystal_s13.yaml", tmp_path_factory.mktemp("s13"))


@pytest.fixture(scope="module")
def film_run(tmp_path_factory: pytest.TempPathFactory):
    """The commensurate film example: lamellae exist."""
    return _run_example("cu_commensurate_film.yaml", tmp_path_factory.mktemp("film"))


# ---------------------------------------------------------------------------
# a run without lamellae
# ---------------------------------------------------------------------------
def test_s13_report_data_keep_the_internal_values(s13_run):
    """The data contract is untouched: the report dict still holds nan and -1."""
    rep = s13_run.twins.report
    assert rep["n_lamella_separations"] == 0
    assert rep["min_mirror_separation"] == -1
    assert math.isnan(rep["creation_min_extent_layers"])
    assert rep["n_creation_below_mmin"] == 0


def test_s13_report_md_says_no_lamella_was_created(s13_run):
    line = _g29_report_line(s13_run)
    assert "nan" not in line.lower() and "-1" not in line
    assert "no lamella was created" in line
    assert "no separations" in line
    assert "below m_min: **0**" in line
    text = (Path(s13_run.outdir) / "twins_report.md").read_text(encoding="utf-8")
    assert "nan" not in text.lower()                # (a Miller index such as [-1 5 0] is legitimate)


def test_s13_gate_message_says_no_lamella_was_created(s13_run):
    g = _g29(s13_run)
    assert "nan" not in g.message.lower() and "-1" not in g.message
    assert "no lamella was created" in g.message
    assert "no coherent contact" in g.message
    assert g.passed is True
    assert g.measured == -1                       # the number, unchanged (text only)


def test_s13_report_csv_keeps_the_internal_values(s13_run):
    """The CSV is data, not text: the nan of the creation extent is still written as it was."""
    csv_path = Path(s13_run.outdir) / s13_run.config.twins.report_csv
    with csv_path.open(newline="", encoding="utf-8") as fh:
        value = {row["quantity"]: row["value"] for row in csv.DictReader(fh)
                 if row["subkey"] == "value"}
    assert value["min_mirror_separation"] == "-1"
    assert value["creation_min_extent_layers"].lower() == "nan"


# ---------------------------------------------------------------------------
# a run with lamellae: the numbers are printed as before
# ---------------------------------------------------------------------------
def test_film_report_md_prints_the_numeric_minimum(film_run):
    rep = film_run.twins.report
    assert rep["n_lamella_separations"] > 0 and math.isfinite(rep["creation_min_extent_layers"])
    line = _g29_report_line(film_run)
    assert f"minimum s = **{rep['min_mirror_separation']}**" in line
    assert f"at creation (period-aware) {rep['creation_min_extent_layers']:.3f} layers" in line
    assert "no lamella was created" not in line and "no separations" not in line


def test_film_gate_message_prints_the_numeric_minimum(film_run):
    rep = film_run.twins.report
    g = _g29(film_run)
    assert f"minimum s = {rep['min_mirror_separation']} " in g.message
    assert f"(minimum {rep['creation_min_extent_layers']:.3f})" in g.message
    assert f"final minimum slab {rep['min_coherent_slab_layers']:.3f} layers" in g.message
    assert "no lamella was created" not in g.message and "no minimum s" not in g.message
    assert g.passed is True
    assert g.measured == rep["min_mirror_separation"]


# ---------------------------------------------------------------------------
# the gate function on hand-built audit dicts
# ---------------------------------------------------------------------------
def test_gate_g29_finite_audit_keeps_the_text():
    g = gate_g29_twin_thickness(_audit(), s_min=3, m_min=3)
    assert g.passed is True and g.measured == 6
    assert g.message == (
        "2 lamella separation(s); minimum s = 6 (s_min 3), 0 below s_min; 0 piece(s) below "
        "m_min=3 layers at creation (minimum 6.000); final minimum slab 6.000 layers, area share "
        "below m_min 0.250 (diagnostic)")


def test_gate_g29_no_lamella_audit_names_the_missing_values():
    a = _audit(n_lamella_separations=0, min_mirror_separation=-1, creation_min_extent_layers=_NAN,
               min_coherent_slab_layers=_NAN, coherent_area_share_below_mmin_layers=0.0)
    g = gate_g29_twin_thickness(a, s_min=3, m_min=3)
    assert g.passed is True and g.measured == -1
    assert g.message == (
        "0 lamella separation(s), no minimum s (s_min 3), 0 below s_min; 0 piece(s) below "
        "m_min=3 layers at creation (no lamella was created); final minimum slab none (no coherent "
        "contact), area share below m_min 0.000 (diagnostic)")


def test_gate_g29_unevaluated_area_share_is_not_printed_as_nan():
    """The sampled engine does not evaluate the area share (it reports nan)."""
    g = gate_g29_twin_thickness(_audit(coherent_area_share_below_mmin_layers=_NAN), s_min=3, m_min=3)
    assert "nan" not in g.message.lower()
    assert "area share below m_min not evaluated (diagnostic)" in g.message
    assert "minimum s = 6 (s_min 3)" in g.message


def test_gate_g29_pass_and_measured_do_not_depend_on_the_text():
    bad_sep = _audit(n_separation_below_smin=1, min_mirror_separation=2)
    g = gate_g29_twin_thickness(bad_sep, s_min=3, m_min=3)
    assert g.passed is False and g.measured == 2
    bad_cre = _audit(n_creation_below_mmin=1, creation_min_extent_layers=2.5)
    g = gate_g29_twin_thickness(bad_cre, s_min=3, m_min=3)
    assert g.passed is False and "(minimum 2.500)" in g.message


def test_final_slab_clause_finite_and_non_finite():
    assert _final_slab_clause(dict(min_coherent_slab_layers=5.0,
                                   coherent_area_share_below_mmin_layers=0.125)) == (
        "minimum 5.000 layers, 12.5 % of the coherent area below m_min")
    no_contact = _final_slab_clause(dict(min_coherent_slab_layers=_NAN,
                                         coherent_area_share_below_mmin_layers=_NAN))
    assert no_contact == "no coherent contact, area share below m_min not evaluated"
    assert "nan" not in no_contact.lower()
