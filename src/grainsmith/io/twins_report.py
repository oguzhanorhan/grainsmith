"""Twin outputs: grains.csv / boundaries.csv extra columns, twins report CSV/MD, summary rows.

Output contract (``twins:`` runs only; runs without the block write none of this):

grains.csv gains (after the standard columns)
    parent_envelope_id   id of the twin-related domain (TRD) the piece was cut from
    generation           twin generation (0 = parent orientation, +1 per mirror operation)
    bsp_depth            number of {111} cuts on the piece's path from its TRD
    twin_role            root | near | twin | far  (position in the creating operation)
    twin_plane_hkl       {111} family of the creating plane in the piece's own crystal frame
    twin_plane_nx/ny/nz  lab-frame unit normal of the creating plane (0 for roots)
    lamella_layers       cut-plane layers of the lamella this piece IS (twin role), else -1
    mirror_separation    mirror-layer separation s of that lamella, else -1
    twin_id              twin index k: 0 = the piece has the PARENT orientation (disorientation
                         from the parent TRD below TWIN_PARENT_ORIENTATION_TOL_DEG, whatever its
                         role), k = 1, 2, ... for the twin-orientation pieces of that parent in
                         ascending piece id
    molecule_id          per-atom code of the piece: parent*TWIN_ID_BASE + twin_id with parent =
                         parent_envelope_id + 1 (the LAMMPS molecule id of a twin run)
    grain_twin           the same code as the label "P_k" (P = parent_envelope_id + 1, k = twin_id)
    (``seed_x/y/z`` of a twin piece is its LATTICE ORIGIN c: atom = c + R @ lattice)

boundaries.csv gains
    coherent             true iff every contact of the pair is a coherent {111} twin
    coherent_area_A2     coherent-twin area of the pair
    boundary_type        type of the largest contact of the pair: coherent_twin |
                         incoherent_S3 | S9 | S27a | S27b | own_image | random |
                         identity_perfect | identity_inherited | identity_new_misfit
    sigma_exact          strict (<= 1e-6 deg from the EXACT rotation) Sigma of the pair:
                         3 | 9 | 27a | 27b | '' (``csl_sigma`` keeps the Brandon assignment)
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from grainsmith.io.common import atomic_writer, fmt
from grainsmith.tessellation.twins import crystallography as xtal

#: match tolerance (A) between the periodic image of a deleted pair and a contact shift (G28):
#: both are exact box-vector multiples (>= a few A apart) up to rounding (<= 1e-6 A as stored).
IMAGE_MATCH_TOL_A = 1e-3

GRAINS_COLUMNS_TWINS: list[str] = [
    "parent_envelope_id", "generation", "bsp_depth", "twin_role", "twin_plane_hkl",
    "twin_plane_nx", "twin_plane_ny", "twin_plane_nz", "lamella_layers",
    "mirror_separation", "twin_id", "molecule_id", "grain_twin",
]
BOUNDARIES_COLUMNS_TWINS: list[str] = [
    "coherent", "coherent_area_A2", "boundary_type", "sigma_exact",
]
CONTACT_COLUMNS: list[str] = [
    "piece_a", "piece_b", "kind", "area_A2", "nx", "ny", "nz", "shift_x", "shift_y",
    "shift_z", "boundary_type", "sigma_exact", "strict_sigma3", "strict_sigma9", "coherent",
    "plane_dev_a_deg", "plane_dev_b_deg", "disorientation_deg",
]


def grains_extra(res) -> dict[str, list]:
    """Extra grains.csv columns, one value per piece (final piece-id order)."""
    n = res.n_pieces
    return {
        "parent_envelope_id": [int(x) for x in res.trd_of],
        "generation": [int(x) for x in res.generation],
        "bsp_depth": [int(x) for x in res.depth],
        "twin_role": list(res.role),
        "twin_plane_hkl": list(res.variant),
        "twin_plane_nx": [float(res.plane_normal[i, 0]) for i in range(n)],
        "twin_plane_ny": [float(res.plane_normal[i, 1]) for i in range(n)],
        "twin_plane_nz": [float(res.plane_normal[i, 2]) for i in range(n)],
        "lamella_layers": [int(x) for x in res.lamella_layers],
        "mirror_separation": [int(x) for x in res.mirror_sep],
        "twin_id": [int(x) for x in res.twin_index],
        "molecule_id": [int(x) for x in res.molecule_id],
        "grain_twin": list(res.grain_twin),
    }


def twin_id_convention_line(res=None) -> str:
    """One-sentence statement of the per-atom twin-code convention (reports, METHODS)."""
    from grainsmith.constants import TWIN_ID_BASE

    tail = ""
    if res is not None and res.twin_index is not None:
        nk = int(np.count_nonzero(res.twin_index > 0))
        tail = (f" This run: {res.n_pieces} pieces = {len(set(res.molecule_id.tolist()))} distinct "
                f"codes ({nk} twin-orientation pieces, {res.n_pieces - nk} pieces with the parent "
                f"orientation).")
    return (f"Per-atom identification: molecule id = parent grain number * {TWIN_ID_BASE} + twin "
            f"index (parent grain number = parent_envelope_id + 1; twin index 0 = parent "
            f"orientation, 1, 2, ... = the twin-orientation pieces of that parent in ascending "
            f"piece id); the extxyz file carries the integer columns parent_grain and twin_id "
            f"besides grain (= piece id), and grains.csv maps every piece to its "
            f"molecule_id and label grain_twin (\"P_k\")." + tail)


def pair_table(res) -> dict[tuple[int, int], dict]:
    """Per piece pair (i<j): total/coherent area, dominant type, strict Sigma."""
    ct = res.contacts
    pairs: dict[tuple[int, int], dict] = {}
    for k in range(len(ct["area"])):
        a, b = int(ct["a"][k]), int(ct["b"][k])
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        d = pairs.setdefault(key, dict(area=0.0, coh=0.0, by={}, code=int(ct["strict_code"][k]),
                                       coh_shifts=[], other_shifts=[]))
        d["area"] += float(ct["area"][k])
        lab = str(ct["label"][k])
        d["by"][lab] = d["by"].get(lab, 0.0) + float(ct["area"][k])
        # contact (a, b, s): x_a = y_b + s.  Stored oriented lo -> hi: x_lo = y_hi + s_lohi.
        sh = np.asarray(ct["shift"][k], dtype=np.float64)
        sh = sh if a <= b else -sh
        if lab == "coherent_twin":
            d["coh"] += float(ct["area"][k])
            d["coh_shifts"].append(sh)
        else:
            d["other_shifts"].append(sh)
    return pairs


def _boundary_contacts(res):
    """``res`` reduced to the contacts that are grain boundaries: the ``identity_perfect`` contacts (pieces of
    one lattice-continuous crystal, e.g. a periodic box face cut) are not.  ``pair_table`` only reads
    ``contacts``."""
    ct = res.contacts
    keep = np.asarray(ct["label"]) != "identity_perfect"
    return SimpleNamespace(contacts={k: np.asarray(v)[keep] for k, v in ct.items()})


def boundaries_extra(res, boundary_reports) -> dict[str, list]:
    """Extra boundaries.csv columns, one value per row of ``boundary_reports``.

    A row describes the grain-boundary contacts of its piece pair: ``identity_perfect`` contacts are no
    boundary, so they neither enter the area, the type or the coherent share of a pair that also has other
    contacts, nor does a pair that has only such contacts get a row.  (A row the tessellation still exposes for
    such a pair keeps the label of its contacts.)"""
    every = pair_table(res)
    pairs = pair_table(_boundary_contacts(res))
    out: dict[str, list] = {c: [] for c in BOUNDARIES_COLUMNS_TWINS}
    for r in boundary_reports:
        d = pairs.get((r.grain_i, r.grain_j)) or every.get((r.grain_i, r.grain_j))
        if d is None:
            out["coherent"].append(False)
            out["coherent_area_A2"].append(0.0)
            out["boundary_type"].append("")
            out["sigma_exact"].append("")
            continue
        top = max(sorted(d["by"]), key=lambda k: d["by"][k])
        out["coherent"].append(bool(d["coh"] >= d["area"] * (1.0 - 1e-12)))
        out["coherent_area_A2"].append(float(d["coh"]))
        out["boundary_type"].append(top)
        out["sigma_exact"].append(xtal.KEYS[d["code"]] if d["code"] >= 0 else "")
    return out


def n_deleted_coherent(res, boundary_reports, ledger=None, tol_A: float = IMAGE_MATCH_TOL_A) -> int:
    """Atoms deleted by overlap removal across a coherent contact (gate G28).

    With *ledger* carrying the image bookkeeping (``OverlapLedger.images_recorded``) a deletion is
    booked when the periodic image of the deleted pair equals the shift of one of the pair's
    coherent contacts, so that the two atoms touch THROUGH that contact.  This holds for every
    pair that has a coherent contact, purely coherent or not: a pair that also touches across a
    periodic seam, or through an incoherent plane, keeps its coherent contact checked, and a
    deletion at one of the pair's OTHER contacts (another image) is not a coherent-plane overlap.
    A deletion at an image that a non-coherent contact of the same pair also has is not certified
    as coherent either (the two contacts cannot be told apart by their image); a pair of convex
    pieces has at most one contact per image, so this only arises for inconsistent tables.

    Without the image bookkeeping (``ledger`` omitted or recorded without images) the only
    available number is the pair-level count ``r.n_overlap_deleted``, which cannot say which
    contact a deletion belongs to.  It is returned for a PURELY coherent pair (every listed contact
    of the pair is a coherent twin plane) and a pair that also has a non-coherent contact is not
    counted: an incoherent or seam deletion is never booked as coherent.  The image-aware path
    above is the exact test; pipeline G28 always runs with it for twin runs with overlap removal.

    Contact (a, b, s) means ``x_a = y_b + s``; for the stored positions ``r_lo`` / ``r_hi`` of
    the two deleted atoms ``(r_hi - r_lo) - minimg(r_hi - r_lo) = -s_lohi`` (see
    ``OverlapLedger.deletions_by_pair_image``).
    """
    pairs = pair_table(res)
    image_aware = ledger is not None and getattr(ledger, "images_recorded", False)
    tot = 0
    for r in boundary_reports:
        key = (r.grain_i, r.grain_j)
        d = pairs.get(key)
        if d is None or not d["coh"] > 0:
            continue
        if not image_aware:
            if d["coh"] >= d["area"] * (1 - 1e-12):            # purely coherent pair
                tot += int(r.n_overlap_deleted)
            continue
        wanted = [-np.asarray(s, dtype=np.float64) for s in d["coh_shifts"]]
        foreign = [-np.asarray(s, dtype=np.float64) for s in d["other_shifts"]]
        for img, cnt in ledger.deletions_by_pair_image.get(key, {}).items():
            im = np.asarray(img, dtype=np.float64)
            if (any(float(np.max(np.abs(im - w))) <= tol_A for w in wanted)
                    and not any(float(np.max(np.abs(im - f))) <= tol_A for f in foreign)):
                tot += int(cnt)
    return tot


def _scalar_rows(report: dict) -> list[tuple[str, str, object]]:
    rows = []
    for k, v in report.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                rows.append((k, str(kk), vv))
        elif isinstance(v, (list, tuple)):
            if k.startswith("lamella_"):
                arr = np.asarray(v)
                rows.append((k, "count", int(arr.size)))
                if arr.size:
                    rows.append((k, "min", int(arr.min())))
                    rows.append((k, "median", float(np.median(arr))))
                    rows.append((k, "max", int(arr.max())))
            else:
                rows.append((k, "value", " ".join(str(x) for x in v)))
        else:
            rows.append((k, "value", v))
    return rows


def _fmt(v):
    if isinstance(v, (np.generic,)):
        v = v.item()
    if isinstance(v, float):
        return fmt(v) if np.isfinite(v) else ("nan" if np.isnan(v) else ("inf" if v > 0 else "-inf"))
    return v


def write_twins_report_csv(res, path: Path) -> None:
    """twins_report.csv -- long format (key, sub, value) of every diagnostic."""
    with atomic_writer(Path(path), newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(["quantity", "subkey", "value"])
        for k, sub, v in _scalar_rows(res.report):
            w.writerow([k, sub, _fmt(v)])


def write_twins_contacts_csv(res, path: Path) -> None:
    """twins_contacts.csv -- one row per grain-boundary contact (exact polygon patch)."""
    ct = res.contacts
    with atomic_writer(Path(path), newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CONTACT_COLUMNS)
        for k in range(len(ct["area"])):
            code = int(ct["strict_code"][k])
            w.writerow([
                int(ct["a"][k]), int(ct["b"][k]), str(ct["kind"][k]), _fmt(float(ct["area"][k])),
                *(_fmt(float(x)) for x in ct["n"][k]), *(_fmt(float(x)) for x in ct["shift"][k]),
                str(ct["label"][k]), xtal.KEYS[code] if code >= 0 else "",
                bool(ct["s3"][k]), bool(ct["s9"][k]), bool(ct["coh"][k]),
                _fmt(float(ct["plane_dev_a"][k])), _fmt(float(ct["plane_dev_b"][k])),
                _fmt(float(ct["disorientation_deg"][k]))])


def summary_rows(res) -> list[tuple[str, str, object]]:
    """``twins`` section of summary.csv: the scalar diagnostics."""
    rows = []
    for k, v in res.report.items():
        if isinstance(v, (dict, list, tuple)) or v is None:
            continue
        rows.append(("twins", k, v))
    return rows


def _thin_and_junction_lines(r: dict, twins_cfg) -> list[str]:
    """Thin-tip and triple-line sections (exact polytope engine only)."""
    if r["engine"] != "polytope":
        return [
            "## Thin tips and triple lines",
            "",
            "Not available for the sample-based engine (they need exact polytope pieces); "
            "areas of this run carry the plane-quadrature and Crofton uncertainty "
            f"(Crofton S_V = {r.get('crofton_S_V_per_A', float('nan')):.5g} 1/A +- "
            f"{r.get('crofton_se_per_A', float('nan')):.1e}, calibration factor kappa = "
            f"{r.get('crofton_kappa', float('nan')):.4f}, {r.get('crofton_n_lines', 0)} lines).",
            "",
        ]
    return [
        "## Thin tips (diagnostic; wedge rule R1 "
        + ("ON" if twins_cfg.wedge_rule.enabled else "OFF") + ")",
        "",
        f"Thin-tip area (local chord < {r['thin_lam']:.2f} A): {r['thin_thin_tip_share']:.4f} of the "
        f"coherent area; sliver area (outside the delta = {r['thin_delta']:.1f} A / delta_int = "
        f"{r['thin_delta_int']:.2f} A bands): {r['thin_sliver_share']:.4f}.",
        "",
        "## Triple lines",
        "",
        f"{r['junction_n_lines']:.0f} lines: J0 = {r['junction_J0']:.0f}, J1 = {r['junction_J1']:.0f}, "
        f"J2 = {r['junction_J2']:.0f}, J3 = {r['junction_J3']:.0f}"
        # junction_stats bins triple lines only; the lines where >= 4 grains meet are counted in
        # junction_n_lines and reported as junction_n_multi (key present only when > 0)
        + (f" (+ {r['junction_n_multi']:.0f} line(s) where >= 4 grains meet, not binned)"
           if r.get("junction_n_multi") else "")
        + f" (Brandon-special boundaries "
        f"per line, Sigma <= 29); CSL product rule: strict {r['junction_strict_violating']:.0f} of "
        f"{r['junction_strict_testable']:.0f} testable lines violate, Brandon "
        f"{r['junction_brandon_violating']:.0f} of {r['junction_brandon_testable']:.0f}.",
        "",
    ]


def _lamella_sep_clause(r: dict, s_min: int) -> str:
    """Summary clause for lamella mirror-layer separations; hides the -1 sentinel when there are none."""
    n_sep = r["n_lamella_separations"]
    if n_sep == 0 or r["min_mirror_separation"] < 0:
        return (f"{n_sep}; no separations (s_min = {s_min}); below s_min: "
                f"**{r['n_separation_below_smin']}**")
    return (f"{n_sep}; minimum s = **{r['min_mirror_separation']}** "
            f"(s_min = {s_min}); below s_min: **{r['n_separation_below_smin']}**")


def _creation_created(r: dict) -> bool:
    """True when a lamella was created: ``creation_min_extent_layers`` is nan when no split was recorded."""
    return math.isfinite(r["creation_min_extent_layers"])


def _final_slab_clause(r: dict) -> str:
    """Final slab thickness and the area share below m_min; a nan is named, not printed.

    ``min_coherent_slab_layers`` is nan when the geometry has no coherent contact and
    ``coherent_area_share_below_mmin_layers`` is nan where the engine does not evaluate it."""
    mn, share = r["min_coherent_slab_layers"], r["coherent_area_share_below_mmin_layers"]
    lead = f"minimum {mn:.3f} layers" if math.isfinite(mn) else "no coherent contact"
    tail = (f"{100 * share:.1f} % of the coherent area below m_min" if math.isfinite(share)
            else "area share below m_min not evaluated")
    return f"{lead}, {tail}"


def write_twins_report_md(res, twins_cfg, path: Path) -> None:
    """Human-readable twins report (what was built, the gates, the diagnostics)."""
    r = res.report
    if r.get("mode") == "commensurate":
        return _write_commensurate_report_md(res, twins_cfg, path)
    t3 = r["f3_target"]
    lines = [
        "# Coherent-twin (H+) report",
        "",
        f"Engine: **{r['engine']}**; {r['n_trd']} twin-related domains (TRDs) -> "
        f"{r['n_pieces']} pieces ({r['n_trd_twinned']} TRDs twinned); geometry sha256[:16] "
        f"`{r['geometry_sha256_16']}`.",
        "",
        twin_id_convention_line(res),
        "",
        "## Targets",
        "",
        "| quantity | target | achieved | note |",
        "|---|---|---|---|",
        f"| coherent {{111}} Sigma3 area fraction f3 | {t3 if isinstance(t3, str) else f'{t3:.4f}'} "
        f"| {r['f3_coherent']:.4f} | stop: {r['build_stop_reason']}; tolerance {r['tolerance']:g} |",
    ]
    if r.get("f9_target") is not None:
        lines.append(f"| strict Sigma9 area fraction f9 | {r['f9_target']:.4f} | {r['f9_strict']:.4f} | |")
    else:
        lines.append(f"| strict Sigma9 area fraction f9 | (not targeted) | {r['f9_strict']:.4f} | |")
    lines += [
        "",
        f"Capacity pre-check: S_V = {r['capacity_S_V_per_A']:.4g} 1/A, lambda_min = "
        f"{r['capacity_lambda_min_A']:.3f} A, x = {r['capacity_x']:.3f}, "
        f"f3_max ~ 1/(1+x/eta) = {r['capacity_f3_max_est']:.3f} (eta = {r['capacity_eta']}); "
        f"warning: **{r['capacity_warning']}**.",
        "",
        "## Boundary network (area shares)",
        "",
        "| type | share |",
        "|---|---|",
    ]
    for t in ("coherent_twin", "incoherent_S3", "S9", "S27a", "S27b", "own_image", "random",
              "identity_perfect", "identity_inherited", "identity_new_misfit"):
        lines.append(f"| {t} | {r['share_' + t]:.4f} |")
    lines += [
        "",
        f"Strict Sigma3^n (exact CSL rotations): f3 = {r['strict_f3']:.4f}, f9 = {r['strict_f9']:.4f}, "
        f"f27a = {r['strict_f27a']:.4f}, f27b = {r['strict_f27b']:.4f}; coherent share of strict "
        f"Sigma3 = {r['share_coherent_of_strict_S3']:.4f}; f3 excluding perfect continuations = "
        f"{r['f3_interface']:.4f}.",
        "",
        "## Gates re-measured from the finished geometry",
        "",
        f"* coherent contacts: {r['n_coherent_contacts']}; failing the 3-D registry test: "
        f"**{r['n_registry_failures']}**",
        f"* lamella mirror-layer separations: {_lamella_sep_clause(r, twins_cfg.s_min)}",
        "* cut-plane layers at creation: "
        + (f"minimum {r['creation_min_extent_layers']:.3f}" if _creation_created(r)
           else "no lamella was created")
        + f" (m_min = {twins_cfg.m_min}); pieces below m_min at creation: "
        f"**{r['n_creation_below_mmin']}**",
        f"* final slab thickness along coherent normals (diagnostic: an oblique later cut can "
        f"thin a piece along an older plane normal): {_final_slab_clause(r)}",
        f"* same-orientation contacts: {r['identity_contacts']['perfect']} perfect, "
        f"{r['identity_contacts']['inherited']} inherited, **{r['identity_contacts']['new_misfit']}** "
        f"new-misfit (identity gate: {twins_cfg.identity_gate})",
        f"* closure (relative): TRD volume {r['max_trd_volume_closure_rel']:.1e}, box volume "
        f"{r['box_volume_closure_rel']:.1e}, piece surface area {r['max_piece_area_closure_rel']:.1e}",
        "",
        "## Self-join diagnostic (untwinned tessellation)",
        "",
        f"Level **{r['selfjoin_level']}**: {r['selfjoin_n_trd']} TRD(s) touch their own periodic "
        f"image (volume share {r['selfjoin_vol_share']:.3f}, area share "
        f"{r['selfjoin_area_share']:.2e}); area-weighted |eps0| = {r['selfjoin_eps0_aw']:.3f} A "
        f"(normal {r['selfjoin_eps0_normal_aw']:.3f}, in-plane {r['selfjoin_eps0_inplane_aw']:.3f}), "
        f"max {r['selfjoin_eps0_max']:.3f} A; predicted deleted-atom fraction "
        f"{r['selfjoin_f_del_pred']:.2e}.",
        "",
        *_thin_and_junction_lines(r, twins_cfg),
        "Full quantities: `" + twins_cfg.report_csv + "`; per-contact table: `"
        + twins_cfg.contacts_csv + "`.",
        "",
    ]
    with atomic_writer(Path(path), newline="") as fh:
        fh.write("\n".join(lines))


_BICRYSTAL_KEYS = ("boundary_plane", "sigma", "misorientation_angle_deg", "csl_period_y_A", "csl_period_z_A",
                   "lateral_multiples", "grain_widths_A", "grain_periods", "x_period_A")


def _write_commensurate_report_md(res, twins_cfg, path: Path) -> None:
    """Report of a commensurate run: what was derived, what was built, the gates re-measured."""
    r = res.report
    cm = twins_cfg.commensurate
    info = cm.resolved or {}
    lines = [
        "# Coherent-twin (H+) report -- commensurate mode",
        "",
        f"Kind **{cm.kind}**; engine {r['engine']}; {r['n_trd']} slab TRD(s) -> {r['n_pieces']} pieces; "
        f"geometry sha256[:16] `{r['geometry_sha256_16']}`.",
        "",
        twin_id_convention_line(res) + " P is the number of the slab (parent_envelope_id + 1) of the "
        "commensurate construction: single_crystal and film are ONE slab (P = 1; parent-orientation "
        "domains k = 0, mirrored domains k = 1, 2, ...), bicrystal has the two grains P = 1, 2.",
        "",
        "## Derived geometry (no silent assumptions)",
        "",
        f"* lattice parameter a = {r['a_A']:g} A, d111 = {r['d111_A']:.5f} A; units: Angstrom, degrees",
        f"* box = {r['box_Lx_A']:.6f} x {r['box_Ly_A']:.6f} x {r['box_Lz_A']:.6f} A, axes: {info.get('axes', '')}",
        f"* ideal atom count 4 V / a^3 = {r['n_atoms_ideal']:.3f}",
        "* orientation convention: R is crystal->lab (atom = c + R a (T + f)); matrices and quaternions in "
        "`resolved_config.yaml` (`twins.commensurate.resolved.grains`)",
    ]
    if cm.kind == "bicrystal":
        if all(k in info for k in _BICRYSTAL_KEYS):
            lines.append(
                f"* boundary ({info['boundary_plane'][0]} {info['boundary_plane'][1]} 0)[001], Sigma{info['sigma']}, "
                f"misorientation angle {info['misorientation_angle_deg']:.4f} deg; CSL periods y {info['csl_period_y_A']:.4f} A, "
                f"z {info['csl_period_z_A']:.4f} A, multiples {info['lateral_multiples']}; grain widths "
                f"{info['grain_widths_A']} A ({info['grain_periods']} x-periods of {info['x_period_A']:.4f} A)")
        else:
            lines.append("* boundary: the resolved plan (`twins.commensurate.resolved`) is not recorded in this "
                         "configuration")
        translation = (f"* grain-2 translation ({r['translation_mode']}): fractions {r['translation_uvw']} of its "
                       f"conventional cell = {r['translation_lab_A']} A (lab); ")
        if r["translation_mode"] == "explicit":
            translation += "not scanned (explicit translation)"
        else:
            translation += (f"overlap pairs at the optimum (scan cutoff "
                            f"{r.get('translation_scan_cutoff_A', float('nan')):.4f} A): "
                            f"{r['translation_scan_overlap_pairs']}")
        lines.append(translation)
    if cm.kind == "film":
        lines += [f"* film stack (layers): {r['film_layers']}; alternating sum {r['film_alternating_sum']} "
                  f"(mod 3 = {r['film_alternating_sum_mod3']}; must be 0)"]
    if r["n_families"] and cm.kind != "film":
        lines += ["", "## Twin families", ""] + [f"* {s}" for s in r["families"]]
    lines += [
        "",
        "## Boundary network (area shares)",
        "",
        "| type | share |",
        "|---|---|",
    ]
    for t in ("coherent_twin", "incoherent_S3", "S9", "S27a", "S27b", "own_image", "random",
              "identity_perfect", "identity_inherited", "identity_new_misfit"):
        lines.append(f"| {t} | {r['share_' + t]:.4f} |")
    if cm.kind == "bicrystal" and r["share_random"] > 0:
        boundary = f"Sigma{info['sigma']}" if "sigma" in info else "the tilt boundary"
        lines += [
            "",
            "The boundary types are those of the Sigma3^n family (Sigma3, 9, 27a, 27b); the grain boundary of this "
            f"bicrystal, {boundary} about [001], is not in that family and is counted under `random`.",
        ]
    lines += [
        "",
        "## Gates re-measured from the finished geometry (G27-G32 in commensurate mode)",
        "",
        f"* G27 closure (relative): TRD volume {r['max_trd_volume_closure_rel']:.1e}, box volume "
        f"{r['box_volume_closure_rel']:.1e}, piece surface area {r['max_piece_area_closure_rel']:.1e}",
        f"* G28 coherent contacts: {r['n_coherent_contacts']}; failing the 3-D registry test: "
        f"**{r['n_registry_failures']}**",
        f"* G29 lamella separations: {_lamella_sep_clause(r, twins_cfg.s_min)}; smallest domain thickness "
        f"at creation (period-aware)"
        + (f" {r['creation_min_extent_layers']:.3f} layers" if _creation_created(r)
           else ": no lamella was created")
        + f" (m_min = {twins_cfg.m_min}), below m_min: **{r['n_creation_below_mmin']}**",
        f"* G30 same-orientation contacts: {r['identity_contacts']['perfect']} perfect, "
        f"{r['identity_contacts']['inherited']} inherited, **{r['identity_contacts']['new_misfit']}** new-misfit "
        "(inherited and new-misfit must both be 0)",
        "* G31 not applicable (no f3/f9 target)",
        f"* G32 self-join misfit: {r['final_identity_contacts_n']} same-orientation contact(s) of the finished "
        f"model, max |eps| = **{r['final_identity_misfit_max_A']:.2e} A** (must be 0); untwinned parent: "
        f"{r['selfjoin_n_faces']} self-contact(s), max |eps0| = {r['selfjoin_eps0_max']:.2e} A "
        "(a stack that is periodic only through its twin planes has eps0 != 0 here)",
        "",
        f"Pieces are convex fragments of periodic domains: {r['n_pieces']} pieces, "
        f"{r['n_pieces_volume_below_one_atom']} with a volume below one atom (a^3/4 = {r['a_A'] ** 3 / 4.0:.2f} A^3): "
        "such a piece holds less than one atom on average, so it may hold none or one.",
        "",
        "Full quantities: `" + twins_cfg.report_csv + "`; per-contact table: `" + twins_cfg.contacts_csv + "`.",
        "",
    ]
    with atomic_writer(Path(path), newline="") as fh:
        fh.write("\n".join(lines))
