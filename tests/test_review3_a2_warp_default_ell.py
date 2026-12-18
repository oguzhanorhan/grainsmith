"""w11-a2-default: unset correlation_length resolves to 80 A for warp only."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
import yaml

from grainsmith import constants
from grainsmith import pipeline as P
from grainsmith.config.resolve import (
    _config_yaml,
    config_sha256,
    dump_resolved,
    load_config,
    resolve_config,
)
from grainsmith.config.schema import CurvedBoundaryConfig, RunConfig
from grainsmith.rng import make_rng
from grainsmith.tessellation.warp import WarpTessellation

CU: dict[str, Any] = {
    "space_group": {"number": 225},
    "lattice": {"a": 3.615},
    "wyckoff_sites": [{"element": "Cu", "coords": [0.0, 0.0, 0.0]}],
}


def _raw(
    *,
    box_lengths: list[float] | None = None,
    periodic: list[bool] | None = None,
    n: int = 6,
    seed: int = 1,
    boundaries: dict[str, Any] | None = None,
) -> dict[str, Any]:
    raw: dict[str, Any] = {
        "meta": {"verbose": 0},
        "seed": {"mode": "fixed", "value": seed},
        "box": {
            "lengths": list(box_lengths or [80.0, 80.0, 80.0]),
            "periodic": list(periodic or [True, True, True]),
        },
        "grains": {"number": n},
        "crystal": copy.deepcopy(CU),
        "analysis": {"statistics": False},
    }
    if boundaries is not None:
        raw["boundaries"] = boundaries
    return raw


def _build_default_curved_tess(
    lengths: list[float],
    periodic: list[bool],
    n_grains: int,
    seed: int,
) -> WarpTessellation:
    cfg = resolve_config(
        _raw(
            box_lengths=lengths,
            periodic=periodic,
            n=n_grains,
            seed=seed,
            boundaries={"geometry": "curved"},
        )
    )
    rng = make_rng(seed)
    msd = P._resolve_min_seed_distance(cfg)
    seeds = P._stage_seeding(cfg, msd, rng.seeding)
    tess, _ = P._stage_tessellation(cfg, seeds, msd, rng.fields, rng_sizes=rng.sizes)
    assert isinstance(tess, WarpTessellation)
    return tess


def test_bare_curved_resolves_to_warp_default_correlation_length() -> None:
    cfg = resolve_config(_raw(boundaries={"geometry": "curved"}))
    assert cfg.boundaries.curved is not None
    assert cfg.boundaries.curved.method == "warp"
    assert constants.WARP_DEFAULT_CORRELATION_LENGTH_A == 80.0
    assert (
        cfg.boundaries.curved.correlation_length
        == constants.WARP_DEFAULT_CORRELATION_LENGTH_A
    )

    schema_defaults = CurvedBoundaryConfig()
    assert schema_defaults.correlation_length == 15.0
    for field_name in CurvedBoundaryConfig.model_fields:
        if field_name == "correlation_length":
            continue
        assert getattr(cfg.boundaries.curved, field_name) == getattr(
            schema_defaults, field_name
        ), field_name

    # Unresolved RunConfig fallback in pipeline._curved_cfg matches resolution.
    unresolved_none = RunConfig.model_validate(_raw(boundaries={"geometry": "curved"}))
    assert unresolved_none.boundaries.curved is None
    assert P._curved_cfg(unresolved_none) == cfg.boundaries.curved

    unresolved_warp = RunConfig.model_validate(
        _raw(boundaries={"geometry": "curved", "curved": {"method": "warp"}})
    )
    assert P._curved_cfg(unresolved_warp) == cfg.boundaries.curved


def test_warp_block_unset_vs_explicit_correlation_length() -> None:
    cfg_unset = resolve_config(
        _raw(boundaries={"geometry": "curved", "curved": {"method": "warp"}})
    )
    assert cfg_unset.boundaries.curved is not None
    assert (
        cfg_unset.boundaries.curved.correlation_length
        == constants.WARP_DEFAULT_CORRELATION_LENGTH_A
    )

    cfg_empty = resolve_config(
        _raw(boundaries={"geometry": "curved", "curved": {}})
    )
    assert cfg_empty.boundaries.curved is not None
    assert cfg_empty.boundaries.curved.method == "warp"
    assert (
        cfg_empty.boundaries.curved.correlation_length
        == constants.WARP_DEFAULT_CORRELATION_LENGTH_A
    )

    cfg_explicit_15 = resolve_config(
        _raw(
            boundaries={
                "geometry": "curved",
                "curved": {"method": "warp", "correlation_length": 15.0},
            }
        )
    )
    assert cfg_explicit_15.boundaries.curved is not None
    assert cfg_explicit_15.boundaries.curved.correlation_length == 15.0
    assert P._curved_cfg(cfg_explicit_15).correlation_length == 15.0

    unresolved_explicit_15 = RunConfig.model_validate(
        _raw(
            boundaries={
                "geometry": "curved",
                "curved": {"method": "warp", "correlation_length": 15.0},
            }
        )
    )
    assert P._curved_cfg(unresolved_explicit_15).correlation_length == 15.0


@pytest.mark.parametrize(
    "curved_block",
    [
        pytest.param(
            {"method": "perturbed_distance", "spectrum": "gaussian", "amplitude": 1.0},
            id="perturbed_distance_gaussian",
        ),
        pytest.param(
            {
                "method": "perturbed_distance",
                "spectrum": "self_affine",
                "amplitude": 1.0,
                "l_min": 8.0,
                "l_max": 30.0,
            },
            id="perturbed_distance_self_affine",
        ),
        pytest.param(
            {"method": "anisotropic", "aspect_ratio_range": [1.0, 2.0]},
            id="anisotropic",
        ),
        pytest.param(
            {"method": "additive_weights", "weight_sigma": 1.0},
            id="additive_weights",
        ),
    ],
)
def test_non_warp_methods_without_ell_keep_15_and_canonical_yaml(
    curved_block: dict[str, Any],
) -> None:
    assert "correlation_length" not in curved_block
    cfg_omitted = resolve_config(
        _raw(boundaries={"geometry": "curved", "curved": dict(curved_block)})
    )
    assert cfg_omitted.boundaries.curved is not None
    assert cfg_omitted.boundaries.curved.correlation_length == 15.0

    # Passing correlation_length=15.0 explicitly bypasses any unset-ell fill rule;
    # the canonical YAML and config_sha256 must be byte-identical.
    cfg_explicit = resolve_config(
        _raw(
            boundaries={
                "geometry": "curved",
                "curved": {**curved_block, "correlation_length": 15.0},
            }
        )
    )
    assert _config_yaml(cfg_omitted) == _config_yaml(cfg_explicit)
    assert config_sha256(cfg_omitted) == config_sha256(cfg_explicit)
    assert "correlation_length: 15.0\n" in _config_yaml(cfg_omitted)


def test_bare_curved_resolve_dump_load_idempotence(tmp_path: Path) -> None:
    cfg1 = resolve_config(_raw(boundaries={"geometry": "curved"}))
    assert cfg1.boundaries.curved is not None
    assert (
        cfg1.boundaries.curved.correlation_length
        == constants.WARP_DEFAULT_CORRELATION_LENGTH_A
    )
    sha1 = config_sha256(cfg1)
    yaml1 = _config_yaml(cfg1)

    resolved_path = tmp_path / "resolved_config.yaml"
    dump_resolved(cfg1, resolved_path)

    loaded_raw = yaml.safe_load(resolved_path.read_text(encoding="utf-8"))
    cfg2 = resolve_config(loaded_raw)
    cfg3 = load_config(resolved_path)

    assert config_sha256(cfg2) == sha1
    assert config_sha256(cfg3) == sha1
    assert _config_yaml(cfg2) == yaml1
    assert _config_yaml(cfg3) == yaml1


def test_g6_regression_periodic_80A_box_and_film_box() -> None:
    for seed in range(1, 8):
        tess = _build_default_curved_tess(
            [80.0, 80.0, 80.0], [True, True, True], 12, seed
        )
        assert tess.grad_max < constants.WARP_GRAD_MAX, (seed, tess.grad_max)

    for seed in range(1, 4):
        tess = _build_default_curved_tess(
            [160.0, 160.0, 60.0], [True, True, False], 6, seed
        )
        assert tess.grad_max < constants.WARP_GRAD_MAX, (seed, tess.grad_max)
