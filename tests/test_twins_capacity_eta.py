"""twins.capacity_eta: configurable capacity-law eta of the pre-check (warning/report only)."""
from __future__ import annotations

import copy
import logging

import pytest

from grainsmith.config.resolve import _config_yaml, resolve_config
from grainsmith.errors import ConfigError
from grainsmith.tessellation.twins import params_from_config
from grainsmith.tessellation.twins.diagnostics import capacity_check
from grainsmith.tessellation.twins.params import ETA_CAPACITY

from tests.test_twins_config import BASE, cfg


def test_default_is_0515_and_matches_the_params_constant():
    assert ETA_CAPACITY == 0.515
    c = resolve_config(cfg())
    assert c.twins.capacity_eta == ETA_CAPACITY
    assert "capacity_eta: 0.515" in _config_yaml(c)          # recorded, not implicit
    assert params_from_config(c.twins, 3.615).capacity_eta == ETA_CAPACITY


def test_override_reaches_the_capacity_check():
    c = resolve_config(cfg(capacity_eta=0.469))
    p = params_from_config(c.twins, 3.615)
    r = capacity_check(0.05, p)
    lam = 3 * 3.615 / 3 ** 0.5
    assert r["capacity_eta"] == 0.469
    assert r["capacity_f3_max_est"] == pytest.approx(1.0 / (1.0 + 0.05 * lam / 0.469), rel=1e-12)


@pytest.mark.parametrize("bad", [0.0, -0.1])
def test_non_positive_eta_is_rejected(bad):
    with pytest.raises(ConfigError):
        resolve_config(cfg(capacity_eta=bad))


def test_rule35c_precheck_uses_the_configured_eta(caplog):
    # 120 A, 10 TRDs: x ~ 0.39; f3 = 0.45 is below f3_max(eta=0.515) ~ 0.57 but above f3_max(eta=0.2) ~ 0.34
    with caplog.at_level(logging.WARNING):
        resolve_config(cfg(f3_target=0.45))
    assert "Rule 35c" not in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        resolve_config(cfg(f3_target=0.45, capacity_eta=0.2))
    assert "Rule 35c" in caplog.text and "eta = 0.200" in caplog.text


def test_no_twins_config_is_unaffected():
    c = resolve_config(copy.deepcopy(BASE))
    assert c.twins is None and "capacity_eta" not in _config_yaml(c)
