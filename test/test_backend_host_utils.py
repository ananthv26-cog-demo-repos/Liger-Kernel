from importlib import import_module

import pytest

from liger_kernel.ops._host_utils import _next_power_of_2
from liger_kernel.ops._host_utils import _validate_temperature


def test_next_power_of_2():
    assert [_next_power_of_2(n) for n in (0, 1, 3, 32, 33, 2**32 + 1)] == [0, 1, 4, 32, 64, 2**33]


def test_validate_temperature():
    assert _validate_temperature(1) is None
    assert _validate_temperature(0.5) is None
    for value in (True, "1"):
        with pytest.raises(TypeError, match="temperature must be a real number"):
            _validate_temperature(value)
    for value in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="temperature must be finite and > 0"):
            _validate_temperature(value)


@pytest.mark.parametrize(
    ("dependency", "backend", "scaled_ce_module"),
    [
        ("cutlass.cute", "cutedsl", "fused_scaled_cross_entropy_sm90"),
        ("cuda.tile", "cutile", "fused_linear_scaled_cross_entropy"),
    ],
)
def test_backend_host_helper_reexports(dependency, backend, scaled_ce_module):
    pytest.importorskip(dependency)
    prefix = f"liger_kernel.ops.{backend}.ops"
    assert import_module(f"{prefix}.utils")._next_power_of_2 is _next_power_of_2
    assert import_module(f"{prefix}.{scaled_ce_module}")._validate_temperature is _validate_temperature
