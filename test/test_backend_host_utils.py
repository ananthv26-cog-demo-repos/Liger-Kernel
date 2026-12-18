import pytest

from liger_kernel.ops._host_utils import _next_power_of_2
from liger_kernel.ops.backends import registry


def _baseline_next_power_of_2(n):
    n -= 1
    n |= n >> 1
    n |= n >> 2
    n |= n >> 4
    n |= n >> 8
    n |= n >> 16
    n |= n >> 32
    n += 1
    return n


@pytest.mark.parametrize("n", [0, 1, *[2**k + d for k in (2, 5, 16, 32, 63) for d in (-1, 0, 1)], 2**64 - 1, 2**64])
def test_next_power_of_2_matches_baseline(n):
    assert _next_power_of_2(n) == _baseline_next_power_of_2(n)


@pytest.fixture
def registered_impl(monkeypatch):
    monkeypatch.setattr(registry, "IMPL_REGISTRY", {})
    info = registry.ImplInfo(
        name="synthetic",
        devices=("cuda", "xpu"),
        default_devices=("xpu",),
        module_path="synthetic.ops",
    )
    registry.register_impl(info)
    return info


def test_select_registered_impl(registered_impl):
    assert registry.select_impl("cuda", explicit="synthetic") is registered_impl
    assert registry.select_impl("xpu") is registered_impl
    assert registry.select_impl("cuda") is None
    assert registry.select_impl("cpu") is None


def test_select_unknown_impl(registered_impl):
    with pytest.raises(
        RuntimeError, match="Unknown LIGER_KERNEL_IMPL='missing'. Registered implementations: synthetic"
    ):
        registry.select_impl("cuda", explicit="missing")


def test_select_incompatible_impl(registered_impl):
    with pytest.raises(RuntimeError, match="the current device is 'cpu'"):
        registry.select_impl("cpu", explicit="synthetic")
