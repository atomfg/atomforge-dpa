"""Unit tests for the resource translation. They run on the host, without
deepmd-kit, and cover the CUDA mapping that CI cannot execute."""

import pytest

from atomforge_core.resources.resource_models import ResolvedResources

from atomforge_dpa.definitions import DPAResourceCapabilities
from atomforge_dpa.resources import deepmd_device


def resolved(accelerator=None, precision=None):
    return ResolvedResources(accelerator=accelerator, precision=precision)


@pytest.mark.parametrize(
    ("accelerator", "expected"),
    [("cpu", "cpu"), ("cuda", "cuda"), (None, "cpu")],
)
def test_deepmd_device(accelerator, expected):
    assert deepmd_device(resolved(accelerator=accelerator)) == expected


def test_every_declared_accelerator_has_a_device():
    for accelerator, _ in DPAResourceCapabilities.pairs():
        deepmd_device(resolved(accelerator=accelerator))


def test_only_f32_is_declared():
    # Every checkpoint computes in float32.
    assert {precision for _, precision in DPAResourceCapabilities.pairs()} == {"f32"}


@pytest.mark.parametrize("accelerator", ["mps", "rocm"])
def test_undeclared_accelerator_is_rejected(accelerator):
    with pytest.raises(ValueError, match=accelerator):
        deepmd_device(resolved(accelerator=accelerator))
