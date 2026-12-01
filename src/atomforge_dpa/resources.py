"""Translate atomforge's resource names into the ones deepmd-kit uses.

Plain strings, so they can be tested on the host without deepmd-kit.
"""

from atomforge_core.resources.resource_models import ResolvedResources

# The values of deepmd-kit's DEVICE environment variable.
_DEVICES = {"cpu": "cpu", "cuda": "cuda"}


def deepmd_device(resolved: ResolvedResources) -> str:
    """The device deepmd-kit should run on, as its DEVICE variable names it."""
    if resolved.accelerator is None:
        return "cpu"
    try:
        return _DEVICES[resolved.accelerator]
    except KeyError:
        raise ValueError(
            f"Unsupported accelerator for dpa: {resolved.accelerator!r}"
        ) from None
