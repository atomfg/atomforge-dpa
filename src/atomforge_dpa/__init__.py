"""DPA models from deepmd-kit as an atomforge model plugin.

Everything in this package except ``executor.py`` is imported on the host, where
deepmd-kit is not installed. Only ``executor.py`` imports it, and only inside
methods.
"""

from atomforge_dpa.spec import DPA

__all__ = ["DPA"]
