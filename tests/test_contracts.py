"""The atomforge-testing contracts for the DPA plugin.

    uv run pytest                            # wiring
    uv run pytest --atomforge-environment    # + the model environment resolves
    uv run pytest --atomforge-runtime        # + runs the model

The runtime contracts run one variant per code path of the executor (VARIANTS);
--atomforge-all-variants runs all of them. The runtime run also compares the
results with the references in tests/test_contracts/; a missing one is recorded
on the first run.
"""

import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_testing import ModelManifestCase, ModelPluginContract, structures

from atomforge_dpa.manifest import dpa_manifest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

# One variant per code path: a single-task checkpoint, a head of each multitask
# checkpoint, a head that takes charge and spin (charge_spin), and a DPA4
# checkpoint (vesin neighbor list). DPA3-Omol-Large (charge_spin and fparam)
# has a case of its own, TestDPA3OmolLarge.
VARIANTS = (
    "DPA-3.2-5M",
    "DPA-3.3-1M-Omat24",
    "DPA-3.3-1M-OMol25",
    "DPA-3.1-3M-SPICE2",
    "DPA4-Neo-OMat24-v20260805",
)

# The checkpoint files, as deepmd-kit's pretrained registry
# (deepmd.pretrained.registry) lists them: (Hugging Face repository, file,
# sha256). The test process has no deepmd-kit, so the local weights factory
# downloads them itself.
CHECKPOINTS = {
    "DPA-3.2-5M": (
        "DPA-3.2-5M",
        "DPA-3.2-5M.pt",
        "876354744aeaae17b2639a6a690514470273784f2b4836280850f50cbb799165",
    ),
    "DPA-3.3-1M": (
        "DPA-3.3-1M",
        "DPA-3.3-1M.pt",
        "36fe440c111108d60cda54aa7d3fccac743794de25abef4d49564b9fb896a55b",
    ),
    "DPA-3.1-3M": (
        "DPA-3.1-3M",
        "DPA-3.1-3M.pt",
        "86dd3a804d78ca5d203ebf98747e8f16dff9713ba8950097ceb760b161e19907",
    ),
    "DPA3-Omol-Large": (
        "DPA3-Omol-Large",
        "DPA3-Omol-Large.pt",
        "dc4d252b31450b41eb3546cc48f640ad0831c0b5d069ce27d996e0ff58fc037a",
    ),
    "DPA4-Neo-OMat24-v20260805": (
        "DPA4-OMat24",
        "DPA4-Neo-OMat24-v20260805.pt",
        "fd7f34ae28f921201e4a0328ddf56179892752084f8363e7796038201471c989",
    ),
}

CHECKPOINT_CACHE = (
    Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    / "atomforge-dpa-tests"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download(model: str) -> Path:
    repository, filename, sha256 = CHECKPOINTS[model]
    target = CHECKPOINT_CACHE / filename
    if not target.is_file():
        CHECKPOINT_CACHE.mkdir(parents=True, exist_ok=True)
        url = (
            f"https://huggingface.co/deepmodelingcommunity/{repository}"
            f"/resolve/main/{filename}"
        )
        partial = target.with_suffix(".partial")
        urllib.request.urlretrieve(url, partial)
        if _sha256(partial) != sha256:
            partial.unlink()
            raise RuntimeError(f"{url} does not match its registry sha256")
        partial.rename(target)
    return target


def dpa_spec_factory(model_cls):
    return model_cls(model="DPA-3.2-5M")


def dpa_local_weights(spec, directory: Path) -> LocalWeights:
    """The variant's own pretrained checkpoint, as a local file: what
    fine-tuning with deepmd-kit writes, without the fine-tuning."""
    source = _download(spec.model)
    target = directory / source.name
    shutil.copyfile(source, target)
    return LocalWeights(target)


CASE = dict(
    manifest=dpa_manifest,
    entry_point_name="DPA",
    entry_point_package="atomforge-dpa",
    pyproject_path=PYPROJECT,
    expected_entry_point_target="atomforge_dpa.manifest:dpa_manifest",
    model_spec_factory=dpa_spec_factory,
    runtime_exec_resources=ExecutionResources(accelerator="cpu", precision="f32"),
    local_weights_factory=dpa_local_weights,
)


class TestDPA(ModelPluginContract):
    manifest_case = ModelManifestCase(**CASE, variants=VARIANTS)


class TestDPA3OmolLarge(ModelPluginContract):
    # A molecular model: it keeps at most 30 neighbors within its 6 A cutoff
    # (e_sel=30), so in the dense slab and bulk structures its neighbor list
    # is cut and its energy is not smooth. The physics checks run on the
    # molecule alone.
    manifest_case = ModelManifestCase(
        **CASE,
        variants=("DPA3-Omol-Large",),
        physics_structures={"molecule": structures.ethanol()},
    )
