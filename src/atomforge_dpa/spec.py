from typing import Annotated, Literal

from pydantic import Field

from atomforge_core.model.spec import ModelSpec, Variant
from atomforge_core.model.weights import LocalWeights

from atomforge_dpa.definitions import model_kind


# Names of deepmd-kit's built-in pretrained models (deepmd.pretrained.registry).
# DeepPot(name) downloads the checkpoint into ~/.cache/deepmd/pretrained/models
# on first use and checks its sha256, so the names must match the registry.
DPAVariant = Literal[
    "DPA-3.2-5M",
    "DPA-3.3-1M",
    "DPA-3.1-3M",
    "DPA3-Omol-Large",
    "DPA4-Neo-OMat24-v20260805",
]

# Checkpoints conditioned on the structure's total charge and spin multiplicity
# (2S+1), following OMol25. They take [charge, multiplicity] twice: as the
# descriptor's charge/spin embedding input and as the fitting net's frame
# parameters (fparam). The other checkpoints ignore charge and spin.
CHARGE_SPIN_VARIANTS = frozenset({"DPA3-Omol-Large"})


class DPA(ModelSpec):
    """A pretrained DPA model from deepmd-kit.

    The variant is the checkpoint, chosen by its name in deepmd-kit's
    pretrained registry, so each checkpoint has its own variant id
    (``dpa/<model>``) and ``DPA.variants()`` lists them all.
    """

    # The profiles offered by the environment factory. "tested" must be the default.
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["dpa"] = model_kind

    model: Annotated[DPAVariant, Variant] = Field(
        default="DPA-3.2-5M",
        description="The pretrained checkpoint, by its deepmd-kit registry name."
    )
    # Parameters from a local file, for example a model fine-tuned with the
    # provider's own package. Recognised by its type, so it takes no marker;
    # declaring it is how the plugin says it can load local parameters. When
    # set, the file's parameters replace epsilon and sigma. Leave it out if the
    # model cannot load local parameters.
    weights: LocalWeights | None = Field(
        default=None,
        description=(
            "Parameters from a local JSON file with keys 'epsilon' and 'sigma', "
            "replacing the spec's own."
        ),
    )
