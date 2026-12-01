from typing import Annotated, Literal

from pydantic import Field

from atomforge_core.model.spec import ModelSpec, Setting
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


class DPA(ModelSpec):
    """User-facing settings of the model.

    A spec is a frozen pydantic model that is serialized and sent to the worker.
    Keep it free of heavy imports: it is constructed on the host.

    Every field has a role, given with Annotated:

    - Variant: chooses the trained parameters (a checkpoint). Its type must be
      enumerable (Literal, bool, or their unions with None), so that
      TorchLJ.variants() can list every trained model. Lennard-Jones has no
      trained parameters, so this spec has no variant field and one variant,
      "default". A model with checkpoints would declare, for example:

          model: Annotated[Literal["small", "large"], Variant] = "small"

      Where a variant field has no effect for some values of another, bring it
      to None in a mode="before" validator, so each trained model is one
      variant.
    - Setting: everything else the executor uses, even when it changes the
      numbers (precision modes, dispersion corrections, parameters as here).
    - kind and environment_profile are reserved and take no marker.
    """

    # The profiles offered by the environment factory. "tested" must be the default.
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["dpa"] = model_kind

    model: Annotated[DPAVariant, Setting] = Field(
        default="DPA-3.2-5M",
        description="The variant of the DPA model to use."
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
