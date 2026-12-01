from typing import Annotated, Literal

from pydantic import Field, model_validator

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

# The heads offered for the multitask checkpoints, by the names the
# checkpoints use. Each head is fit to one data set; the narrow domain heads
# (Domains_*, Metals_*, ...) are left out.
DPAHead = Literal[
    "Omat24",
    "OC20M",
    "OC22",
    "ODAC23",
    "Alex2D",
    "Organic_Reactions",
    "MPTrj",
    "OMol25",
    "SPICE2",
    "MP_traj_v024_alldata_mixu",
]

_SHARED_HEADS = ("Omat24", "OC20M", "OC22", "ODAC23", "Alex2D", "Organic_Reactions")
MULTITASK_HEADS: dict[str, frozenset[str]] = {
    "DPA-3.3-1M": frozenset({*_SHARED_HEADS, "MPTrj", "OMol25"}),
    "DPA-3.1-3M": frozenset({*_SHARED_HEADS, "SPICE2", "MP_traj_v024_alldata_mixu"}),
}

# The (model, head) pairs conditioned on the structure's total charge and spin
# multiplicity (2S+1), following OMol25, and the deepmd inputs that take
# [charge, multiplicity]: the descriptor's charge/spin embedding
# ("charge_spin") and the fitting net's frame parameters ("fparam").
# DPA-3.3-1M's shared descriptor has the embedding for every head, with a
# default of [0, 1], but only its OMol25 head was fit to charged and open-shell
# data; the other heads are left at that default. Everything not listed
# ignores charge and spin.
CHARGE_SPIN_INPUTS: dict[tuple[str, str | None], tuple[str, ...]] = {
    ("DPA3-Omol-Large", None): ("charge_spin", "fparam"),
    ("DPA-3.3-1M", "OMol25"): ("charge_spin",),
}


def _listed(heads) -> str:
    return ", ".join(sorted(heads))


class DPA(ModelSpec):
    """A pretrained DPA model from deepmd-kit.

    The variant is the checkpoint, chosen by its name in deepmd-kit's
    pretrained registry, and for a multitask checkpoint also its head, so
    each trained model has its own variant id (``dpa/<model>[-<head>]``) and
    ``DPA.variants()`` lists them all.
    """

    # The profiles offered by the environment factory. "tested" must be the default.
    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["dpa"] = model_kind

    model: Annotated[DPAVariant, Variant] = Field(
        default="DPA-3.2-5M",
        description="The pretrained checkpoint, by its deepmd-kit registry name."
    )
    head: Annotated[DPAHead | None, Variant] = Field(
        default=None,
        description=(
            "The head of a multitask checkpoint (DPA-3.3-1M, DPA-3.1-3M), which "
            "sets the training data set. Required for these; other checkpoints "
            "take none."
        ),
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

    @model_validator(mode="after")
    def check_head(self):
        heads = MULTITASK_HEADS.get(self.model)
        if heads is None:
            if self.head is not None:
                raise ValueError(
                    f"{self.model} has a single head and takes no head; "
                    f"got head={self.head!r}"
                )
        elif self.head is None:
            raise ValueError(
                f"{self.model} is a multitask model and needs a head, "
                f"one of: {_listed(heads)}"
            )
        elif self.head not in heads:
            raise ValueError(
                f"{self.head} is not a head of {self.model}; its heads are: "
                f"{_listed(heads)}"
            )
        return self
