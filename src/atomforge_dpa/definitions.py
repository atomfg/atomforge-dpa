from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

# Unique across every installed plugin. Users select the model by this string.
model_kind = "dpa"

# The properties the executor can return. The runtime contracts run a single point
# for each of energy and forces when they are declared here.
DPASupportedProperties = frozenset({Property.ENERGY, Property.FORCES})

# Every checkpoint computes in float32 (its descriptor and fitting net are
# float32), so f32 is the only precision. deepmd-kit runs on CPU or CUDA.
DPAResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32"], "cuda": ["f32"]},
)

DPAMetadata = ModelMetadata(
    id=model_kind,
    name="DPA (PyTorch)",
    method_family="mlip",
    description="DPA models with PyTorch backend",
    references=(
        Reference(
            label="DPA",
            url="https://github.com/deepmodeling/deepmd-kit",
            kind="repo",
        ),
    ),
)


def dpa_variant_info(spec) -> VariantInfo:
    from atomforge_dpa.spec import CHARGE_SPIN_INPUTS

    description = f"Pretrained DPA checkpoint {spec.model}"
    if spec.head is not None:
        description += f", evaluated with its {spec.head} head"
    reads_charge_spin = (spec.model, spec.head) in CHARGE_SPIN_INPUTS
    # The elements come from the checkpoint's type map, known only after
    # loading, so the executor checks them.
    return VariantInfo(
        description=description + ".",
        # deepmd-kit has no partial periodicity: a cell for all three
        # directions, or none.
        periodicity=frozenset({"isolated", "periodic"}),
        reads_charge=reads_charge_spin,
        reads_spin=reads_charge_spin,
    )
