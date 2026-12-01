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
    description = f"Pretrained DPA checkpoint {spec.model}"
    if spec.head is not None:
        description += f", evaluated with its {spec.head} head"
    return VariantInfo(description=description + ".")
