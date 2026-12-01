from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

# Unique across every installed plugin. Users select the model by this string.
model_kind = "dpa"

# The properties the executor can return. The runtime contracts run a single point
# for each of energy and forces when they are declared here.
DPASupportedProperties = frozenset({Property.ENERGY, Property.FORCES})

# The resource knobs the model responds to, with the precisions it supports on
# each accelerator. Set a knob to None if the model ignores it. Torch has no
# float64 on MPS, so MPS runs f32 only. "rocm" (AMD GPUs) is left out until the
# model has run on one; ROCm builds of torch would use the same "cuda" device.
DPAResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32", "f64"], "cuda": ["f32", "f64"]},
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
