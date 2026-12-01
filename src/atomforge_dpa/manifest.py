from atomforge_core.registry.model_manifest import ModelManifest

# The entry point in pyproject.toml targets this object. Components are referenced by
# "module:attr" strings, so registering the plugin imports nothing heavy.
dpa_manifest = ModelManifest(
    kind="dpa",
    model_spec="atomforge_dpa.spec:DPA",
    executor_cls="atomforge_dpa.executor:DPAExecutor",
    supported_properties="atomforge_dpa.definitions:DPASupportedProperties",
    environment_factory_cls="atomforge_dpa.environment:DPAEnvironmentFactory",
    metadata="atomforge_dpa.definitions:DPAMetadata",
    resource_capabilities="atomforge_dpa.definitions:DPAResourceCapabilities",
    # The distribution that provides this entry point. It is installed into the
    # worker environment alongside the requirements from the environment factory.
    distribution=["atomforge_dpa"],
    # Runs in the worker to report which accelerators are actually available.
    probe="atomforge_runtime.probes.torch_probe:torch_probe",
    # Optional: the declared facts about each variant.
    variant_info="atomforge_dpa.definitions:dpa_variant_info",
)
