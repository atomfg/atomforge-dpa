from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import DependencySummary, EnvironmentFactory

from atomforge_dpa.spec import DPA

# The worker environment. These are the model's real dependencies; the host never
# installs them. "tested" pins what the plugin is tested against, "latest" lets
# users opt into newer versions. numpy is listed because ModelResult holds numpy
# arrays and torch does not require numpy. Its pin must also exist on the
# CPU-only torch index that CI uses, which mirrors numpy with some delay.
#
# deepmd-kit[torch] already pulls in vesin[torch], whose neighbor list the newer
# models (DPA4) need. deepmd imports it as `vesin.torch`, a deprecated shim that
# vesin 0.6.3 removed, so vesin is constrained here, not added.
TESTED_REQUIREMENTS = ("deepmd-kit[torch]==3.2.0", "ase", "numpy", "vesin==0.6.2")
LATEST_REQUIREMENTS = ("deepmd-kit[torch]>=3.2.0", "ase", "numpy", "vesin!=0.6.3")

ENVIRONMENT_PROFILES = {
    "tested": EnvironmentSpec(
        name="dpa", python="==3.12.*", requirements=TESTED_REQUIREMENTS
    ),
    # torch has no wheels for Python 3.15 yet.
    "latest": EnvironmentSpec(
        name="dpa", python=">=3.12,<3.15", requirements=LATEST_REQUIREMENTS
    ),
}


class DPAEnvironmentFactory(EnvironmentFactory[DPA]):
    # Every requirement and Python version that build() can return must be declared
    # here. The contracts check this.
    dependency_summary = DependencySummary(
        possible_requirements=TESTED_REQUIREMENTS + LATEST_REQUIREMENTS,
        possible_python=("==3.12.*", ">=3.12,<3.15"),
    )

    def build(self, spec: DPA) -> EnvironmentSpec:
        # Must be deterministic in the spec. Do not inspect the machine here.
        return ENVIRONMENT_PROFILES[spec.environment_profile]
