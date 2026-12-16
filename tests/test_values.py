"""atomforge's DPA against deepmd-kit's own ASE calculator.

tests/dpa_values.json is written by tests/dpa_values.py, which runs
deepmd-kit's documented route (deepmd.calculator.DP on ase.Atoms, charge and
spin in atoms.info) outside atomforge. The plugin calls DeepPot.eval itself,
with its own type map, cell and charge/spin inputs, so these tests check that
translation, not only the wiring.

    uv run pytest tests/test_values.py
    uv run pytest --atomforge-runtime tests/test_values.py
"""

import json
from pathlib import Path

import pytest
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_dpa.environment import TESTED_REQUIREMENTS
from atomforge_dpa.spec import CHARGE_SPIN_INPUTS, DPA

from test_contracts import CHECKPOINTS, VARIANTS

VALUES = json.loads(Path(__file__).with_name("dpa_values.json").read_text())

# Both sides run the checkpoint in float32 through DeepPot.eval, so what
# remains is summation order between runs and machines: the reference
# contract's tolerances (atomforge_testing.physics.REFERENCE_TOLERANCES), which
# are set for a reference recorded once and checked elsewhere.
ENERGY_PER_ATOM_TOL = 1e-5  # eV/atom
FORCES_TOL = 3e-4  # eV/Å

F32_CPU = ExecutionResources(accelerator="cpu", precision="f32", strict=True)


# The recording


def test_the_recording_used_the_tested_deepmd_kit():
    assert f"deepmd-kit[torch]=={VALUES['versions']['deepmd-kit']}" in (
        TESTED_REQUIREMENTS
    )


def test_the_recording_covers_the_variants_the_contracts_run():
    recorded = {DPA(**entry["spec"]).variant_name for entry in VALUES["cases"].values()}

    assert recorded == {*VARIANTS, "DPA3-Omol-Large"}


@pytest.mark.parametrize("model", sorted(VALUES["checkpoints"]))
def test_deepmd_resolves_the_checkpoints_the_tests_pin(model):
    _, filename, sha256 = CHECKPOINTS[model]

    assert VALUES["checkpoints"][model] == {"file": filename, "sha256": sha256}


def test_the_charge_and_spin_cases_are_the_declared_ones():
    with_charged = {
        (entry["spec"]["model"], entry["spec"]["head"])
        for entry in VALUES["cases"].values()
        if "hydroxide" in entry["results"]
    }

    assert with_charged == set(CHARGE_SPIN_INPUTS)


@pytest.mark.parametrize("case", sorted(VALUES["cases"]))
def test_every_case_has_an_isolated_and_a_periodic_structure(case):
    pbc = {
        all(VALUES["structures"][name]["pbc"])
        for name in VALUES["cases"][case]["results"]
    }

    assert pbc == {True, False}


# The values

PARAMS = [
    pytest.param(case, name, id=f"{case}-{name}")
    for case, entry in VALUES["cases"].items()
    for name in entry["results"]
]


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize(("case", "structure_name"), PARAMS)
def test_matches_deepmd_calculator(atomforge_backend, case, structure_name):
    from atomforge_builtins.task.single_point import SinglePoint

    entry = VALUES["cases"][case]
    expected = entry["results"][structure_name]
    structure = StructureData(**VALUES["structures"][structure_name])
    task = SinglePoint(
        structure=structure,
        properties=frozenset({Property.ENERGY, Property.FORCES}),
    )

    result = atomforge_backend.execute(
        task, model=DPA(**entry["spec"]), exec_resources=F32_CPU
    )

    n = len(structure.numbers)
    assert result.energy / n == pytest.approx(
        expected["energy"] / n, abs=ENERGY_PER_ATOM_TOL
    )
    for got, want in zip(result.forces, expected["forces"], strict=True):
        assert got == pytest.approx(want, abs=FORCES_TOL)
