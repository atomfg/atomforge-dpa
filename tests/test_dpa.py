"""Tests of what is particular to DPA: heads, charge and spin, periodicity and
the environment profiles.

The spec and environment tests run on the host. The runtime tests run the model
through atomforge in the worker environment, with the session's
`atomforge_backend`, and download the checkpoints they use:

    uv run pytest tests/test_dpa.py
    uv run pytest --atomforge-runtime tests/test_dpa.py
"""

import pytest
from pydantic import ValidationError

from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_dpa.manifest import dpa_manifest
from atomforge_dpa.spec import CHARGE_SPIN_INPUTS, DPA, MULTITASK_HEADS

CPU = ExecutionResources(accelerator="cpu", precision="f32", strict=True)


# The spec


def test_every_trained_model_is_one_variant():
    single_task = [
        model
        for model in DPA.model_fields["model"].annotation.__args__
        if model not in MULTITASK_HEADS
    ]
    expected = {(model, None) for model in single_task} | {
        (model, head) for model, heads in MULTITASK_HEADS.items() for head in heads
    }

    assert {(v.model, v.head) for v in DPA.variants()} == expected


def test_a_multitask_model_with_one_of_its_heads_is_a_variant():
    spec = DPA(model="DPA-3.3-1M", head="OMol25")

    assert spec.variant_id == "dpa/DPA-3.3-1M-OMol25"


def test_a_multitask_model_needs_a_head():
    with pytest.raises(ValidationError, match="needs a head"):
        DPA(model="DPA-3.3-1M")


def test_a_single_task_model_takes_no_head():
    with pytest.raises(ValidationError, match="takes no head"):
        DPA(model="DPA-3.2-5M", head="Omat24")


def test_a_head_of_another_model_is_rejected():
    with pytest.raises(ValidationError, match="not a head of DPA-3.1-3M"):
        DPA(model="DPA-3.1-3M", head="OMol25")


def test_charge_spin_inputs_name_variants():
    variants = {(v.model, v.head) for v in DPA.variants()}

    assert set(CHARGE_SPIN_INPUTS) <= variants
    for inputs in CHARGE_SPIN_INPUTS.values():
        assert inputs and set(inputs) <= {"charge_spin", "fparam"}


# The environment


def test_profile_requirements():
    factory = dpa_manifest.environment_factory_cls.load_symbol()()

    tested = factory(DPA(environment_profile="tested"))
    latest = factory(DPA(environment_profile="latest"))

    assert tested.python == "==3.12.*"
    assert frozenset(tested.requirements) == frozenset(
        ("deepmd-kit[torch]==3.2.0", "ase", "numpy", "vesin==0.6.2")
    )
    # vesin 0.6.3 removed vesin.torch, which deepmd-kit imports.
    assert "vesin!=0.6.3" in latest.requirements
    # torch has no wheels for Python 3.15 yet.
    assert latest.python == "<3.15,>=3.12"


def test_variant_info_declares_the_structure_support():
    from atomforge_dpa.definitions import dpa_variant_info

    for spec in DPA.variants():
        info = dpa_variant_info(spec)
        reads = (spec.model, spec.head) in CHARGE_SPIN_INPUTS
        assert info.periodicity == frozenset({"isolated", "periodic"})
        assert info.reads_charge is reads
        assert info.reads_spin is reads


# Runtime


def h2(cell: float = 10.0, pbc=(False, False, False), **charge_spin):
    return StructureData(
        positions=[[0.0, 0.0, 0.0], [0.74, 0.0, 0.0]],
        numbers=[1, 1],
        cell=[[cell, 0.0, 0.0], [0.0, cell, 0.0], [0.0, 0.0, cell]],
        pbc=list(pbc),
        **charge_spin,
    )


def energy(backend, spec: DPA, structure: StructureData) -> float:
    from atomforge_builtins.task.single_point import SinglePoint

    task = SinglePoint(structure=structure, properties=frozenset({Property.ENERGY}))
    return backend.execute(task, model=spec, exec_resources=CPU).energy


CATION = {"charge": 1, "spin_multiplicity": 2}
NEUTRAL_SINGLET = {"charge": 0, "spin_multiplicity": 1}


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize(("model", "head"), sorted(CHARGE_SPIN_INPUTS, key=str))
def test_charge_and_spin_change_the_energy(atomforge_backend, model, head):
    spec = DPA(model=model, head=head)

    neutral = energy(atomforge_backend, spec, h2())
    cation = energy(atomforge_backend, spec, h2(**CATION))

    assert cation != pytest.approx(neutral, abs=1e-4)


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize(("model", "head"), sorted(CHARGE_SPIN_INPUTS, key=str))
def test_unset_charge_and_spin_are_a_neutral_singlet(atomforge_backend, model, head):
    spec = DPA(model=model, head=head)

    assert energy(atomforge_backend, spec, h2()) == energy(
        atomforge_backend, spec, h2(**NEUTRAL_SINGLET)
    )


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize(
    ("model", "head"),
    [("DPA-3.2-5M", None), ("DPA-3.3-1M", "Omat24"), ("DPA-3.1-3M", "SPICE2")],
)
def test_other_variants_reject_charge_and_spin(atomforge_backend, model, head):
    # They read neither, so a cation is outside their declared support.
    spec = DPA(model=model, head=head)

    with pytest.raises(ValueError, match="charge"):
        energy(atomforge_backend, spec, h2(**CATION))


@pytest.mark.atomforge_runtime
def test_a_non_periodic_structure_does_not_see_its_cell(atomforge_backend):
    # A 5 A box puts periodic images within the cutoff (6 A).
    spec = DPA(model="DPA-3.2-5M")

    assert energy(atomforge_backend, spec, h2(cell=5.0)) == pytest.approx(
        energy(atomforge_backend, spec, h2(cell=50.0)), abs=1e-6
    )
    assert energy(atomforge_backend, spec, h2(cell=5.0)) != pytest.approx(
        energy(atomforge_backend, spec, h2(cell=5.0, pbc=(True, True, True))),
        abs=1e-4,
    )


@pytest.mark.atomforge_runtime
def test_partial_periodicity_is_rejected(atomforge_backend):
    spec = DPA(model="DPA-3.2-5M")

    with pytest.raises(ValueError, match="mixed"):
        energy(atomforge_backend, spec, h2(pbc=(True, True, False)))
