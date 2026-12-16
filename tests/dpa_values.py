"""Reference values from deepmd-kit's own ASE calculator, computed outside
atomforge.

The plugin calls DeepPot.eval itself (its own coordinates, cell, type map and
charge/spin inputs); this script goes through deepmd-kit's documented ASE
route instead, ``deepmd.calculator.DP``, with the checkpoint deepmd-kit's
pretrained registry resolves (``resolve_model_path``, which downloads it and
checks its sha256). For one variant per code path of the executor, the same
variants test_contracts.py runs, it records energy and forces on fixed
structures, and for the variants that read charge and spin also on a charged
and an open-shell molecule, with [charge, multiplicity] in atoms.info as the
calculator reads it. It also records the sha256 of each checkpoint file and
the versions. Everything goes to tests/dpa_values.json, which
tests/test_values.py reads.

Run it in a scratch environment with the tested pins, from the plugin root:

    uv run --isolated --no-project --python 3.12 \
        --with "deepmd-kit[torch]==3.2.0" --with vesin==0.6.2 \
        --with ase --with numpy \
        python tests/dpa_values.py
"""

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path

os.environ.setdefault("DEVICE", "cpu")

import numpy as np  # noqa: E402
from ase import Atoms  # noqa: E402
from ase.build import bulk, molecule  # noqa: E402

OUT = Path(__file__).with_name("dpa_values.json")

# case -> (model, head). One per code path of the executor, as in
# test_contracts.py: a single-task checkpoint, a head of each multitask
# checkpoint, the heads that take charge and spin (charge_spin; charge_spin
# and fparam) and a DPA4 checkpoint (vesin neighbor list).
CASES = {
    "DPA-3.2-5M": ("DPA-3.2-5M", None),
    "DPA-3.3-1M-Omat24": ("DPA-3.3-1M", "Omat24"),
    "DPA-3.3-1M-OMol25": ("DPA-3.3-1M", "OMol25"),
    "DPA-3.1-3M-SPICE2": ("DPA-3.1-3M", "SPICE2"),
    "DPA3-Omol-Large": ("DPA3-Omol-Large", None),
    "DPA4-Neo-OMat24-v20260805": ("DPA4-Neo-OMat24-v20260805", None),
}

# The deepmd inputs that take [charge, multiplicity], per case (the plugin's
# CHARGE_SPIN_INPUTS, restated here so that the script does not import it).
CHARGE_SPIN_INPUTS = {
    "DPA-3.3-1M-OMol25": ("charge_spin",),
    "DPA3-Omol-Large": ("charge_spin", "fparam"),
}

# Structures a case leaves out. DPA3-Omol-Large keeps at most 30 neighbors
# within its 6 Å cutoff (e_sel=30; see model_notes.md), and every atom of the
# MgO crystal has 92: its neighbor list is cut, and which neighbors are
# dropped differs between platforms (0.04 eV/atom between macOS and Linux,
# on either architecture). DPA-3.3-1M's OMol25 head, a molecular head far
# from its domain on an ionic crystal, amplifies round-off there: 7e-5 eV/atom
# and 1e-3 eV/Å between macOS and x86 Linux, where every other case agrees to
# 5e-7 eV/atom and 5e-6 eV/Å. The water box, periodic and under 30 neighbors,
# tests their periodic path instead.
LEFT_OUT = {"DPA3-Omol-Large": {"mgo"}, "DPA-3.3-1M-OMol25": {"mgo"}}


def structures() -> dict[str, Atoms]:
    # Two elements, so that the type map is exercised, in a cell that is
    # not cubic after the rattle.
    mgo = bulk("MgO", "rocksalt", a=4.21, cubic=True)
    mgo.rattle(stdev=0.05, seed=1)
    water = molecule("H2O")
    water.pbc = False
    # Periodic, with 19 or 20 neighbors per atom within 6 Å, 17 or 18 of
    # them periodic images: the cell matters, and no model's neighbor list
    # is cut.
    water_box = molecule("H2O")
    water_box.set_cell([5.0, 5.0, 5.0])
    water_box.center()
    water_box.pbc = True
    return {"mgo": mgo, "water": water, "water_box": water_box}


def charged_structures() -> dict[str, tuple[Atoms, int, int]]:
    """name -> (atoms, charge, spin multiplicity)."""
    oh = Atoms("OH", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.97]], pbc=False)
    return {"hydroxide": (oh, -1, 1), "hydroxyl": (oh.copy(), 0, 2)}


def as_dict(atoms: Atoms, charge: int = 0, multiplicity: int | None = None) -> dict:
    out = {
        "positions": atoms.positions.tolist(),
        "numbers": atoms.numbers.tolist(),
        "cell": atoms.cell.array.tolist(),
        "pbc": atoms.pbc.tolist(),
    }
    if charge or multiplicity is not None:
        out["charge"] = charge
        out["spin_multiplicity"] = multiplicity
    return out


def evaluate(calc, atoms: Atoms, inputs=(), charge=0, multiplicity=1) -> dict:
    atoms = atoms.copy()
    for name in inputs:
        atoms.info[name] = np.array([[charge, multiplicity]], dtype=np.float64)
    # ASE's cache compares positions, numbers, cell and pbc, not atoms.info:
    # without a reset, a molecule with the geometry of the last one but
    # another charge or spin would get the last one's results.
    calc.reset()
    atoms.calc = calc
    return {
        "energy": float(atoms.get_potential_energy()),
        "forces": np.asarray(atoms.get_forces(), dtype=np.float64).tolist(),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    from deepmd.calculator import DP
    from deepmd.pretrained.download import resolve_model_path

    systems = structures()
    charged = charged_structures()
    checkpoints = {}
    cases = {}
    for case, (model, head) in CASES.items():
        path = Path(resolve_model_path(model))
        checkpoints[model] = {"file": path.name, "sha256": sha256(path)}
        calc = DP(model=path, head=head)
        inputs = CHARGE_SPIN_INPUTS.get(case, ())
        # A structure with no charge or spin is a neutral singlet, the
        # value the plugin fills in.
        results = {
            name: evaluate(calc, atoms, inputs)
            for name, atoms in systems.items()
            if name not in LEFT_OUT.get(case, ())
        }
        if inputs:
            for name, (atoms, charge, mult) in charged.items():
                results[name] = evaluate(calc, atoms, inputs, charge, mult)
        cases[case] = {"spec": {"model": model, "head": head}, "results": results}

    data = {
        "versions": {p: version(p) for p in ("deepmd-kit", "torch", "ase", "vesin")},
        "checkpoints": checkpoints,
        "structures": {
            **{name: as_dict(atoms) for name, atoms in systems.items()},
            **{name: as_dict(a, c, m) for name, (a, c, m) in charged.items()},
        },
        "cases": cases,
    }
    OUT.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
