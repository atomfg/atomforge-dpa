from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_dpa.resources import deepmd_device
from atomforge_core.structure_support import UnsupportedStructureError

from atomforge_dpa.spec import CHARGE_SPIN_INPUTS, DPA


class DPAExecutor(ModelExecutor[DPA]):
    """Runs a DPA checkpoint through deepmd-kit's DeepPot.

    The only module that imports deepmd-kit, and only inside methods: the host
    imports this module to check the manifest, but deepmd-kit exists only in
    the worker environment.
    """

    def __init__(self, spec: DPA, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        import os

        # deepmd-kit chooses its device once, when deepmd.pt.utils.env is first
        # imported: CPU if DEVICE=cpu or CUDA is unavailable, else CUDA. The
        # checkpoints compute in float32 whatever is requested, so precision
        # needs no translation (only f32 is declared).
        device = deepmd_device(resolved_resources)
        os.environ["DEVICE"] = device
        from deepmd.pt.utils import env as deepmd_env

        if deepmd_env.DEVICE.type != device:
            raise RuntimeError(
                f"deepmd-kit runs on {deepmd_env.DEVICE.type} in this worker, "
                f"not the requested {device}: it fixes its device when first "
                "imported."
            )

        from deepmd.infer import DeepPot
        from deepmd.pretrained.download import resolve_model_path

        # Local weights, or the registry checkpoint resolved to its file
        # (downloaded and sha256-checked if needed). DeepPot(name) would wrap
        # the model in deepmd's pretrained-alias backend, which does not
        # forward has_chg_spin_ebd() and so always reports False.
        if spec.weights is not None:
            model_file = str(spec.weights.path)
        else:
            model_file = str(resolve_model_path(spec.model))
        head = {} if spec.head is None else {"head": spec.head}
        self.model = DeepPot(model_file, **head)
        self._atype_map = self._build_atype_map()

        self._charge_spin_inputs = CHARGE_SPIN_INPUTS.get((spec.model, spec.head), ())
        self._check_charge_spin_inputs()

    def _check_charge_spin_inputs(self) -> None:
        """Fail at load if the checkpoint lacks a declared charge/spin input."""
        missing = []
        if "charge_spin" in self._charge_spin_inputs and not (
            self.model.has_chg_spin_ebd()
        ):
            missing.append("a charge/spin embedding")
        if "fparam" in self._charge_spin_inputs and (self.model.get_dim_fparam() != 2):
            missing.append("2 frame parameters")
        if missing:
            raise RuntimeError(
                f"{self.spec.model} (head {self.spec.head}) is declared to take "
                f"[charge, multiplicity], but the checkpoint has no "
                f"{' or '.join(missing)}."
            )

    def _build_atype_map(self) -> dict[int, int]:
        """

        Build a mapping from atomic numbers to the model's expected atype indices.
        """
        from ase.data import chemical_symbols

        type_map: list[str] = self.model.get_type_map()
        atype_map: dict[int, int] = {}
        for atomic_number, symbol in enumerate(chemical_symbols):
            if symbol in type_map:
                atype_map[atomic_number] = type_map.index(symbol)
        return atype_map

    def _to_atype(self, numbers: list[int]):
        """The model's atom types for the atomic numbers, through its type map.

        deepmd-kit takes a negative type as a virtual atom and leaves it out,
        so an element the model does not know is an error, not -1.
        """
        import numpy as np

        unknown = sorted(set(numbers) - set(self._atype_map))
        if unknown:
            raise UnsupportedStructureError(
                f"{self.spec.model} has no atom type for atomic numbers {unknown}."
            )
        return np.array([self._atype_map[number] for number in numbers], dtype=int)

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np

        coord = np.array(structure.positions)
        # deepmd has two modes: periodic in all directions (a cell) or none
        # (cells=None). The declared periodicity excludes mixed boundary
        # conditions before compute() is called.
        cell = np.array(structure.cell) if all(structure.pbc) else None
        atype = self._to_atype(structure.numbers)
        kwargs = {}
        if self._charge_spin_inputs:
            # OMol25 convention. The runtime fills in a neutral singlet when
            # the structure gives neither.
            charge_spin = np.array(
                [[structure.charge, structure.spin_multiplicity]], dtype=np.float64
            )
            kwargs = {name: charge_spin for name in self._charge_spin_inputs}
        e, f, v = self.model.eval(coord, cell, atype, **kwargs)

        if Property.ENERGY in properties:
            e = float(e[0][0])

        if Property.FORCES in properties:
            f = f[0].astype(np.float64)

        return ModelResult(
            energy=e if Property.ENERGY in properties else None,
            forces=f if Property.FORCES in properties else None,
        )
