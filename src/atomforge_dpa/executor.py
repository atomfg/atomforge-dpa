from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_dpa.resources import torch_device, torch_dtype
from atomforge_dpa.spec import DPA, BUILT_VARIANTS, DOWNLOAD_VARIANTS, DOWNLOAD_VARIANTS_TO_CHECKPOINT


class DPAExecutor(ModelExecutor[DPA]):
    """Runs the model. Constructed once per worker and reused for many structures.

    This is the only module that imports the model's dependencies, and it does so
    inside methods: the host imports this module to check the manifest, but torch
    exists only in the worker environment.

    Do expensive setup (loading weights, compiling) in __init__, not in compute().
    """

    def __init__(self, spec: DPA, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        import torch
        from deepmd.infer import DeepPot
        from pathlib import Path

        self._torch = torch
        self.device = torch.device(torch_device(resolved_resources))
        self.dtype = getattr(torch, torch_dtype(resolved_resources))

        # Determine the checkpoint file for the specified variant if it is a download variant
        if spec.model in DOWNLOAD_VARIANTS_TO_CHECKPOINT:
            suffix = DOWNLOAD_VARIANTS_TO_CHECKPOINT[spec.model]
            model_checkpoint = Path.home() / ".cache/deepmd/pretrained/models" / f"{spec.model}-{suffix}"
        else:
            model_checkpoint = spec.model
    
        # Instantiate the DeepPot model with the specified variant
        self.model = DeepPot(model_checkpoint)
        self._atype_map = self._build_atype_map()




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
        """
        Convert atomic numbers to the model's expected atype array through the type map
        """
        import numpy as np

        atype = np.zeros(len(numbers), dtype=int)
        for i, number in enumerate(numbers):
            atype[i] = self._atype_map.get(number, -1)
        return atype



    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np

        coord = np.array(structure.positions)
        cell = np.array(structure.cell)
        atype = self._to_atype(structure.numbers)
        e, f, v = self.model.eval(coord, cell, atype)

        if Property.ENERGY in properties:
            e = float(e[0][0])

        if Property.FORCES in properties:
            f = f[0].astype(np.float64)


        return ModelResult(
            energy=e if Property.ENERGY in properties else None,
            forces=f if Property.FORCES in properties else None,
        )
