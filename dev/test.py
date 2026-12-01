from atomforge_dpa.spec import DPA
from atomforge.backend.subprocess.backend import SubprocessBackend
from atomforge_builtins.task.single_point import SinglePoint
from atomforge_core.structure import StructureData
from rich import print

def structure_example() -> StructureData:
    positions = [[0, 0, 0], [1, 0, 0]]

    cell = [[5, 0, 0], 
        [0, 5, 0], 
        [0, 0, 5]]

    pbc = [False, False, False]
    numbers = [1, 1]

    structure = StructureData(positions=positions, numbers=numbers, cell=cell, pbc=pbc)
    return structure



model = DPA(model="DPA4-Neo-OMat24-v20260805")
task = SinglePoint(structure=structure_example())

backend = SubprocessBackend()


record = backend.try_execute(model=model, task=task)
print(record)
