# atomforge-dpa

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
pretrained DPA interatomic potentials (DPA-3, DPA3-Omol, DPA4) of
[DeePMD-kit](https://github.com/deepmodeling/deepmd-kit), run on its PyTorch
backend.

```python
from atomforge_dpa.spec import DPA

model = DPA()                                         # DPA-3.2-5M
model = DPA(model="DPA4-Neo-OMat24-v20260805")
model = DPA(model="DPA-3.3-1M", head="OMol25")        # multitask: a head is required
model = DPA(model="DPA3-Omol-Large")                  # reads charge and spin
```

| Kind | Models | Properties | Resources |
|---|---|---|---|
| `dpa` | 5 checkpoints, 19 variants | energy, forces | cpu, cuda: f32 |

`atomforge model variants dpa` lists the variants.

## Spec

| Field | Role | Values | Default |
|---|---|---|---|
| `model` | variant | `DPA-3.2-5M`, `DPA-3.3-1M`, `DPA-3.1-3M`, `DPA3-Omol-Large`, `DPA4-Neo-OMat24-v20260805` | `DPA-3.2-5M` |
| `head` | variant | the head of a multitask checkpoint (below); `None` for the others | `None` |
| `weights` | local weights | `LocalWeights(<.pt or .pth file>)`, e.g. a model fine-tuned with DeePMD-kit | `None` |
| `environment_profile` | | `"tested"`, `"latest"` | `"tested"` |

The `model` values are the names in DeePMD-kit's pretrained registry
(`deepmd.pretrained.registry`). The heads offered for the two multitask
checkpoints:

| Checkpoint | Heads |
|---|---|
| `DPA-3.3-1M` | `Omat24`, `OC20M`, `OC22`, `ODAC23`, `Alex2D`, `Organic_Reactions`, `MPTrj`, `OMol25` |
| `DPA-3.1-3M` | `Omat24`, `OC20M`, `OC22`, `ODAC23`, `Alex2D`, `Organic_Reactions`, `SPICE2`, `MP_traj_v024_alldata_mixu` |

A multitask checkpoint without a head, a head on a single-task checkpoint, or
a head the checkpoint does not have, is rejected when the spec is built.

## Layout

```
src/atomforge_dpa/
├── spec.py          # checkpoints, heads, charge/spin inputs, the DPA spec (host)
├── definitions.py   # kind, properties, resource capabilities, metadata (host)
├── environment.py   # the worker environment: deepmd-kit and its pins (host)
├── resources.py     # atomforge accelerator -> deepmd-kit's DEVICE
├── executor.py      # runs DeepPot; the only module that imports deepmd-kit (worker)
└── manifest.py      # the manifest of kind "dpa"
tests/
├── test_contracts.py     # the atomforge-testing contracts
├── test_contracts/       # recorded references (dpa-<variant>-<structure>.npz)
├── test_dpa.py           # heads, charge and spin, periodicity, profiles
└── test_resources.py     # device translation, host only
```

## Run the tests

```bash
uv run pytest                            # wiring and host-side tests
uv run pytest --atomforge-environment    # + the worker environment resolves
uv run pytest --atomforge-runtime        # + runs the models
```

The contracts run one variant per code path of the executor (`VARIANTS` in
`test_contracts.py`, and DPA3-Omol-Large in a case of its own);
`--atomforge-all-variants` runs all 19. The runtime tests download the five
checkpoints (about 380 MB) into DeePMD-kit's cache,
`~/.cache/deepmd/pretrained/models`, and the local weights test keeps a
second copy in `~/.cache/atomforge-dpa-tests`.

## Model notes

Sources: the source of deepmd-kit 3.2.0 (`deepmd/pretrained/`,
`deepmd/pt/infer/deep_eval.py`, `deepmd/pt/model/descriptor/dpa3.py`,
`deepmd/utils/argcheck.py`), the training configuration stored in each
checkpoint, and the
[DPA3-Omol-Large model card](https://huggingface.co/deepmodelingcommunity/DPA3-Omol-Large).

**Package.** `deepmd-kit[torch]` 3.2.0 in `tested`, `>=3.2.0` in `latest`
(Python below 3.15, which torch has no wheels for yet). deepmd-kit already
depends on `vesin[torch]`, whose neighbor list the DPA4 models use. It imports
it as `vesin.torch`, a deprecated alias that vesin 0.6.3 removed, so vesin is
pinned to 0.6.2 in `tested` and 0.6.3 is excluded in `latest`. A later vesin
that drops the alias for good breaks `latest` again; the fix belongs in
deepmd-kit (import `vesin_torch`).

**Weights.** DeePMD-kit's pretrained registry lists each checkpoint with
Hugging Face and mirror URLs and a sha256. The executor resolves the name
with `deepmd.pretrained.download.resolve_model_path`, which downloads on
first use and checks the hash, and loads the file. It does not pass the name
to `DeepPot`: the pretrained-alias wrapper that this selects does not forward
`has_chg_spin_ebd()`, which then always reports `False`. The registry pins
the files by hash, so the `tested` pin of deepmd-kit pins the weights.

The registry also has DPA-2.4-7M and the Nano, Mini, Air and Plus sizes of
DPA4-OMat24, which are not offered yet.

**Heads.** DPA-3.3-1M (23 heads) and DPA-3.1-3M (31) are multitask models:
one descriptor shared by all heads, and a fitting net per head, each fit to
one data set. The general data-set heads are offered; the narrow domain heads
(`Domains_*`, `Metals_*`, `H2O_H2O_PD`, ...) are left out. Each head
reproduces its own data set's energy reference, so absolute energies are not
comparable across heads: H₂ is about −6.6 eV on the materials heads,
−26.7 eV on `Organic_Reactions`, −31.5 eV on the molecular heads and +0.2 eV
on `ODAC23`.

**Charge and spin.** `StructureData.charge` and `spin_multiplicity`, as the
pair `[charge, multiplicity]` with multiplicity 2S+1 (the OMol25 convention,
stated on the DPA3-Omol-Large model card; deepmd-kit's own docs call it
"spin" in some places). Unset fields mean a neutral singlet, `[0, 1]`. Which
variants read them, and through which deepmd-kit input, is declared in
`CHARGE_SPIN_INPUTS` (`spec.py`) and checked against the loaded model:

- `DPA3-Omol-Large` conditions on the pair twice: in the descriptor's
  charge/spin embedding (`charge_spin`, no default in the checkpoint, so
  leaving it out fails) and in the fitting net's frame parameters (`fparam`,
  default `[0, 1]`). The executor passes the same pair to both.
- `DPA-3.3-1M` has the charge/spin embedding in its shared descriptor for
  every head, with a default of `[0, 1]`. Only the `OMol25` head was fit to
  charged and open-shell data, so only it gets the structure's pair; the
  other heads stay at the default, since a charge moves them far outside
  their training (2 eV on H₂ for the `Omat24` head).
- The other checkpoints have no charge or spin input and ignore both fields.

The response to charge is small: H₂⁺ comes out 3 meV (DPA3-Omol-Large) and
0.44 eV (DPA-3.3-1M-OMol25) above H₂, against about 15 eV in reality. H₂ is
far from OMol25's molecules, so this is not a verdict on the models; see the
open questions.

**Periodicity.** DeePMD-kit has two modes: periodic in all three directions
(a cell) or in none (`cells=None`). The executor passes the cell only for a
fully periodic structure and rejects partial periodicity; give a slab a
periodic cell with vacuum along the surface normal. DeePMD-kit's own ASE
calculator instead treats any partly periodic structure as fully periodic.

**Neighbors.** The cutoff is 6 Å for all checkpoints. DPA-3.x selects up to
1200 neighbors, dynamically. DPA3-Omol-Large keeps at most 30 (`e_sel=30`),
so in dense solids its neighbor list is cut and its energy is not smooth:
on the Cu slab and Si bulk test structures it changes by 2 meV/atom under a
rigid translation and its forces differ from the energy gradient by up to
12 eV/Å. Its contract case runs the physics checks on the molecule only.
Use it for molecules.

**Elements.** An element outside a checkpoint's type map is an error.
DeePMD-kit takes a negative atom type as a virtual atom and leaves it out, so
mapping unknown elements to −1 would drop them silently.

**Forces.** Forces are the gradient of the energy; the contracts' physics
checks pass for the contract variants (DPA3-Omol-Large on the molecule).
Stress and per-atom energies are not declared yet.

**Precision.** Every checkpoint is float32 (descriptor and fitting net), so
f32 is the only precision. Results are returned as float64.

**Device.** CPU and CUDA. DeePMD-kit picks its device once, when
`deepmd.pt.utils.env` is first imported: CPU if `DEVICE=cpu` or CUDA is not
available, else CUDA. The executor sets `DEVICE` before importing it, and
raises if the worker already fixed another device. atomforge runs all models
of an environment in one worker, so a CPU and a CUDA DPA model cannot share a
backend session. CUDA is declared but **not yet run on an NVIDIA GPU**. No
MPS or ROCm.

**Local weights.** `DeepPot` loads a `.pt` checkpoint or a frozen `.pth`
model, so a model fine-tuned with DeePMD-kit loads directly. `model` and
`head` then record the checkpoint it was fine-tuned from, `head` selects the
head of a multitask file, and the charge/spin inputs are those of that
checkpoint.

**Licence.** DeePMD-kit is LGPL-3.0-or-later. The licence of the pretrained
weights is not checked yet.

## Open questions

- Whether the OMol-trained variants respond to charge and spin as they
  should, checked on OMol25-like molecules against DFT or another OMol25
  model.
- CUDA has not run, and a CPU and a CUDA DPA model cannot share a worker.
- Training data and level of theory per variant are not recorded in the
  variant info.
- Stress and per-atom energies.
- The licence of the pretrained weights.
- Whether to offer the other DPA4 sizes and DPA-2.4-7M.
