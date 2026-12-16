# atomforge-dpa

An [atomforge](https://github.com/atomfg/atomforge) model plugin for the
pretrained DPA interatomic potentials (DPA-3, DPA3-Omol, DPA4) of
[DeePMD-kit](https://github.com/deepmodeling/deepmd-kit), run on its PyTorch
backend.

```python
from atomforge_dpa import DPA

model = DPA()                                         # DPA-3.2-5M
model = DPA(model="DPA4-Neo-OMat24-v20260805")
model = DPA(model="DPA-3.3-1M", head="OMol25")        # multitask: a head is required
model = DPA(model="DPA3-Omol-Large")                  # reads charge and spin
```

Model kind: `dpa`, with 5 checkpoints and 19 variants.

Properties:

- energy
- forces

Resources:

- cpu: f32
- cuda: f32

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
├── test_resources.py     # device translation, host only
├── test_values.py        # the plugin against deepmd-kit's own ASE calculator
├── dpa_values.py         # records dpa_values.json with deepmd-kit, outside atomforge
└── dpa_values.json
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

The [model notes](https://github.com/atomfg/atomforge-dpa/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, the
weights, heads, charge and spin, periodicity, neighbors, elements, forces,
precision, device and local weights.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and DeePMD-kit downloads the weights, each under its own
terms.

- Code: [DeePMD-kit](https://github.com/deepmodeling/deepmd-kit) is under the
  [GNU LGPL 3.0](https://github.com/deepmodeling/deepmd-kit/blob/master/LICENSE).
- Weights: the DPA-3 checkpoints (`DPA-3.1-3M`, `DPA-3.2-5M`, `DPA-3.3-1M`)
  and `DPA3-Omol-Large` are under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), according to
  their [Hugging Face model cards](https://huggingface.co/deepmodelingcommunity),
  which requires attribution: cite the
  [DPA-3 paper](https://arxiv.org/abs/2506.01686).
  `DPA4-Neo-OMat24-v20260805` is under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
  ([model card](https://huggingface.co/deepmodelingcommunity/DPA4-OMat24)),
  which allows non-commercial use only; cite the
  [DPA4 paper](https://arxiv.org/abs/2606.02419).
