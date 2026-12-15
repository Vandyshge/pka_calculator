<p align="center">
  <img src="assets/pika-logo.svg" alt="PIKA" width="360">
</p>

<h1 align="center">Molecular pK<sub>a</sub> prediction from SMILES</h1>

<p align="center">
  Python and CLI tools for structural ML, selective xTB, and reproducible ORCA workflows.
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="examples/quickstart.ipynb">Notebook</a> ·
  <a href="https://github.com/Vandyshge/pka_calculator/releases/download/v1.4.0/pika-november-seed1.zip">Download weights</a> ·
  <a href="docs/prediction.md">Prediction guide</a> ·
  <a href="#run-on-slurm">Slurm</a> ·
  <a href="docs/validation.md">Validation</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

<p align="center"><code>Python 3.10+</code> · <a href="LICENSE">MIT license</a></p>

PIKA estimates aqueous **pKa** and **pKaH** from a neutral parent SMILES. It can
return a structural prediction on the CPU or run ORCA/GFN2-xTB for selected
molecules to refine the ensemble. The same package also supports explicit
ORCA projects with custom levels of theory and thermodynamic calibration.

## Installation

From the local project checkout, install the inference dependencies:

```bash
python -m pip install -e '.[ml]'
```

The Python import is `pka_calculator` and the CLI is `pka-calculator`.
To run predictions, [download the November seed-1 model bundle (ZIP, 76 MB)](https://github.com/Vandyshge/pka_calculator/releases/download/v1.4.0/pika-november-seed1.zip)
and extract it. Keep `bundle.toml` and `weights/` together, then pass the
path to the extracted manifest to `Predictor`. See the
[model setup guide](docs/prediction.md#model-files) for details. ORCA is required
for xTB-assisted prediction. Slurm is required when the selected profile
uses the Slurm backend.

## Quick start

The [Jupyter notebook](examples/quickstart.ipynb) walks through model setup,
pKa and pKaH predictions, and a detachable Slurm run.

Predict the acidic pKa of acetic acid from its structure:

```python
from pka_calculator import Predictor

pika = Predictor(bundle="/path/to/model-bundle/bundle.toml")
result = pika.predict("CC(=O)O", target="pka", mode="ml")
print(f"{result.value:.2f} ({result.method})")
```

The same prediction from the command line:

```bash
pka-calculator predict-smiles --smiles 'CC(=O)O' --target pka --mode ml \
  --bundle /path/to/model-bundle/bundle.toml
```

Use `target="pkah"` to predict the acidity of a base's conjugate acid
(BH⁺ → B + H⁺). Prediction inputs are single, neutral, closed-shell parent
molecules. Full polyprotic ionization networks are outside the scope of
the current model bundles.

## Prediction modes

| Mode | How the estimate is produced |
|---|---|
| `ml` | Average the structural models. Runs on the CPU with no quantum calculations. |
| `auto` | Use model disagreement or a batch budget to select molecules for xTB. |
| `hybrid` | Calculate xTB features for every input and use the QC-assisted model. |

The hybrid path embeds neutral conformers, optimizes them in water, generates
ion candidates from the selected parents, and optimizes the ions. The
November bundle uses an electronic reaction-energy feature. The result records
the structural estimate, model IDs, route selection and QC coverage.

## Run on Slurm

Choose a TOML profile for your cluster. The presets for
[softcluster](examples/profiles/softcluster.toml) and
[CCCP](examples/profiles/cccp.toml) configure the queue, resources and ORCA
module. A [model bundle](docs/prediction.md#model-files) separately pins the
weights and the required QC protocol.

```python
from pka_calculator import Predictor

pika = Predictor(
    bundle="/path/to/model-bundle/bundle.toml",
    profile="examples/profiles/softcluster.toml",
    run_dir="./pika-runs",
)
run_id = pika.submit(
    ["CN", "c1ccncc1"], target="pkah", mode="auto", qc_budget=0.5,
)
print(run_id)
```

Slurm schedules the dependent stages after submission. You can close the
client and reconnect with the same run directory and ID. Use
`pika.status(run_id)`, `pika.result(run_id, wait=True)`, or
`pika.resume(run_id)` to check, retrieve or resume the run.
See the [detached run guide](docs/prediction.md#detached-slurm-runs)
for the CLI equivalents.

## Validation

On the frozen **test20** split, selective QC lowered MAE for both targets
using archived xTB features.

| Target | Molecules | Share selected for xTB | ML MAE | Auto MAE |
|---|---:|---:|---:|---:|
| pKa | 2,464 | 16.2% | 0.4925 | **0.4844** |
| pKaH | 2,635 | 20.3% | 0.4949 | **0.4896** |

Fresh xTB runs and recovery of a failed calculation were tested on
**softcluster** and **CCCP**. The [validation report](docs/validation.md) describes
the test split, error tails, QC coverage and differences against archived energies.

## Develop and extend

- **Models** — replace checkpoints through the bundle manifest or register
  an adapter for a new architecture. [Model setup guide](docs/prediction.md#model-files)
- **ORCA** — prepare explicit states, choose a calculation level, and fit
  thermodynamic references for pKa, pKaH, or pKb. [Manual workflow](docs/orca-workflow.md)
- **Tests** — install with `python -m pip install -e '.[chem,dev]'` and run
  `python -m pytest`. Linux is required for the Slurm worker.

For research use, cite the software using [CITATION.cff](CITATION.cff).
Source code is available under the [MIT license](LICENSE).
