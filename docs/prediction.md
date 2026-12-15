# SMILES prediction

The predictor consumes a single neutral, closed-shell parent and returns a pKa
or conjugate-acid pKaH estimate from frozen models. Values represent a
neutral-parent transition. Full polyprotic networks require a separate calculation.

Install the inference extra, then point the library at a model manifest. For
reproducible CPU environments use the same RDKit, Torch, PyG and Chemprop
versions as the validated bundle (RDKit 2025.9.5, Torch 2.10.0, PyG 2.8.0,
Chemprop 2.2.1 for the November example).

```bash
pip install '.[ml]'
export PKA_MODEL_BUNDLE=/path/to/november-seed1.toml
export PKA_CLUSTER_PROFILE=/path/to/softcluster.toml
```

```python
from pka_calculator import Predictor, predict

result = predict("CC(=O)O", target="pka", mode="auto")
print(result.value, result.method, result.reason)

predictor = Predictor(run_dir="./qc-work")
results = predictor.predict_many(
    ["CN", "c1ccncc1"], target="pkah", mode="auto", qc_budget=0.5,
)
```

```bash
pka-calculator predict-smiles --smiles 'CC(=O)O' --target pka --mode auto
pka-calculator predict-smiles --csv molecules.csv --target pkah --qc-budget 0.2
```

The existing `pka-calculator predict` command still accepts prepared QC projects.
The new CLI prints JSON, and Python returns typed `Prediction` values with
`to_dict()`. Keep a `Predictor` instance for repeated calls to reuse loaded weights.

## Automatic selection

- `ml` averages the configured structural models and needs no ORCA or Slurm.
- `auto` uses the structural-model spread before QC. The November seed-1
  example uses the 80th percentile of the saved development OOF spread per
  target (0.7155 pK for pKa and 0.6479 pK for pKaH).
  These are candidate thresholds for deployment validation.
- `qc_budget` overrides the threshold for a batch. It ranks distinct canonical
  SMILES and selects up to the ceiling of the fraction times the batch size.
- `hybrid` requires QC for every molecule. In `auto`, a failed selected
  calculation returns the structural estimate with `reason="qc_fallback"` and
  `qc_error`. Pass `strict=True` to make calculation failures errors.

On the QC route the November bundle keeps the wide model in the average and
replaces the compact structural member with the compact QC model. The manifest
field `hybrid.replaces` sets that member. A hybrid entry without this field
returns the hybrid adapter's estimate directly.

The result includes the structural estimate, model IDs, spread and, when
available, the QC protocol, energy and ion coverage. The spread controls QC
selection and has no interpretation as a calibrated prediction interval.
The bundle uses one seed for each model, and the original paper's retrospective
gain does not establish a performance guarantee for this deployment policy.

## Model files

[Download the November seed-1 bundle from the v1.4.0 release](https://github.com/Vandyshge/pka_calculator/releases/download/v1.4.0/pika-november-seed1.zip).
Extract the ZIP and use its `bundle.toml` with `Predictor(bundle=...)`.
The archive also includes `SHA256SUMS` for the manifest and six checkpoints.

`examples/november-seed1.toml` describes six existing checkpoints from
`retrain_no_sampl_holdout_2026-11-03/models`, under
`~/pKa/iupac_high-confidence_v2_3` on softcluster. The files are separate
artifacts. Place them in `weights/` next to the manifest with these names:

| File in the bundle | Source within `models/` |
|---|---|
| `weights/{target}-compact.pt` | `gnn/final/seed_1/{target}_dmpnn_structural/fold_101_model.pt` |
| `weights/{target}-wide.pt` | `chem/final/seed_1/{target}_scratch/fold_101_model.pt` |
| `weights/{target}-hybrid.pt` | `gnn/final/seed_1/{target}_dmpnn_macro/fold_101_model.pt` |

Each checkpoint is checksum-verified and loaded in PyTorch's weights-only mode.
New weights of the same architecture need updated manifest entries. New
architectures implement `Model.predict` from `prediction/contracts.py`. Add a
factory to the built-in adapter map or supply one through `ModelLoader(factories=...)`.
Re-evaluate the selection threshold after changing structural models.

## Cluster profile and QC protocol

Use the same package and model bundle on both clusters. The TOML profiles in
`examples/profiles/` select the partition, account, CPU budget, wall time,
module initialization and ORCA module. Launch the Python caller or CLI on
the selected cluster. CCCP sources Modules and adds
`/home/CCP/shared/modules/modulefiles/` before loading `orca/6.1.1`.
For an ORCA host without Slurm set `execution.backend = "local"` in the
profile. The local backend runs the same prepared ORCA inputs sequentially.

The QC protocol in the manifest is fixed separately. It uses ORCA 6.1.1
GFN2-xTB/ALPB water electronic energies with OPT, up to 8 embedded neutrals,
and up to 4 optimized parents inside a 3 kcal/mol window. The reaction energy
for each ion uses its own neutral parent. The macro feature takes the minimum
of E(A−) − E(HA) for pKa and the maximum of E(B) − E(BH+) for pKaH.
The same fixed embedding seed is used for every input, making the result
independent of input ordering. Training runs used seeds derived from row index.
The method covers the O/N/S/P candidate rules from the research pipeline.
Frequency/Boltzmann protocols require their own feature and compatible weights.

The Slurm executor groups each stage's calculations and keeps logs and
submission IDs under the run directory. Repeating the same selected SMILES set
with the same profile and run directory reconnects to submitted jobs and
reuses completed stages. A timeout keeps the jobs and run files available for
resumption. To try a calculation again after a terminal Slurm/ORCA failure, use
a new run directory. An interrupted caller can resume with the original one.

## Detached Slurm runs

```python
from pka_calculator import Predictor

predictor = Predictor(run_dir="./qc-work")
run_id = predictor.submit(["CN", "c1ccncc1"], target="pkah", qc_budget=0.5)
print(predictor.status(run_id))
rows = predictor.result(run_id, wait=True)
```

Once `submit()` returns, the client can exit. Slurm starts a short
`afterany` continuation after each calculation stage. The continuation
collects results, retries invalid calculations up to `execution.retries`
(default 1), then schedules the next stage or writes the final JSON.
The run directory and the Python environment must be visible to compute
nodes, and those nodes must be able to submit dependent jobs.
To reconnect, use the same run directory and ID. To restart an interrupted
continuation, call `resume(run_id)`. A completed run can be read repeatedly.
The default `result()` is nonblocking and returns `None` while queued.

From the CLI, add `--submit` to `predict-smiles`, then use
`prediction-status RUN_ID`, `prediction-result RUN_ID --wait`, or
`prediction-resume RUN_ID`. These commands also accept `--run-dir`.
Detached QC currently uses the built-in adapters and a Slurm profile.
Synchronous calls also support injected model and QC implementations.

## Packaging a custom model bundle

With the checkpoint files next to the manifest, run
`python examples/pack_model_bundle.py bundle.toml model-bundle.zip`.
The archive includes the manifest, verified checkpoints and SHA256SUMS.
The MIT license applies to the package source. Model weights, source data,
and third-party executables have separate distribution terms.
