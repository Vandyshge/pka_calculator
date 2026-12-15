# Predictor validation, 2026-12-15

The same package and November seed-1 inference bundle ran on softcluster
(Slurm 23.11.11, Python 3.11) and CCCP (Slurm 25.11.2, Python 3.12).
Both profiles loaded ORCA 6.1.1. CCCP added
`/home/CCP/shared/modules/modulefiles/` to its module search path.
Pytest reported 43 passes on each cluster.

## Linux/Slurm smoke test

Run `examples/smoke_prediction.py` with the cluster profile and a populated
bundle. The test uses a 50% budget on each two-molecule batch to exercise both
routes. Hybrid calculations comprise one neutral and one ion per selected
molecule, as separate Slurm stages.

| Target | SMILES | Route | Predicted pK | QC energy, kcal/mol |
|---|---|---|---:|---:|
| pKa | `CC(=O)O` | Hybrid | 4.561314 | 124.5666903978 |
| pKa | `O=C(O)c1ccccc1` | ML | 4.235221 | |
| pKaH | `CN` | Hybrid | 10.154760 | 121.6109328233 |
| pKaH | `c1ccncc1` | ML | 5.172279 | |

QC energies matched at the precision written by the parser. The largest
inter-cluster prediction difference was 4.77e-7 pK. Repeating the test with
the same run directory returned the same outputs on each cluster and reused
the four existing Slurm IDs. The smoke covers completed-job reuse.

## Inference parity

`examples/check_frozen_inference.py` verified compact, wide and compact+QC
seed-1 predictions against the archived November SAMPL predictions for 38 pKa
and 29 pKaH entries. For this check, the hybrid model consumed the archived
QC features. The largest adapter discrepancy was 1.91e-6 pK.

## Development-only comparison

On saved group-held-out development predictions, the 80th-percentile
disagreement policy selected approximately 20% for QC. The structural
ensemble averages compact and wide. The hybrid ensemble averages compact+QC
and wide for selected molecules.

| Target | n | Structural MAE | Selective QC MAE | QC on all MAE |
|---|---:|---:|---:|---:|
| pKa | 9,752 | 0.5462 | 0.5380 | 0.5281 |
| pKaH | 10,488 | 0.5198 | 0.5129 | 0.5097 |

These are retrospective estimates using saved OOF predictions. The
development OOF thresholds were frozen before the test20 evaluation below.

## Frozen test20

The test uses the stored November seed-1 models, unchanged thresholds and
archived QC features. Out-of-scope SMILES account for 2 of 2,466 pKa entries
and 1 of 2,636 pKaH entries. All supported entries have archived QC.
The comparator averages 200 random allocations at the same molecule budget.

| Target | Supported | Auto QC | ML MAE | Random QC MAE | Auto MAE | QC on all MAE |
|---|---:|---:|---:|---:|---:|---:|
| pKa | 2,464 | 400 (16.2%) | 0.4925 | 0.4909 | 0.4844 | 0.4831 |
| pKaH | 2,635 | 536 (20.3%) | 0.4949 | 0.4933 | 0.4896 | 0.4874 |

pKaH RMSE increased from 0.8110 with ML to 0.8149 with auto. The auto
improvement is therefore specific to MAE and some error thresholds.
The output of `examples/evaluate_frozen_policy.py` records errors above
1, 2 and 3 pK, coverage, inference time, and hashes of the test files and
model manifest. QC budget counts are in molecules. This test reused stored
QC features, so it provides no estimate of production Slurm failure rate
or wall time for the test20 cohort.

## Detached Slurm chain and archive comparison

The submission client exited after returning the run IDs. Slurm's dependent
jobs continued on both clusters and generated the same predictions at the
displayed precision. The panel covers four retained neutral parents for
succinic acid and two competing protonation centres for
N,N-diethylethylenediamine.

| Target | SMILES | Valid ions | New QC, kcal/mol | Archived QC, kcal/mol |
|---|---|---:|---:|---:|
| pKa | `O=C(O)CCC(=O)O` | 4 | 118.43257 | 119.67077 |
| pKa | `Oc1ccc(O)cc1` | 1 | 141.67997 | 141.53395 |
| pKaH | `CCN(CC)CCN` | 8 | 124.54109 | 124.19994 |
| pKaH | `CCN(CC)CC` | 4 | 119.92296 | 118.59550 |

Archived features are from the September electronic-energy run. The two
implementations use the same parent-relative energy definition and different
ETKDG seeds (fixed per query versus dataset row). The measured absolute
differences were 0.15–1.33 kcal/mol. This panel establishes inter-cluster
agreement, with approximate agreement against the archive. It leaves the
effect of regenerated QC on large-cohort prediction accuracy open.
On softcluster, the 38 ORCA optimizations in the panel took about 129 summed
single-worker seconds including process launch, excluding queue and collector
time.

For the recovery test, one of two temporary neutral inputs was deliberately
invalidated. Both clusters queued a retry containing exactly the failed input.
An independent client reconnected by run ID while the retry was in the queue.
Both runs then produced two hybrid predictions.

Both clusters passed 46 source tests, including dependency construction,
reconnection for stored results, and scheduling only invalid calculations.
The source and wheel passed `twine check`, and 46 tests also passed when
run against a wheel installed outside the source directory on softcluster.
