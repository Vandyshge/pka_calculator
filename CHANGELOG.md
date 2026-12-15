# Changelog

## 1.4.0

- Add SMILES-to-pKa/pKaH Python and command-line prediction.
- Load versioned structural and hybrid model bundles with SHA-256 verification.
- Run the selective ORCA/GFN2-xTB workflow using local or Slurm profiles.
- Add persistent Slurm submission, status, result and resume. Dependent stages
  run independently of the caller and retry failed calculations only.
- Validate the predictor on softcluster and CCCP.
- Add MIT licensing for the package, citation metadata and wheel-install CI.
- Introduce the PIKA logo, a prediction quick start, and a dedicated ORCA workflow guide.

## 1.3.1

- Release the rewritten ORCA workflow with grouped Slurm workers and
  route-specific thermochemistry and calibration.
