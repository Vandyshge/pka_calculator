# Agent instructions

## Project map

- `pka_calculator/prediction/` contains the public SMILES predictor, model bundle
  loaders, and persistent prediction runs.
- `pka_calculator/chemistry/` handles molecular inputs and conformers.
  `thermodynamics/` contains the route-specific energy conventions.
- `pka_calculator/engines/` and `schedulers/` handle ORCA and Slurm. Site-specific
  settings belong in TOML profiles under `examples/profiles/`.
- `examples/quickstart.ipynb` demonstrates the public API. Preserve the existing
  `pka_calculator` import and `pka-calculator` CLI when adding capabilities.

## Working in this repository

- Test with `python -m pip install -e '.[chem,dev]'` and `python -m pytest`.
  For inference with real checkpoints, install `.[ml]` and use a local bundle.
  CI tests the installed wheel outside the checkout.
- Keep checkpoints, private datasets, credentials, cluster run directories,
  and notebook outputs out of Git. Example manifests and profiles may be
  committed. Run notebooks with the Slurm submission switch off by default.
- Validate the manifest's checkpoint SHA-256 and QC protocol when changing
  models. Choose routing thresholds on development data and keep held-out
  measurements separate from tuning.
- Keep the pKa and conjugate-acid pKaH routes distinct. Check the energy
  sign, units, and aggregation when modifying QC features.
- Use a fake scheduler or small test input for development. Submit real Slurm
  jobs only within the requested scope and keep run artifacts in a dedicated
  directory.
