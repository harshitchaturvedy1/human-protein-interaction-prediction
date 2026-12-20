# Contributing

Use Python 3.11 and follow the [installation instructions](README.md#run-the-evaluation). Record the operating system and package versions when reporting a difference in model scores.

## Checking a change

From the repository root, verify the archived predictions and run the five splits in a separate output directory.

```bash
python scripts/verify.py --bootstrap
python scripts/protein_disjoint_evaluation.py --output-dir runs/check
python scripts/verify.py --directory runs/check --compare
```

The comparison uses the verification run in [results/verification](results/verification/). The original aggregate scores are in [results/reported.csv](results/reported.csv). See [Results and methods](RESULTS.md) for the distinction.

Keep generated files under `runs/`. If a proposed change affects the features, sampling, data or model settings, explain the change and report its results separately. Preserve the published inputs, outputs and [earlier implementations](archive/pre-v1.0.0/).

## Pull requests

Start from the current `main` branch. Describe what changed and which checks you ran. For changes to the offline workflow, check that it still runs with the included data and no network connection after installation.

The [version 1.0.0 archive](https://doi.org/10.5281/zenodo.25433292) is the permanent reference for that release. Use a new version for future deposits.
