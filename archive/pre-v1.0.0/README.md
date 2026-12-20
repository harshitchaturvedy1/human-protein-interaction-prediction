# Earlier implementations

This directory preserves the five scripts and dependency list from [the repository before the Zenodo release](https://github.com/harshitchaturvedy1/human-protein-interaction-prediction/tree/fc35a9a40d79f07872a16660ff4433edfc1afbd7). The files are unchanged. The [original README](https://github.com/harshitchaturvedy1/human-protein-interaction-prediction/blob/fc35a9a40d79f07872a16660ff4433edfc1afbd7/README.md) documents their original context.

| File | Purpose |
| --- | --- |
| [Filter](scripts/filter_biogrid.py) | Select physical interactions between human proteins and sample evidence rows |
| [Phase 1](scripts/01_phase1_feature_engineering.py) | Compute separate descriptors for each partner |
| [Phase 2](scripts/02_phase2_baseline_models.py) | Evaluate the initial random split with shuffled feature columns |
| [Phase 2b](scripts/03_phase2b_fixed_evaluation.py) | Introduce symmetric features and sampled comparison pairs |
| [Phase 2c](scripts/03c_phase2c_corrected_evaluation.py) | Partition symbols before sampling pairs and exclude known interactions across the full filtered release |

The early experiments allowed artifacts from synthetic examples or shared gene symbols. Phase 2c addressed both issues. For the published analysis, use the [current instructions](../../README.md#run-the-evaluation) and [results](../../RESULTS.md). The release includes the prepared inputs. The older scripts expect separate files in the working directory and some write results under the same names.
