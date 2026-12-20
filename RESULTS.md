# Results and methods

## Reported results

These are the Phase 2c values from [commit fc35a9a](https://github.com/harshitchaturvedy1/human-protein-interaction-prediction/blob/fc35a9a40d79f07872a16660ff4433edfc1afbd7/README.md). The repository reported the aggregate values and stated that every per-seed 95% ROC-AUC interval included 0.5. The original per-seed files were unavailable. The [machine-readable summary](results/reported.csv) retains the reported precision.

| Model | ROC-AUC | Average precision | Precision@20 | Precision@50 |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.532 ± 0.057 | 0.558 ± 0.042 | 0.530 | 0.516 |
| Random Forest | 0.531 ± 0.072 | 0.555 ± 0.044 | 0.520 | 0.524 |
| Length only | 0.463 ± 0.052 | — | — | — |
| Shuffled labels | 0.474 ± 0.036 | — | — | — |

## Verification run

The [original evaluation script](https://github.com/harshitchaturvedy1/human-protein-interaction-prediction/blob/fc35a9a40d79f07872a16660ff4433edfc1afbd7/scripts/03c_phase2c_corrected_evaluation.py) ran against the 1,000-row sequence sample and the full filtered BioGRID file. The release script ran separately against the same sample and the compressed index of 910,954 known pairs. Both runs produced identical assignments, metrics and feature importances. Predicted probabilities agreed within 10⁻¹².

| Model | ROC-AUC | Average precision | Precision@20 | Precision@50 |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.5430 ± 0.0485 | 0.5522 ± 0.0215 | 0.560 | 0.508 |
| Random Forest | 0.5321 ± 0.0724 | 0.5550 ± 0.0443 | 0.520 | 0.524 |
| Length only | 0.4554 ± 0.0604 | — | — | — |
| Shuffled labels | 0.4400 ± 0.0517 | — | — | — |

The verification environment used Linux x86-64, Python 3.11.18 and the versions in [requirements.txt](requirements.txt). With the same input and seeds, a separate Python 3.12 check using NumPy 2.0.2, pandas 2.2.2, SciPy 1.16.3, Biopython 1.87, scikit-learn 1.6.1 and XGBoost 3.3.0 gave mean ROC-AUCs of 0.5378 and 0.5320. Package versions affected the scores. The exact cause of the difference from the original summary remains unresolved.

### What changed across splits

| Seed | Training pairs | Test pairs | Recorded pairs crossing the split | Shared gene symbols | Identical sequence strings shared |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 1,210 | 62 | 318 | 0 | 0 |
| 7 | 1,198 | 68 | 321 | 0 | 0 |
| 123 | 1,226 | 90 | 296 | 0 | 0 |
| 2024 | 1,198 | 78 | 316 | 0 | 1 |
| 99 | 1,228 | 72 | 304 | 0 | 2 |

Training and test counts include both classes. Each split holds out 318 of 1,594 official gene symbols. Different symbols can encode identical sequences, as seen in the last two splits. The split tests generalization to held-out symbols. It does not enforce sequence or homology separation.

## Evaluation design

1. From the [sequence sample](data/README.md), retain one row per unordered pair with both sequences present and different gene symbols.
2. For each seed, permute symbols in first-appearance order with NumPy `RandomState`. Hold out the first 20% rounded down. Keep a pair only when both partners fall in the same partition.
3. Draw as many unobserved pairs as observed pairs within each partition. Exclude self-pairs, reversed duplicates and every known pair in the full filtered BioGRID index. Training uses the split seed and testing uses that seed plus 10,000.
4. Compute sequence properties with Biopython ProtParam. Length uses the original string. Other properties use the sequence after removing `X` and `*`. Pairs with missing descriptors drop out. No pair was lost at this step in the verification run.
5. Fit XGBoost with 100 trees, maximum depth 6, learning rate 0.1 and row and column subsampling fractions of 0.8. Fit a Random Forest with 100 trees, maximum depth 10 and a minimum of five observations to split a node. Both use the split seed.
6. Fit two additional XGBoost models, each with 100 trees. The first uses only the two length features and depth 3. The second uses all features, depth 6 and training labels permuted with the split seed plus 5,000. Other parameters follow the library defaults.

The tables report equal-weight means across the five splits. The ± values are population standard deviations across seeds. The field `auprc` uses scikit-learn average precision. Precision@K is the fraction of observed pairs among the K highest-scoring test pairs. Accuracy, weighted F1 and confusion counts use the classifiers’ predicted classes.

For each model and split, the evaluation draws 2,000 bootstrap samples of test rows with replacement and skips single-class samples. The interval spans the 2.5th and 97.5th percentiles of ROC-AUC. These intervals describe variation in the test rows with the fitted model held fixed. Pairs may share proteins within a split.

## Verification files

| File | Contents |
| --- | --- |
| [Summary](results/verification/phase2c_results.txt) | Split sizes, aggregate metrics and per-seed intervals |
| [Metrics](results/verification/phase2c_metrics_by_seed.csv) | One row per model and seed. Control rows contain split sizes and ROC-AUC. |
| [Test predictions](results/verification/phase2c_test_predictions.csv) | 370 rows with gene symbols, observed (1) or unlabeled (0) status, and both model scores |
| [Split assignments](results/verification/phase2c_split_assignments.csv) | 6,430 training and test pair assignments across the five seeds |
| [Feature importance](results/verification/feature_importance_fixed.csv) | XGBoost feature importances for each split and their mean |

Run `python scripts/plot_intervals.py` to rebuild the [interval plot](results/verification_auc.svg) from the metrics CSV.

## Development history

The [earlier experiments](https://github.com/harshitchaturvedy1/human-protein-interaction-prediction/tree/fc35a9a40d79f07872a16660ff4433edfc1afbd7/scripts) used shuffled feature columns or allowed symbols to cross the train/test boundary. Phase 2c replaced these comparisons with direct symbol partitioning and checked unobserved pairs against the entire filtered release.
