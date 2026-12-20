# Sequence-Based Evaluation of Human Protein-Protein Interactions Using BioGRID

**Harshit Chaturvedy and Shivansh Sahni** · Software v1.0.0

Can the length, mass and chemical properties of two proteins tell us whether BioGRID records a physical interaction between them? We tested this on 954 distinct human pairs. In each of five splits, the models saw neither test partner’s gene symbol during training.

**Both models ranked pairs near chance.** The original analysis reported mean ROC-AUCs of 0.532 for XGBoost and 0.531 for Random Forest. A separate run with the repository’s pinned dependencies gave 0.543 and 0.532. In that run, all ten 95% bootstrap intervals included 0.50.

| Model | Original ROC-AUC | Verification ROC-AUC | Original average precision | Verification average precision |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | 0.532 | 0.543 | 0.558 | 0.552 |
| Random Forest | 0.531 | 0.532 | 0.555 | 0.555 |

The [original summary](results/reported.csv) preserves the values reported in the [source repository](https://github.com/harshitchaturvedy1/human-protein-interaction-prediction/blob/fc35a9a40d79f07872a16660ff4433edfc1afbd7/README.md). The [verification files](results/verification/) contain new predictions, split assignments and metrics. [Results and methods](RESULTS.md) explains the numerical differences and control experiments.

![ROC-AUC estimates with 95% bootstrap intervals for the verification run. Every interval includes 0.50.](results/verification_auc.svg)

## Run the evaluation

Both inputs are included. After installing the dependencies, the analysis runs offline on a CPU. Use Python 3.11 in the extracted project directory.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/protein_disjoint_evaluation.py
python scripts/verify.py --directory runs/phase2c --compare
```

In Windows PowerShell, create the environment with `py -3.11 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`. On macOS, the XGBoost wheel may require the OpenMP runtime (`brew install libomp`).

The evaluation writes to `runs/phase2c/`. Use `--output-dir` to keep a separate run. The comparison checks the four generated CSVs against the verification files with a small tolerance for floating-point differences.

To audit the archived predictions and recalculate all ten intervals without training, run `python scripts/verify.py --bootstrap`.

## What the models see

Each protein contributes six values. For length, molecular weight, aromaticity, instability index, hydropathy and isoelectric point, the model receives the sum and absolute difference across the pair. These 12 features are unchanged when the partners switch places.

Each split pairs recorded interactions with an equal number of pairs absent from the filtered BioGRID release. These comparison pairs are unlabeled. Average precision therefore describes the balanced test sets used here. The [data notes](data/README.md) explain how to rebuild the exclusion index from BioGRID 5.0.253.

## Citation and credits

Chaturvedy, H., & Sahni, S. *Sequence-Based Evaluation of Human Protein-Protein Interactions Using BioGRID* (version 1.0.0) [Computer software]. [GitHub](https://github.com/harshitchaturvedy1/human-protein-interaction-prediction). See [CITATION.cff](CITATION.cff).

Sai Panda contributed as a project collaborator. [Acknowledgments](ACKNOWLEDGMENTS.md) includes the data sources and attribution. The [GNU General Public License v3.0](LICENSE) covers the software. BioGRID and UniProt data retain their respective licenses.
