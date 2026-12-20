"""Audit an evaluation directory from its pair assignments and saved test scores."""

import argparse
import csv
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results" / "verification"
SEEDS = (42, 7, 123, 2024, 99)
MODELS = {"XGBoost": "xgb_proba", "Random Forest": "rf_proba"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def pair(a, b):
    return (a, b) if a < b else (b, a)


def load_data():
    sample = ROOT / "data" / "biogrid_sample_1000_with_sequences.csv"
    sequences = {}
    positives = set()
    with sample.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            a, b = (row[f"Official Symbol Interactor {side}"] for side in "AB")
            sa, sb = (row[f"Sequence Interactor {side}"] for side in "AB")
            if a and b and sa and sb and a != b:
                positives.add(pair(a, b))
                sequences.update({a: sa, b: sb})
    with gzip.open(
        ROOT / "data" / "biogrid_known_pairs.csv.gz", "rt", encoding="utf-8"
    ) as stream:
        rows = csv.reader(stream)
        next(rows)
        known = {tuple(row) for row in rows}
    check(len(known) == 910954 and positives <= known, "Invalid BioGRID index")
    check(len(positives) == 954 and len(sequences) == 1594, "Invalid sample")
    return positives, sequences, known


def check_partition(frame, positives, sequences, known):
    keys = [pair(a, b) for a, b in zip(frame.id_a, frame.id_b)]
    check(len(set(keys)) == len(keys), "Duplicate pair")
    symbols = set(frame.id_a) | set(frame.id_b)
    check(symbols <= sequences.keys(), "Unrecognized symbol")
    check(all(a != b for a, b in keys), "Self-pair")
    check(all(k in positives or k not in known for k in keys), "Contaminated control")
    labels = np.array([int(k in positives) for k in keys])
    check(0 < labels.sum() * 2 == len(keys), "Unexpected class counts")
    return symbols, labels


def check_scores(rows, labels, metric, column, bootstrap):
    scores = rows[column].to_numpy()
    check(np.all((scores >= 0) & (scores <= 1)), "Invalid probability")
    ranked = labels[np.argsort(-scores)]
    actual = [
        roc_auc_score(labels, scores),
        average_precision_score(labels, scores),
        ranked[:20].mean(),
        ranked[:50].mean(),
    ]
    expected = [metric.roc_auc, metric.auprc, metric.p_at_20, metric.p_at_50]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
    if bootstrap:
        rng = np.random.RandomState(int(metric.seed))
        aucs = []
        for _ in range(2000):
            index = rng.randint(0, len(labels), len(labels))
            if np.unique(labels[index]).size == 2:
                aucs.append(roc_auc_score(labels[index], scores[index]))
        intervals = np.percentile(aucs, [2.5, 97.5])
        np.testing.assert_allclose(
            intervals, [metric.roc_auc_ci_lo, metric.roc_auc_ci_hi], rtol=0, atol=1e-10
        )


def audit(directory, bootstrap, compare):
    def read(name):
        data = pd.read_csv(directory / name, float_precision="round_trip")
        if compare:
            reference = pd.read_csv(ARCHIVE / name, float_precision="round_trip")
            pd.testing.assert_frame_equal(
                data, reference, check_exact=False, rtol=1e-7, atol=1e-10
            )
        return data

    metrics = read("phase2c_metrics_by_seed.csv")
    splits = read("phase2c_split_assignments.csv")
    predictions = read("phase2c_test_predictions.csv")
    importance = read("feature_importance_fixed.csv")
    for frame in (metrics, splits, predictions):
        check(set(frame.seed) == set(SEEDS), "Unexpected seed list")
    check(set(splits.split) == {"train", "test"}, "Unexpected partition")
    check(len(importance) == 12, "Expected 12 features")
    columns = [f"seed_{s}" for s in SEEDS]
    np.testing.assert_allclose(
        importance[columns].mean(axis=1), importance.mean_importance, rtol=1e-6, atol=1e-8
    )
    positives, sequences, known = load_data()
    for seed in SEEDS:
        group = splits[splits.seed == seed]
        train, test = (group[group.split == side] for side in ("train", "test"))
        a, train_labels = check_partition(train, positives, sequences, known)
        b, labels = check_partition(test, positives, sequences, known)
        check(a.isdisjoint(b), f"Shared gene symbol at seed {seed}")
        overlap = len({sequences[x] for x in a} & {sequences[x] for x in b})
        rows = predictions[predictions.seed == seed]
        for key in ("id_a", "id_b"):
            np.testing.assert_array_equal(rows[key].to_numpy(), test[key].to_numpy())
        np.testing.assert_array_equal(labels, rows.label.to_numpy())
        summary = metrics[metrics.seed == seed].set_index("model")
        check(
            len(summary) == 4
            and set(summary.index) == set(MODELS) | {"length_only", "shuffled_label"},
            "Missing or repeated model",
        )
        check(
            (summary.n_train == len(train)).all() and (summary.n_test == len(test)).all(),
            "Unexpected split size",
        )
        for name, column in MODELS.items():
            metric = summary.loc[name]
            check(
                metric.n_train_pos == train_labels.sum() and metric.n_test_pos == labels.sum(),
                "Unexpected positive counts",
            )
            check_scores(rows, labels, metric, column, bootstrap)
        print(
            f"Seed {seed:4}: {len(test)} test pairs, 0 shared symbols, "
            f"{overlap} shared sequence strings"
        )
    print(f"Verified {len(predictions)} predictions per model across {len(SEEDS)} splits.")
    if compare:
        print("All four CSV files agree with the archived verification run within tolerance.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--bootstrap", action="store_true", help="Recompute all 10 ROC-AUC intervals"
    )
    parser.add_argument(
        "--compare", action="store_true", help="Compare CSVs with the archived rerun"
    )
    args = parser.parse_args()
    audit(args.directory, args.bootstrap, args.compare)
