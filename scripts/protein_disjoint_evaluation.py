"""Evaluate the BioGRID human interaction sample across five gene-symbol splits.

Adapted from scripts/03c_phase2c_corrected_evaluation.py on 2026-12-19.
The packaged inputs and per-run output directory allow offline execution.
"""

import argparse
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from Bio.SeqUtils.ProtParam import ProteinAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "biogrid_sample_1000_with_sequences.csv"
INDEX = ROOT / "data" / "biogrid_known_pairs.csv.gz"

SEEDS = [42, 7, 123, 2024, 99]
PROP_NAMES = ["len", "mw", "arom", "inst", "gravy", "pi"]
FEATURE_COLS = [f"{p}_sum" for p in PROP_NAMES] + [f"{p}_absdiff" for p in PROP_NAMES]

ID_A_COL = "Official Symbol Interactor A"
ID_B_COL = "Official Symbol Interactor B"
SEQ_A_COL = "Sequence Interactor A"
SEQ_B_COL = "Sequence Interactor B"


def load_positive_pairs(path=SAMPLE):
    df = pd.read_csv(path)
    df = df.rename(
        columns={
            ID_A_COL: "id_a",
            ID_B_COL: "id_b",
            SEQ_A_COL: "seq_a",
            SEQ_B_COL: "seq_b",
        }
    )
    df = df.dropna(subset=["id_a", "id_b", "seq_a", "seq_b"]).reset_index(drop=True)
    df = df[df["id_a"] != df["id_b"]].reset_index(drop=True)

    def canonicalize(row):
        if row["id_a"] <= row["id_b"]:
            return row["id_a"], row["id_b"], row["seq_a"], row["seq_b"]
        return row["id_b"], row["id_a"], row["seq_b"], row["seq_a"]

    canon = df.apply(canonicalize, axis=1, result_type="expand")
    canon.columns = ["id_a", "id_b", "seq_a", "seq_b"]
    return canon.drop_duplicates(subset=["id_a", "id_b"]).reset_index(drop=True)


def load_known_pairs(path=INDEX):
    full_ids = pd.read_csv(
        path,
        usecols=[ID_A_COL, ID_B_COL],
        low_memory=False,
    ).rename(columns={ID_A_COL: "id_a", ID_B_COL: "id_b"})
    full_ids = full_ids.dropna()
    full_ids = full_ids[full_ids["id_a"] != full_ids["id_b"]]
    return set(
        zip(
            np.minimum(full_ids["id_a"], full_ids["id_b"]),
            np.maximum(full_ids["id_a"], full_ids["id_b"]),
        )
    )


def build_protein_disjoint_split(pairs_df, seed, test_size=0.2):
    # First appearance order is part of the seeded split.
    proteins = pd.unique(pd.concat([pairs_df["id_a"], pairs_df["id_b"]]))
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(proteins)
    n_test = int(len(shuffled) * test_size)
    test_proteins = set(shuffled[:n_test])
    train_proteins = set(shuffled[n_test:])

    train_rows, test_rows = [], []
    dropped = 0
    for _, row in pairs_df.iterrows():
        a_train = row["id_a"] in train_proteins
        b_train = row["id_b"] in train_proteins
        a_test = row["id_a"] in test_proteins
        b_test = row["id_b"] in test_proteins

        if a_train and b_train:
            train_rows.append(row)
        elif a_test and b_test:
            test_rows.append(row)
        else:
            dropped += 1

    return (
        pd.DataFrame(train_rows).reset_index(drop=True),
        pd.DataFrame(test_rows).reset_index(drop=True),
        train_proteins,
        test_proteins,
        dropped,
    )


def sample_negatives(protein_pool_df, n_needed, seed, known_pairs):
    """Draw distinct unobserved pairs from one side of the symbol partition."""
    rng = np.random.RandomState(seed)
    proteins = protein_pool_df.reset_index(drop=True)
    seen = set()
    rows = []
    attempts = 0
    max_attempts = n_needed * 200

    while len(rows) < n_needed and attempts < max_attempts and len(proteins) >= 2:
        attempts += 1
        i, j = rng.choice(len(proteins), size=2, replace=False)
        p1, p2 = proteins.iloc[i], proteins.iloc[j]
        key = (min(p1["id"], p2["id"]), max(p1["id"], p2["id"]))
        if key in known_pairs or key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "id_a": p1["id"],
                "id_b": p2["id"],
                "seq_a": p1["seq"],
                "seq_b": p2["seq"],
            }
        )

    return pd.DataFrame(rows)


@cache
def seq_props(seq):
    # The reference pipeline uses the original string for length only.
    try:
        clean = str(seq).replace("*", "").replace("X", "")
        pa = ProteinAnalysis(clean)
        return {
            "len": len(seq),
            "mw": pa.molecular_weight(),
            "arom": pa.aromaticity(),
            "inst": pa.instability_index(),
            "gravy": pa.gravy(),
            "pi": pa.isoelectric_point(),
        }
    except (KeyError, ValueError, IndexError, ZeroDivisionError):
        return {k: np.nan for k in PROP_NAMES}


def add_symmetric_features(pairs_df):
    props_a = pairs_df["seq_a"].apply(seq_props).apply(pd.Series).add_suffix("_a")
    props_b = pairs_df["seq_b"].apply(seq_props).apply(pd.Series).add_suffix("_b")
    out = pairs_df.copy()

    for prop in PROP_NAMES:
        out[f"{prop}_sum"] = props_a[f"{prop}_a"] + props_b[f"{prop}_b"]
        out[f"{prop}_absdiff"] = (props_a[f"{prop}_a"] - props_b[f"{prop}_b"]).abs()

    out = out.dropna(subset=FEATURE_COLS).reset_index(drop=True)

    if len(out):
        check = out.sample(min(15, len(out)), random_state=1)
        sw_a = check["seq_b"].apply(seq_props).apply(pd.Series)
        sw_b = check["seq_a"].apply(seq_props).apply(pd.Series)
        max_drift = 0.0
        for prop in PROP_NAMES:
            max_drift = max(
                max_drift,
                np.abs(check[f"{prop}_sum"].values - (sw_a[prop] + sw_b[prop]).values).max(),
                np.abs(
                    check[f"{prop}_absdiff"].values - (sw_a[prop] - sw_b[prop]).abs().values
                ).max(),
            )
        if max_drift >= 1e-6:
            raise ValueError(f"Pair order changed a feature by {max_drift:g}.")

    return out


def precision_at_k(y_true, y_scores, k):
    order = np.argsort(-y_scores)[:k]
    return y_true.values[order].mean()


def bootstrap_auc_ci(y_true, y_scores, n_boot=2000, ci=0.95, seed=0):
    """Percentile interval from resampled test rows, holding the fitted model fixed."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        yt, ys = y_true[idx], y_scores[idx]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, ys))
    lo = np.percentile(aucs, (1 - ci) / 2 * 100)
    hi = np.percentile(aucs, (1 + ci) / 2 * 100)
    return lo, hi


def run_seed(df, known_pairs, seed):
    train_pos, test_pos, train_proteins, test_proteins, dropped = build_protein_disjoint_split(
        df, seed
    )

    protein_table = pd.concat(
        [
            df[["id_a", "seq_a"]].rename(columns={"id_a": "id", "seq_a": "seq"}),
            df[["id_b", "seq_b"]].rename(columns={"id_b": "id", "seq_b": "seq"}),
        ]
    ).drop_duplicates(subset="id")

    train_pool = protein_table[protein_table["id"].isin(train_proteins)]
    test_pool = protein_table[protein_table["id"].isin(test_proteins)]

    train_neg = sample_negatives(train_pool, len(train_pos), seed, known_pairs)
    test_neg = sample_negatives(test_pool, len(test_pos), seed + 10000, known_pairs)

    if len(train_neg) != len(train_pos) or len(test_neg) != len(test_pos):
        raise ValueError(f"Seed {seed} produced too few unobserved pairs.")
    if train_pos.empty or test_pos.empty:
        raise ValueError(f"Seed {seed} produced an empty partition.")

    for neg in (train_neg, test_neg):
        keys = set(
            zip(
                np.minimum(neg["id_a"], neg["id_b"]),
                np.maximum(neg["id_a"], neg["id_b"]),
            )
        )
        if keys & known_pairs or len(keys) != len(neg):
            raise ValueError(f"Seed {seed} sampled a known or duplicate pair.")

    train_pos = train_pos.copy()
    test_pos = test_pos.copy()
    train_pos["label"] = 1
    test_pos["label"] = 1
    train_neg["label"] = 0
    test_neg["label"] = 0

    train_all = pd.concat([train_pos, train_neg], ignore_index=True)
    test_all = pd.concat([test_pos, test_neg], ignore_index=True)

    for combined in (train_all, test_all):
        keys = list(
            zip(
                np.minimum(combined["id_a"], combined["id_b"]),
                np.maximum(combined["id_a"], combined["id_b"]),
            )
        )
        if len(keys) != len(set(keys)):
            raise ValueError(f"Seed {seed} has a duplicate or reversed pair.")

    final_train = set(train_all["id_a"]) | set(train_all["id_b"])
    final_test = set(test_all["id_a"]) | set(test_all["id_b"])
    if final_train & final_test:
        raise ValueError(f"Seed {seed} has a gene symbol in both partitions.")

    train_feat = add_symmetric_features(train_all)
    test_feat = add_symmetric_features(test_all)
    if train_feat["label"].nunique() != 2 or test_feat["label"].nunique() != 2:
        raise ValueError(f"Seed {seed} lost a class during feature calculation.")

    X_train, y_train = train_feat[FEATURE_COLS], train_feat["label"]
    X_test, y_test = test_feat[FEATURE_COLS], test_feat["label"]

    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        eval_metric="logloss",
    )
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        random_state=seed,
        n_jobs=-1,
    )
    xgb_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    len_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        random_state=seed,
        eval_metric="logloss",
    )
    len_model.fit(X_train[["len_sum", "len_absdiff"]], y_train)
    len_auc = roc_auc_score(
        y_test,
        len_model.predict_proba(X_test[["len_sum", "len_absdiff"]])[:, 1],
    )

    y_shuffled = y_train.sample(frac=1, random_state=seed + 5000).reset_index(drop=True)
    shuf_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        random_state=seed,
        eval_metric="logloss",
    )
    shuf_model.fit(X_train, y_shuffled.values)
    shuf_auc = roc_auc_score(y_test, shuf_model.predict_proba(X_test)[:, 1])

    def evaluate(model):
        proba = model.predict_proba(X_test)[:, 1]
        pred = model.predict(X_test)
        cm = confusion_matrix(y_test, pred)
        return {
            "roc_auc": roc_auc_score(y_test, proba),
            "auprc": average_precision_score(y_test, proba),
            "p_at_20": precision_at_k(y_test, proba, min(20, len(y_test))),
            "p_at_50": precision_at_k(y_test, proba, min(50, len(y_test))),
            "f1": f1_score(y_test, pred, average="weighted"),
            "accuracy": accuracy_score(y_test, pred),
            "cm": cm,
            "proba": proba,
        }

    xgb_metrics = evaluate(xgb_model)
    rf_metrics = evaluate(rf_model)
    xgb_metrics["ci"] = bootstrap_auc_ci(y_test.values, xgb_metrics["proba"], seed=seed)
    rf_metrics["ci"] = bootstrap_auc_ci(y_test.values, rf_metrics["proba"], seed=seed)

    return {
        "seed": seed,
        "dropped_pairs": dropped,
        "n_train": len(train_feat),
        "n_test": len(test_feat),
        "n_train_pos": int((train_feat["label"] == 1).sum()),
        "n_train_neg": int((train_feat["label"] == 0).sum()),
        "n_test_pos": int((test_feat["label"] == 1).sum()),
        "n_test_neg": int((test_feat["label"] == 0).sum()),
        "test_prevalence": y_test.mean(),
        "xgb": xgb_metrics,
        "rf": rf_metrics,
        "len_auc": len_auc,
        "shuf_auc": shuf_auc,
        "y_test": y_test.values,
        "test_id_a": test_feat["id_a"].values,
        "test_id_b": test_feat["id_b"].values,
        "train_id_a": train_feat["id_a"].values,
        "train_id_b": train_feat["id_b"].values,
        "importances": pd.Series(
            xgb_model.feature_importances_, index=FEATURE_COLS
        ).sort_values(ascending=False),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--known-pairs", type=Path, default=INDEX)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs" / "phase2c")
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if any(output_dir.is_relative_to(ROOT / name) for name in ("data", "results")):
        parser.error("Write new output outside data/ and results/.")
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_positive_pairs()
    known_pairs = load_known_pairs(args.known_pairs)
    if len(known_pairs) != 910_954 or len(df) != 954:
        raise ValueError("Check the BioGRID 5.0.253 pair index and sequence sample.")
    if not set(zip(df.id_a, df.id_b)).issubset(known_pairs):
        raise ValueError("One or more sampled positives are absent from the pair index.")
    print(f"Positive pairs: {len(df):,}")
    print(f"Known BioGRID canonical pairs: {len(known_pairs):,}")

    results = []
    for seed in SEEDS:
        print(f"Running seed {seed}...")
        results.append(run_seed(df, known_pairs, seed))

    def aggregate(model_key, metric):
        vals = [r[model_key][metric] for r in results]
        return np.mean(vals), np.std(vals)

    lines = [
        "Human protein interactions | Phase 2c verification",
        "=" * 60,
        f"Seeds: {SEEDS}",
        "The control class contains pairs absent from the BioGRID physical subset.",
        "Values are means and population SDs across seeds. AUPRC is average precision.",
        "",
        "Seed    Train    Test    Positive test pairs    Boundary pairs excluded",
        *[
            f"{r['seed']:4}    {r['n_train']:5}    {r['n_test']:4}    "
            f"{r['n_test_pos']:19}    {r['dropped_pairs']:23}"
            for r in results
        ],
        "",
    ]

    for model_key, model_name in (("xgb", "XGBoost"), ("rf", "Random Forest")):
        roc_mean, roc_sd = aggregate(model_key, "roc_auc")
        pr_mean, pr_sd = aggregate(model_key, "auprc")
        p20 = np.mean([r[model_key]["p_at_20"] for r in results])
        p50 = np.mean([r[model_key]["p_at_50"] for r in results])
        lines.extend(
            [
                f"{model_name}",
                f"  ROC-AUC:      {roc_mean:.4f} +/- {roc_sd:.4f}",
                f"  AUPRC:        {pr_mean:.4f} +/- {pr_sd:.4f}",
                f"  Precision@20: {p20:.4f}",
                f"  Precision@50: {p50:.4f}",
                "",
            ]
        )

    lines.append(
        f"Length-only ROC-AUC: {np.mean([r['len_auc'] for r in results]):.4f} +/- "
        f"{np.std([r['len_auc'] for r in results]):.4f}"
    )
    lines.append(
        f"Shuffled-label ROC-AUC: {np.mean([r['shuf_auc'] for r in results]):.4f} +/- "
        f"{np.std([r['shuf_auc'] for r in results]):.4f}"
    )
    lines.append("")
    lines.append("Per-seed ROC-AUC with 95% bootstrap CI:")
    for r in results:
        lines.append(
            f"  seed {r['seed']}: XGBoost {r['xgb']['roc_auc']:.4f} "
            f"[{r['xgb']['ci'][0]:.4f}, {r['xgb']['ci'][1]:.4f}], "
            f"Random Forest {r['rf']['roc_auc']:.4f} "
            f"[{r['rf']['ci'][0]:.4f}, {r['rf']['ci'][1]:.4f}]"
        )

    report = "\n".join(lines)
    print("\n" + report)
    with (output_dir / "phase2c_results.txt").open("w", encoding="utf-8") as f:
        f.write(report + "\n")

    metric_rows = []
    prediction_rows = []
    split_rows = []

    for r in results:
        for key, label in (("xgb", "XGBoost"), ("rf", "Random Forest")):
            m = r[key]
            metric_rows.append(
                {
                    "seed": r["seed"],
                    "model": label,
                    "n_train": r["n_train"],
                    "n_test": r["n_test"],
                    "n_train_pos": r["n_train_pos"],
                    "n_train_neg": r["n_train_neg"],
                    "n_test_pos": r["n_test_pos"],
                    "n_test_neg": r["n_test_neg"],
                    "roc_auc": m["roc_auc"],
                    "roc_auc_ci_lo": m["ci"][0],
                    "roc_auc_ci_hi": m["ci"][1],
                    "auprc": m["auprc"],
                    "p_at_20": m["p_at_20"],
                    "p_at_50": m["p_at_50"],
                    "f1": m["f1"],
                    "accuracy": m["accuracy"],
                    "tn": m["cm"][0, 0],
                    "fp": m["cm"][0, 1],
                    "fn": m["cm"][1, 0],
                    "tp": m["cm"][1, 1],
                }
            )

        metric_rows.append(
            {
                "seed": r["seed"],
                "model": "length_only",
                "roc_auc": r["len_auc"],
                "n_train": r["n_train"],
                "n_test": r["n_test"],
            }
        )
        metric_rows.append(
            {
                "seed": r["seed"],
                "model": "shuffled_label",
                "roc_auc": r["shuf_auc"],
                "n_train": r["n_train"],
                "n_test": r["n_test"],
            }
        )

        for i in range(len(r["y_test"])):
            prediction_rows.append(
                {
                    "seed": r["seed"],
                    "id_a": r["test_id_a"][i],
                    "id_b": r["test_id_b"][i],
                    "label": r["y_test"][i],
                    "xgb_proba": r["xgb"]["proba"][i],
                    "rf_proba": r["rf"]["proba"][i],
                }
            )

        for a, b in zip(r["train_id_a"], r["train_id_b"]):
            split_rows.append({"seed": r["seed"], "split": "train", "id_a": a, "id_b": b})
        for a, b in zip(r["test_id_a"], r["test_id_b"]):
            split_rows.append({"seed": r["seed"], "split": "test", "id_a": a, "id_b": b})

    # Control rows only have ROC-AUC and split sizes.
    metrics = pd.DataFrame(metric_rows).fillna("")
    metrics.to_csv(output_dir / "phase2c_metrics_by_seed.csv", index=False)
    pd.DataFrame(prediction_rows).to_csv(
        output_dir / "phase2c_test_predictions.csv", index=False
    )
    pd.DataFrame(split_rows).to_csv(output_dir / "phase2c_split_assignments.csv", index=False)

    importance = pd.DataFrame({f"seed_{r['seed']}": r["importances"] for r in results})
    importance["mean_importance"] = importance.mean(axis=1)
    importance.sort_values("mean_importance", ascending=False).to_csv(
        output_dir / "feature_importance_fixed.csv"
    )

    print(f"\nSaved results to {output_dir}.")


if __name__ == "__main__":
    main()
