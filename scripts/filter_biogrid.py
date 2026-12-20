"""Rebuild the full exclusion index and check the sampled evidence against BioGRID.

Adapted from the BioGRID filtering pipeline on 2026-12-19.
"""

import argparse
import csv
import gzip
import hashlib
import io
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "biogrid_sample_1000_with_sequences.csv"
INDEX = ROOT / "data" / "biogrid_known_pairs.csv.gz"
ARCHIVE_SHA256 = "622416bb723190ef1555415675ac78715f3c1dd9a32c9d52ed9f638206bd682b"
SYMBOLS = ["Official Symbol Interactor A", "Official Symbol Interactor B"]


def canonical_pairs(frame):
    for a, b in frame[SYMBOLS].itertuples(index=False, name=None):
        if a and b and a != b:
            yield (a, b) if a < b else (b, a)


def write_pairs(pairs, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        destination.open("wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as buffer,
        io.TextIOWrapper(buffer, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(SYMBOLS)
        writer.writerows(sorted(pairs))


def rebuild(archive, destination):
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the original BIOGRID-ALL-5.0.253.tab3.zip archive.")

    sample = pd.read_csv(SAMPLE, dtype=str, keep_default_na=False)
    metadata = [c for c in sample.columns if not c.startswith("Sequence Interactor ")]
    # Draw evidence positions before deduplication. Preserve the original sample order.
    positions = pd.RangeIndex(1_214_422).to_series().sample(n=1000, random_state=42).to_numpy()
    evidence = []
    pairs = set()
    count = 0
    with pd.read_csv(
        archive, sep="\t", usecols=metadata, dtype=str, keep_default_na=False, chunksize=100_000
    ) as reader:
        for chunk in reader:
            keep = (
                chunk["Experimental System Type"].str.lower().eq("physical")
                & chunk["Organism ID Interactor A"].eq("9606")
                & chunk["Organism ID Interactor B"].eq("9606")
            )
            rows = chunk.loc[keep, metadata]
            rows.index = pd.RangeIndex(count, count + len(rows))
            count += len(rows)
            evidence.append(rows.loc[rows.index.isin(positions)])
            pairs.update(canonical_pairs(rows))

    if count != 1_214_422 or len(pairs) != 910_954:
        raise ValueError(f"Unexpected counts of {count} evidence rows and {len(pairs)} pairs.")
    drawn = pd.concat(evidence).loc[positions].reset_index(drop=True)
    pd.testing.assert_frame_equal(drawn, sample[metadata])
    write_pairs(pairs, destination)
    print(f"{count:,} physical human evidence rows. All {len(drawn):,} sampled rows match.")
    print(f"Saved {len(pairs):,} canonical pairs to {destination}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, required=True, help="BioGRID ALL 5.0.253 TAB3 ZIP"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / INDEX.name)
    args = parser.parse_args()
    if not args.output.name.endswith(".csv.gz") or any(
        args.output.resolve().is_relative_to(ROOT / name) for name in ("data", "results")
    ):
        parser.error("Choose a .csv.gz output path outside data/ and results/.")
    rebuild(args.input, args.output)
