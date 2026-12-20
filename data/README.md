# Data and provenance

The two files in this directory are sufficient to rerun the evaluation offline.

| Input | Contents |
| --- | --- |
| [biogrid_sample_1000_with_sequences.csv](biogrid_sample_1000_with_sequences.csv) | The project’s frozen sequence sample. The first 16 fields come from BioGRID, followed by the two amino acid sequences. |
| [biogrid_known_pairs.csv.gz](biogrid_known_pairs.csv.gz) | All 910,954 distinct, non-self human physical interaction pairs, sorted by official symbol within each pair. The sampler excludes every pair in this index. |

## Evidence and sequence sample

The source is the [BioGRID 5.0.253 ALL TAB3 archive](https://downloads.thebiogrid.org/File/BioGRID/Release-Archive/BIOGRID-5.0.253/BIOGRID-ALL-5.0.253.tab3.zip). Human physical interactions have `Experimental System Type` equal to `physical` and both organism IDs equal to 9606. These filters retained 1,214,422 evidence rows. Multiple experiments may support a pair.

The project sampled 1,000 evidence rows without replacement with pandas `random_state=42`. All 16 BioGRID fields matched the archived release for all 1,000 rows in the same order. The sequence columns come from the project’s saved UniProt lookup. The original UniProt release number was unrecorded. The supplied snapshot preserves the sequences and missing values used here without a fresh lookup.

| Step | Rows remaining |
| --- | ---: |
| Evidence sample | 1,000 |
| Remove 32 rows missing a sequence | 968 |
| Remove 12 self-pairs | 956 |
| Collapse 2 repeated or reversed pairs | 954 |

The final sample contains 1,594 unique symbols. The index uses the full filtered release, including pairs outside the sample. Of the original 1,214,422 records, 1,205,816 had two different symbols. Deduplication leaves 910,954 pairs.

## Rebuild the exclusion index

Download the [original ZIP](https://downloads.thebiogrid.org/Download/BioGRID/Release-Archive/BIOGRID-5.0.253/BIOGRID-ALL-5.0.253.tab3.zip) to the project root. Leave it compressed. From the root, run the following commands after installing the software.

```bash
python scripts/filter_biogrid.py --input BIOGRID-ALL-5.0.253.tab3.zip
python scripts/protein_disjoint_evaluation.py --known-pairs runs/biogrid_known_pairs.csv.gz --output-dir runs/rebuilt
python scripts/verify.py --directory runs/rebuilt --compare
```

The first command checks the ZIP’s SHA-256, reads the source in chunks, verifies the sampled metadata and writes the canonical index under `runs/`. The sequence columns remain fixed. The expected SHA-256 for the source ZIP is `622416bb723190ef1555415675ac78715f3c1dd9a32c9d52ed9f638206bd682b`.

See [data attribution and licenses](../ACKNOWLEDGMENTS.md) and the [BioGRID license](BIOGRID-LICENSE.txt).
