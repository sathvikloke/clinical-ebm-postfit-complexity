# Historical reproduction scripts

These are cleaned copies of four scripts from the December 1 synthetic prototype repair record, [results/archive/smart_prototype_repair_2026-12-01](../archive/smart_prototype_repair_2026-12-01/). The cleaned copies remove explanatory comments and docstrings only. Their syntax trees match the originals after docstring removal. They are reading copies and were not executed for this release.

The original files stay in Git history at baseline commit `d6d04fc`. The archived records `package_receipt.json` and `reproduction.md` still name the original paths and hashes, which describe the original bytes. To retrieve an original, for example:

```sh
git show d6d04fc335f6370d7357c6e9f5a3b8b935c77769:results/archive/smart_prototype_repair_2026-12-01/reproduction/reproduce_paths.py
```

| Script (under `smart_prototype_repair_2026-12-01/`) | Original SHA-256 | Cleaned SHA-256 | Change |
| --- | --- | --- | --- |
| `receipts/build_verification.py` | `17786d26f2cf3cc7…` | `13ae3fbe992a3740…` | remove explanatory comments, remove docstrings |
| `reproduction/compare_16_cases.py` | `fd5656ca9cf6a9f9…` | `160a243108b040d0…` | remove docstrings |
| `reproduction/reproduce_paths.py` | `389e4091348e9f2c…` | `2bb775f91e45691f…` | remove docstrings |
| `reproduction/sweep_repair2.py` | `bc4b8106bb6acdc2…` | `c2abb5ad6a950c86…` | remove docstrings |

Full hashes and the disposition of each file are in [results/archive_manifest.json](../archive_manifest.json) under `removed_from_active_tree`. The prior manifest is preserved byte for byte at [results/provenance/archive_manifest_d6d04fc.json](../provenance/archive_manifest_d6d04fc.json).
