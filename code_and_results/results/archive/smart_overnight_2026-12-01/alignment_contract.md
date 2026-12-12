# Term alignment contract (synthetic prototype; real-data use NOT_EXECUTED)

## Established structural facts (trace metadata only; no model loaded)
Sources are the 180 fit traces (45 parents and 135 calibration clones) listed with hashes in `term_schema_inventory.csv`. The per-context summary is `term_overlap_by_context.csv` and the pair lists are `term_pairs_by_fit.jsonl`.

- Every parent and clone selects exactly 50 native pairs out of 2,701 possible unordered predictor pairs (74 predictors).
- **Pairs common to the parent and all three clones:** a median of 2 in the full lane (range 0–5) and 1 in the half lane (range 0–4).
- **Distinct pairs in the union of the four fits:** a median of 149 (full) and 153 (half).
- **Parent pairs selected by no clone:** a median of 17 (full) and 20 (half).
- **Clone pairs not in the parent:** a median of 99 (full) and 103 (half).

Consequence: native column position j names different interactions in different fits. Position-based stacking is invalid. The synthetic test `test_position_alignment_differs_from_canonical_alignment` demonstrates that it splits a single true term's signal across mismatched columns. All 180 traces carry a `feature_digest` equal to the digest of the authenticated predictor list. `metadata.inventory()` checks this in code, added in repair cycle 1.

## Canonical identity rules (implemented in `src/ecg_smart_term_reweighting_prototype/`)
1. **Coordinates.** A canonical coordinate is a sorted two-element tuple of authenticated predictor positions in `feature_manifest.json` (`full_predictors`, SHA256 `0238d751…`). Names are carried alongside. Sorting changes ordering only: no alias merging, rescaling or unit assumptions.
2. **Rejections.** Unknown positions, self-pairs, duplicate unordered tuples, higher-order terms and inconsistent dictionaries are all rejected (`metadata.canonical_pairs`, `TermIdentityError`).
3. **Structural absence.** A canonical pair the fit did not select is filled with 0, and the presence mask is set to False.
4. **Extraction failure.** A pair the fit selected whose extracted column is missing, malformed or nonfinite raises `ExtractionFailure`. It is never zero-imputed.
5. **Dictionary validation.** Every dictionary entry must already be a sorted, in-range, integral, distinct pair (`validate_dictionary`). Non-integral positions such as floats, strings or booleans are rejected rather than coerced (repair cycle 1).
6. **Outside the dictionary.** A native term outside the chosen dictionary raises an error and is never silently dropped.
7. **Same key, different function.** A shared canonical key does not mean the same fitted function. Each fit learns its own bins, centering and table values for a pair. A head weight learned on one fit's pair columns and applied to another fit's function for the same key is a transfer assumption, recorded below as a modeling limitation.

## Dictionary choices (scientific decision reserved for Codex)

| Option | Definition | Label dependence | Dimensionality | Consequence |
|---|---|---|---|---|
| D1 full universe | all 2,701 unordered pairs | none | 2,701 | very sparse columns; most columns structurally zero in every row |
| D2 layer union | union of pairs selected by every fit whose outputs the layer's head is fitted on **or applied to**: its internal bases plus the layer's base (B_T or B_{T\Cc}) | uses only that layer's training labels (through native pair selection) | about 150 per context (observed) | valid only if computed inside each layer; not a cross-layer constant |
| D3 final-parent pairs | the 50 pairs of the base model being reweighted | parent's training labels | 50 | head-training fits cover only a median of 1–2 of these jointly |

## Unobserved-pair weight default (critical; decision reserved)
With the prototype's L1 penalty pulling weights toward 0, a final-model pair that is structurally absent in every head-training row has no gradient beyond the penalty. Its fitted weight is therefore exactly 0. Given the observed overlap, D3 under this default would zero most of the parent's pairs, approaching RAW_ZERO-like behavior by construction rather than through learned evidence.

| Choice | Effect |
|---|---|
| (a) Penalize toward 0 (as prototyped) | Unobserved pairs are removed |
| (b) Penalize deviation from 1, i.e. `lambda*sum(|w-1|)` with `w>=0` | Unobserved pairs are retained unchanged |
| (c) Restrict reweighting to pairs observed in at least m head-training fits | Other pairs keep weight 1 |

The synthetic solver implements (a) only. Neither option is a frozen scientific choice.

This is not specific to D3. Under any dictionary, a pair of the model being reweighted that is structurally absent from all of that layer's head-training rows receives weight 0 under (a). Parent pairs that no clone selected number a median of 17 (full) and 20 (half) of 50. Option (b) also interacts with column scaling: "pull toward 1" must be defined on the unscaled contribution scale, or the scale must be folded into the target. The prototype does not implement (b).

## Native order
`term_pairs_by_fit.jsonl` keeps each trace's native pair order (`native_pairs_in_trace_order`) alongside the sorted canonical tuples, so a future extractor can map native column positions without changing numerical meaning (repair cycle 1).

## Existing arrays cannot supply term columns
The saved v6 `z_base` and `I_raw` arrays (`component_oof.parquet`, `eval_components.parquet`) hold only the base logit and the summed pair contribution. Individual pair columns cannot be recovered from the sum, and none is estimated or presented as cached. A real-data extractor would need separately authorized model loading and `eval_terms` inference, with the exposure design below fixed first.
