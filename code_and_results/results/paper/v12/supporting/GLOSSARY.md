# Evidence-level glossary

These operational definitions say what each kind of evidence establishes and what it does not. They let a reader judge claim limits without decoding project-internal status names.

**In this V12 release, only aggregate replay is executed.** The other levels below are either historical (performed earlier and recorded in the evidence files) or not performed.

| Term | Operational definition | What it does not establish |
|---|---|---|
| **Executed source** | The exact code and configuration bytes that ran during a historical execution, identified by path and SHA-256 and bound by that execution's freeze or seal. In this release, the as-executed snapshot is preserved in branch history (commit `13da308` for v9/v10/v11 families). | That the code is correct, or that it will run unchanged on another machine. |
| **Hash authentication** | Recomputing a file's SHA-256 and comparing it with a value recorded earlier in a manifest, freeze or seal. | That the file's contents are scientifically right, or that the recorded value was itself written before a particular event unless the record's own timing shows it. A manifest authenticates bytes, not interpretation or redistribution permission. |
| **Independent arithmetic check** | A separate calculation, by separately written code or a separate reviewer context, that reproduces stated quantities from the same frozen inputs (for example the v9, v10 and v11 independent numerical reviews). | Full independence: these checks share inputs and often share readers or numerical libraries, as each review discloses. It is not a new experiment. |
| **Aggregate replay** | Rebuilding presentation tables and figures from the released aggregate CSV/JSON files only, with no model files, predictions, labels or patient-level data. This is the only reproduction level executed by V12. | That the aggregates are correct beyond their stated hashes and source maps, or that the underlying analyses or training would reproduce. |
| **Saved-model conditional interval** | A pointwise 2.5th to 97.5th percentile range over 10,000 evaluation-group reweightings, with the saved models, splits and selections held fixed (seed 20261205; at least 9,900 defined draws). Called a "range" in the evidence files. | Retraining variation, uncertainty from the full adaptive research history, population confidence, equivalence, or simultaneous coverage across the matrix. |
| **Full experimental reproduction** | Re-acquiring the public source data, rebuilding cohorts and splits, retraining every parent, head and control, regenerating predictions, and repeating the outcome analyses. | Not performed in V12. The historical pipelines exist as source, but no one-command fresh-data pipeline has been established; see [DATA_ACQUISITION.md](DATA_ACQUISITION.md). |
| **Prospective confirmation** | Evaluation of a fully pre-specified procedure on data whose outcomes were not available during development, ideally a new cohort. | Not performed. All evaluated outcomes were previously examined ([QUALIFICATIONS.md](QUALIFICATIONS.md) Q1). A frozen analysis on exposed tasks is not prospective confirmation. |
| **Human approval** | Explicit confirmation by the named human authors that they have verified the claims and approve the text and release. | Not yet supplied. AI review passes, automated checks and compilation success are not human approval. |

## Related terms used in the evidence files

- **Freeze (F0, F1, F2).** A hashed record written before a specified step: typically F0 before real optimization, F1 before evaluation reads or exports, F2 at closure. A freeze is execution control, not blinding.
- **Seal / generation.** A hashed index of a completed package. A later generation does not alter an earlier one.
- **Alias.** A required cell whose prediction is byte-identical to another arm's prediction (for example ridge contexts that selected lambda zero and reuse FREE_MI). An alias is not a new fit or a new sample.
- **Logical cell.** One method in one context. Logical cells include aliases and repeated evaluations; they are not independent fits, hypotheses or patients.

Sources: [v10 analysis specification](../../../evidence/regularized_head_analysis_v10/ANALYSIS_SPECIFICATION.md), [v11 analysis specification](../../../evidence/termwise_analysis_v11/ANALYSIS_SPECIFICATION.md), [v9 methods review](../../../evidence/two_component_analysis_v9/INDEPENDENT_METHODS_REVIEW.md), [v10 diagnostics reproduction guide](../../../evidence/manuscript_strengthening_v10/diagnostics/REPRODUCING.md).
