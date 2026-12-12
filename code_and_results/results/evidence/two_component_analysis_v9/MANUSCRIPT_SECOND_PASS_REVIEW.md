# Second-pass manuscript review

**Disposition: PASS after the corrections recorded below. No unresolved material numerical or scientific-claim defect was found in the populated draft.** This is a computational claims and text review, not human coauthor approval or a prediction of conference acceptance.

Review date: December 6, 2026. Reviewed files include `manuscript.template.tex`, `build.py`, the populated `manuscript.tex`, `SOURCE_MAP.json`, the verified v9 aggregate tables and the contribution decision in `ecg-as-study/docs/results/two_component_analysis_v9/CODEX_ANALYSIS.md`. The manuscript SHA256 at the completed numerical/text check was `9c85cba244c4f7dab3a9ed0b878af912a83473e044471cc289b99c2891210a37`. The corresponding builder SHA256 was `e44d568acd79513c0d9b3a9ca6cff5929421c05870fa3fc9545be32488088a81`.

The reviewer first completed the separate methods/provenance review without reading the new outcome narrative. For this manuscript pass, outcome tables and the root's completed interpretation were then inspected as authorized. The reviewer edited only this review file. No model computation, outcome rerun or draft modification was performed. PDF appearance and page layout were inspected separately by the root agent, not certified by this text review.

## Material findings resolved during review

1. **SMART selector identity was overgeneralized.** The earlier draft said nested and earlier minimum selection produced identical SMART profiles. That is true for geographic SMART, but not development. The corrected text names geographic SMART explicitly.

2. **The absence of an incremental nesting gain was stated too broadly.** SMART development half training has a favorable nested-minus-earlier difference of approximately -0.579%, with a conditional range of [-0.896%, -0.275%]. That same nested procedure remains approximately +0.543% worse than GLOBAL, with range [+0.075%, +1.046%]. The revised abstract and discussion restrict the unresolved incremental-gain statement to the full-training primary comparisons and report the half-training exception with both comparators.

3. **The blanket HGB tuning description did not cover the SMART half control.** Public and SMART full/geographic HGB use the recorded four-recipe selection. SMART development half HGB instead reuses a fixed 15-leaf, L2=1 stability recipe. The methods now distinguish these cases.

4. **The two new primary contrasts needed explicit identification.** The methods now name FREE versus the inherited selected exact scalar profile and FREE versus the exact unattenuated profile. The full-training table includes both effects. The reader can distinguish an improvement over the parent from the smaller increment beyond selected attenuation.

5. **The policy and selector definitions needed precision.** The revised methods identify training OOF specificity of at least 90% as the cutoff target, clarify that evaluation specificity is not constrained, and define paired excess loss relative to the minimum-loss profile. Profile-specific coefficients are written as `c_alpha` and `t_alpha`, with coefficients unconstrained in sign. Half-minus-full scope is identified as metric effects, not an unreported collection of policy-rate interactions.

6. **The builder contained a deterministic punctuation-guard conflict.** Its table formatter inserted a LaTeX semicolon spacing command while the final guard rejected every semicolon. The formatter now uses a comma spacing command. Static inspection confirms that all template tokens have replacements and the builder parses. The populated manuscript has no unresolved template tokens.

7. **The abstract initially presupposed improvement.** “How much post-fit flexibility improved” was replaced with neutral wording about how flexibility affected predictions. The results retain both adverse and uncertain effects.

## Numerical and source checks

The review independently compared all 55 displayed numerical entries in the main full-training result table with the verified source tables at the manuscript's printed precision. This covers 25 mean BCE values and 30 primary-effect point/range values. All match. All 44 source-map provenance entries carry the correct hash for their source table, and the source map's manuscript hash matches the checked generated text. The final map contains 43 selected-row records and one aggregate numerical-controls record, not 44 distinct source files.

The five cohort record, event and group counts agree with the execution inventories. CTG and Diabetes each select alpha=1 in all 15 full contexts. Geographic SMART and Arrhythmia attenuation favor the parent comparison in all three repeats. The stated 915 training-objective comparisons, accepted-head count, coefficient sign counts and raw Arrhythmia coefficient range agree with the earlier independent methods checks.

Diabetes's completed full-training FREE-minus-selected-exact effect is approximately -0.023%, with range [-0.078%, +0.031%]. Its table and prose therefore correctly retain a small favorable point estimate without establishing an additional advantage. Its half-training selected-scalar contrast is approximately +0.051%, with a range including zero. No Diabetes result is used to imply a general benefit of the free head.

The Arrhythmia half-training FREE-minus-selected effect of approximately +15.415% and the paired half-minus-full change of +14.270 percentage points agree with the tables. The latter range is approximately [+6.792, +21.926] percentage points. The SMART development full-to-half change and the numerical-control maxima also agree. The largest overall exact/clipped BCE difference is approximately 1.11e-16, the largest robust-clipped/historical difference is approximately 3.91e-10, and the eta/probability BCE sensitivity reaches approximately 5.81e-12. These scales are appropriately distinguished from the substantive free-head differences.

For the separate contribution report, 102 printed numerical values across its two main result tables were checked against the aggregate tables. All match. Its additional claims about Arrhythmia Brier, AP and AUROC deterioration, the partial-AUROC range crossing zero, paired training-amount effects, and half-training comparisons with additive/HGB controls agree with the saved results. The historical reproduction file contains 435 entries and a maximum absolute error of exactly zero, supporting the stated reproduction result.

## Scientific scope and background

The final manuscript and contribution decision support an empirical comparison of the specified fitted-model procedures. They do not claim invention of post-fit editing or ordinary logistic recalibration, a universally better algorithm, a validated rule for selecting a method on a new task, or superiority to all boosted-tree procedures. The discussion distinguishes scalar editing gains, the extra free coefficient, separately trained alternatives and selector construction. A lower smoothed training objective is not presented as evidence of better evaluation performance.

Prior outcome exposure is stated for all tasks, including the public replications. The new analysis freeze is described as preceding the new prediction/outcome joins, not as making previously examined outcomes untouched. The reported ranges are conditional, pointwise and tied to the saved development process. Full/half behavior is not promoted to a universal sample-size theorem. The favorable development-half nesting exception prevents an overbroad statement that nesting never helps.

Negative interaction coefficients are described as fitted weighting behavior. They are not interpreted as causal feature importance or proof of a specific failure mechanism. Likewise, the numerical controls are used to bound numerical explanations rather than to invent a causal decomposition. Clinical scope remains probability prediction on the stated endpoints, without claims of improved treatment, safe triage, deployment readiness or independent OMI validation from the other tasks.

The manuscript's Greenwell, GAM Changer, shrinkage/selection uncertainty, Lengerich decomposition and SMART feature/endpoint statements are supported by the existing project source assessment and source records. No unsupported new background claim was identified. This was not a new literature search or an independent full-text rereading of every citation. Exact literature priority remains unestablished, as the draft acknowledges.

The previously inspected frozen SMART overlap metadata reports zero exact original-vector matches between the 3,287 geographic records and derivation records. There is therefore no known feature-duplicate leakage finding to add. This does not establish patient independence, and the manuscript correctly keeps the non-Diabetes sample sizes as records rather than verified unique people.

The final author order and affiliations agree with the user's updated information in `docs/paper/AUTHORS.md`: Mishka Hota, Aarav Shah and Adhrit Krishnamoorthy at Neuqua Valley High School, Sagar Raut at both Neuqua Valley High School and Somn Labs, and Sathvik Loke at both Somn Labs and Illinois Mathematics and Science Academy. Sathvik remains corresponding author. Both TeX and editable Markdown have the correct affiliation markers. The draft does not invent institutional sponsorship, funding or author approval. The AI-assistance acknowledgment preserves the distinction between this assisted working draft and planned human rewriting and approval.

## Readability and resolved refinements

The populated manuscript uses professional, concrete language and defines its technical comparison before interpreting it. No semicolons, Unicode em dashes, or LaTeX triple-hyphen em-dash sequences were found. The first four blocks and the completed Diabetes results remain consistent between abstract, tables, results and conclusion.

Two minor refinements were reported to the root agent. Neither changes a scientific result:

- “Rather than newly untouched validation” was replaced in the final rebuild with “We therefore treat these comparisons as exploratory follow-up analyses.” This readability issue is resolved.
- The final source map contains `rows.numerical_controls`, including the `contrasts.csv` SHA256, aggregation and filtering definitions, and both numerical-control maxima. The hash independently matches the table. The builder persistently emits this entry. This traceability refinement is resolved. A final-review lookup initially checked only top-level fields and missed the nested entry, which was then inspected directly. No further artifact correction was required.

No additional model study, fitting campaign or new clinical validation is required to describe the finite comparisons already completed. Such work could support different or stronger future claims, but it is not a repair requested by this review.

## Final artifact update

After the numerical/text checks above, the root agent adopted the exposure wording, reordered the bibliography by first citation, adjusted reference-page balancing and incorporated the user's final dual-affiliation updates. The final checked manuscript SHA256 is `855e4b9a7cd6277016c03c3987fe15c6113fa1c845da36ddf76fa1a9ed298ef8`. The final builder SHA256 is `0082c40d2cd06ce6b61816de4f5bc68aa729ed53ed94261b18927de447986150`. The regenerated source map matches these hashes and retains 43 selected-row records plus one aggregate numerical-controls record. The scientific text and numerical results are unchanged.

The bibliography's 14 entries are now in exact first-citation order. Independent text comparison confirms that their contents are unchanged from the supplied prior bibliography. The compile log reports five pages and contains no overfull warnings. The final TeX has no unresolved placeholders, semicolons or em-dash sequences. This log inspection is distinct from the root's visual PDF review.

The editable Markdown contains the abstract, final supplied author affiliations and all 14 numbered references. Its main results table is now a clean pipe table. The stray `2-6` span from the LaTeX midrule command has been removed. This presentation refinement is resolved.

The review record is closed with no unresolved material finding or pending nonblocking refinement.
