# SMART v5 development decision — November 29, 2026

The next authorized Claude assignment is a finite exploratory study of attenuation of fitted EBM interaction contributions. Codex has completed v4 analysis; this is a new development question, not a restart of v4 or a claim that earlier results were positive.

The completed external primary comparison favored NAT_F_ADAPT over HGB4_F by 0.001614477 in calibrated standardized pAUC, with a 95% interval of [-0.010781286, 0.014154671]. Superiority remains inconclusive. The additive and boosted-tree controls were competitive, and native pair selection varied substantially across complementary training halves. These findings motivate testing whether some fitted pair contribution adds unstable probability variation. They do not establish that interactions are the cause of all model limitations, or that attenuation will help.

The computational question is whether reducing a supported purified pair component improves exploratory development BCE beyond a matched global sigmoid calibration while preserving ranking performance. RAW attenuation, zero-component endpoints, the unchanged-interaction GLOBAL arm, separately fitted ADD_F, expanded HGB24_F and historical HGB4_F distinguish selective attenuation, ordinary calibration, component removal and competitive alternatives. The proposed operation builds on established purification and post-fit reweighting work; generic algorithmic novelty is not claimed.

The clinical motivation is reliable OMI risk estimation from available ECG-derived predictors. Probability errors can affect risk communication and threshold-based referral behavior even when overall ranking looks similar. This study measures probability accuracy, ranking, frozen-policy counts and prediction stability. It cannot show improved patient outcomes, home-device suitability or clinical deployment readiness. Feature semantics and units remain incompletely documented, so physiological interpretation remains restricted.

Use the existing public SMART derivation data only: 4,026 released records and 210 OMI outcomes. Preserve the exact original feature sets and partitions, with predictor-vector grouping accurately distinguished from verified patient or site IDs. Development labels have already been inspected repeatedly. V4 external outcomes were opened by Codex at 2026-11-30T00:09:53.887584+00:00, after its recorded analysis freeze. Therefore v5 is exploratory; no new SMART external reads, scoring, threshold adaptation or analysis are assigned.

Reuse fifteen full adaptive and thirty fixed half EBM parents, reconstruct their three original calibration clones each, and evaluate the fixed two-basis alpha grid. Expected scientific fitting is 135 new EBM clone identities and 1,620 sigmoid identities, with 405 profile evaluations and 330 logical comparison cells. There are no new parent fits, recovery fits, baseline fits, model search, data downloads or paid-compute operations. Technical retries retain their original identities and failures and are capped by the specification. A 24-active-hour bound limits this assignment; it is not a runtime forecast.

Before real fitting, Claude must freeze its implementation, runtime, inputs, matrix and scientific configuration. Each parent's chosen alpha, calibrated profiles and cutoffs must be immutable before its original outer rows are scored. All alpha profiles and all required comparisons must be returned, irrespective of direction. The engineering triage rule does not establish statistical or clinical success and cannot authorize external evaluation. Codex owns final uncertainty analysis, interpretation and the contribution decision after the complete return.

IEEE EMBC 2027 is the current working conference target following the user's latest direction. Evidence determines eventual venue and claim scope; manuscript work remains deferred. A rigorous methods contribution is acceptable. A journal extension remains conditional on substantive evidence, not an impact-factor target.

Execution contract: `docs/superpowers/plans/2026-11-29-claude-smart-attenuation-v5.md`.
Machine-readable parameters: `configs/smart_interaction_attenuation_v5.json`.
Launch: `docs/CLAUDE_SMART_ATTENUATION_V5_START.md`.
Delivery and coverage receipt: `status/SMART_ATTENUATION_V5_HANDOFF_2026-11-29.json`.

At preparation, the v5 scientific implementation and results do not exist. Codex has prepared and checked the contract only. Claude owns all new implementation, experiments and prescribed mechanical calculations. Delivery, acknowledgment, implementation and completed results must be recorded as separate states.
