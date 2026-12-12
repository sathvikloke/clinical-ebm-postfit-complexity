# C6: Selective prediction (abstention) for OMI triage

**Status: NARROWED BY PRECEDENT. Recorded so that its rejection is traceable.** **Type:** this would be an application of established methods.

**One-sentence question.** Can an OMI model defer its most uncertain cases and so improve the accuracy of the cases it does decide?

## Why it was considered
Rule-out and rule-in triage with an "observe" zone is clinically natural.
- P0001 (Results): uses three risk bands.
- P0017 (Results, Predefined thresholds): evaluates a rule-out/observe/rule-in triage with fixed thresholds.

## Evidence that narrows it
- **P0006** (Abstract; Results, Tables 2 and 4): selective classification for prehospital ACS has already been done. It used entropy over a GBDT ensemble from the same prehospital research programme, and its "external" cohort is a later period at the same site.
- **Elaborate uncertainty methods add little over plain confidence:**
  - P0057 (Results, Selective prediction): plain softmax confidence matched MC dropout and ensembles.
  - P0045 (Results, Selective risk): richer posteriors did not beat max-softmax for abstention.
- **Conformal coverage fails to transport** (abstracts only): P0033 macro coverage fell from 94.3% to 45.5%, and P0034 from 0.901 to 0.72–0.76.
- **Reporting pitfalls are documented:** P0060 (§3.5, §6) reports thresholds possibly chosen on the test set and no risk-coverage curve.

## Local evidence
The SMART v1 frozen policies have OOF specificities of 0.86–0.90 and sensitivities of 0.65–0.79 (D2_error_overlap.csv). Abstention would need prespecified coverage targets. None was computed in this audit, because threshold optimization is out of scope.

## Residual opportunity, if any
A prespecified risk-coverage evaluation of the existing models on the SMART external release would count as evaluation methodology, not a method. Its novelty relative to P0006 is weak.

**Feasibility:**
| Item | Status |
|---|---|
| Data | Present |
| Endpoint | Verified |
| Comparators | Simple |
| Novelty | Weak; overlapped by P0006 |

**Recommendation status:** none. This is recorded for Codex as narrowed.
