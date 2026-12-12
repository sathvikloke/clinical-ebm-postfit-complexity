# B2. Confidently wrong predictions in the two named Arrhythmia half contexts (aggregate counts)

| Context | Arm | tau | Evaluation records | Class-0 errors (p>=tau) | Class-1 errors (p<=1-tau) | Total |
|---|---|---|---|---|---|---|
| arrhythmia/half/r2027/f0/h1 | EXACT_NEST_CAL_PAIRED | 0.9 | 86 | 0 | 2 | 2 |
| arrhythmia/half/r2027/f0/h1 | EXACT_NEST_CAL_PAIRED | 0.99 | 86 | 0 | 0 | 0 |
| arrhythmia/half/r2027/f0/h1 | FREE_MI | 0.9 | 86 | 0 | 0 | 0 |
| arrhythmia/half/r2027/f0/h1 | FREE_MI | 0.99 | 86 | 0 | 0 | 0 |
| arrhythmia/half/r2028/f3/h1 | EXACT_NEST_CAL_PAIRED | 0.9 | 86 | 0 | 3 | 3 |
| arrhythmia/half/r2028/f3/h1 | EXACT_NEST_CAL_PAIRED | 0.99 | 86 | 0 | 0 | 0 |
| arrhythmia/half/r2028/f3/h1 | FREE_MI | 0.9 | 86 | 6 | 14 | 20 |
| arrhythmia/half/r2028/f3/h1 | FREE_MI | 0.99 | 86 | 5 | 11 | 16 |

Confident error: y=0 with p>=tau or y=1 with p<=1-tau, at frozen diagnostic levels tau .90 and .99; these are not the clinical operating cutoff. Counts are aggregates per fitted context; no individual probabilities or labels are released. All 183 contexts x 2 arms x 2 levels: b2_confident_errors.csv. These are mathematical loss summaries, not patient-harm claims.
