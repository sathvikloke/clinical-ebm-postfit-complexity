# A4. Selected attenuation alpha: context counts by task, training and selector

| Task | Training | Selector | a=0 | a=.25 | a=.5 | a=.75 | a=1 | Denominator |
|---|---|---|---|---|---|---|---|---|
| SMART geographic | full | NEST_CAL_MIN (primary) | 0 | 0 | 1 | 2 | 0 | 3 |
| SMART geographic | full | LEGACY_CAL_ABS1SE | 0 | 0 | 0 | 0 | 3 | 3 |
| SMART geographic | full | LEGACY_CAL_MIN | 0 | 0 | 1 | 2 | 0 | 3 |
| SMART geographic | full | LEGACY_CAL_PAIRED | 0 | 0 | 0 | 3 | 0 | 3 |
| SMART geographic | full | NEST_CAL_PAIRED | 0 | 0 | 0 | 2 | 1 | 3 |
| SMART geographic | full | RAW_BCE_MIN | 0 | 0 | 0 | 2 | 1 | 3 |
| SMART development | full | NEST_CAL_MIN (primary) | 0 | 1 | 5 | 7 | 2 | 15 |
| SMART development | full | LEGACY_CAL_ABS1SE | 0 | 0 | 0 | 0 | 15 | 15 |
| SMART development | full | LEGACY_CAL_MIN | 0 | 1 | 5 | 4 | 5 | 15 |
| SMART development | full | LEGACY_CAL_PAIRED | 0 | 0 | 1 | 2 | 12 | 15 |
| SMART development | full | NEST_CAL_PAIRED | 0 | 0 | 2 | 3 | 10 | 15 |
| SMART development | full | RAW_BCE_MIN | 0 | 0 | 0 | 7 | 8 | 15 |
| SMART development | half | NEST_CAL_MIN (primary) | 0 | 2 | 7 | 9 | 12 | 30 |
| SMART development | half | LEGACY_CAL_ABS1SE | 0 | 0 | 1 | 0 | 29 | 30 |
| SMART development | half | LEGACY_CAL_MIN | 2 | 1 | 3 | 11 | 13 | 30 |
| SMART development | half | LEGACY_CAL_PAIRED | 0 | 0 | 3 | 5 | 22 | 30 |
| SMART development | half | NEST_CAL_PAIRED | 0 | 0 | 0 | 6 | 24 | 30 |
| SMART development | half | RAW_BCE_MIN | 0 | 0 | 2 | 8 | 20 | 30 |
| CTG | full | NEST_CAL_PAIRED (primary) | 0 | 0 | 0 | 0 | 15 | 15 |
| CTG | full | LEGACY_CAL_ABS1SE | 0 | 0 | 0 | 0 | 15 | 15 |
| CTG | full | LEGACY_CAL_MIN | 0 | 0 | 1 | 1 | 13 | 15 |
| CTG | full | LEGACY_CAL_PAIRED | 0 | 0 | 0 | 0 | 15 | 15 |
| CTG | full | NEST_CAL_MIN | 0 | 0 | 0 | 2 | 13 | 15 |
| CTG | full | RAW_BCE_MIN | 0 | 0 | 0 | 2 | 13 | 15 |
| CTG | half | NEST_CAL_PAIRED (primary) | 0 | 0 | 0 | 5 | 25 | 30 |
| CTG | half | LEGACY_CAL_ABS1SE | 0 | 0 | 0 | 0 | 30 | 30 |
| CTG | half | LEGACY_CAL_MIN | 0 | 0 | 4 | 7 | 19 | 30 |
| CTG | half | LEGACY_CAL_PAIRED | 0 | 0 | 0 | 3 | 27 | 30 |
| CTG | half | NEST_CAL_MIN | 0 | 0 | 0 | 12 | 18 | 30 |
| CTG | half | RAW_BCE_MIN | 0 | 0 | 1 | 10 | 19 | 30 |
| Arrhythmia | full | NEST_CAL_PAIRED (primary) | 9 | 1 | 2 | 0 | 3 | 15 |
| Arrhythmia | full | LEGACY_CAL_ABS1SE | 0 | 3 | 1 | 3 | 8 | 15 |
| Arrhythmia | full | LEGACY_CAL_MIN | 9 | 5 | 0 | 1 | 0 | 15 |
| Arrhythmia | full | LEGACY_CAL_PAIRED | 5 | 5 | 1 | 1 | 3 | 15 |
| Arrhythmia | full | NEST_CAL_MIN | 12 | 3 | 0 | 0 | 0 | 15 |
| Arrhythmia | full | RAW_BCE_MIN | 11 | 3 | 0 | 1 | 0 | 15 |
| Arrhythmia | half | NEST_CAL_PAIRED (primary) | 12 | 0 | 4 | 2 | 12 | 30 |
| Arrhythmia | half | LEGACY_CAL_ABS1SE | 2 | 4 | 3 | 3 | 18 | 30 |
| Arrhythmia | half | LEGACY_CAL_MIN | 18 | 5 | 1 | 1 | 5 | 30 |
| Arrhythmia | half | LEGACY_CAL_PAIRED | 15 | 2 | 0 | 2 | 11 | 30 |
| Arrhythmia | half | NEST_CAL_MIN | 18 | 5 | 3 | 1 | 3 | 30 |
| Arrhythmia | half | RAW_BCE_MIN | 25 | 3 | 0 | 0 | 2 | 30 |
| Diabetes | full | NEST_CAL_PAIRED (primary) | 0 | 0 | 0 | 0 | 15 | 15 |
| Diabetes | full | LEGACY_CAL_ABS1SE | 0 | 0 | 0 | 0 | 15 | 15 |
| Diabetes | full | LEGACY_CAL_MIN | 0 | 0 | 0 | 0 | 15 | 15 |
| Diabetes | full | LEGACY_CAL_PAIRED | 0 | 0 | 0 | 0 | 15 | 15 |
| Diabetes | full | NEST_CAL_MIN | 0 | 0 | 0 | 1 | 14 | 15 |
| Diabetes | full | RAW_BCE_MIN | 0 | 0 | 0 | 2 | 13 | 15 |
| Diabetes | half | NEST_CAL_PAIRED (primary) | 0 | 0 | 1 | 1 | 28 | 30 |
| Diabetes | half | LEGACY_CAL_ABS1SE | 0 | 0 | 0 | 0 | 30 | 30 |
| Diabetes | half | LEGACY_CAL_MIN | 0 | 2 | 3 | 3 | 22 | 30 |
| Diabetes | half | LEGACY_CAL_PAIRED | 0 | 0 | 0 | 1 | 29 | 30 |
| Diabetes | half | NEST_CAL_MIN | 0 | 0 | 3 | 7 | 20 | 30 |
| Diabetes | half | RAW_BCE_MIN | 0 | 0 | 2 | 14 | 14 | 30 |

Counts are fitted model contexts, not people. Explicit zeros are retained. SMART (geographic and development) uses the minimum rule (NEST_CAL_MIN); public tasks use the paired-allowance rule (NEST_CAL_PAIRED); other selectors are historical/secondary. Geographic SMART has 3 full contexts and no half setting; other tasks have 15 full and 30 half contexts.

Sources: SMART development from the v7 nested analysis selected-alpha table; SMART geographic and public tasks from the v8 public selection selector-frequency table, as authenticated in diagnostics/existing/selected_alpha_frequency.csv. The paired allowance is a deterministic selection heuristic, not an inferential standard error.
