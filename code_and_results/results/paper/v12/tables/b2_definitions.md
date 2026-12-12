# B. Diagnostic definitions (copied from METHOD_DETAILS.md)

| Term | Definition |
|---|---|
| record_loss | Record loss `ell(y,p) = -y*log(p*) - (1-y)*log1p(-p*)`, `p* = clip(p, 1e-15, 1-1e-15)`; paired difference `d = ell(FREE_MI) - ell(selected exact scalar)` with hard binary outcomes. Positive d is excess free-head loss. |
| context_weight | Context weight `w_c = 1/(R*F*H)`; overall contrast `D = sum_c w_c * sum_i(d_ci)/n_c`. |
| concentration | Concentration: `P_i`, `N_i` are weighted positive and negative loss-difference masses collapsed to each canonical record |
| component_bins | Component descriptions use training OOF location and scale only; evaluation standardized bins `[-inf,-4,-2,-1,0,1,2,4,inf]`, left-inclusive except the final bin. |
| confident_error | Confident errors at tau 0.90 and 0.99: `y=0, p>=tau` or `y=1, p<=1-tau`. |
| descriptive_scope | These are descriptions of existing outputs. They compare different fitted scoring systems and samples and do not identify a causal mechanism. |
| components | Parent score `z` (native EBM logit) and its pair-interaction component `I`. Main component `M = z - I`; the parent intercept is included in `M`. |
| standardization | Standardization: centered by the training mean and divided by the training root-mean-square deviation (denominator n). Standardized-to-raw conversion: slope `beta_j = theta_j / s_j`; intercept `b = theta_0 - sum_j(theta_j * mu_j / s_j)`. |

Each definition is an exact substring of results/evidence/manuscript_strengthening_v10/diagnostics/METHOD_DETAILS.md.
