# Selection and calibration data-dependency graph (v6 as executed vs a term head)

Notation for one outer context:
- **E:** the untouched outer evaluation fold.
- **T:** the parent training rows (full outer training, or one half).
- **C0, C1, C2:** the original calibration folds partitioning T.

## v6 as executed (for reference; not alleged to leak into E)

```
parent EBM  <- fit on T (labels of T)
clone_c     <- fit on T \ Cc ; scores Cc            (c = 0,1,2)  => OOF z_base, I_raw for all of T
profile(alpha) raw OOF = f(clone outputs)
meta sigmoid_j(alpha) <- fit on OOF rows in T \ Cj ; BCE on Cj      (training control)
   NOTE: OOF features on T \ Cj were produced by clones whose fitting rows include Cj (clone_c for c != j
   trains on Cj), so Cj's labels influenced the features used to fit sigmoid_j -> not fully nested.
alpha selection <- mean meta BCE                   (training control, not nested validation)
final sigmoid(alpha) <- fit on all OOF rows of T
cutoff <- calibrated OOF of T
E scored once by parent + frozen profile/sigmoid/cutoff     (E never used upstream)
```

E is excluded from every arrow. The meta-fold losses are training controls, as already disclosed in the v5/v6 methods packets.

## Why a term head cannot reuse that layout
A head h fitted on clone OOF term columns of T, then calibrated by a sigmoid fitted on the same OOF rows, uses each row twice: once to fit h and once to fit the calibrator on h's in-sample outputs. Reusing the meta folds does not repair this, because the upstream clone features already used the nominal holdout's labels. The head and calibrator need whole-system out-of-fold logits.

## Row exposure for the proposed design (see `prospective_comparator_contract.md`)

| Operation | Rows whose labels may be used | Rows it may score | Must exclude |
|---|---|---|---|
| Base parent B_T | T | E (final), T-internal nothing | E |
| Internal base B_{T\Ik} (head features for final head) | T \ I_k (I_k = internal fold k of T) | I_k | E, I_k |
| Column transform (mean/RMS) for H_T | T (head-training OOF features) | applied unchanged to E-row features of B_T | E |
| Final head H_T | T (via OOF features from internal bases) | — | E |
| Lambda selection for H_T (only under L-b) | requires a further nested layer: any CV over H_T's OOF table reuses features whose internal bases saw the nominal holdout's labels | — | E and that nested holdout |
| Calibration-system base B_{T\Cc} | T \ Cc | Cc | E, Cc |
| Calibration-system internal base B_{(T\Cc)\Ik'} | (T \ Cc) \ I'_k | I'_k | E, Cc, I'_k |
| Column transform for H_{T\Cc} | T \ Cc | applied unchanged to Cc-row features of B_{T\Cc} | E, Cc |
| Calibration-system head H_{T\Cc} | T \ Cc (OOF from its internal bases) | — | E, Cc |
| Whole-system OOF logit for row in Cc | — | Cc via B_{T\Cc} + H_{T\Cc} | — |
| Final sigmoid | all of T (whole-system OOF logits) | — | E |
| Cutoff | T (calibrated whole-system OOF) | — | E |
| Evaluation | — | E via B_T + H_T + frozen sigmoid + cutoff | — |

Reuse in the proposed contract: the final head's internal bases B_{T\Ik} are the existing calibration clones (I_k = C_k), and each calibration layer's base B_{T\Cc} is the same clone c. These are the same fitted objects listed under two roles, not extra fits. The calibration layers' internal bases B_{(T\Cc)\I'_k} are new.

Dictionary choices of type D2 must also be computed inside the layer that uses them: from that layer's internal bases and that layer's own base (B_{T\Cc} for a calibration layer, B_T for the final layer), never from B_T or any fit outside the layer when building a calibration layer's head.
