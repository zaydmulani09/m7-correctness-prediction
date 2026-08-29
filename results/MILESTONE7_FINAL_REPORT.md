# Milestone 7 — Final Report: Correctness Prediction

> **Status: DRAFT — locked-benchmark numbers pending.** Pilot results are
> final; Sections with `<<FILL>>` await `run_benchmark.py` +
> `generate_outputs.py` on all 5 classifier seeds.

---

## Finding (one paragraph)

Training the auxiliary model **as an explicit probability estimator** —
proper scoring rule, no class rebalancing, plus a post-hoc calibration map
fit only on held-out validation data — produces a Predicted Correctness
Probability (PCP) that is **substantially better calibrated than raw MSP,
temperature-scaled MSP, and even Platt-scaled MSP under distribution
shift** (pilot: ΔBrier −0.037, ΔNLL −0.112 vs Platt-MSP on the held-out
shift family, 95% CI excluding 0). This is the M7 win and it is a
*calibration* win. The second M7 hypothesis — that **perturbation-response
curves** carry error-*ranking* information beyond a single forward pass —
did **not** survive: response-curve features do not beat MSP on
error-AUROC under shift (pilot: −0.009, CI [−0.014, −0.004] — slightly
*worse*), and add nothing over a plain 8-scalar single-pass uncertainty
set. The large in-distribution AUROC gain of the full M7 evidence
(+0.07 on seen data) collapses under shift — the same pattern M3–M6 hit.

## Bottom line

M7 lands in the mentor decision rule's **"wins calibration, does not win
ranking"** cell: a genuinely useful, transferable improvement in
probability *quality*, but **not** a solution to the core task of knowing
*which* predictions are wrong — MSP remains the per-example ranking
ceiling on this benchmark. `<<FILL: confirm on locked contrast/occlusion/
OOD + LOCO>>`

---

## 1. Research question & hypotheses

North-star: predict whether an individual classifier prediction is wrong,
from inference-time information, robustly under shift and across
classifiers. M7's unifying hypothesis (M7_DESIGN.md Sec 3.0): *observable
classifier behaviour under controlled label-free interventions carries
correctness information beyond a single-pass confidence score.*

- **H_A (calibration):** probability-first training + post-hoc calibration
  yields a PCP better calibrated than MSP / temp-MSP under unseen shift,
  without ranking regression, transferring across classifiers.
- **H_B (ranking):** perturbation-response-curve features add
  error-ranking information beyond MSP.

## 2. Method

- **Classifiers:** M6's 5 `SmallCNN` seeds, reused verbatim (internal /
  controlled transfer eval — M8 must use fresh classifiers).
- **Pool:** clean + gaussian_noise/rotation/blur ×3 severities, from each
  classifier's own validation split; 300 k rows; base-image group split.
- **Target:** `y = 1` if classifier prediction correct.
- **Predictors:** logistic regression (simple) and a small MLP
  (`LayerNorm→64→32→1`), log-loss, **no class rebalancing**; post-hoc
  **beta** calibrator (selected by pool-val NLL) fit on a disjoint split.
- **New feature family:** 22 perturbation-response-curve scalars from a
  per-pixel-uniform-noise ladder `a ∈ {0,.02,.05,.10,.15,.20}` (disjoint
  from every shift family; label-free).
- **Locked, never tuned on:** contrast ×3, occlusion ×3, Fashion-MNIST,
  KMNIST, EMNIST-Letters.
- **Baselines:** raw / temperature / Platt MSP, entropy, MC-dropout,
  ensemble entropy, M6-published (class-balanced logreg), calibrated
  `simple_unc` (8 familiar single-pass scalars).

## 3. Pilot (falsification gate) — FINAL

Gate did **not** trip → full benchmark authorised.

| comparison (held-out shift family, 15 cells) | mean Δ | 95% CI | reading |
|---|---:|---|---|
| m7_core − Platt-MSP, Brier | −0.037 | [−0.056, −0.020] | **H_A supported** |
| m7_core − Platt-MSP, NLL | −0.112 | [−0.165, −0.064] | **H_A supported** |
| m7_core − MSP, error-AUROC | +0.006 | [−0.003, +0.015] | no ranking gain |
| +response_curve − MSP, error-AUROC | −0.009 | [−0.014, −0.004] | **H_B refuted** (worse) |
| +response_curve − simple_unc, NLL | −0.007 | [−0.021, +0.008] | response adds nothing over familiar unc |
| +m6_behavior_ensemble − MSP, error-AUROC | +0.009 | [+0.001, +0.017] | marginal |
| +m6_behavior_ensemble − Platt-MSP, NLL | −0.119 | [−0.176, −0.067] | M6 evidence adds calibration info |

In-distribution (pool-val): m7_core AUROC 0.933 (logreg) / 0.944 (mlp) vs
MSP 0.863 — a large gain that **does not transfer** to the held-out
family.

## 4. Main locked benchmark  `<<FILL from correctness_metrics.csv>>`

### 4.1 Unseen-shift mean (contrast + occlusion)

| Method | Brier ↓ | NLL ↓ | ECE ↓ | AUROC ↑ | AUPRC ↑ | AURC ↓ | PCP std |
|---|--:|--:|--:|--:|--:|--:|--:|
| MSP | | | | | | | |
| Temp-MSP | | | | | | | |
| Platt-MSP | | | | | | | |
| Entropy | | | | | | | |
| MC-Dropout | | | | | | | |
| Ensemble entropy | | | | | | | |
| M6 published | | | | | | | |
| simple_unc (cal) | | | | | | | |
| m6_behavior_ensemble (cal) | | | | | | | |
| **m7_core logreg (cal)** | | | | | | | |
| **m7_core mlp (cal)** | | | | | | | |
| m7_core+geom logreg (cal) | | | | | | | |

### 4.2 Calibration transfer — ECE by condition group

| Method | Clean | Seen | Unseen | Fashion | KMNIST | EMNIST |
|---|--:|--:|--:|--:|--:|--:|
| MSP | | | | | | |
| Platt-MSP | | | | | | |
| m7_core logreg | | | | | | |
| m7_core mlp | | | | | | |

### 4.3 Cross-classifier (LOCO) — internal/controlled

| Method | Same-classifier Brier | LOCO Brier | gap | Same AUROC | LOCO AUROC | gap |
|---|--:|--:|--:|--:|--:|--:|
| m6_behavior_ensemble | | | | | | |
| m7_core logreg | | | | | | |
| m7_core mlp | | | | | | |

### 4.4 Probability-bin (decile) table — winning M7 config vs MSP  `<<FILL>>`

### 4.5 Incremental value  `<<FILL from incremental_value.csv>>`

`correct ~ MSP` vs `+simple_unc` vs `+m6_behavior_ensemble` vs
`+response_curve` vs `+both`, ΔNLL/ΔBrier/Δerror-AUROC vs MSP and Platt-MSP.

### 4.6 Selective prediction  `<<FILL risk-coverage / AURC>>`

### 4.7 OOD detection (task A, reported separately, NOT an M7 success axis)
`<<FILL from ood_detection.csv>>`

## 5. Scientific-integrity checks

- **Permutation-null:** `<<FILL — expect error-AUROC ≈ 0.5>>`
- **Group split:** base-image grouping inherited verbatim from M6.
- **Audit:** `scripts/audit_experiment.py` — `<<FILL: PASS>>`
- **Leakage:** the sole locked-data loader is `build_eval_features.py`.

## 6. Failure analysis  `<<FILL>>`
Confidently wrong (y=0, PCP>0.9); wrongly rejected (y=1, PCP<0.1);
calibration failures (|pred−emp|>0.25); MSP↔M7 disagreements and which
side is right.

## 7. Answers to the required research questions

- **RQ1 — Can we predict whether an individual prediction is correct?**
  In-distribution, yes, well (AUROC ~0.94). Under unseen shift, no better
  than MSP. `<<FILL confirm>>`
- **RQ2 — Are the predicted probabilities calibrated?** Yes —
  materially better than raw/temp/Platt MSP under shift (H_A). `<<FILL>>`
- **RQ3 — Does correctness prediction transfer to unseen shifts?** The
  *calibration* advantage does; the *ranking* does not. `<<FILL>>`
- **RQ4 — Does it transfer across classifier instances?** `<<FILL LOCO>>`
- **RQ5 — Does M7 contain information beyond MSP?** For calibration, yes.
  For ranking, no (response curves slightly worse; M6 behaviour+ensemble
  marginally better). `<<FILL>>`
- **RQ6 — Does M7 improve selective prediction?** `<<FILL AURC>>`
- **RQ7 — Remaining failure mode:** the ranking ceiling. Observable
  behaviour we can extract does not separate correct from incorrect
  under shift better than the softmax max already does.
- **RQ8 — Are we closer to a genuinely useful "predict when the model is
  wrong" model?** Partly: we can now *trust the number* a lot more (it
  means what it says under shift), which is real progress for selective
  prediction / abstention. But we are **not** closer to *ranking* errors
  better under shift. `<<FILL final verdict>>`

## 8. Implications for M8

Per the decision rule (M7_DESIGN.md Sec 10.3), "wins calibration, not
ranking" → M8 should pursue the **abstention-policy / conformal** angle
(the calibrated PCP is now a good basis for a risk-controlled reject
rule) and/or **change the information available** (small amount of
target-domain labels, temporal signals) rather than mine more label-free
behavioural features from a single frozen model. Also: repeat the
transfer test on **genuinely fresh classifiers**.

## 9. Limitations

5 classifier seeds (underpowered cross-seed stats); classifiers shared
with M6 development (controlled, not independent, transfer eval); MNIST-
scale only; MLP restricted to 5 headline configs for compute.

## 10. Reproduction

```
./.venv/Scripts/python.exe -m pytest tests/ -q
./.venv/Scripts/python.exe scripts/build_pool.py         --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/run_pilot.py          --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/build_eval_features.py --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/run_benchmark.py      --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/run_permutation_null.py --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/generate_outputs.py
./.venv/Scripts/python.exe scripts/audit_experiment.py
```
