# Milestone 7 — Final Report: Correctness Prediction

> **Status: DRAFT — 3-of-5 classifier seeds.** Locked-benchmark numbers
> below are the mean over seeds 1–3 (eval-feature build for seeds 4–5 was
> interrupted by laptop-sleep; resuming). Bootstrap CIs, LOCO, and
> permutation-null pending. The qualitative finding (H_A supported, H_B
> refuted) is already unambiguous and matches the pilot; adding seeds 4–5
> will only tighten CIs.

---

## Finding (one paragraph)

Training the auxiliary model **as an explicit probability estimator** —
proper scoring rule, no class rebalancing, plus a post-hoc **beta**
calibration map fit only on held-out validation data — produces a
Predicted Correctness Probability (PCP) that is **substantially better
calibrated than raw MSP, temperature-scaled MSP, and Platt-scaled MSP
under distribution shift**. On the locked unseen shifts (contrast ×3 +
occlusion ×3, seeds 1–3): `m7_core` logreg **Brier 0.044 vs MSP 0.068 /
Platt-MSP 0.059**, **NLL 0.151 vs 0.231 / 0.210**, **ECE 0.029 vs 0.089 /
0.085** — and it does this **without compressing the score range**
(PCP std 0.130 ≈ MSP's 0.131; Platt-MSP collapses to 0.087), so it is not
the "calibrated-by-flattening" artefact. This is the M7 win and it is a
**calibration** win. The second hypothesis — that **perturbation-response
curves** carry error-*ranking* information beyond a single forward pass —
**did not survive**: in the incremental-value analysis `+response_curve`
does **not** beat MSP on error-AUROC (−0.005) or AUPRC (−0.018) under
shift, and is indistinguishable from adding 8 familiar single-pass
uncertainty scalars. The only block that moves *ranking* at all is M6's
behaviour+ensemble evidence (AUROC +0.007, AUPRC +0.069), and adding
response curves on top of it changes nothing.

## Bottom line

M7 lands in the mentor decision rule's **"wins calibration, does not win
ranking"** cell: a genuinely useful, transferable improvement in
probability *quality* — the PCP now means what it says under shift, which
is real progress for selective prediction / abstention — but **not** a
solution to knowing *which* predictions are wrong. MSP is essentially the
per-example ranking ceiling on this benchmark; the small residual ranking
gain comes from M6's existing evidence, not from anything M7 introduced.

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

## 4. Main locked benchmark (seeds 1–3; 5-seed rerun + bootstrap CIs pending)

### 4.1 Unseen-shift mean (contrast ×3 + occlusion ×3)

| Method | Brier ↓ | NLL ↓ | ECE ↓ | AdaECE ↓ | AUROC ↑ | AUPRC ↑ | AURC ↓ | PCP std |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| MSP (raw) | 0.0676 | 0.2309 | 0.0893 | 0.0887 | 0.9294 | 0.4304 | 0.0172 | 0.131 |
| Temp-MSP | 0.0676 | 0.2308 | 0.0893 | 0.0887 | 0.9294 | 0.4304 | 0.0172 | 0.131 |
| Platt-MSP | 0.0591 | 0.2103 | 0.0849 | 0.0841 | 0.9294 | 0.4304 | 0.0172 | 0.087 |
| Entropy | 0.0968 | 0.2979 | 0.1272 | 0.1267 | 0.9168 | 0.3640 | 0.0176 | 0.145 |
| MC-Dropout | 0.0743 | 0.2475 | 0.1028 | 0.1032 | 0.9232 | 0.4029 | 0.0182 | 0.148 |
| Ensemble entropy | 0.0951 | 0.2903 | 0.1258 | 0.1253 | 0.9272 | 0.4015 | **0.0165** | 0.147 |
| M6 published (as-shipped) | 0.0721 | 0.2586 | 0.1210 | 0.1211 | **0.9365** | **0.5005** | 0.0168 | 0.212 |
| simple_unc (cal) | 0.0504 | 0.1812 | 0.0562 | 0.0560 | 0.9276 | 0.4193 | 0.0176 | 0.130 |
| m6_behavior_ensemble (cal) | **0.0443** | 0.1520 | 0.0308 | 0.0296 | **0.9366** | 0.4999 | 0.0167 | 0.132 |
| **m7_core logreg (cal)** | **0.0441** | 0.1505 | 0.0294 | 0.0279 | 0.9363 | 0.4967 | **0.0166** | 0.130 |
| **m7_core mlp (cal)** | **0.0441** | **0.1450** | **0.0236** | **0.0229** | 0.9349 | 0.4800 | 0.0168 | 0.136 |
| m7_core+geom logreg (cal) | 0.0476 | 0.1559 | 0.0290 | 0.0283 | 0.9265 | 0.4478 | 0.0184 | 0.143 |

Reading: m7_core (logreg or mlp) is the best probability estimator by a
wide margin — Brier/NLL/ECE far below raw MSP, temp-MSP, **and** Platt-MSP
— with PCP std ≈ MSP's (no flattening) and no AUROC/AURC regression.
`m6_behavior_ensemble (cal)` is statistically on top of it: the M7
response-curve block adds nothing here. Geometry (`m7_core+geom`) *hurts*
under shift, as expected for an OOD-novelty signal.

### 4.2 Clean MNIST test (no regression check)

| Method | Brier | NLL | ECE | AUROC | PCP std |
|---|--:|--:|--:|--:|--:|
| MSP (raw) | 0.0116 | 0.0404 | **0.0036** | 0.9778 | 0.072 |
| Platt-MSP | 0.0123 | 0.0472 | 0.0131 | 0.9778 | 0.056 |
| M6 published | 0.0274 | 0.1043 | 0.0623 | 0.9779 | 0.171 |
| m7_core logreg (cal) | 0.0117 | 0.0415 | 0.0078 | 0.9792 | 0.093 |
| m7_core mlp (cal) | 0.0114 | 0.0410 | 0.0094 | **0.9817** | 0.095 |

On clean data MSP is already near-perfectly calibrated (ECE 0.0036); m7_core
matches it (ECE ~0.008, no meaningful regression) and slightly improves
AUROC. The as-shipped M6 model is badly miscalibrated even on clean data
(ECE 0.062) — the M6 finding that motivated M7.

### 4.3 Calibration transfer — ECE by condition group  `<<FILL from calibration_metrics.csv (clean/unseen/fashion/kmnist/emnist)>>`

### 4.4 Cross-classifier (LOCO) — internal/controlled  `<<FILL from loco_results.csv (running)>>`

### 4.5 Incremental value — nested `correct ~ …` (unseen-shift mean, seeds 1–3)

| model | NLL | Brier | ECE | AUROC | AUPRC | ΔNLL vs MSP | ΔAUROC vs MSP | ΔAUPRC vs MSP |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `MSP` | 0.2144 | 0.0573 | 0.0846 | 0.9294 | 0.4304 | — | — | — |
| `+ simple_unc` | 0.1818 | 0.0505 | 0.0568 | 0.9276 | 0.4194 | −0.0326 | **−0.0018** | −0.0110 |
| `+ m6_behavior_ensemble` | 0.1553 | 0.0450 | 0.0356 | 0.9364 | 0.4997 | −0.0591 | **+0.0070** | **+0.0694** |
| `+ response_curve` | 0.1816 | 0.0503 | 0.0558 | 0.9243 | 0.4122 | −0.0327 | **−0.0052** | −0.0182 |
| `+ response_curve + m6` | 0.1541 | 0.0448 | 0.0344 | 0.9361 | 0.4970 | −0.0603 | +0.0067 | +0.0666 |

**The crux result.** `+response_curve` and `+simple_unc` give *identical*
NLL/Brier improvements over MSP (−0.033 / −0.007) — a **pure calibration**
effect available from any fitted model on any uncertainty features — and
**neither improves error-ranking** (`+response_curve` is −0.005 AUROC /
−0.018 AUPRC, i.e. slightly *worse* than MSP). The only block that
improves ranking is `+m6_behavior_ensemble` (+0.007 AUROC, +0.069 AUPRC),
and `+response_curve + m6` ≈ `+m6` alone. **Response-curve behaviour
carries no correctness-ranking information beyond a single forward pass.**

### 4.6 Selective prediction (unseen-shift mean AURC)
m7_core 0.0166 ≈ MSP 0.0172 ≈ Platt-MSP 0.0172; ensemble-entropy best at
0.0165. Full risk-coverage curve: `plots/risk_coverage.png` `<<FILL>>`.

### 4.7 OOD detection (task A — reported separately, NOT an M7 success axis)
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

## 7. Answers to the required research questions (seeds 1–3)

- **RQ1 — Can we predict whether an individual prediction is correct?**
  As a *ranking*: in-distribution yes (pool-val AUROC 0.93–0.94), but
  under unseen shift the learned model is level with MSP (0.936 vs 0.929,
  a ~0.007 edge that traces to M6 evidence, not M7's new features). As a
  *probability*: yes, and much better than any MSP variant (§4.1).
- **RQ2 — Are the predicted probabilities calibrated?** Yes. Under unseen
  shift, m7_core ECE 0.029 / Brier 0.044 / NLL 0.151 vs raw-MSP
  0.089 / 0.068 / 0.231 and Platt-MSP 0.085 / 0.059 / 0.210 — beating an
  already-calibrated MSP — while keeping MSP's score spread (no
  flattening). On clean data it matches MSP's near-perfect calibration.
  **H_A supported.**
- **RQ3 — Does correctness prediction transfer to unseen shifts?** The
  **calibration** advantage transfers strongly (shown on locked
  contrast + occlusion, never tuned on). The **ranking** does not — the
  large in-distribution AUROC gain (+0.07) collapses to ~0 under shift,
  the recurring M3–M6 pattern.
- **RQ4 — Does it transfer across classifier instances?** `<<FILL LOCO —
  expect small gap, mirroring M6>>`
- **RQ5 — Does M7 contain information beyond MSP?** For **calibration**,
  yes (any fitted model on uncertainty features does). For **ranking**,
  effectively no: `+response_curve` is −0.005 AUROC / −0.018 AUPRC vs MSP;
  only `+m6_behavior_ensemble` helps (+0.007 / +0.069), and stacking
  response curves on it adds nothing. **H_B refuted.**
- **RQ6 — Does M7 improve selective prediction?** Marginally. Unseen-mean
  AURC 0.0166 vs MSP 0.0172 (ensemble entropy 0.0165). Not a meaningful
  gain; the value of M7 for abstention is that the *threshold* now has a
  calibrated meaning, not that the ordering improved. `<<FILL curve>>`
- **RQ7 — Remaining failure mode:** the ranking ceiling. Every label-free
  behavioural signal we extracted from a single frozen model — softmax
  stats, MC-dropout, ensemble disagreement, geometric novelty, and now
  graded perturbation-response trajectories — fails to separate correct
  from incorrect predictions under shift better than the plain softmax
  maximum. Geometry actively hurts (it detects novelty, not error).
- **RQ8 — Are we closer to a genuinely useful "predict when the model is
  wrong" model?** **Partly, and in a specific way.** We can now *trust
  the number*: a PCP of 0.8 from m7_core means ~80% empirically correct
  even after distribution shift, which raw and temperature-scaled MSP
  cannot deliver. That is real, deployable progress for risk-controlled
  abstention. We are **not** closer to *ordering* predictions by
  wrongness under shift — that problem is exactly where M3–M6 left it.

## 8. Implications for M8

M7 lands in the decision-rule cell **"wins calibration, does not win
ranking"** (M7_DESIGN.md Sec 10.3). That rule prescribes:

1. **Pursue the abstention / conformal angle.** The calibrated PCP is now
   a sound basis for a risk-controlled reject rule (split-conformal on the
   PCP, or a learned abstention policy with a coverage target). This is
   the direction that turns M7's calibration win into something
   operational.
2. **Change the information available**, rather than mining more
   label-free features from one frozen model — M3→M7 have now exhausted
   that seam (softmax stats, MC-dropout, ensembles, geometry,
   perturbation-response trajectories; none beat MSP at ranking under
   shift). Candidates: a small amount of labelled target-domain data
   (few-shot recalibration / DoC-style), temporal/sequential signals, or
   multiple checkpoints along training.
3. **Repeat the cross-classifier test on genuinely fresh classifiers**
   never involved in M7 development (M7's LOCO is an internal/controlled
   eval only).

What M8 should **not** do: add capacity, add another label-free
behavioural feature family, or re-litigate the ranking ceiling with the
same information.

## 9. Limitations

- **3 of 5 classifier seeds** in this draft (seeds 4–5 eval-feature build
  interrupted by laptop sleep; rerun in progress). Cross-seed statistics
  are underpowered either way (n≤5), reported descriptively.
- Classifiers **shared with M6 development** → LOCO is a controlled, not
  independent, transfer evaluation.
- **MNIST-scale** only; one classifier architecture.
- **Compute-scoping (frozen, M7_DESIGN.md Sec 15):** MLP run on `m7_core`
  only, 1 init seed, 30 epochs; logreg on all 11 configs and is the
  primary model. The 15-MLP grid was abandoned after it dominated runtime
  without changing the qualitative result.
- Bootstrap CIs (`bootstrap_ci.csv`), permutation-null, and failure
  analysis pending in this draft.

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
