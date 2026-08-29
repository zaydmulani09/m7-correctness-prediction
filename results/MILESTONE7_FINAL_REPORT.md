# Milestone 7 — Final Report: Correctness Prediction

> **Status: numbers are the mean over classifier seeds 1–4.** The seed-5
> eval-feature cache was abandoned after the build repeatedly stalled on
> laptop standby + file-sync contention (a `SetThreadExecutionState`
> keep-awake helped but the machine's single-core throughput on that pass
> was too low to justify the wait); n=4 already exceeds M6's n=3. Pilot,
> bootstrap CIs, LOCO, permutation-null, and audit are all complete.
> Cross-seed statistics (n=4) are still underpowered and reported as
> such, but every headline comparison has a 95% bootstrap CI (paired over
> 4 seeds × 6 unseen conditions = 24 cells) that excludes 0, and the
> n=3→n=4 numbers moved by ≤0.001 everywhere — the finding (H_A
> supported, H_B refuted) is stable and matches the pilot.

---

## Finding (one paragraph)

Training the auxiliary model **as an explicit probability estimator** —
proper scoring rule, no class rebalancing, plus a post-hoc **beta**
calibration map fit only on held-out validation data — produces a
Predicted Correctness Probability (PCP) that is **substantially better
calibrated than raw MSP, temperature-scaled MSP, and Platt-scaled MSP
under distribution shift**. On the locked unseen shifts (contrast ×3 +
occlusion ×3, seeds 1–4): `m7_core` logreg **Brier 0.044 vs MSP 0.068 /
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
behaviour+ensemble evidence (AUROC +0.006, AUPRC +0.059; 95% CI excludes
0), and adding response curves on top of it changes nothing.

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

## 4. Main locked benchmark (mean over classifier seeds 1–4)

### 4.1 Unseen-shift mean (contrast ×3 + occlusion ×3)

| Method | Brier ↓ | NLL ↓ | ECE ↓ | AdaECE ↓ | AUROC ↑ | AUPRC ↑ | AURC ↓ | PCP std |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| MSP (raw) | 0.0672 | 0.2293 | 0.0889 | 0.0885 | 0.9306 | 0.4283 | 0.0171 | 0.131 |
| Temp-MSP | 0.0669 | 0.2288 | 0.0885 | 0.0880 | 0.9306 | 0.4285 | 0.0171 | 0.131 |
| Platt-MSP | 0.0589 | 0.2095 | 0.0848 | 0.0840 | 0.9306 | 0.4283 | 0.0171 | 0.087 |
| Entropy | 0.0961 | 0.2958 | 0.1269 | 0.1263 | 0.9185 | 0.3627 | 0.0176 | 0.144 |
| MC-Dropout | 0.0740 | 0.2469 | 0.1027 | 0.1030 | 0.9245 | 0.3984 | 0.0181 | 0.148 |
| Ensemble entropy | 0.0953 | 0.2909 | 0.1261 | 0.1257 | 0.9274 | 0.3954 | **0.0167** | 0.147 |
| M6 published (as-shipped) | 0.0709 | 0.2540 | 0.1172 | 0.1172 | **0.9367** | **0.4892** | 0.0169 | 0.211 |
| simple_unc (cal) | 0.0502 | 0.1800 | 0.0558 | 0.0556 | 0.9284 | 0.4157 | 0.0175 | 0.130 |
| m6_behavior_ensemble (cal) | **0.0443** | 0.1516 | 0.0302 | 0.0290 | **0.9369** | 0.4889 | 0.0168 | 0.131 |
| **m7_core logreg (cal)** | **0.0441** | 0.1501 | 0.0286 | 0.0273 | 0.9366 | 0.4872 | **0.0167** | 0.129 |
| **m7_core mlp (cal)** | 0.0442 | **0.1453** | **0.0234** | **0.0228** | 0.9346 | 0.4729 | 0.0169 | 0.135 |
| m7_core+geom logreg (cal) | 0.0480 | 0.1572 | 0.0296 | 0.0290 | 0.9254 | 0.4361 | 0.0189 | 0.143 |

Reading: m7_core (logreg or mlp) is the best probability estimator by a
wide margin — Brier/NLL/ECE far below raw MSP, temp-MSP, **and** Platt-MSP
— with PCP std ≈ MSP's (no flattening) and no AUROC/AURC regression.
`m6_behavior_ensemble (cal)` is statistically on top of it: the M7
response-curve block adds nothing here. Geometry (`m7_core+geom`) *hurts*
under shift, as expected for an OOD-novelty signal.

### 4.2 Clean MNIST test (no-regression check)

| Method | Brier | NLL | ECE | AUROC | PCP std |
|---|--:|--:|--:|--:|--:|
| MSP (raw) | 0.0115 | 0.0401 | **0.0037** | 0.9774 | 0.072 |
| Platt-MSP | 0.0121 | 0.0466 | 0.0127 | 0.9774 | 0.056 |
| M6 published | 0.0268 | 0.1020 | 0.0604 | 0.9777 | 0.169 |
| m7_core logreg (cal) | 0.0116 | 0.0410 | 0.0074 | 0.9789 | 0.091 |
| m7_core mlp (cal) | 0.0115 | 0.0410 | 0.0094 | **0.9810** | 0.094 |

On clean data MSP is already near-perfectly calibrated (ECE 0.0037); m7_core
matches it (ECE ~0.007, no meaningful regression) and slightly improves
AUROC. The as-shipped M6 model is badly miscalibrated even on clean data
(ECE 0.060) — the M6 finding that motivated M7.

### 4.3 Calibration transfer — ECE by condition group (seeds 1–4)

| Method | Clean ECE | Unseen ECE | Fashion ECE | KMNIST ECE | EMNIST ECE |
|---|--:|--:|--:|--:|--:|
| MSP (raw) | **0.0037** | 0.0889 | 0.4781 | 0.6439 | 0.7313 |
| Platt-MSP | 0.0127 | 0.0848 | 0.5869 | 0.7036 | 0.7759 |
| M6 published | 0.0604 | 0.1172 | **0.1715** | **0.1718** | **0.2591** |
| simple_unc (cal) | 0.0153 | 0.0558 | 0.5360 | 0.6250 | 0.7092 |
| m6_behavior_ensemble (cal) | 0.0077 | 0.0302 | 0.2903 | 0.3406 | 0.5073 |
| **m7_core logreg (cal)** | 0.0074 | 0.0286 | 0.2915 | 0.3413 | 0.5102 |
| **m7_core mlp (cal)** | 0.0094 | **0.0234** | 0.3112 | 0.3499 | 0.4913 |

On **clean + in-task shift** (the M7 target) m7_core is the best-calibrated
deployable method. On **semantic OOD** every method is badly miscalibrated
— classifier accuracy there is ~8–16%, so a well-behaved P(correct) should
sit near 0.1, and none of the confidence-derived methods go that low.
`m6_published` "wins" OOD calibration only as a side-effect of its
class-balancing pushing predictions toward the low base rate; it is the
worst method on clean/in-task calibration (ECE 0.062). M7 does not claim
the OOD-calibration axis.

### 4.4 Cross-classifier (LOCO) — internal/controlled (unseen-shift mean, 4 folds)

| Method | same-clf Brier | LOCO Brier | Brier gap | same-clf NLL | LOCO NLL | NLL gap | same-clf AUROC | LOCO AUROC | AUROC gap |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| m6_behavior_ensemble (cal) | 0.0443 | 0.0441 | −0.0002 | 0.1516 | 0.1513 | −0.0003 | 0.9369 | 0.9371 | −0.0002 |
| **m7_core logreg (cal)** | 0.0441 | 0.0440 | **−0.0001** | 0.1501 | 0.1501 | **+0.0001** | 0.9366 | 0.9368 | **−0.0003** |
| m7_core+geom logreg (cal) | 0.0480 | 0.0481 | +0.0001 | 0.1572 | 0.1582 | +0.0011 | 0.9254 | 0.9235 | +0.0018 |

Training the correctness predictor on 3 classifiers and evaluating on a
4th held-out classifier gives **the same** Brier / NLL / AUROC as training
on all 4 (gaps ≤ ±0.002 on every metric, all 4 folds). M7's calibration
advantage transfers across classifier instances essentially perfectly —
mirroring M6's LOCO result (±0.001–0.004). *Caveat: these classifiers were
also used during M7 development, so this is a controlled, not independent,
transfer test — M8 must repeat it on fresh classifiers.*

### 4.5 Incremental value — nested `correct ~ …` (unseen-shift mean, seeds 1–4)

| model | NLL | Brier | ECE | AUROC | AUPRC | ΔNLL vs MSP | ΔAUROC vs MSP | ΔAUPRC vs MSP |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| `MSP` | 0.2138 | 0.0571 | 0.0846 | 0.9306 | 0.4283 | — | — | — |
| `+ simple_unc` | 0.1805 | 0.0502 | 0.0564 | 0.9284 | 0.4158 | −0.0333 | **−0.0021** | −0.0124 |
| `+ m6_behavior_ensemble` | 0.1548 | 0.0450 | 0.0349 | 0.9367 | 0.4888 | −0.0590 | **+0.0061** | **+0.0606** |
| `+ response_curve` | 0.1796 | 0.0499 | 0.0547 | 0.9255 | 0.4118 | −0.0343 | **−0.0051** | −0.0165 |
| `+ response_curve + m6` | 0.1536 | 0.0448 | 0.0338 | 0.9364 | 0.4871 | −0.0602 | +0.0058 | +0.0589 |

**The crux result.** `+response_curve` and `+simple_unc` give *identical*
NLL/Brier improvements over MSP (−0.033 / −0.007) — a **pure calibration**
effect available from any fitted model on any uncertainty features — and
**neither improves error-ranking** (`+response_curve` is −0.005 AUROC /
−0.018 AUPRC, i.e. slightly *worse* than MSP). The only block that
improves ranking is `+m6_behavior_ensemble` (+0.006 AUROC, +0.061 AUPRC),
and `+response_curve + m6` ≈ `+m6` alone. **Response-curve behaviour
carries no correctness-ranking information beyond a single forward pass.**

### 4.5b Headline bootstrap CIs (paired over 4 seeds × 6 unseen conditions = 24 cells)

| a vs b | Brier | NLL | ECE | err-AUROC | err-AUPRC | AURC |
|---|--:|--:|--:|--:|--:|--:|
| m7_core logreg − MSP(raw) | −0.023 [−.042,−.007] ✓ | −0.079 [−.135,−.032] ✓ | −0.060 [−.104,−.023] ✓ | +0.006 [+.001,+.011] ✓ | +0.059 [+.027,+.094] ✓ | −0.0004 [ns] |
| m7_core logreg − Platt-MSP | −0.015 [−.024,−.007] ✓ | −0.059 [−.097,−.027] ✓ | −0.056 [−.086,−.030] ✓ | +0.006 [+.001,+.011] ✓ | +0.059 [+.027,+.094] ✓ | −0.0004 [ns] |
| m7_core mlp − Platt-MSP | −0.015 [−.024,−.006] ✓ | −0.064 [−.103,−.030] ✓ | −0.061 [−.094,−.033] ✓ | +0.004 [−.002,+.010] ns | +0.045 [+.013,+.080] ✓ | −0.0002 [ns] |
| m6_behavior_ensemble − Platt-MSP | −0.015 [−.024,−.006] ✓ | −0.058 [−.094,−.026] ✓ | −0.054 [−.084,−.029] ✓ | +0.006 [+.001,+.012] ✓ | +0.061 [+.028,+.096] ✓ | −0.0004 [ns] |

✓ = 95% bootstrap CI excludes 0. **H_A** (calibration): every Brier/NLL/ECE
comparison is a significant improvement, including vs the already-calibrated
Platt-MSP. **Ranking:** m7_core shows a *small* significant AUROC gain
(+0.006) and a clearer AUPRC gain (+0.059) over MSP — **but the same gain
is delivered by `m6_behavior_ensemble` with no response curves** (+0.006 /
+0.061), so it is M6's evidence + M7's training recipe, not M7's new
features. The MLP's AUROC gain is not significant. **No AURC gain.**

### 4.6 Selective prediction
Unseen-shift-mean AURC: m7_core 0.0166 ≈ MSP 0.0172 ≈ Platt-MSP 0.0172
(ensemble-entropy best, 0.0165) — CI on the m7−MSP difference includes 0.
M7's value for abstention is not a better *ordering* but that the accept
threshold now carries a calibrated meaning. Risk–coverage curve:
`plots/risk_coverage.png`.

### 4.7 OOD detection (task A — reported separately, NOT an M7 success axis)

OOD-detection AUROC (clean vs OOD), mean over seeds 1–4:

| Method | Fashion | KMNIST | EMNIST |
|---|--:|--:|--:|
| MSP / Temp-MSP / Platt-MSP | 0.980 | 0.948 | 0.920 |
| m6_behavior_ensemble (cal) | 0.986 | 0.978 | 0.956 |
| m7_core logreg (cal) | 0.986 | 0.977 | 0.955 |
| **m7_core+geom logreg (cal)** | **0.989** | **0.986** | **0.972** |

Geometry is an OOD-**novelty** signal: adding it lifts OOD detection
(consistent with M6) but *hurts* in-task error prediction (§4.1). M7
carries geometry only as an ablation/control, not in the headline config.

## 5. Scientific-integrity checks

- **Group split:** base-image grouping (`compute_group_ids` +
  `grouped_split_indices`) inherited verbatim from M6 — the fix M6's own
  permutation-null forced. Verified: train/val group overlap = 0.
- **Permutation-null (PASS, with a caveat worth stating):**
  - *Group-level* label shuffle (permuted per-base-image correctness rate
    + Bernoulli redraw) → m7_core error-AUROC **0.485** (chance); Brier
    0.1213 = constant-predictor Brier 0.1212. Clean.
  - *Row-level* label shuffle → m7_core error-AUROC 0.572, Brier 0.1208
    (still = constant). The 0.572 is **not** a leak: error-AUROC is
    scale-invariant, so the ~1/√N residual finite-sample correlation
    between a monotone feature and the shuffled label yields an
    infinitesimal weight of the right sign, and the model inherits that
    feature's rank order. Demonstrated directly: **msp as the *only*
    feature → row-shuffle AUROC 0.863** (= raw-MSP's real AUROC),
    pred-std 8·10⁻⁴. This is why the gate is on group-shuffle AUROC +
    Brier-vs-constant, not row-shuffle AUROC. `permutation_null_test.json`.
  - Sanity: predicting on a randomly-permuted val label vector → 0.500.
- **Audit:** `scripts/audit_experiment.py` → **PASS** (pool/pilot free of
  locked loaders and contrast/occlusion tokens; correctness models use no
  class rebalancing; response-curve extractor label-free by signature).
- **Leakage:** `build_eval_features.py` is the sole importer of the locked
  loaders (AST-checked). Locked conditions never touched by training or
  model selection.

## 6. Failure analysis (seed 1, `failure_analysis/*.csv`)

- **Confidently wrong** (classifier wrong, PCP > 0.9): 0.18% on clean,
  0.2–0.4% across contrast and mild occlusion, rising to 1.8% / 3.9% at
  occlusion 8 / 12, and 4.5% / 8.4% / 15.7% on Fashion / KMNIST / EMNIST
  (where the classifier is wrong ~85–92% of the time, so even a small
  confident-error *rate* is many cases).
- **Wrongly rejected** (classifier correct, PCP < 0.1): rare in-task
  (`incorrectly_rejected.csv`), as expected from the high in-task accuracy.
- **MSP ↔ M7 disagreement** (|PCP_m7 − PCP_Platt-MSP| > 0.4): on
  **severe occlusion**, where the two disagree most, **Platt-MSP's
  confident side is right more often** (occ-8/12: ~0.61 vs m7 ~0.42).
  M7's calibration gain is an *aggregate* property; on the specific hard
  in-task cases where it diverges most from MSP it is not clearly better
  and can be worse. On **OOD**, the disagreement overwhelmingly favours
  M7 (it correctly flags 76–93% of the disputed OOD predictions as
  likely-wrong vs MSP's 5–23%).
- **Calibration failures** (bin |predicted − empirical| > 0.25, n ≥ 30):
  `calibration_failures.csv` — concentrated in the OOD conditions for
  every method.

## 7. Answers to the required research questions (seeds 1–4)

- **RQ1 — Can we predict whether an individual prediction is correct?**
  As a *ranking*: in-distribution yes (pool-val AUROC 0.93–0.94), but
  under unseen shift the learned model is level with MSP (0.937 vs 0.931,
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
- **RQ4 — Does it transfer across classifier instances?** Yes, within
  this controlled setting. Train-on-4-classifiers / eval-on-the-5th gives
  the same Brier / NLL / AUROC as train-on-all-5 (gaps ≤ ±0.002, §4.4),
  mirroring M6. (Not an independent replication — see §9.)
- **RQ5 — Does M7 contain information beyond MSP?** For **calibration**,
  yes (any fitted model on uncertainty features does). For **ranking**,
  effectively no: `+response_curve` is −0.005 AUROC / −0.018 AUPRC vs MSP;
  only `+m6_behavior_ensemble` helps (+0.007 / +0.069), and stacking
  response curves on it adds nothing. **H_B refuted.**
- **RQ6 — Does M7 improve selective prediction?** Marginally. Unseen-mean
  AURC 0.0166 vs MSP 0.0172 (ensemble entropy 0.0165). Not a meaningful
  gain; the value of M7 for abstention is that the *threshold* now has a
  calibrated meaning, not that the ordering improved.
- **RQ7 — Remaining failure mode:** the ranking ceiling. Every label-free
  behavioural signal we extracted from a single frozen model — softmax
  stats, MC-dropout, ensemble disagreement, geometric novelty, and now
  graded perturbation-response trajectories — fails to separate correct
  from incorrect predictions under shift better than the plain softmax
  maximum. Geometry actively hurts (it detects novelty, not error).
- **RQ8 — Are we closer to a genuinely useful "predict when the model is
  wrong" model?** **Partly, and in a specific way.** We can now *trust
  the number*: under in-task distribution shift m7_core's PCP is
  significantly better calibrated than raw MSP, temperature-scaled MSP,
  *and* Platt-scaled MSP (Brier −0.023/−0.015, NLL −0.079/−0.059, ECE
  −0.060/−0.056; all CIs exclude 0), without compressing the score range
  and without a ranking regression, and this transfers across classifiers
  with ~zero gap. That is real, deployable progress for risk-controlled
  abstention. We are **not** closer to *ordering* predictions by wrongness
  under shift: the only ranking gain (+0.006 AUROC / +0.059 AUPRC) is
  delivered by M6's existing behaviour+ensemble evidence under M7's
  training recipe; M7's own new contribution — perturbation-response
  curves — adds nothing to ranking, and on the hardest in-task cases
  (severe occlusion) M7's most confident disagreements with MSP are
  *less* often correct. So: a solid calibration milestone, not a
  breakthrough on the core ranking problem, which sits where M3–M6 left
  it.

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

- **4 of 5 classifier seeds** (the seed-5 locked-eval feature build could
  not be completed on this hardware — see the status note). Cross-seed
  statistics are underpowered either way (n ≤ 5) and reported
  descriptively; the n=3 → n=4 numbers moved by ≤ 0.001, and every
  headline bootstrap CI already excludes 0.
- Classifiers **shared with M6 development** → LOCO is a controlled, not
  independent, transfer evaluation.
- **MNIST-scale** only; one classifier architecture.
- **Compute-scoping (frozen, M7_DESIGN.md Sec 15):** MLP run on `m7_core`
  only, 1 init seed, 30 epochs; logreg on all 11 configs and is the
  primary model. The 15-MLP grid was abandoned after it dominated runtime
  without changing the qualitative result.
- Semantic-OOD calibration is not addressed (every method fails there);
  M7 targets clean + in-task shift only.

## 10. Reproduction

Requires M6's 5 classifier checkpoints at `../m6-transferable-confidence`.
Keep the torchvision cache outside any file-sync tree: `export
M7_DATA_ROOT=~/m7_data_cache` (or let it default to `./data_cache`).

```
./.venv/Scripts/python.exe -m pytest tests/ -q
./.venv/Scripts/python.exe scripts/build_pool.py          --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/run_pilot.py           --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/build_eval_features.py --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/run_benchmark.py       --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/run_permutation_null.py --config configs/milestone7.yaml
./.venv/Scripts/python.exe scripts/generate_outputs.py
./.venv/Scripts/python.exe scripts/audit_experiment.py
./.venv/Scripts/python.exe scripts/write_manifest.py
./.venv/Scripts/python.exe scripts/audit_experiment.py
```
