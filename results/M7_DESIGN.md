# Milestone 7 — Design Document (Correctness Prediction)

Status while this file is being written: **DRAFT.**
Once Section 12 is marked FROZEN and this file is committed with the message
`freeze: M7 protocol`, the protocol below is locked and may not change in
response to any locked-evaluation result. Bugs may still be fixed (with a
documented changelog entry + full rerun of affected experiments), but the
*question*, *metrics*, *splits*, and *success criteria* are fixed at freeze.

---

## 0. M6 repository audit (Phase 1)

Read in full from `../m6-transferable-confidence`: `results/M6_DESIGN.md`,
`results/MILESTONE6_FINAL_REPORT.md`, `README.md`,
`src/confidence/{features,behavior,ensemble,geometry,feature_families,pipeline,pool_ops,temperature,perturbations}.py`,
`src/models/confidence_models.py`, `src/evaluation/{metrics,selective,conditions,statistics}.py`,
`scripts/{build_features,train_m6,train_loco,run_benchmark}.py`,
`configs/milestone6.yaml`, and every file under `results/metrics/`.

### 0.1 What M6 actually built

- **Classifier**: `SmallCNN` (Conv-Conv-FC, ~207k params), 3 training epochs,
  5 independent seeds `[1..5]`. Same architecture used since M3.
- **Data**: MNIST 54k/6k/10k train/val/test. Seen shift families (used to
  build the confidence-training pool, drawn from each classifier's own
  validation split): `gaussian_noise [0.1,0.2,0.3]`, `rotation [15,30,45]`,
  `blur [1,2,3]`, plus `clean`. Locked/unseen shift families: `contrast
  [0.3,0.5,0.7]`, `occlusion [4,8,12]`. Locked semantic OOD: Fashion-MNIST,
  KMNIST (full 10k test sets). All shift/OOD data caches already present in
  `../m6-transferable-confidence/data_cache/`.
- **M6 evidence vector = 55 dims**, three classifier-agnostic families:
  - **Behavior (38)**: 14 single-pass softmax/logit scalars (MSP, top2/top3
    prob, top1-2 / top1-3 prob margin, entropy, normalised entropy, prob
    variance, Gini, logit margin, logit range, logit std, logit max, logit
    min) + 8 stability scalars x 3 fixed generic perturbation probes
    (weak Gaussian sigma=0.05, 1px translation, 2px pad-crop). Stability
    scalars: pred-agreement, prob cosine sim, KL, JS, |MSP change|,
    |entropy change|, top-class-flip, mean|prob change|.
  - **Ensemble (9)**: over all 5 classifiers' predictions on the same input
    — mean entropy, mean/max per-class variance, variation ratio, vote
    entropy, majority-agreement fraction, mean pairwise KL, mean pairwise
    JS, logit variance.
  - **Geometry (8)**: distances/densities in each classifier's *own*
    penultimate embedding space (Mahalanobis to predicted-class centroid
    with tied covariance, nearest-prototype Euclid, cosine dist to nearest
    centroid, Euclid to predicted / nearest centroid, relative distance,
    kNN density k=10, density-normalised distance). Fit **only** on that
    classifier's validation embeddings. The raw embedding is never an input
    to the confidence model — only these 8 scalars, averaged across the 5
    ensemble members.
- **M6 confidence models**: `LogisticRegression(max_iter=2000,
  class_weight="balanced")`, a small MLP (`in->64->32->1`,
  `BCEWithLogitsLoss(pos_weight=n_neg/n_pos)`), and
  `GradientBoostingClassifier(100, depth 3)`. LogReg run on all 7
  feature-family ablations; MLP/GBT on `full` only.
- **Target**: `label = 1.0 if classifier prediction is INCORRECT else 0.0`
  (note: M6 stores the *incorrect* indicator; `predict_proba(...)[:,1]` is
  P(incorrect); confidence = `1 - P(incorrect)`).
- **Splits**: group-aware by base image (`compute_group_ids` +
  `grouped_split_indices` in `src/confidence/pool_ops.py`). Every base
  image's 10 shift-condition rows stay entirely in one partition. This was
  added *because* the mandated permutation-null test exposed a real
  row-level leakage bug (0.744 AUROC on shuffled labels; 0.490 after fix).
- **Leakage audit**: `scripts/audit_experiment.py`, AST-based; verifies no
  feature/training script imports the locked-test/OOD loaders,
  `run_benchmark.py` is the sole locked-data loader, geometry is fit only
  on calibration embeddings, `fit_temperature` takes only logits/labels.

### 0.2 M6 results that matter for M7 (from `results/metrics/`)

**(a) M6's "OOD win" is OOD *detection*, not error prediction.**
`ood_results.csv`: `m6_full_logreg` Fashion-MNIST `ood_auroc = 0.988`,
KMNIST `0.987`, beating MSP (`0.979`, `0.948`). But `ood_auroc` here is
*clean-vs-OOD separation*. On the OOD rows, per-example `error_auroc` is
`~0.43-0.49` for **every** method (classifier accuracy on OOD is ~0.1, so
"which prediction is wrong" is nearly degenerate). **M6 did not show
better error prediction on OOD — it showed better OOD detection.** M7 must
not repeat this conflation.

**(b) On unseen shifts, error-AUROC is roughly at parity.**
`main_results.csv`, error_auroc, mean over 5 seeds:

| condition | MSP | m5_best | m6_behavior_ensemble | m6_full_logreg |
|---|---|---|---|---|
| clean | .9782 | .9734 | .9773 | .9802 |
| contrast .3 | .9553 | .9586 | **.9800** | .9631 |
| contrast .5 | .9753 | .9553 | **.9813** | .9748 |
| contrast .7 | .9778 | .9681 | **.9803** | .9787 |
| occlusion 4 | .9688 | .9599 | .9673 | .9686 |
| occlusion 8 | **.9019** | .8826 | .9025 | .8907 |
| occlusion 12 | **.8036** | .7837 | .8105 | .7736 |

`behavior_ensemble` (not `full`) is M6's best unseen-shift config; it beats
MSP on contrast and ~ties on occlusion; `full` is behind MSP at severe
occlusion. Net: **no method has a decisive per-example error-ranking edge
over MSP on unseen shift.**

**(c) The learned M6 models are badly calibrated as probabilities.**
`main_results.csv`, ECE / Brier:

| condition | MSP ECE | temp_msp ECE | m6_full ECE | m5_best ECE |
|---|---|---|---|---|
| clean | **.0038** | **.0036** | .0614 | .0686 |
| contrast .3 | .3131 | .3131* | **.1313** | .1587 |
| contrast .5 | .0731 | — | .0879 | .1581 |
| occlusion 12 | **.0984** | — | .2298 | .1868 |

(*temp_msp ECE on shifted data is essentially MSP's — a single temperature
fit on clean val does not fix shift miscalibration.) On **clean** data MSP
is far better calibrated than any learned model; under **contrast** MSP
collapses to ECE .31 while the learned models degrade more gracefully
(.13-.16). **Reason, found in code:** `class_weight="balanced"` /
`pos_weight` train the M6 models to *rank* the rare error class, not to
emit base-rate-correct probabilities, and M6 applied **no post-hoc
calibration** to the confidence head. M6's "confidence" is a ranking score
wearing a probability's clothes.

**(d) LOCO transfer is solved.** `loco_results.csv`: `m6_full` LOCO
error-AUROC is within +-0.004 of its same-classifier value on every
held-out classifier x condition. `m5_best` (uncertainty-only) also
transfers (within .01-.05). `m3/m4` replicas collapse to ~chance. Identity
probes: `ensemble_only` carries ~zero classifier-identity info (.201 vs
.20 chance); every family carries substantial *shift-family* identity
(up to .84 vs .25 chance) — M6 did **not** remove shift-identity structure.

**(e) Permutation-null is the trusted leakage gate.** After the group-split
fix it returned 0.490. M7 reuses `compute_group_ids` / `grouped_split_indices`
verbatim and reruns the same test.

### 0.3 Information available at inference time (before the label)

Everything in the 55-dim M6 evidence vector is label-free and available at
inference for a single input, **except** it needs the 5-classifier ensemble
present (ensemble + averaged geometry). Temperature `T` is fit on
classifier validation logits (label-dependent but training-time, frozen
before evaluation — allowed). The correctness target itself
(`pred == label`) is label-dependent and is the thing being predicted —
never an input.

### 0.4 Which M6 signals are shift-identity-correlated rather than
correctness-correlated

Identity probes (`identity_probe_results.json`) show `geometry_only` and
`full` encode shift-family identity at .80-.84 (chance .25). Geometry is
largely a *novelty / OOD* signal (its big wins are OOD detection, Section
0.2a), which is task A ("does this input look different"), not task C
("is this prediction wrong"). M7 treats geometry as an OOD-detection
control, not a core correctness feature, and reports geometry-in vs
geometry-out explicitly.

---

## 1. The scientific gap M7 attacks

The project has now cleanly separated three tasks that M3-M5 conflated:

- **A. OOD detection** — "does this input look unlike training data?"
  M6 does this well (geometry features, OOD-detection AUROC ~.99).
- **B. uncertainty estimation** — "how uncertain does the classifier look?"
  MSP / entropy / MC-dropout / ensemble already do this well.
- **C. per-example error prediction** — "is *this* prediction wrong?",
  with the answer usable as a **calibrated probability** `P(correct)`.

**The whole project's goal is C, expressed as a calibrated probability.**
After M6 we know: better A does not give better C (0.2a); learned evidence
that transfers across classifiers (0.2d) still does not beat MSP at C's
*ranking* under unseen shift (0.2b); and nobody has actually produced a
*calibrated* `P(correct)` — M6's numbers are ranking scores with ECE
2-30x worse than MSP on clean data (0.2c).

So M7's opening is **calibration, not features**: treat C as probability
estimation, measure it with proper scoring rules, and ask whether an
explicitly probability-trained, post-hoc-calibrated correctness predictor
gives a `P(correct)` that *means what it says* under shift and across
classifiers — which MSP does not (its ECE goes from .004 clean to .31
under contrast).

---

## 2. Literature review (Phase 2)

Consulted to decide what M7 should test; each item changes a design choice.

1. **Corbière et al., "Addressing Failure Prediction by Learning Model
   Confidence" (NeurIPS 2019) — ConfidNet / True Class Probability (TCP).**
   Establishes the exact framing: an auxiliary model trained to predict
   whether the main classifier is correct, with TCP (`p` assigned to the
   *true* class) as a better learning target than MCP/MSP for *ranking*
   failures. **Design impact:** confirms the auxiliary-correctness-model
   framing is standard; M7 keeps MSP-as-input (ConfidNet found the aux
   model struggles to beat MSP from scratch — matches M3-M6) and adds a
   TCP-style *regression-to-`P(correct)`* head as one M7 variant.

2. **Zhu et al., "Rethinking Confidence Calibration for Failure Prediction"
   (ECCV 2022) and "Revisiting Confidence Estimation: Towards Reliable
   Failure Prediction" (2024).** Central finding: **many popular
   calibration methods make failure prediction *worse*** — they compress
   the confidence range and destroy the correct/incorrect *ranking* even
   while improving ECE; flat-minima / proper training helps both.
   **Design impact:** M7 must report ranking (AUROC/AUPRC) and calibration
   (Brier/NLL/ECE) *jointly*, and a calibration gain that costs AUROC is
   a **failure**, not a success. This directly shapes the success
   criterion (Section 10) — calibration improvement is only counted if
   AUROC/AURC do not regress beyond CI.

3. **Guo et al., "On Calibration of Modern Neural Networks" (ICML 2017).**
   Temperature scaling; Platt scaling; isotonic regression as post-hoc
   calibrators; ECE/reliability-diagram methodology. **Design impact:**
   M7's post-hoc calibration layer = {temperature (for MSP-logit
   baselines), Platt/logistic, isotonic, beta}. Calibrator fit on the
   confidence-model validation split only, frozen before locked eval.

4. **Kull et al., "Beta calibration" (AISTATS 2017).** A 3-parameter
   calibration map better suited to scores already in [0,1] than Platt.
   **Design impact:** included as one calibrator option in the pilot;
   the pilot picks the calibrator by validation NLL (model selection on
   *seen* data only).

5. **Ovadia et al., "Can You Trust Your Model's Uncertainty?" (NeurIPS
   2019).** Calibration reliably degrades as shift intensity grows;
   temperature scaling fit on in-distribution val does **not** transfer to
   shifted data; deep ensembles degrade most gracefully. **Design impact:**
   this is exactly M7's "calibration transfer" experiment (Section 9.5) —
   report Brier/NLL/ECE separately at ID / seen / unseen / OOD, expecting
   temp-scaled MSP to fail the transfer and testing whether M7 does
   better. Ensemble-derived features get first-class treatment.

6. **Garg et al., "ATC: Leveraging Unlabeled Data to Predict OOD
   Performance" (ICLR 2022)** and **Guillory et al., "Predicting with
   Confidence on Unseen Distributions" — DoC (ICCV 2021).** Predict
   *aggregate* accuracy on an unlabeled target set from a confidence
   threshold / confidence-shift regressor. **Design impact:** motivates
   M7's optional **environment-aggregate** feature ablation — batch-level
   summaries of classifier behaviour (mean entropy, mean ensemble
   disagreement, flip rate, margin distribution) appended to per-example
   features. ATC/DoC show aggregate accuracy is predictable from these;
   M7 tests whether they *also* sharpen per-example `P(correct)`. Reported
   as a separate ablation because it needs a batch of same-distribution
   inputs at inference (a real deployment caveat).

7. **Jiang et al., "To Trust or Not to Trust a Classifier" — Trust Score
   (NeurIPS 2018).** kNN agreement between prediction and high-density
   class neighbourhoods predicts correctness. **Design impact:** M6's
   geometry family already operationalises this; M7 keeps it only as an
   ablation/OOD control (Section 0.4), not a headline feature.

8. **Traub et al., "Overcoming Common Flaws in the Evaluation of Selective
   Classification Systems" (NeurIPS 2024).** AURC comparisons are
   confounded by the underlying accuracy; recommends AUROC of
   correct-vs-incorrect + explicit accuracy reporting alongside AURC/EAURC.
   **Design impact:** M7 reports accuracy with every AURC/EAURC number and
   never compares AURC across conditions with different accuracy without
   also giving EAURC.

9. **"Perturbation-response / input-consistency" line** (e.g. test-time
   augmentation consistency; Bahat & Shakhnarovich 2020 "Classification
   Confidence Estimation with Test-Time Data Augmentation"). Consistency
   of the prediction under increasing input perturbation is a label-free
   correctness signal. M6 used **3 fixed weak probes**. **Design impact:**
   M7's one genuinely new feature family = **perturbation-response curves**:
   a graded ladder of perturbation strengths, with features = the
   *shape* of the MSP/entropy/agreement decay (slope, area-under-curve,
   curvature, half-strength point) rather than a single snapshot. This is
   the concrete instantiation of the prompt's "learn the relationship
   between observable classifier behaviour and correctness" idea, kept
   per-example and label-free.

---

## 3. M7 hypothesis and falsification plan (Phase 3)

### 3.1 Primary hypothesis H_A (calibration)

> A correctness predictor trained as **probability estimation** — proper
> scoring rule (log loss / Brier), **no class rebalancing** (so outputs
> respect the true base rate), plus a **post-hoc calibration map** fit on
> the confidence-model validation split — produces a Predicted Correctness
> Probability (PCP) whose calibration (Brier, NLL, ECE, reliability-diagram
> deviation) is **better than raw MSP and better than temperature-scaled
> MSP** on held-out *unseen* shift conditions, **without** regressing
> error-AUROC / AURC beyond bootstrap CI, and this calibration advantage
> **survives LOCO** (held-out classifier).

Rationale: 0.2c shows the miscalibration is a *training-choice* artdefact
(class balancing + no calibration head), not evidence that the task is
impossible; and temp-scaled MSP is known (ref 5) to fail under shift.

### 3.2 Secondary hypothesis H_B (incremental ranking information)

> Perturbation-response-curve features (and/or M6 behaviour+ensemble
> evidence) contain **error-ranking information beyond MSP** — i.e.
> `correct ~ MSP + response-curve` beats `correct ~ MSP` on validation
> NLL and error-AUROC by a margin whose 95% bootstrap CI excludes zero.

M3-M6 make H_B the *less* likely of the two. A clean falsification of H_B
("no feature set beats MSP for ranking") is an explicitly acceptable and
useful M7 outcome and would sharpen M8 toward "the ranking ceiling is MSP;
the only remaining lever is calibration / abstention policy."

### 3.3 Cheap falsification pilot (Phase 6, run BEFORE the locked benchmark)

Uses **only** the M6-style pool (clean + seen shifts, from classifier
*validation* images) with the group-aware split. No locked data touched.

Pilot A — calibration on seen data:
- Fit on pool-train, evaluate on pool-val: MSP, temp-MSP, Platt(MSP),
  isotonic(MSP), M7-logreg(features)+calibrator, M7-MLP(features)+calibrator.
- If the calibrated M7 predictor cannot beat temp-MSP on **both** Brier
  and NLL on pool-val -> H_A looks weak; still proceed but flag.

Pilot B — pseudo-unseen calibration transfer (the real gate):
- Reuse M6's leave-one-shift-family-out protocol (train on 2 of
  {gaussian_noise, rotation, blur}, "test" on the 3rd — this held-out
  family is a stand-in for a genuinely unseen shift; contrast/occlusion
  stay locked).
- Measure Brier/NLL/ECE + error-AUROC on the held-out family, averaged
  over the 3 rotations and 5 classifier seeds.
- **Gate:** if M7-calibrated does not improve mean Brier **and** mean NLL
  over temp-MSP on the held-out family by an amount whose across-(seed x
  fold) 95% bootstrap CI excludes zero, **and** does not regress
  error-AUROC beyond CI -> **H_A is falsified cheaply.** Write the
  negative result into the report, run the permutation-null + a minimal
  locked-eval for completeness, and stop expanding. Do **not** proceed to
  the full ablation grid.

Pilot C — incremental value (tests H_B):
- On pool-val and on the Pilot-B held-out family: nested-model NLL/AUROC
  for `MSP` vs `MSP + behavior_ensemble` vs `MSP + response_curve` vs
  `MSP + response_curve + behavior_ensemble`.
- If no superset beats `MSP` alone with CI excluding zero -> H_B falsified;
  the full benchmark still runs (for H_A) but the "new features" ablations
  are reported as null.

Only if **Pilot B passes** does the full locked benchmark (Section 9.2+)
run at full scale.

---

## 4. Frozen protocol — data, splits, seeds, leakage controls

### 4.1 Classifiers and data
- Reuse M6's 5 trained classifiers verbatim
  (`../m6-transferable-confidence/results/checkpoints/classifier_seed{1..5}.pt`),
  `SmallCNN`, and M6's exact MNIST train/val/test split logic
  (`split_train_val(full_train, 6000, seed)`). Copied into M7, checksummed
  in the reproducibility manifest. Rationale: M7 is about the correctness
  predictor, not the classifier; reusing keeps M3-M6 comparability and
  saves compute. **No classifier is retrained.**
- Seen shift families (pool construction, from each classifier's *val*
  images): `gaussian_noise [0.1,0.2,0.3]`, `rotation [15,30,45]`,
  `blur [1,2,3]`, `clean`. Identical to M6.
- **Locked, evaluation-only, never used for any selection:**
  `contrast [0.3,0.5,0.7]`, `occlusion [4,8,12]` (unseen shifts, applied
  to MNIST *test*), Fashion-MNIST test, KMNIST test (semantic OOD).
- New locked dataset added for M7: **EMNIST-Letters** test split (28x28
  grayscale, same loader mechanism as KMNIST, downloadable reproducibly)
  as a *third* semantic-OOD set — evaluation-only, never tuned on.
  If the download is not reproducibly available in the run environment,
  this is dropped and the omission is recorded here; M7 does not block on
  it.

### 4.2 Splits (leakage prevention — inherited from M6, non-negotiable)
- Confidence-model pool rows are split **group-aware by base image** using
  `compute_group_ids` + `grouped_split_indices` copied verbatim from
  `../m6-transferable-confidence/src/confidence/pool_ops.py`. Every base
  image's clean+shift variants stay entirely in one partition.
- Split hierarchy:
  `classifier train (54k) -> classifier val (6k, = calibration + pool
  source) -> [pool] correctness-model train / correctness-model val
  (group-aware, val_fraction 0.2) -> LOCKED eval (MNIST test + unseen
  shifts + OOD)`.
- The post-hoc **calibration map is fit on the correctness-model val
  split only** (a further internal group-aware sub-split: fit predictor on
  train, fit calibrator on val, or 5-fold cross-fitting within
  train+val — decided in pilot, recorded before freeze).
- Geometry references (if geometry ablation is run): reuse M6's
  `georef_seed{k}.pt`, fit only on classifier-val embeddings.
- Temperature `T` for MSP baselines: fit on classifier-val logits/labels
  only, frozen. Never refit per evaluation distribution.

### 4.3 Seeds
- **5 classifier seeds `[1,2,3,4,5]`** (M6's, reused).
- Correctness-model training seed: the model is retrained with **3
  initialisation seeds `[0,1,2]`** per configuration for the headline
  configs (M7-full, M7-response-only, MSP-Platt, M6-evidence-recal) to
  bound optimisation noise; diagnostic ablations run 1 seed. Every
  reported number states its seed count. **No seed count is ever reduced
  silently** — if compute forces a cut, this file gets a changelog entry
  and the report says so.
- Cross-condition statistics: paired bootstrap (1000 resamples) within
  condition x classifier-seed; across the 5 classifier seeds, descriptive
  + Wilcoxon flagged underpowered (same stance as M6's `statistics.py`,
  reused verbatim).

### 4.4 Leakage controls
- `scripts/audit_experiment.py` ported from M6 and extended: assert no
  M7 feature/training module imports the locked loaders
  (`load_*_test` for contrast targets is via `apply_shift` on test — the
  audit asserts only `run_benchmark`-type scripts import
  `load_mnist_test` / `load_fashion_mnist_test` / `load_kmnist_test` /
  `load_emnist_letters_test`); assert the calibration-fit code path never
  sees a locked condition; assert `response_curve` perturbations are not
  any seen/unseen shift family.
- **Permutation-null test** (mandatory): shuffle correctness labels within
  the pool-train partition, retrain M7-full + calibrator, evaluate on real
  pool-val labels. Expect AUROC ~ 0.5 and Brier ~ base-rate Brier. If
  AUROC > ~0.55 or Brier beats the base-rate constant predictor -> **STOP**,
  investigate leakage before any locked number is reported.
- **Grouped everything**: any split touching pooled rows uses group ids.

---

## 5. Features

### 5.1 Reused from M6 (verbatim extractors, copied into `src/confidence/`)
- **behavior (38)**, **ensemble (9)**, **geometry (8)** — exactly M6's
  `behavior.py` / `ensemble.py` / `geometry.py`. MSP is
  `behavior[:,0]` and also read from the 168-dim vector for baselines.

### 5.2 New in M7 — perturbation-response curves (`src/confidence/response_curve.py`)
- Perturbation ladder, **deliberately disjoint from every seen/unseen
  shift family and from M6's 3 fixed probes**: additive Gaussian at
  sigma in `[0.02, 0.05, 0.10, 0.15, 0.20]` (5 rungs) — chosen because
  Gaussian *noise as a shift family* uses sigma `[0.1,0.2,0.3]`, i.e. the
  ladder overlaps only at 0.10/0.20 which are already "seen"; to stay
  fully disjoint the ladder uses a **different noise construction**
  (per-pixel uniform in `[-a,a]`, `a in {0.02..0.20}`) rather than
  Gaussian. Final ladder + construction fixed in the pilot and recorded
  here before freeze.
- Per rung, compute: MSP, entropy, top1-top2 margin, agreement-with-clean,
  KL-to-clean. Curve features per example (label-free):
  - slope of MSP vs perturbation strength (OLS),
  - area under the MSP-retention curve,
  - curvature (2nd-difference mean),
  - half-fall strength (interpolated strength at which MSP drops to 50% of
    clean, capped),
  - agreement-at-max-strength, flip count across the ladder,
  - same slope/AUC for entropy and margin.
  ~15-20 scalars. Exact list frozen post-pilot.
- Cost: 5 extra forward passes per example (vs M6's 3). Cached to
  `results/raw/` once, reused across all configs.

### 5.3 Optional — environment aggregates (`src/confidence/env_aggregate.py`, ablation only)
- Given the evaluation batch (a set of inputs assumed same-distribution),
  append batch-level summaries: mean/median/90th-pct of {MSP, entropy,
  ensemble variation ratio, response-curve slope}, fraction of ladder
  flips, mean geometry Mahalanobis. ~12 scalars, identical for every row
  in the batch.
- **Deployment caveat (stated in report):** needs a batch of
  same-distribution inputs at inference. Reported strictly as an ablation
  ("does knowing the environment help per-example C?"), never in the
  headline M7 config.
- Leakage note: computed from inputs only, no labels; but it *does* encode
  condition identity, so it is kept out of any config used for the
  transfer claims unless explicitly labelled `+env`.

### 5.4 Feature configs (frozen list)
| id | features |
|---|---|
| `msp` | MSP only (1) |
| `msp_unc` | 13 single-pass + 7 MC uncertainty scalars (M5-best set, 20) |
| `m6_behavior` | M6 behaviour (38) |
| `m6_behavior_ensemble` | M6 behaviour + ensemble (47) |
| `m6_full` | M6 behaviour + ensemble + geometry (55) |
| `resp` | response-curve only (~18) |
| `resp_msp` | response-curve + MSP |
| `m7_core` | MSP + M6 behaviour + ensemble + response-curve (~104) |
| `m7_core_geom` | m7_core + geometry |
| `m7_core_env` | m7_core + environment aggregates (ablation) |

---

## 6. Correctness-predictor models

Every model outputs a scalar in [0,1] interpreted as `P(correct)`.
**No class rebalancing** (this is the H_A intervention vs M6). Training
objective: **log loss** (primary) with a Brier-loss variant as a
robustness check.

- **`logreg`**: `LogisticRegression(max_iter=2000, C` tuned on pool-val
  NLL over `{0.01,0.1,1,10}`, **no `class_weight`**). The designated
  "simplest model"; primary if competitive.
- **`mlp`**: `in -> LayerNorm -> Linear(64) -> ReLU -> Dropout(0.2) ->
  Linear(32) -> ReLU -> Linear(1) -> sigmoid`. `BCELoss` (no `pos_weight`),
  Adam lr 1e-3, early-stop on pool-val NLL, 3 init seeds.
- Post-hoc **calibration map** applied to both, fit on pool-val (or
  cross-fitted): choose per-pilot from {identity, temperature, Platt/
  logistic, isotonic, beta} by pool-val NLL. Frozen choice recorded here
  before freeze.
- **Complexity control:** `logreg` vs `mlp` compared head-to-head on every
  headline metric. If `logreg` is within CI of `mlp`, `logreg` is the
  reported M7 model (simpler-wins rule, consistent with M3-M6).

Explicitly **not** doing: bigger nets, transformers over trajectories,
new exotic losses, meta-learning outer loops. The prompt's "behaviour
meta-model" idea is operationalised as the response-curve features + the
env-aggregate ablation, not as a heavyweight architecture.

---

## 7. Baselines (all evaluated on every locked condition)

1. **MSP** — max softmax prob.
2. **Temperature-scaled MSP** — `T` from classifier-val.
3. **Platt-scaled MSP** — logistic map fit on pool-val correctness (a
   *calibrated* MSP; the true bar for H_A).
4. **Entropy** — `1 - normalised entropy`.
5. **MC-Dropout** — mean-softmax MSP over 10 passes (M6's `mc_msp`).
6. **Ensemble entropy** — `1 - meanprob entropy / log C` (5 classifiers).
7. **M6 best evidence, recalibrated** — `m6_behavior_ensemble` logreg
   retrained M7-style (no rebalancing) + calibrator. (The apples-to-apples
   "does M7's *new* stuff beat M6's *old* stuff under M7's *new* training
   recipe" control.)
8. **M6 best evidence, as-published** — M6's `class_weight="balanced"`
   logreg, no calibration. (Shows the size of the training-recipe effect.)
9. **ORACLE / ANALYSIS-ONLY** — per-condition empirical reliability curve
   (bin predictions by a base score, read off empirical accuracy on the
   *evaluation* set). Not deployable, never a comparison winner; used only
   to draw the "best achievable calibration on this eval set" reference on
   reliability diagrams. Clearly labelled `ORACLE / ANALYSIS ONLY`.

---

## 8. Metrics

### 8.1 Primary — probability quality
- **Brier score** `mean((PCP - correct)^2)`.
- **Log loss / NLL** `-mean(correct*log PCP + (1-correct)*log(1-PCP))`.
- **ECE** (15 bins, equal-width) and **Adaptive ECE** (15 equal-mass bins).
- **Reliability diagram** (predicted vs empirical, per condition group).
- **Calibration slope & intercept** — logistic regression of `correct`
  on `logit(PCP)`; ideal slope 1, intercept 0.
- **Probability-bin table** — deciles of PCP: [predicted mean, n,
  empirical correctness, gap]. This is the "most important test" from the
  prompt; produced for clean / seen / unseen / each OOD set.

### 8.2 Secondary — ranking / selective (guardrails, per ref 2)
- **Error-AUROC**, **Error-AUPRC** (errors are rare -> AUPRC matters).
- **AURC**, **EAURC**, **risk @ coverage** {.9,.8,.7,.6,.5}, **selective
  accuracy** — always reported next to raw accuracy (ref 8).

### 8.3 OOD detection — reported SEPARATELY, not mixed into C
- **OOD-detection AUROC / AUPRC / FPR@95** (clean vs OOD separation),
  exactly M6's `ood.py`. Kept so M7 is comparable to M6, but labelled as
  task A and never counted toward the M7 success criterion.

### 8.4 Transfer diagnostics
- **LOCO gap** = same-classifier metric − held-out-classifier metric, per
  metric (Brier, NLL, ECE, AUROC).
- **Calibration-transfer table** — Brier/NLL/ECE/AUROC/AURC at
  ID / seen / unseen / each OOD, per method.

---

## 9. Experiments (frozen)

### 9.1 Pilot / falsification — Section 3.3 (Pilots A, B, C). **Gate.**

### 9.2 Main locked benchmark
For each classifier seed x locked condition (clean, contrast x3,
occlusion x3, Fashion, KMNIST, [EMNIST]): every baseline (Section 7) and
every feature config (Section 5.4) x {logreg, mlp}. All Section-8 metrics.
Bootstrap CIs on Brier/NLL/AUROC for the headline comparisons
(M7 vs MSP, M7 vs temp-MSP, M7 vs Platt-MSP, M7 vs M6-recal).

### 9.3 Cross-classifier (LOCO)
5-fold: train correctness predictor + calibrator on 4 classifiers' pooled
evidence, evaluate on the 5th's locked conditions. Rotate over all 5.
Report same-classifier vs LOCO for Brier/NLL/ECE/AUROC/AURC and the gap.
Headline configs only ({msp_platt, m6_behavior_ensemble_recal, m7_core,
m7_core_geom} x logreg, + m7_core x mlp).

### 9.4 Leave-one-shift-family-out
Train on 2 of {gaussian_noise, rotation, blur}, evaluate on the held-out
family (+ still on locked contrast/occlusion/OOD). 3 folds. Tests shift
generalisation of the *calibration*, not just ranking.

### 9.5 Calibration transfer (the ref-5 experiment)
For each headline method, one table: rows = {ID clean, seen-shift mean,
unseen-shift mean, Fashion, KMNIST, [EMNIST]}, cols = Brier, NLL, ECE,
AUROC, AURC. The question answered in prose: **does a predicted 0.8 still
mean ~80% correct after shift?** — read from the probability-bin tables.

### 9.6 Selective prediction
Risk-coverage curves + AURC/EAURC/risk@coverage for every method on
clean / unseen mean, vs MSP / entropy / MC-dropout / ensemble / M6.

### 9.7 Ablations (which information predicts C)
`msp` | `msp_unc` | `m6_behavior` | `m6_behavior_ensemble` |
`resp` | `resp_msp` | `m7_core` | `m7_core_geom` | `m7_core_env` |
`m7_core` **without** the post-hoc calibrator (isolates the
calibration-layer effect) | `m7_core` trained **with** class rebalancing
(isolates the H_A training-recipe effect).

### 9.8 Incremental value (mandatory, tests H_B)
Nested logistic models on pool-val and on unseen conditions:
`correct ~ MSP` ; `+ M6 behavior_ensemble` ; `+ response_curve` ;
`+ both`. Compare NLL, Brier, ECE, AUROC, AURC; report Δ with 95% CI.
Honest null reported if no superset beats `MSP`.

### 9.9 Permutation-null — Section 4.4. **Gate.**

### 9.10 Failure analysis
- **A. Confidently wrong**: classifier wrong, PCP > 0.9 — dump images +
  features, per condition.
- **B. Wrongly rejected**: classifier correct, PCP < 0.1.
- **C. Calibration failures**: bins where predicted ~0.9 but empirical
  ~0.5 (and the reverse).
- **D. Baseline disagreement**: MSP confident & M7 says likely-wrong, and
  vice versa — count, and check which is right more often. Tells us
  whether M7 learned a *different* signal or a rescaled MSP.

---

## 10. Success criteria (pre-registered, frozen)

M7 does **not** succeed merely by `AUROC > MSP`. Nor does it fail merely
by `AUROC <= MSP`.

**H_A is SUPPORTED iff all of:**
1. On the unseen-shift conditions (contrast x3 + occlusion x3), the best
   M7 config improves **mean Brier and mean NLL** over both raw MSP and
   temperature-scaled MSP, with the across-(seed x condition) 95%
   bootstrap CI of the improvement excluding 0, on **>= 4 of the 6**
   unseen conditions for Brier and **>= 4 of 6** for NLL.
2. It also improves mean Brier/NLL over **Platt-scaled MSP** on at least
   3 of the 6 (this is the hard bar — beating an already-calibrated MSP).
3. Error-AUROC and AURC do **not** regress vs MSP by more than CI on any
   unseen condition (ref 2 guardrail).
4. The LOCO Brier/NLL gap for the winning config is within +-0.01
   (absolute) — calibration advantage transfers across classifiers.
5. ECE at unseen-shift mean is lower than raw MSP's.

**H_A is REFUTED** if the Pilot-B gate fails, or if after the full
benchmark criterion 1 fails.

**H_B is SUPPORTED iff:** in Section 9.8, `MSP + response_curve` (or
`+ both`) beats `MSP` on validation **and** unseen-condition NLL and
error-AUROC with 95% CI excluding 0. Otherwise **H_B is REFUTED** and the
report states plainly that MSP is the per-example ranking ceiling on this
benchmark.

Both `H_A refuted` and `H_B refuted` are valid, publishable milestone
outcomes and feed M8.

---

## 11. Required outputs

```
results/
  M7_DESIGN.md                     (this file, frozen)
  MILESTONE7_FINAL_REPORT.md
  metrics/
    correctness_metrics.csv         (Brier/NLL/ECE/AdaECE/slope per method x condition x seed)
    calibration_metrics.csv         (calibration-transfer table)
    selective_metrics.csv           (AURC/EAURC/risk@cov/selective-acc)
    probability_bins.csv            (decile predicted-vs-empirical, per method x condition group)
    ranking_metrics.csv             (error-AUROC/AUPRC)
    ood_detection.csv               (task-A AUROC/AUPRC/FPR95, reported separately)
    loco_results.csv
    leave_one_shift_out.csv
    incremental_value.csv
    ablations.csv
    bootstrap_ci.csv
    permutation_null_test.json
    pilot_results.json
    raw_results.json
  plots/
    reliability_clean.png  reliability_unseen.png  reliability_ood.png
    risk_coverage.png  correctness_roc.png  probability_histograms.png
    calibration_transfer.png  ablation_bars.png
  failure_analysis/
    confidently_wrong.csv  incorrectly_rejected.csv
    calibration_failures.csv  baseline_disagreements.csv
  audit/
    M7_AUDIT.md
  manifests/
    reproducibility_manifest.json   (data checksums, classifier ckpt hashes, versions, seed list, git hash)
```

### Required final tables (in the report)
- `Method x {Brier, NLL, ECE, AUROC, AUPRC, AURC}` at unseen-shift mean.
- `Method x {Clean ECE, Seen ECE, Unseen ECE, Fashion ECE, KMNIST ECE}`.
- `Method x {Same-classifier, LOCO, gap}` for Brier and for AUROC,
  including the M6 row.
- Probability-bin (decile) table for the winning M7 config vs MSP, at
  clean / unseen / OOD.

### Required scientific interpretation (RQ1-RQ8 from the prompt)
Answered explicitly and "brutally honestly" at the end of the report,
including RQ8: *are we closer to a genuinely useful "predict when the
classifier is wrong" model?*

---

## 12. Ambiguities encountered and resolutions (recorded before freeze)

| # | Ambiguity | Resolution (scientifically safest) |
|---|---|---|
| 1 | "Learn a representation of classifier behaviour" — how heavy a model? | Operationalised as *features* (response-curve + env-aggregate), not a heavy architecture. logreg/mlp only. Avoids repeating M3-M5's "more capacity hurt generalisation". |
| 2 | Is M7 allowed a 3rd OOD dataset? | Yes, EMNIST-Letters, **locked**, evaluation-only, dropped without blocking if not reproducibly downloadable. |
| 3 | Where is the calibrator fit? | correctness-model **val** split only (or cross-fitted within train+val); never on locked data; frozen choice from pilot. |
| 4 | Retrain classifiers? | No. Reuse M6's 5 checkpoints verbatim for M3-M6 comparability. |
| 5 | Class rebalancing? | **No** for M7 models — that is the H_A intervention. A rebalanced variant is kept as one ablation to measure the effect. |
| 6 | Seed count for correctness models | 3 init seeds for headline configs, 1 for diagnostics, always reported, never silently cut. Classifier seeds stay 5. |
| 7 | Does geometry belong in the headline M7 config? | No — it is an OOD-detection (task A) signal (Section 0.4); kept as `m7_core_geom` ablation + OOD-detection control. |
| 8 | response-curve perturbation vs "seen Gaussian noise" overlap | Use per-pixel uniform noise (different construction) on a disjoint strength ladder; final ladder fixed in pilot, recorded here. |
| 9 | AURC cross-condition comparability (ref 8) | Always report accuracy + EAURC alongside AURC; no bare cross-condition AURC claims. |
| 10 | "Beat MSP" — which MSP? | Success criterion requires beating **raw MSP, temp-MSP, and (softer bar) Platt-MSP**. Platt-MSP is the honest bar for a calibration claim. |

---

## 13. What M7 will NOT do

- Not add a larger MLP, a transformer, or a new bespoke loss.
- Not tune anything on contrast / occlusion / Fashion-MNIST / KMNIST /
  EMNIST or on LOCO held-out folds.
- Not select the winning config after seeing locked results — configs and
  the success criterion are frozen here.
- Not report an OOD-detection AUROC improvement as an error-prediction
  (task C) result.
- Not drop failed variants or the permutation-null / pilot outcomes from
  the report.
- Not claim significance from 5 classifier seeds beyond descriptive +
  flagged-underpowered tests.

---

## 14. Changelog (post-freeze edits — bugs only)

_(none yet)_

---

## FREEZE STATUS: NOT FROZEN — awaiting mentor review of this design.
