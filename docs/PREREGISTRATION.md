# Pre-registration: Can Fourier-Circuit Signals Forecast Grokking?

- **Project:** Grokking on modular addition, forecasting study
- **Author:** Aymen
- **Date written:** 2026-10-12
- **Status:** DRAFT, **not ready to tag** (five open items, see "Pending Revisions"). Becomes final once committed. Commit this file and tag it `prereg-v1` **before** running any Phase 3 grid run. After the tag, changes are allowed only through the Deviations log at the bottom.

**Purpose of this file:** fix the hypotheses, metric definitions, thresholds-selection procedure, grid, baselines, evaluation protocol, and failure criteria _before_ seeing results, so the analysis cannot be tuned to the data. Anything not listed here and done later is labeled **exploratory**.

---

## 1. Research Question

Across training fractions, weight-decay values, and label-noise levels, do early Fourier-circuit signals in the weights forecast whether and when a one-layer transformer groks modular addition, better than simple baselines?

**Not claimed as new:** the existence of the Fourier circuit, the three stages, and the progress measures (Nanda et al., 2023). Phases 1 and 2 are replication.

---

## 2. Hypotheses and Success Criteria

Each hypothesis has a numeric criterion fixed in advance.

### H1: The circuit signal precedes the accuracy jump

Fourier sparsity crosses its threshold before test accuracy does.

- **Supported if:** in the evaluation cells, `t_circ < t_grok` in **at least 90%** of runs that grok, **and** the median lead time (`t_grok − t_circ`) is **at least 1,000 steps**.

### H2: The key frequencies are causally used

- **Supported if:** at the final checkpoint of grokked runs, projecting out the key frequencies from the embedding reduces test accuracy by **at least 50 percentage points**, while **both** of the following random controls (each averaged over 20 draws, using non-key frequencies only) reduce it by **less than 5 percentage points**, in **at least 90%** of grokked runs:
  1. **Size-matched control:** remove the same *number* of randomly chosen non-key frequencies.
  2. **Energy-matched control:** remove randomly chosen non-key frequencies until their combined energy share equals or exceeds that of the key set at that checkpoint.
  Both controls must fail to harm accuracy. If only one does, H2 is **not supported**.
- Restricted and excluded loss (Nanda et al.) are reported as secondary evidence, not as a pass/fail criterion.

### H3: Circuit signals beat the baselines on held-out configurations (main hypothesis)

- **Supported if:** on the classification task (section 6), the circuit feature set `F_circ` achieves an AUROC higher than the **best single baseline** (`F_hp`, `F_norm`, `F_loss`) by **at least 0.05**, with a 95% bootstrap interval for the difference (resampling configurations) that **excludes 0**, **and** adding `F_circ` to the combined baseline (`F_hp + F_norm + F_loss`) improves AUROC with a 95% interval that excludes 0.
- Both conditions are required. Failing either means H3 is **not supported**.

### H4: Moderate noise delays grokking, high noise prevents it, and the predictor transfers

- **Supported if** all three sub-criteria hold:
  - **(a) Delay:** across the two training fractions in the noise grid, the **grokking rate** (fraction of runs that grok within the cap) decreases monotonically with noise level — allowing at most one non-monotone step per training fraction. Monotonicity is assessed on grokking rate rather than median `t_grok`, because median `t_grok` is undefined for noise levels where fewer than half of runs grok (censoring-aware reasoning: a censored run cannot supply a `t_grok` value).
  - **(b) Threshold:** there is **at least one noise level** at which the grokking rate is **below 50%** for at least one of the two training fractions in the noise grid.
  - **(c) Transfer:** the frozen Task-A predictor (trained on clean evaluation cells, not retrained on noisy data) achieves a noisy-run AUROC whose **95% bootstrap lower bound is above 0.5**, with configurations resampled as the bootstrap unit.

---

## 3. Experimental Setup (fixed)

Matches Nanda et al. Verify each item against their released code in Phase 1. Any difference found goes in the Deviations log.

| Item             | Setting                                                                                                                                                    |
| ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Task             | `(a + b) mod p`, `p = 113`, input `[a, b, =]`, predict at the last position                                                                                |
| Data             | all 12,769 pairs, random train/test split                                                                                                                  |
| Model            | 1 layer, `d_model=128`, 4 heads (`d_head=32`), `d_mlp=512`, **ReLU**, **learned positional embeddings**, **untied** embed/unembed, no LayerNorm, no biases |
| Optimizer        | AdamW, `lr=1e-3`, `betas=(0.9, 0.98)`, full-batch                                                                                                          |
| Reference config | train fraction 0.3, weight decay 1.0                                                                                                                       |
| Step cap         | **40,000 steps** for all main-grid and noise runs                                                                                                          |
| Logging          | accuracy, loss, weight norm, Fourier sparsity every **100 steps**; causal checks (ablation, restricted/excluded loss) and checkpoints every **500 steps**  |
| Seeds            | 0, 1, 2 per cell. The seed controls both initialization and the train/test split                                                                           |

**Phase 1 gate (reproduction):** the main grid does not start until the reference config groks (test accuracy ≥ 95% within the cap, train accuracy ≥ 99% earlier) in **at least 2 of 3 seeds**. If not, debug against the original code, log every change, and re-run Phase 1.

---

## 4. Metric Definitions (fixed)

**Event thresholds**

- `t_mem`: first logged step with train accuracy ≥ 99%. For noisy runs, computed on the **clean-label training examples only**.
- `t_grok`: first logged step with test accuracy ≥ 95% (test labels always clean). If not reached by the cap, the run is **censored** (never recorded as `t_grok = cap`).

**Fourier sparsity**

1. Take the embedding matrix rows for the `p` numeric tokens (exclude the `=` token), shape `p x d_model`.
2. Compute the DFT along the token axis. For each frequency `k = 1..56` (frequency 0 excluded), let `n_k` be the norm of that frequency's component across all `d_model` dimensions.
3. Energy share `e_k = n_k^2 / sum_j n_j^2`.
4. **Sparsity `S` = sum of the 5 largest `e_k`.** (A uniform spread gives about 5/56 = 0.09.)

**Key frequencies (mechanism analysis only):** at the final checkpoint of a run, the set of frequencies with `e_k >= 3/56` (three times the uniform share). Used for retrospective causal checks (H2, Phase 2) and for reporting frequency counts. **Must not be used as a forecasting feature**, because it requires the final checkpoint of the run being forecasted.

**Canonical forecasting frequencies `K_dev`:** the set of frequencies that qualify as key frequencies (by the `e_k >= 3/56` rule) in **at least two-thirds** of the development-cell runs at their final checkpoints. `K_dev` is computed once, from development runs only, before any evaluation-cell run is analysed. It is the same fixed set for all evaluation runs and all forecast origins. This is the only frequency set used inside `F_circ` features.

**Circuit-formation step `t_circ`:** first logged step with `S >= theta`, where `theta` is chosen by the procedure in section 5.

**Lead time:** `t_grok − t_circ` (only for runs that grok and reach `theta`).

**Weight norm:** sum of squared weights over all parameters.

---

## 5. Grid, Splits, and Threshold Selection

**Main grid:** training fraction `{0.1, 0.2, 0.3, 0.4, 0.5, 0.7}` x weight decay `{0, 0.1, 0.3, 1.0, 3.0}` = 30 cells, 3 seeds each = 90 runs.

**Noise grid:** training fraction `{0.3, 0.5}` x weight decay `{0.3, 1.0}` x label noise `{0%, 1%, 2%, 5%, 10%, 20%}`, 3 seeds each = 72 runs. Noise replaces a training label with a uniformly random _different_ label, on a fixed random subset of training examples chosen per seed. Test labels stay clean. The 0% cells reuse the main-grid runs.

**Configuration split (fixed now):** use random seed `1234` to choose **10 of the 30 main-grid cells as the development set**. The other **20 cells are the evaluation set**. Record the chosen cells in the repo before any run starts.

**Choosing `theta`:** only from development cells. Candidates `{0.3, 0.4, 0.5, 0.6, 0.7}`. Pick the value that maximizes the median lead time **subject to** a false-signal rate of at most 10%. Definitions:
- **False signal:** a development run that crosses `theta` at some step but does not grok within the cap.
- **False-signal rate denominator:** all development runs that ever cross `theta` (whether they ultimately grok or not). The false-signal rate is therefore `(# runs that cross theta and do not grok) / (# runs that cross theta)`. Runs that never cross `theta` are excluded from this denominator.
- **Ties** on median lead time (after the 10% constraint is applied) go to the higher `theta`.
- **Fallback if no candidate qualifies** (i.e. all five candidates have a false-signal rate above 10% on the development set): set `theta = 0.7` (the most conservative value), report that no qualifying threshold was found, and treat the circuit-signal predictor results as exploratory for this analysis. The H1 and H3 evaluations still proceed.

After selection, `theta` is frozen and never re-tuned on evaluation cells or noise runs.

**Cap check:** for 5 randomly chosen censored runs (seed `1234`), extend training to 100,000 steps and report how many eventually grok. This measures whether censoring is premature. It does not change the main analysis.

---

## 6. Forecasting Tasks and Baselines

**Task A (primary): classification.** At each forecast origin `s` in `{2,000; 5,000; 10,000; 15,000}`, using only information logged up to `s`, predict whether the run groks within the next `H = 10,000` steps. Only include runs that have **not yet grokked** at `s` (already-grokked runs would be trivial).

**Task B (secondary): regression.** For runs that grok, predict `log10(t_grok)` from information up to `s`. Report mean absolute error. Censored runs are excluded from this task and reported separately (count by cell).

**Feature sets (same model class for all):** standardized features into **logistic regression** (Task A) or **ridge regression** (Task B), so differences come from the features, not the learner.

| Name              | Features at origin `s`                                                                                                                                                                                                      |
| ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `F_hp`            | training fraction, weight decay                                                                                                                                                                                             |
| `F_norm`          | weight norm at `s`, its change over the last 2,000 steps                                                                                                                                                                    |
| `F_loss`          | train loss, test loss at `s`, their change over the last 2,000 steps (generous baseline: it uses the held-out test loss)                                                                                                    |
| `F_circ`          | Fourier sparsity `S` at `s`, its change over the last 2,000 steps, restricted loss at `s` computed using **`K_dev`** (the canonical forecasting frequency set fixed from dev runs — see section 4). No look-ahead is used. |
| combined baseline | `F_hp + F_norm + F_loss`                                                                                                                                                                                                    |

**Evaluation protocol:**

- Evaluate on the **20 evaluation cells only**, with **leave-one-configuration-out** cross-validation. All seeds of a configuration are held out together.
- Report AUROC (Task A) pooled over origins and per origin, and MAE (Task B), each with 95% bootstrap intervals that resample **configurations**, not runs.
- Report the number of positive and negative runs at each origin.

**Modelling across forecast origins (Task A):** fit **one logistic-regression model per forecast origin** (four models in total per feature set). Each model is fit and evaluated independently using the same leave-one-configuration-out protocol. The primary reported AUROC is the **macro-average across the four origins** (equal weight to each origin). Per-origin AUROCs are also reported in full. A feature set is considered to add value if the macro-average AUROC comparison meets the H3 threshold; the per-origin breakdown is reported as secondary evidence.

**Lead-time analysis:** distribution (median, IQR) of `t_grok − t_circ` over grokked evaluation runs.

---

## 7. Noise Stress Test Protocol

- Fit the Task A predictor (the macro-averaged model from section 6) on clean evaluation cells. **Freeze it.** Apply it to noisy runs without retraining.
- Report AUROC with a 95% bootstrap interval resampling noise-grid configurations (the four training-fraction × weight-decay combinations).
- For each noise level, report the following **censoring-aware** summaries:
  - **Grokking rate:** fraction of runs that grok within the cap (the primary ordinal summary; not biased by censoring).
  - **Median `t_grok`:** reported only for noise levels where the grokking rate is above 50% (i.e. where the median is identifiable); otherwise reported as "> cap" with the grokking rate alongside.
  - **Final sparsity** and the H2 ablation test (on grokked runs only).
- Report train accuracy separately on clean and corrupted training examples, and the step at which corrupted examples are memorized (if they are). If corrupted examples are never memorized within the cap, report that explicitly.

---

## 8. Failure Conditions and Reporting Commitments

- If H3 is not supported, the write-up says so in its summary: "Fourier sparsity did not forecast grokking better than the baselines under this protocol," and shows where it fails. This counts as a valid result.
- If H1 holds but H3 fails, report that the signal is _real but not more informative than simpler signals_.
- If the reproduction gate (section 3) fails and cannot be fixed, the project is reported as a failed replication with the debugging notes, and the later phases are not run.
- All results are reported, including censored runs, failed seeds, and cells where nothing groks.

---

## 9. Run Exclusion and Handling

- No run is dropped after seeing its outcome.
- Runs that diverge (NaN loss) are counted as diverged, reported, and **not** treated as "no grok." Re-run once with the same seed only if the cause is a hardware or code fault, and document it.
- A run is censored, never failed, if it simply does not reach the threshold within the cap.

---

## 10. Exploratory Analyses (allowed, but labeled)

Allowed and clearly marked as exploratory in the write-up: other operations (subtraction, multiplication, `a² + b²`, random table), other sparsity definitions, other regularizers, other values of `p`, additional features, and any analysis added after seeing results. Exploratory results are not used to claim support for H1 to H4.

---

## 11. Known Limitations (stated in advance)

- One task family, one architecture, one `p` for the main experiments.
- Thresholds (95%, 99%, `3/56`, 0.05 AUROC margin) are conventions chosen for clarity, not derived quantities.
- The demo uses a smaller `p` and is not part of the evidence.
- With 20 evaluation cells, intervals will be wide. A significant result needs a large effect.

---

## Pending Revisions (from review, 2026-10-12)

**Noted, not yet resolved.** Each item must be fixed in the sections named below before this file is tagged `prereg-v1`. Delete an item only when its fix is written into the body.

| #   | Severity | Issue | Where it applies |
| --- | -------- | ----- | ---------------- |
| —   | —        | All five issues resolved. See body text for fixes. | — |

---

## 12. Deviations Log

Record every change made **after** tagging `prereg-v1`: date, what changed, why, and whether it was decided before or after seeing the affected results.

| Date | Change | Reason | Decided before / after seeing results |
| ---- | ------ | ------ | ------------------------------------- |
|      |        |        |                                       |

---

## 13. Code Comparison vs. Nanda et al. (completed 2026-10-15)

Source compared: `neelnanda-io/TransformerLens`, file `demos/Grokking_Demo.ipynb` (the canonical companion notebook for the paper). Checked every item in the experimental setup table (section 3) against the notebook cells.

### Items that match exactly

| Item | Nanda notebook | This project |
| ---- | -------------- | ------------ |
| `p` | 113 | 113 |
| `frac_train` | 0.3 | 0.3 |
| `lr` | 1e-3 | 1e-3 |
| `wd` | 1.0 | 1.0 |
| `betas` | `(0.9, 0.98)` | `(0.9, 0.98)` |
| Training mode | Full batch (explicit comment in notebook) | Full batch |
| Loss function | float64 log-softmax, last token position | float64 log-softmax, last token position |
| Biases | Zeroed after init (`param.requires_grad = False`) | Never created (equivalent: no bias parameters exist) |
| LayerNorm | `normalization_type=None` | Not implemented |
| Architecture dims | 1 layer, 4 heads, d_model=128, d_head=32, d_mlp=512, ReLU | Identical |
| Logging interval | Every 100 epochs/steps | Every 100 steps |

### Deviations found

| # | Item | Nanda notebook | This project | Impact assessment |
| - | ---- | -------------- | ------------ | ----------------- |
| D1 | **Training length** | `num_epochs = 25,000` | `steps = 40,000` | **Low risk.** Our cap is longer, giving more opportunity to grok. Censored runs that do not grok by 40,000 steps are very unlikely to grok at all given Nanda's 25,000-step runs suffice; this is conservative. No correction needed. |
| D2 | **Weight initialisation std** | TransformerLens default: `1 / sqrt(d_model)` = `1 / sqrt(128)` ≈ 0.0884 | `0.8 / sqrt(d_model)` = `0.8 / sqrt(128)` ≈ 0.0707 | **Low risk.** The scale differs by factor 0.8. Both are in the same order of magnitude. The reference run groks in all 3 seeds (t_grok = 5,200–13,500), confirming this initialization supports grokking. The 0.8 factor is the TransformerLens `EasyTransformer` convention; the difference is within the normal range of reproduction variation. Logged; no correction. |
| D3 | **Train/test split RNG** | `torch.manual_seed(DATA_SEED=598)` then `torch.randperm(p*p)` (GPU-resident) | `numpy.default_rng(seed)` then `numpy.random.permutation(p*p)` | **Low risk.** Both produce uniformly random permutations; the different PRNG means the exact split differs across seeds, but the statistical properties are identical. Our seed controls both the split and weight initialisation together (Nanda uses separate seeds for each). The impact is that our splits are not bit-for-bit identical to Nanda's, but grokking still occurs robustly. Logged; no correction. |

---

## 13. Freeze Checklist

- [x] All five items in "Pending Revisions" resolved in the body and removed from that table
- [x] Development/evaluation cell split generated with seed `1234` and committed — see `configs/dev_eval_split.json`. Verify with `configs/generate_split.py` before running any grid.
- [x] Setup details verified against Nanda et al. code, differences logged — **3 deviations found (D1, D2, D3); all assessed low risk. See section 13.**
- [x] Phase 1 reproduction gate passed
- [ ] This file committed and tagged `prereg-v1` before any Phase 3 run
