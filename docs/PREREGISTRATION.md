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

- **Supported if:** at the final checkpoint of grokked runs, projecting out the key frequencies from the embedding reduces test accuracy by **at least 50 percentage points**, while projecting out the same number of random frequencies (average over 20 random draws) reduces it by **less than 5 percentage points**, in **at least 90%** of grokked runs.
- Restricted and excluded loss (Nanda et al.) are reported as secondary evidence, not as a pass/fail criterion.

### H3: Circuit signals beat the baselines on held-out configurations (main hypothesis)

- **Supported if:** on the classification task (section 6), the circuit feature set `F_circ` achieves an AUROC higher than the **best single baseline** (`F_hp`, `F_norm`, `F_loss`) by **at least 0.05**, with a 95% bootstrap interval for the difference (resampling configurations) that **excludes 0**, **and** adding `F_circ` to the combined baseline (`F_hp + F_norm + F_loss`) improves AUROC with a 95% interval that excludes 0.
- Both conditions are required. Failing either means H3 is **not supported**.

### H4: Moderate noise delays grokking, high noise prevents it, and the predictor transfers

- **Supported if:** (a) median `t_grok` increases monotonically (allowing one non-monotone step) with noise level in the noise grid, (b) there is at least one noise level at which fewer than half of runs grok within the cap, and (c) the frozen predictor from the clean grid (no retraining) achieves a noisy-run AUROC whose **95% interval lower bound is above 0.5**.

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

**Key frequencies:** at the final checkpoint of a run, the set of frequencies with `e_k >= 3/56` (three times the uniform share). Report the count per run.

**Circuit-formation step `t_circ`:** first logged step with `S >= theta`, where `theta` is chosen by the procedure in section 5.

**Lead time:** `t_grok − t_circ` (only for runs that grok and reach `theta`).

**Weight norm:** sum of squared weights over all parameters.

---

## 5. Grid, Splits, and Threshold Selection

**Main grid:** training fraction `{0.1, 0.2, 0.3, 0.4, 0.5, 0.7}` x weight decay `{0, 0.1, 0.3, 1.0, 3.0}` = 30 cells, 3 seeds each = 90 runs.

**Noise grid:** training fraction `{0.3, 0.5}` x weight decay `{0.3, 1.0}` x label noise `{0%, 1%, 2%, 5%, 10%, 20%}`, 3 seeds each = 72 runs. Noise replaces a training label with a uniformly random _different_ label, on a fixed random subset of training examples chosen per seed. Test labels stay clean. The 0% cells reuse the main-grid runs.

**Configuration split (fixed now):** use random seed `1234` to choose **10 of the 30 main-grid cells as the development set**. The other **20 cells are the evaluation set**. Record the chosen cells in the repo before any run starts.

**Choosing `theta`:** only from development cells. Candidates `{0.3, 0.4, 0.5, 0.6, 0.7}`. Pick the value that maximizes the median lead time **subject to** a false-signal rate of at most 10% (a false signal = a run that crosses `theta` but never groks within the cap). Ties go to the higher `theta`. After this, `theta` is frozen. It is never tuned on evaluation cells or noise runs.

**Cap check:** for 5 randomly chosen censored runs (seed `1234`), extend training to 100,000 steps and report how many eventually grok. This measures whether censoring is premature. It does not change the main analysis.

---

## 6. Forecasting Tasks and Baselines

**Task A (primary): classification.** At each forecast origin `s` in `{2,000; 5,000; 10,000; 15,000}`, using only information logged up to `s`, predict whether the run groks within the next `H = 10,000` steps. Only include runs that have **not yet grokked** at `s` (already-grokked runs would be trivial).

**Task B (secondary): regression.** For runs that grok, predict `log10(t_grok)` from information up to `s`. Report mean absolute error. Censored runs are excluded from this task and reported separately (count by cell).

**Feature sets (same model class for all):** standardized features into **logistic regression** (Task A) or **ridge regression** (Task B), so differences come from the features, not the learner.

| Name              | Features at origin `s`                                                                                                   |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `F_hp`            | training fraction, weight decay                                                                                          |
| `F_norm`          | weight norm at `s`, its change over the last 2,000 steps                                                                 |
| `F_loss`          | train loss, test loss at `s`, their change over the last 2,000 steps (generous baseline: it uses the held-out test loss) |
| `F_circ`          | Fourier sparsity `S` at `s`, its change over the last 2,000 steps, restricted loss at `s`                                |
| combined baseline | `F_hp + F_norm + F_loss`                                                                                                 |

**Evaluation protocol:**

- Evaluate on the **20 evaluation cells only**, with **leave-one-configuration-out** cross-validation. All seeds of a configuration are held out together.
- Report AUROC (Task A) pooled over origins and per origin, and MAE (Task B), each with 95% bootstrap intervals that resample **configurations**, not runs.
- Report the number of positive and negative runs at each origin.

**Lead-time analysis:** distribution (median, IQR) of `t_grok − t_circ` over grokked evaluation runs.

---

## 7. Noise Stress Test Protocol

- Fit the Task A predictor on clean evaluation cells. **Freeze it.** Apply it to noisy runs without retraining.
- Report AUROC with a bootstrap interval resampling configurations.
- For each noise level, report: grokking rate, median `t_grok` among grokked runs, final sparsity, and the ablation test (H2 criterion) on grokked runs.
- Report train accuracy separately on clean and corrupted training examples, and the step at which corrupted examples are memorized (if they are).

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

| #   | Severity     | Issue                                                                                                                                                                                                            | Where it applies                                  |
| --- | ------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------- |
| 1   | **Critical** | Forecasting features must use no frequencies selected from future checkpoints. Currently the key-frequency set is defined at the final checkpoint, and `F_circ` uses restricted loss, which depends on that set. | Section 4 (key frequencies), Section 6 (`F_circ`) |
| 2   | **Critical** | Improve the causal-ablation controls so they account for differences in the energy removed. Key frequencies carry more energy than random ones, so the random control must be matched.                           | Section 2 (H2 criterion)                          |
| 3   | High         | Define the denominator of the false-signal rate, and say what happens if no `theta` candidate qualifies.                                                                                                         | Section 5 (choosing `theta`)                      |
| 4   | High         | Use a censoring-aware analysis for the label-noise hypothesis, and define the highest-noise criterion precisely.                                                                                                 | Section 2 (H4), Section 7                         |
| 5   | High         | Specify how the four forecast origins are modeled (separate models vs. one pooled model) and how they are summarized.                                                                                            | Section 6 (Task A, evaluation protocol)           |

---

## 12. Deviations Log

Record every change made after tagging `prereg-v1`: date, what changed, why, and whether it was decided before or after seeing the affected results.

| Date | Change | Reason | Decided before / after seeing results |
| ---- | ------ | ------ | ------------------------------------- |
|      |        |        |                                       |

---

## 13. Freeze Checklist

- [ ] All five items in "Pending Revisions" resolved in the body and removed from that table
- [ ] Development/evaluation cell split generated with seed `1234` and committed
- [ ] Setup details verified against Nanda et al. code, differences logged
- [ ] Phase 1 reproduction gate passed
- [ ] This file committed and tagged `prereg-v1` before any Phase 3 run
