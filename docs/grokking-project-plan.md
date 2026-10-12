# Project: Can We Predict Grokking from the Weights?

**Version 2 (revised after review).** A small-scale mechanistic interpretability and training-dynamics project. A one-layer transformer learns modular addition: it memorizes first, then suddenly generalizes. Nanda et al. (2023) already showed that a Fourier-based circuit forms _before_ test accuracy jumps. This project reproduces that quickly, then asks a new, falsifiable question.

---

## 1. The Research Question

> **Across hyperparameters and label noise, can early Fourier-circuit signals in the weights forecast whether and when a network will grok, better than simple baselines?**

### What is replication vs. what is new

| Part                                                                   | Status                                       |
| ---------------------------------------------------------------------- | -------------------------------------------- |
| Grokking curve, Fourier circuit, restricted/excluded loss on one setup | **Replication** (Nanda et al.). Keep it fast |
| Forecasting grokking time across a grid of configurations              | **New** (the main contribution)              |
| Comparison against baselines (weight norm, hyperparameters alone)      | **New**, and what makes the claim honest     |
| Robustness of the circuit and the predictor under label noise          | **New / less explored**                      |
| Other operations (subtraction, multiplication)                         | Optional extension, partly known already     |

### Hypotheses (each can be wrong)

- **H1:** A Fourier-sparsity signal crosses a threshold before test accuracy does, consistently across configurations.
- **H2:** The key frequencies are _causally_ used: removing them destroys accuracy, removing the same number of random frequencies does not.
- **H3:** A predictor using early circuit signals beats (a) a hyperparameters-only predictor and (b) a weight-norm-only predictor on **held-out configurations**.
- **H4:** Moderate label noise delays grokking but the circuit still forms. Above some noise level it never forms.

**A negative result is acceptable.** If H3 fails, report that sparsity does not forecast better than the baselines, and show where it breaks. That is still a finding.

---

## 2. Background Reading

| Paper                                                                                           | Why                                                                                                         |
| ----------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Power et al., 2022, _Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets_ | Original discovery                                                                                          |
| Nanda et al., 2023, _Progress Measures for Grokking via Mechanistic Interpretability_           | Main reference: Fourier circuit, three stages (memorization, circuit formation, cleanup), progress measures |
| Liu et al., 2022, _Omnigrok_                                                                    | Role of weight norm and initialization                                                                      |
| Zhong et al., 2023, _The Clock and the Pizza_                                                   | Different algorithms can emerge for the same task                                                           |

Also read the released code of Nanda et al. and compare it to your implementation line by line before running experiments.

---

## 3. Experimental Setup

Match the Nanda et al. setup as closely as possible. Architecture details matter, because small changes can change which algorithm the network finds. Verify each item against their released code.

**Task:** predict `(a + b) mod p`, `p = 113`. Input sequence `[a, b, =]`, predict at the last position.

**Data:** all `p²` = 12,769 pairs, random split, **30% train / 70% test**.

**Model (one-layer transformer):**

- `d_model = 128`, 4 attention heads (`d_head = 32`), `d_mlp = 512`
- **ReLU** activation in the MLP
- **Learned positional embeddings**
- **Untied** embedding and unembedding matrices
- No LayerNorm, no biases

**Optimizer:** AdamW, `lr = 1e-3`, `weight_decay = 1.0`, `betas = (0.9, 0.98)`, full-batch training.

**Length:** about 30k to 40k steps, but confirm against their code. Log every 100 steps and save checkpoints every 500 steps (denser around the transition once you know where it is).

**Items to verify against the original code:** initialization scale, how batches are handled, exact number of steps, how train/test splits are seeded, any gradient clipping.

**Compute:** a run is small, but measure actual time per run in Phase 1 before planning the grid. Expect minutes on a GPU and longer on CPU.

---

## 4. Metrics (define these _before_ running the grid)

| Metric                          | Definition                                                                                                                                              |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Memorization step `t_mem`       | First step with train accuracy > 99% (see noise note in Phase 5)                                                                                        |
| Grokking step `t_grok`          | First step with test accuracy > 95%, or **censored** if not reached by the step cap                                                                     |
| Grokking delay                  | `t_grok − t_mem`                                                                                                                                        |
| Fourier sparsity                | One fixed definition, chosen up front (e.g. top-k energy fraction of the embedding FFT, or a Gini-style measure). Do not change it after seeing results |
| Circuit-formation step `t_circ` | First step where sparsity exceeds a threshold `θ` (set on a development subset, see Phase 4)                                                            |
| Lead time                       | `t_grok − t_circ`                                                                                                                                       |
| Restricted loss                 | Test loss using only the key-frequency components in the logits                                                                                         |
| Excluded loss                   | Test loss with the key-frequency components removed from the logits                                                                                     |
| Weight norm                     | Sum of squared weights (baseline signal)                                                                                                                |

Note: Fourier sparsity is a **correlational** signal. It shows the weights look Fourier-like, not that the model uses those frequencies. That is why the causal checks in Phase 2 are required, not optional.

---

## 5. Phases

### Phase 0: Setup, Reading, and Pre-registration (2 days)

**Goal:** Environment ready, plan locked before any results can bias it.

- Create the repo, pin library versions, fix seeds.
- Read the four papers and the Nanda et al. code. Write a one-page summary.
- **Pre-register in a short file** (`PREREGISTRATION.md`): the hypotheses, metric definitions, thresholds-selection procedure, the grid, the step cap, the baselines, and what would count as failure.

**Done when:** the pre-registration file is committed, and you can explain in five sentences why test accuracy jumps late.

---

### Phase 1: Faithful Reproduction (2 to 3 days)

**Goal:** See the three stages with your own code, matching Nanda et al.

- Implement dataset, model (with the details in section 3), training loop, logging.
- Log train/test loss and accuracy and weight norm. Plot with a log-x axis.
- Measure time per run.

**Deliverable:** one figure showing memorization, a plateau, and a late test-accuracy jump.

**Done when:** train accuracy reaches ~100% early and test accuracy reaches >95% much later, in at least 3 seeds.

**If grokking doesn't appear:** first check implementation differences against their code (positional embeddings, untied matrices, ReLU, initialization), then weight decay, training fraction, and training length.

---

### Phase 2: Mechanism Verification (3 to 4 days)

**Goal:** Show that the Fourier circuit exists _and is causally used_, then lock the measurement tools.

- **Embedding FFT:** FFT of the embedding matrix along the token axis. Compute the norm per frequency (about 56 non-zero frequencies for `p = 113`).
- **Key frequencies:** identify the few dominant ones in the final model.
- **Required causal checks:**
  1. **Restricted and excluded loss** (as in Nanda et al.): restricted should stay low, excluded should become high after grokking.
  2. **Ablation:** project out the key frequencies, then measure test accuracy (expect a collapse). Do the same with an equal number of random frequencies (expect little change).
  3. Run both checks at several checkpoints, not only at the end, to see when the circuit becomes causally used.
- **Sparsity over time:** compute your fixed sparsity metric at every checkpoint.

**Deliverables:** frequency bar plot before vs. after grokking; sparsity, restricted loss, excluded loss and accuracy over training; ablation table.

**Done when:** you can state, for the reference run, when the circuit forms, when it is causally used, and when test accuracy rises, with evidence for each.

---

### Phase 3: Build the Run Dataset (3 to 4 days)

**Goal:** Produce many runs with metric time series, to be forecast in Phase 4.

- Grid: **training fraction** `{0.1, 0.2, 0.3, 0.4, 0.5, 0.7}` x **weight decay** `{0, 0.1, 0.3, 1.0, 3.0}`, at least 3 seeds per cell.
- For every run, save the time series of: train/test accuracy and loss, weight norm, Fourier sparsity, restricted and excluded loss (cheaper to compute on a subset of checkpoints if needed).
- Use a fixed step cap. Mark runs that never reach the threshold as **censored**, not as `t_grok = cap`.
- Save everything to tidy CSV/Parquet files, one row per run and per checkpoint.

**Deliverable:** heatmaps of grokking time, final test accuracy, and final sparsity, plus the raw dataset.

**Done when:** you have a clear map of where grokking occurs, with seed spread shown.

---

### Phase 4: The Predictor (main result) (4 to 5 days)

**Goal:** Test H3 honestly.

- **Split by configuration, not by run.** Choose `θ` and any model settings on a development set of configurations. Evaluate on held-out configurations (e.g. leave-one-configuration-out). Seeds from the same configuration must never be split across train and test.
- **Tasks:**
  1. _Classification:_ given signals up to step `s`, will this run grok within the next `H` steps? (report AUROC)
  2. _Regression:_ predict `t_grok`. Treat censored runs properly (survival-style analysis or report them separately).
  3. _Lead time:_ `t_grok − t_circ` across runs, with a distribution plot.
- **Baselines (all required):**
  - Hyperparameters only (training fraction, weight decay)
  - Weight norm only
  - Train/test loss curves only (what you could see without opening the model)
  - Optionally, restricted loss alone
- **Report:** confidence intervals across configurations, and where the predictor fails.

**Done when:** you can say, with numbers, whether Fourier sparsity adds forecasting power over each baseline, or that it does not.

---

### Phase 5: Label-Noise Stress Test (3 days)

**Goal:** Test H4 and check whether the predictor survives distribution changes.

- Corrupt a fraction of **training labels**: `{0%, 1%, 2%, 5%, 10%, 20%}`. Always evaluate on **clean** test labels.
- Report train accuracy separately on the clean and the corrupted training examples. Define `t_mem` on the clean examples, and report when (or whether) the noisy ones are memorized.
- Measure grokking time, final accuracy, sparsity, and the causal checks vs. noise level.
- Run the predictor from Phase 4 **without retraining** on noisy runs. Does it still work?

**Question to answer:** is there a noise threshold above which the circuit never forms, and does the predictor detect that early?

---

### Phase 6 (Optional): Other Operations (3 days)

**Goal:** Check whether the story is specific to addition. Only do this if time allows.

- Subtraction (non-commutative), multiplication mod `p` (structure is hidden), `a² + b²`, and a random lookup table as a no-structure control.
- For each: grokking curve, embedding FFT, restricted/excluded loss, and a "same / different / none" verdict.
- Be careful with claims: parts of this are already known, so frame it as a check, not a discovery.

---

### Phase 7: Interactive Demo (3 to 4 days)

**Goal:** A deployable proof people can play with.

- **Hugging Face Space (Gradio).** Train live on CPU with a smaller `p` (e.g. 53 or 67) so a run finishes in seconds.
- **Caveat:** a smaller `p` can change grokking dynamics and the number of key frequencies, so check that the demo model still groks, and label clearly that the demo uses a different `p` from the main experiments.
- Controls: training fraction, weight decay, label noise, "Train".
- Outputs: live curves, frequency bar plot, sparsity over time, and a message such as "circuit formed at step X, test accuracy rose at step Y."
- Include the precomputed phase-diagram heatmaps from the real experiments, and a hard step cap with a fallback of stored runs so the Space never times out.

---

### Phase 8: Write-up and Release (3 to 4 days)

**Goal:** Make the work reusable and clearly scoped.

- **README:** the question, three key figures, how to reproduce, limitations.
- **Short report (4 to 6 pages):** question, setup, reproduction, causal checks, predictor results vs. baselines, noise results, limitations.
- State plainly: _this is a small-scale study of one task family; the reproduction part is not novel; the contribution is the forecasting test across configurations._
- Ship configs, seeds, and result files so every figure regenerates with one command.

---

## 6. Timeline

| Week | Phases                            |
| ---- | --------------------------------- |
| 1    | 0, 1, 2                           |
| 2    | 3                                 |
| 3    | 4, 5                              |
| 4    | 7, 8 (and Phase 6 if time allows) |

About 4 weeks part-time. If short on time, the minimum complete project is Phases 0 to 4 plus the write-up.

---

## 7. Risks and Mitigations

| Risk                                                 | Mitigation                                                                                                  |
| ---------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Grokking doesn't appear                              | Re-check architecture details against the original code first, then weight decay, fraction, training length |
| Architecture differences change the algorithm        | Match ReLU, learned positional embeddings, untied embeddings; verify with their code                        |
| Sparsity looks informative only in hindsight         | Pre-register metric and threshold procedure; evaluate on held-out configurations                            |
| Data leakage between seeds of the same configuration | Split by configuration                                                                                      |
| Censored runs treated as real values                 | Mark as censored; use survival-style handling or report separately                                          |
| High variance across seeds                           | At least 3 seeds per cell, report spread and confidence intervals                                           |
| Predictor only beats weak baselines                  | Include hyperparameters-only and weight-norm baselines                                                      |
| Grid too slow                                        | Measure run time first; reduce the grid or use fewer checkpoints, not shorter training                      |
| Demo times out or behaves differently at smaller `p` | Step cap, stored fallback runs, clear label of the `p` used                                                 |
| Over-claiming                                        | Separate "replication" from "new" in the README and report                                                  |

---

## 8. Repo Structure

```
grokking/
├── README.md
├── PREREGISTRATION.md
├── requirements.txt
├── configs/            # one YAML per experiment
├── src/
│   ├── data.py         # dataset, split, noise injection
│   ├── model.py        # one-layer transformer (ReLU, learned pos., untied)
│   ├── train.py        # training loop, checkpointing, logging
│   ├── fourier.py      # FFT, sparsity, key frequencies
│   ├── causal.py       # ablation, restricted/excluded loss
│   ├── sweep.py        # grid runs
│   └── predict.py      # forecasting and baselines
├── notebooks/          # exploration and figures
├── results/            # CSVs and figures
├── app.py              # Gradio demo
└── report/
```

---

## 9. Deliverables Checklist

- [ ] `PREREGISTRATION.md` committed before the grid runs (Phase 0)
- [ ] Grokking curve matching Nanda et al. (Phase 1)
- [ ] Frequency plot, sparsity-over-time, restricted/excluded loss, ablation table (Phase 2)
- [ ] Run dataset and phase-diagram heatmaps (Phase 3)
- [ ] Predictor results vs. all baselines, on held-out configurations (Phase 4)
- [ ] Noise stress test, including the predictor without retraining (Phase 5)
- [ ] Optional: other-operations comparison (Phase 6)
- [ ] Live demo on Hugging Face Spaces (Phase 7)
- [ ] README and short report with an honest "replication vs. new" statement (Phase 8)

---

## 10. Stretch Ideas

- Compare weight-decay grokking with other regularizers (dropout, L1).
- Check whether the number of key frequencies changes with `p` or model size.
- Separate the "circuit formation" and "cleanup" phases using weight norm alongside sparsity.
- Test whether initializing from a model trained on a related operation speeds up grokking.
