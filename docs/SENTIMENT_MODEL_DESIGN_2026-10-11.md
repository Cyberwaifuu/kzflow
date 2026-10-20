# Sentiment model: design, feasibility plan and selection rule (2026-10-11)

**Status: checkpoint 1 reviewed by the author on 2026-10-11.** Nothing here has been trained or cross-validated. The selection rule (code: `scripts/sentiment_select.py`) was accepted with two changes (§5) and is committed before any CV result is seen. The fine-tuning configuration was fixed a priori by the author on 2026-10-13, after the feasibility measurement and before any CV result (§6). Items marked **Author** are open decisions.

## 1. Target

| item | decision |
|---|---|
| label | `label_sentiment` ∈ {-1, 0, +1} of on-topic documents (`"off_topic"` not in `label_topic`) |
| document score | S = P(+1) - P(-1), from corrected probabilities (§4); S ∈ [-1, 1] is the expected label |
| used for | daily series per layer, weighted by the **final** relevance classifier's `p_on_topic` (never v0) |
| training data, dry run | gold + recall on-topic (the 233 documents); code validation only, no model is selected |
| training data, final | gold + recall + wave 2 on-topic, after wave 2 ends; final CV, selection and training happen only then |

## 2. Units, folds, groups

| item | decision |
|---|---|
| parallel documents | two units (kz half, ru half), same label, same group; both train; the document's S is the **ru half** (as relevance `par=ru` and the embedding store) - fixed, not selected |
| outer CV | `StratifiedGroupKFold`, 5 folds, seed 42 |
| strata | sentiment label x label source x layer; a cell < 5 merges with the same label from another source in the same layer, else with the neutral label of the same source and layer |
| groups | near-duplicate groups (`relevance_v0.NEAR_DUP_GROUPS` for the dry run; recomputed over all labelled documents before the final CV, char-5-gram Jaccard >= 0.8 as pre-check I) and parallel halves |
| inner CV | LR models: 5-fold group-aware inner CV of the training fold - fits the temperature (§4) |
| validation split | neural models: one of 7 group-aware splits of the training fold - BiLSTM early stopping and the temperature of both neural models |
| class weighting | `balanced` on the training fold (n / (k * n_c)), every model |
| evaluation weights | never in training. Primary metric unweighted over all labelled on-topic documents; the calibration guard G2 is design-weighted within each sampling frame (§5) |

## 3. Models (all compared; ИПР: Transformer vs LSTM)

Hyperparameters are fixed in advance; nothing is tuned (no nested search).

| name | model | fixed settings |
|---|---|---|
| `tfidf_lr` | TF-IDF + multinomial LR (baseline) | word 1-2 + char_wb 3-5, min_df 2, sublinear (as relevance M1); LR C = 1.0, lbfgs, `class_weight="balanced"` |
| `e5_lr` | frozen encoder + multinomial LR | e5-small @614241f6, `"query: "`, 512 tokens (variant b) - the embedding store; StandardScaler -> LR C = 1.0, balanced |
| `bilstm` | BiLSTM | as relevance M2: frozen XLM-R input embeddings (fp16), BiLSTM 1 layer, hidden 128/direction, dropout 0.3, masked mean+max pooling -> 3 logits; Adam 1e-3, batch 32, <= 30 epochs, patience 4 on validation loss; weighted CE |
| `mbert_ft` | fine-tuned mBERT (plan of the earlier report) | `google-bert/bert-base-multilingual-cased` @3f076fdb; AdamW lr 2e-5, weight decay 0.01, linear schedule with 10 % warm-up, 4 epochs (no early stopping), effective batch 16 (micro-batch 4 x accumulation 4), weighted CE, seed 42; max length 512; all transformer layers fine-tuned; input embeddings frozen to fit memory (85.6 M of 177.9 M parameters trained); gradient checkpointing (§6, decision 2026-10-13) |
| `xlmr_ft` | fine-tuned XLM-R base | `FacebookAI/xlm-roberta-base` @e73636d4; same protocol as `mbert_ft`: max length 512; all transformer layers fine-tuned; input embeddings frozen to fit memory (85.6 M of 278.0 M parameters trained); gradient checkpointing |

No keyword features, channel, layer, date or source enter any model (as relevance v0).

## 4. Probabilities

1. The class-weighted model gives q_c. The class weighting is undone analytically: p_c ∝ q_c / w_c (renormalised).
2. One temperature T on the logits of step 1, fitted by log-loss on the inner OOF (LR) or the validation split (neural). Nothing else is fitted.
3. S = p(+1) - p(-1). Decisions for recall and F1 use argmax of q (the class-weighted model), so the minority classes are not suppressed by step 1.

## 5. Selection rule (code: `scripts/sentiment_select.py`)

| part | rule |
|---|---|
| primary | out-of-fold MSE(S, y), unweighted, all labelled on-topic documents; lower is better. S is the expected label, and MSE is the proper score for an expectation: it rewards calibration and discrimination together |
| G0 skill | beats the constant "mean label of the training fold": upper bound of the paired 95 % bootstrap CI of the MSE difference < 0 |
| G1 recall | recall(+1) >= 0.50 and recall(-1) >= 0.50 on argmax of q |
| G2 calibration | per cell sampling frame x layer, for the frames gold (Frame G weights 1/π) and wave 2 (weights of the wave-2 sample key): calibration-in-the-large Σw(S - y)/Σw with the frame's design weights; \|value\| <= 0.05 or its 95 % CI contains 0. The unweighted value and CI are reported alongside and do not decide. The recall frame is reported unweighted and is not part of G2 |
| winner | eligible model (G0-G2) with the lowest MSE(S) |
| tie | an eligible model whose paired-CI lower bound of MSE(model) - MSE(winner) is <= 0 is indistinguishable; among the winner and those, the cheapest and simplest is selected: fewer v5 scoring hours, then `tfidf_lr` < `e5_lr` < `bilstm` < `mbert_ft` < `xlmr_ft` |
| none eligible (fallback) | if no model passes G1/G2: the model with the lowest MSE(S) among those passing G0, flagged for the decision; if no model passes G0: no selection, author decides |
| bootstrap | B = 1000, seed 42, groups resampled whole within strata (label x source), as relevance v0 |
| reported, not deciding | macro-F1, per-class recall/precision, multiclass Brier, calibration slope, CITL by language; Transformer vs LSTM (ИПР): paired CIs of MSE(S) and macro-F1 differences of each fine-tuned transformer against BiLSTM |

Accepted by the author on 2026-10-11: thresholds 0.50 and 0.05, the parsimony tie-break and the unweighted primary metric; changed at the same review: G2 design-weighted per frame and the fallback above.

## 6. Fine-tuning feasibility (measured before any training)

Command (machine otherwise idle; each configuration runs as its own process; a configuration whose static estimate - weights + gradients + AdamW states + process base - exceeds free memory minus a margin is recorded as not fitting and not started):

```
$env:HF_HUB_OFFLINE = "1"; venv\Scripts\python scripts\sentiment_finetune.py feasibility
```

Grid: mBERT and XLM-R x {all layers trained, embeddings frozen, embeddings + lower 6 layers frozen} at 256 tokens; embeddings frozen with gradient checkpointing at 256; embeddings frozen at 512 with and without checkpointing; embeddings + 6 frozen with checkpointing at 512. Micro-batch 4 x accumulation 4. Labels are random (seeded); no metric is computed. Output: `logs/sentiment/feasibility.json` - peak working set and private bytes per phase, seconds per training document, seconds per inference document, and projections (epoch, outer CV of 5 folds x 4 epochs, scoring v5).

Options for the decision among A, B and D, by measured peak RAM and time (not chosen here):

| option | what it means | data leaving the machine |
|---|---|---|
| A. CPU, partial freezing | embeddings (± lower 6 layers) frozen, 256 tokens, micro-batch + accumulation, checkpointing if needed | none |
| B. CPU, full fine-tuning | all layers trained; fits only if the measured peak stays inside free RAM | none |
| ~~C. Free cloud GPU (Colab or Kaggle)~~ | **ruled out by the author on 2026-10-11**: the texts would leave the machine, which `docs/ethics_statement.md` (storage section, lines 53-55) does not allow | - |
| D. Parameter-efficient (LoRA adapters) | trains ~1 % of weights; memory ~ frozen weights | none; needs the `peft` package - acceptable if needed, under the dependency rule (§9) |

**Measured 2026-10-12** (`logs/sentiment/feasibility.json`; overnight run, code at 04a2e0c): 13 of 14 configurations; `xlmr-256-none` was not started (static estimate 4,693 MB > free 4,728 MB - 400 MB margin). Only `mbert-256-none` trains all layers: peak working set 4.1 GB at 4.3 GB free, 6.1 GB committed (paging). At 256 tokens 37.5 % of the timed mBERT units are truncated (XLM-R 25 %); at 512, 3 % (XLM-R 0 %). Timed units: 32 random labelled on-topic units, random labels.

**Decision (2026-10-13, a priori - before any CV result).** The fine-tuned candidates are `mbert-512-emb-ckpt` and `xlmr-512-emb-ckpt`: max length 512; **all transformer layers fine-tuned; input embeddings frozen to fit memory** (85.6 M of 177.9 M parameters trained for mBERT; 85.6 M of 278.0 M parameters trained for XLM-R); gradient checkpointing. Reasons: 256 tokens truncate about a third of the mBERT inputs; full mBERT fine-tuning at 256 runs at the physical memory limit with paging. Options B and D are not used. The other candidates stay as planned (`e5_lr`, `bilstm`, `tfidf_lr`).

**Deviation from the plan of the earlier report.** The earlier report planned full fine-tuning of mBERT (all parameters trained). Here, in both fine-tuned candidates, all transformer layers are fine-tuned and the input embeddings (token, position and token-type embeddings with their LayerNorm) are frozen to fit memory: 85.6 M of 177.9 M parameters trained for mBERT; 85.6 M of 278.0 M parameters trained for XLM-R. The reason is memory on this machine (8 GB, CPU only, no cloud - §6 option C). Full fine-tuning was measured only at 256 tokens: peak 4.1 GB of physical memory at 4.3 GB free, with paging. At 512 tokens it was not measured. With only the embeddings frozen and no checkpointing, 512 tokens already reached a 4.5 GB peak (6.9 GB committed). The article and the dissertation must state this deviation.

| configuration | trainable / total parameters | peak working set / committed | free at start | train s per unit | inference s per unit |
|---|---|---|---|---|---|
| `mbert-512-emb-ckpt` | 85.6 M / 177.9 M | 2.7 / 3.5 GB | 5.1 GB | 3.53 | 0.453 |
| `xlmr-512-emb-ckpt` | 85.6 M / 278.0 M | 3.3 / 4.1 GB | 5.2 GB | 2.74 | 0.387 |

**Projected compute** (projection, not measured). Final set ~ 540 on-topic documents (estimate) ~ 582 units, at the dry-run ratio 251 units / 233 documents. Fine-tuned models: per outer fold 0.8 x 582 x 6/7 ~ 399 training units (the 1/7 validation split of §2 fits the temperature), 4 epochs, 5 folds, plus inference on the validation split and the test fold. The final model trains on all units except a 1/7 validation split. Other models: wall time of the same model type in the relevance v0 CV (620 documents, 645 units, binary), as a proxy.

| step | `mbert_ft` | `xlmr_ft` |
|---|---|---|
| final outer CV | 7.9 h | 6.2 h |
| final outer CV, other candidates | `bilstm` ~ 0.6 h (relevance M2: 2,014-2,121 s), `tfidf_lr` ~ 0.5 min, `e5_lr` ~ 2 s (embeddings from the store) | |
| **final CV, all five candidates** | **~ 14.7 h** | |
| if selected: final training | 2.0 h | 1.5 h |
| if selected: v5 scoring (283,093 documents, 512 tokens) | 35.6 h | 30.4 h |
| **total if selected** | **~ 52 h** | **~ 47 h** |

v5 scoring is projected from the inference time of labelled on-topic units; v5 also holds many short comments. The same kind of projection for the relevance model gave 2.53 h against 2.33 h measured (`logs/relevance_v0/scoring_run.json`). If a non-fine-tuned model is selected, v5 scoring is short: `e5_lr` applies to the stored embeddings; `tfidf_lr` ~ 0.08 h and `bilstm` ~ 0.23 h (relevance v0 estimates).

## 7. Dry run (after checkpoint 1)

`tfidf_lr`, `e5_lr` and `bilstm` go through the full outer CV on the 233 documents. `mbert_ft` and `xlmr_ft` get a smoke run only: one fold, one epoch (projected ~ 11 and ~ 8 minutes), to validate the code; their full outer CV runs once, on the final set after wave 2 (decision 2026-10-13). Outputs: OOF probabilities, the selection-rule report and timings. The purpose is to prove the code end to end. Its numbers are not used to choose a model, a threshold or a setting. Checkpoint 2 follows it.

## 8. Open items

- Near-duplicate groups over wave 2 labels: recomputed before the final CV (§2).
- Once the final relevance classifier exists (no action now): report the share of total p_on_topic mass below p = 0.01, 0.02 and 0.05, overall and per layer, and the number of documents above each cut-off. This is the input for a possible sentiment-scoring floor in the series specification (§11), together with its bias bound. If documents below a floor are left unscored, then on any day |S_full - S_floor| <= 2 * (p mass below the floor) / (total p mass), because |S| <= 1. The bound holds day by day, so the daily maximum of that share is the binding figure.

## 9. Dependencies

Rule (2026-10-11): a new package is installed only after `pip install --dry-run` shows that no installed package (numpy, pandas, pyarrow, scipy, scikit-learn, torch, transformers) is upgraded or downgraded; exact versions are then pinned in `requirements.txt`.

| package | status | dry run 2026-10-11 |
|---|---|---|
| `statsmodels` (series estimation: ADF, KPSS, ARDL, HAC, Granger, Ljung-Box) | **installed 2026-10-12**, pinned in `requirements.txt` (`pip freeze` = 107 lines = the pins); the full test suite before and after the install: 1,872 checks in both modes, unchanged | 2026-10-11 and again before the install on 2026-10-12: only new packages - statsmodels 0.15.0, formulaic 1.2.2, interface_meta 2.0.1, patsy 1.0.3, wrapt 2.5.0; no installed package changes |
| `peft` (option D only) | acceptable if option D is chosen; same rule | not run |

## 10. Embedding store - verified 2026-10-12

Overnight run `logs/run_overnight_2026-10-12.txt` (code at 04a2e0c, clean); summary `logs/embed_store/verify.json`, all checks passed. Store: `models/embeddings_v5/v5_e5-small_b.parquet` (not in git), 283,093 rows = v5, float16, 2,000 parallel posts stored as their Russian half.

| check | result |
|---|---|
| p_on_topic recomputed from the stored float16 embeddings vs the v0 scored file | max \|Δ\| 9.9e-4 (tolerance 0.01), mean 5.0e-5, p99 3.6e-4 |
| documents crossing the v0 threshold (p = 0.2387) | **16 of 283,093**, caused by float16 rounding of the stored embeddings (the scored file was computed in float32) |
| fresh float32 re-encoding, 200 documents (10 parallel) | embeddings vs store max \|Δ\| 6.1e-5; p vs scored file max \|Δ\| 4.1e-7 |

Decision (2026-10-12): the v0 scored file `data/filtered/all_documents_v5_scored.parquet` stays the source of the wave-2 strata; nothing is recomputed from the store. The store is the input of `e5_lr` (§3).

## 11. Inputs to the series specification (recorded 2026-10-13, nothing decided)

Measured by `tests/test_sentiment_estimate.py` on the article's process, regenerated in the test with fixed seeds; no real series was used.

**ARDL order selection** (E4: S_mass with S_mass(t-1), causal lags 1..q of S_gov and S_blog, grid q ∈ 1..5, one common sample; T = 200, 100 replications). Share of replications that select the true orders (3, 1): BIC 89 %, HQIC 82 %, AIC 54 %. The article's tie rule (AIC when T >= 200) would therefore pick the criterion that is correct least often. The specification pre-registers one criterion, with this simulation as the justification, and reports the other two as robustness. The real process is unknown, so this does not make AIC wrong in general: the result holds for this process. The shares were measured at T = 200 only; our window is T = 274.

**Granger S_blog -> S_mass under the article's scenario A** (E10: β2 = 0, so S_blog does not cause S_mass, while S_gov drives both; T = 200, 300 replications, 5 % level; 95 % CI half-width <= 0.057):

| test | p = 1 | p = 2 | p = 3 | p = 4 |
|---|---|---|---|---|
| bivariate VAR (S_blog, S_mass), S_gov omitted | 0.690 | 0.577 | 0.513 | 0.487 |
| three-variable VAR (S_gov, S_blog, S_mass) | 0.580 | 0.327 | 0.037 | 0.053 |
| control: bivariate, no common driver (β1 = β2 = 0) | - | - | 0.040 | - |

Reading: the rejections come from confounding, not from a small-sample size distortion. With S_gov in the model and enough lags (p >= 3, the true lag of S_gov in S_mass), the rate is nominal at T = 200. So is the bivariate test when S_gov does not drive S_mass. The article's 66 % is matched by the bivariate test at p = 1 (0.690, 95 % CI 0.638-0.742). The article's lag order is not recorded in the repository. A three-variable VAR with too few lags (p < 3) also over-rejects: the omitted S_gov(t-3) acts like an omitted variable.

**Draft limitation wording for the article and the dissertation.** It replaces the earlier text, which attributed the 66.0 % rejection rate to small-sample size distortion.

> *Limitation (revised).* In the calibration study, the Granger test of S_blog -> S_mass rejected the null hypothesis in 66.0 % of replications under the null scenario (β₂ = 0, T = 200). An earlier version of this text attributed this rate to small-sample size distortion. A re-simulation of the same data-generating process does not support that reading. In this process S_gov drives S_blog at lag 2 and S_mass at lag 3, so S_blog(t-1) carries information on S_gov(t-3), which drives S_mass(t). In the bivariate information set {S_blog, S_mass} the hypothesis of no Granger causality is therefore false even though S_blog has no effect on S_mass: the rejections reflect an omitted common driver, not a distortion of the test's size; Granger-causality conclusions are conditional on the information set [1]. In 300 replications at T = 200 and a nominal level of 5 %, the bivariate test rejected in 69.0 % of replications at lag order p = 1 (95 % CI 63.8-74.2 %), close to the reported 66.0 %, and in 57.7 %, 51.3 % and 48.7 % at p = 2, 3 and 4. Once S_gov entered a three-variable VAR whose order covered its lag, the rejection rate fell to the nominal level: 3.7 % at p = 3 and 5.3 % at p = 4. A control process without a common driver (β₁ = β₂ = 0) gave 4.0 % for the bivariate test at p = 3. The lag order matters as much as the information set: the three-variable test still over-rejected at p = 1 and p = 2 (58.0 % and 32.7 %), and with the order selected by BIC it rejected in 57.7 % of replications. The lag order of the original calibration was not recorded, so the match at p = 1 is indicative rather than a reconstruction.
>
> [1] H. Lütkepohl, "Non-causality due to omitted variables," *Journal of Econometrics*, vol. 19, no. 2-3, pp. 367-378, 1982.

Notes on this draft (2026-10-13):

- **Interpretation is not fixed here.** Whether Granger results are read as descriptive or inferential is fixed by the specification. The closing sentence of the earlier draft is removed until then.
- **Reference [1]** is verified bibliographically (RePEc), but its content has not been read. It is therefore attached only to the general statement that Granger-causality conclusions depend on the information set.
- **The two 57.7 % figures are separate computations.** The bivariate test at p = 2 (E10, seeds 7000-7299) and the BIC-ordered three-variable VAR (E11, seeds 8000-8299) each rejected in 173 of 300 replications.

**Under-fitted VAR order (finding for the specification).** In this process, the Granger test of S_blog -> S_mass in the three-variable VAR over-rejects when the VAR order is below the longest true lag of *any* variable in the system. Here that lag is S_gov(t-3), not a lag of the variable under test: 0.580 at p = 1, 0.327 at p = 2, nominal at p >= 3 (table above). A rule "order >= longest lag under test" would not prevent the problem, because the tested blogger lag is 1.

**End-to-end comparison of test procedures for S_blog -> S_mass** (E11, 2026-10-13). Each procedure runs from order selection to the test decision. All columns use the same 300 seeds (8000-8299): the false-rejection rate (size) in scenario A (β2 = 0), and the power at β2 = 0.05, 0.20 and 0.45 (0.45 is the article's full process). Settings: T = 200, 5 % level, lag range 1..7. That range was assumed for this comparison; the specification pre-registers the actual one. Expectations were written down before each run. The size and 0.45 columns were run first, without the fixed-b and classical rows; the 0.05 and 0.20 columns and those two rows were added in a second run.

| procedure | size, β2 = 0 | power, 0.05 | power, 0.20 | power, 0.45 | expected: size / 0.05 / 0.20 |
|---|---|---|---|---|---|
| (a) three-variable VAR, order by BIC | **0.577** | 0.847 | 1.000 | 1.000 | 0.45-0.60 / 0.55-0.70 / 0.90-1.00 |
| (a) three-variable VAR, order by HQIC | **0.307** | 0.510 | 0.940 | 1.000 | 0.15-0.45 / 0.30-0.45 / 0.85-1.00 |
| (a) three-variable VAR, order by AIC | **0.137** | 0.230 | 0.870 | 1.000 | 0.05-0.20 / 0.15-0.30 / 0.85-0.98 |
| (b) three-variable VAR at the upper bound, p = 7 | **0.063** | 0.080 | 0.677 | 1.000 | 0.03-0.08 / 0.06-0.12 / 0.60-0.85 |
| (c) ARDL, HAC Wald, χ²(7) critical value | **0.173** | 0.233 | 0.807 | 1.000 | 0.06-0.15 in the first run / 0.18-0.30 / 0.75-0.92 |
| (c) ARDL, HAC Wald, fixed-b critical value, statistic without the n/(n-k) correction (Kiefer-Vogelsang as derived) | **0.123** | 0.157 | 0.717 | 1.000 | 0.15-0.25 / 0.17-0.32 / 0.75-0.92 |
| (c) ARDL, HAC Wald, fixed-b critical value, statistic with the n/(n-k) correction (as the module computes it) | **0.110** | 0.147 | 0.673 | 1.000 | 0.10-0.16 / 0.12-0.25 / 0.70-0.90 |
| (c) ARDL, classical Wald, χ²(7) (reference) | **0.083** | 0.130 | 0.720 | 1.000 | 0.06-0.10 / 0.08-0.15 / 0.65-0.85 |
| (c′) cautionary: the S_blog order is also selected by BIC, then the selected lags are tested (post-selection) | **0.127** | 0.240 | 0.950 | 1.000 | above (c) / - / - |

The ARDL rows (c) share one specification: S_mass on its own lags and the lags of S_gov, each order chosen by BIC over 1..7; S_blog lags 1..7 are always in the model, not selected, and tested jointly; n = 193. The HAC Wald statistic uses Bartlett weights with L = 4, the module's rule.

The fixed-b critical value was simulated in the test; published tables were not looked up or compared. Setup: location model with q = 7 and b = (L + 1)/n = 5/193 = 0.0259, N = 1,000, Bartlett bandwidth M = 26, 10,000 draws, seed 20261013. Result: **17.67**, against χ²(7) = 14.07 and the 14.5-16.5 expected. Two checks on the simulator: without autocovariances it gives 14.22 (40,000 draws); its kernel matches statsmodels `S_hac_simple`.

Selected orders, scenario A, out of 300:

- VAR by BIC: p = 1 in 222, p = 2 in 76, p = 3 in 2.
- VAR by HQIC: 1 in 47, 2 in 156, 3 in 97.
- VAR by AIC: 2 in 60, 3 in 223, 4 in 14, 5 in 2, 6 in 1.
- ARDL q_gov: 3 in 267, below 3 in 22, above 3 in 11.
- (c′) q_blog: 1 in 292, 2 in 5, 3 in 3.

On the full process the VAR orders differ by at most 7 per cell (BIC is identical), and the ARDL orders are identical, because the S_blog lags are in every candidate model.

Reading:

- **Two procedures stay near the nominal level.** (b) VAR(7) is at 0.063, about 1.0 SE above 0.05 at R = 300 (SE ~ 0.0126). The ARDL classical Wald is at 0.083: near nominal but slightly above, about 2.6 SE above 0.05, so it does not hold the nominal level exactly. The classical rate includes the 22 replications with q_gov < 3; with the true orders imposed it is 0.053. Their power is 0.080 and 0.130 at β2 = 0.05, 0.677 and 0.720 at β2 = 0.20, and 1.000 at 0.45. An effect of 0.05 is practically undetectable at T = 200.
- **For the article revision: the 97 % is an oracle figure.** The article's calibration of a single-coefficient OLS test reported 11.5 % power at β2 = 0.05 and 97 % at 0.20. That test assumes the true blogger lag is known. With the lag unknown, the measured power at β2 = 0.20 is 0.68-0.72: VAR(7) and the ARDL joint test over lags 1..7. The revision must state this.
- **The higher rejection rates of the BIC- and HQIC-ordered VARs and of (c′) are not interpretable as power.** Their size is distorted (0.577, 0.307, 0.127), so many of their rejections at β2 = 0.05 would occur without any effect. Size-adjusted power was not computed.
- **Fixed-b critical values reduce the HAC over-rejection but do not reach the nominal level.** Size falls from 0.173 to 0.123 without and 0.110 with the n/(n-k) correction. Power at 0.20 falls with it, from 0.807 to 0.717 and 0.673. The decomposition of the χ² row in scenario A still holds:
  - When BIC chose q_gov < 3 (22 replications), the false-rejection rate was 0.50; for q_gov >= 3, 0.147.
  - With the true orders imposed (q_mass = 1, q_gov = 3), the HAC Wald over 7 lags rejects in 0.140 of replications against 0.053 for the classical test; over one lag, 0.063 against 0.057.

  The classical Wald test is valid here because the simulated errors are serially uncorrelated. For real data the specification must not assume this. Before any use in the specification, the simulated fixed-b critical value (17.67) must be checked against published fixed-b tables. A first attempt on 2026-10-13 found no table: the `fixedCV` R package documentation was unreachable (HTTP 404), and the ForeComp paper (arXiv 2603.07458) cites Kiefer and Vogelsang (2005) but does not reproduce their table. The check stays open and is **not blocking: it is needed only if the specification uses fixed-b** (2026-10-13). Until then all fixed-b results here are provisional.
- **Many tested lags cost power.** (c′) usually tests one S_blog lag and reaches 0.950 at 0.20, against 0.720 for the classical test over 7 lags, but its size is 0.127. A single blogger lag fixed in advance rather than chosen from the data would avoid the post-selection problem with one restriction. It was not measured.
- **(c′) is below (c), against the first expectation.** BIC kept a single S_blog lag in 292 of 300 replications, so (c′) usually tests one restriction; the post-selection effect is barely visible in this process. That does not make it valid in general.

For the specification:

- Do not select the Granger VAR order by BIC or HQIC; use the upper bound of the pre-registered range, as in (b). At T = 200 its power is 0.68 at β2 = 0.20 and 0.08 at 0.05. T = 274 was not measured.
- If the ARDL route is used for blogger influence, choose the test before seeing data:
  - classical Wald: valid only if the residuals are serially uncorrelated;
  - HAC Wald: needs more than fixed-b critical values at this n.

  Further options, none measured: a bootstrap, fewer pre-registered blogger lags, a single pre-registered lag.
- Ljung-Box as a gate before testing was not measured. Granger results across orders remain a robustness report.

**Extended comparison: single lag, max-|t|, two-step rule, T = 274, AR(1) errors** (grid, 2026-10-13)

Source: `tests/_granger_mc.py`; summary `logs/estimation_mc/granger_procedures.json` (logs are not in git). The run took 237 s. Its run identity is HEAD 8143af0 plus the uncommitted grid code, which is committed together with this record.

Design:

- T = 200 and 274; errors of the S_mass equation iid or AR(1) with ρ = 0.3 (innovations N(0, 0.15²)); β2 = 0 (size), 0.05 and 0.20 (power).
- 300 replications per cell, seeds 8000-8299 shared by all cells; lag range 1..7.
- All ARDL procedures choose the S_mass and S_gov orders (1..7) by BIC, with the blogger block always in the model.
- Inference variants:
  - C: classical Wald;
  - FB: HAC Wald without the n/(n-k) correction, against the simulated fixed-b critical value (provisional, see above);
  - TS: the two-step rule (f), evaluated as one procedure - C if Ljung-Box(7) on the residuals does not reject at 5 %, otherwise FB.
- (e) is max|t| over lags 1..7. Its critical value is data-driven, not an oracle. In each replication it is computed from that replication's estimated covariance of the S_blog coefficients: classical s²(A′A)⁻¹, or the module's HAC (Bartlett, L = 4, n/(n-k)). The covariance is normalised to a correlation matrix R̂, which is the correlation of the t-statistics under H0. The critical value is the 95th percentile of max|z| over 5,000 draws of z ~ N(0, R̂). The N(0, 1) draws are seeded by the replication and carry no information about the process. This is exactly what can be computed on real data. Both versions (classical and HAC) are in the table, so no re-run was needed (question, 2026-10-13).
- Simulated fixed-b critical values: q = 7 - 17.67 (T = 200) and 16.65 (T = 274); q = 1 - 4.25 and 4.14. For comparison, χ²: 14.07 and 3.84.
- Consistency check: at T = 200 with iid errors, the grid reproduces the E11 counts for (b), (c)-C and (c)-FB in all nine cells.

Cells read size (β2 = 0) / power at 0.05 / power at 0.20:

| procedure | T = 200, iid | T = 200, AR(1) | T = 274, iid | T = 274, AR(1) |
|---|---|---|---|---|
| (b) VAR(7) | 0.063 / 0.080 / 0.677 | 0.063 / 0.087 / 0.630 | 0.070 / 0.123 / 0.830 | 0.070 / 0.120 / 0.803 |
| (c) lags 1..7 jointly, C | 0.083 / 0.130 / 0.720 | 0.107 / 0.163 / 0.717 | 0.060 / 0.097 / 0.857 | 0.093 / 0.140 / 0.820 |
| (c) FB | 0.123 / 0.157 / 0.717 | 0.133 / 0.187 / 0.703 | 0.070 / 0.113 / 0.853 | 0.113 / 0.153 / 0.827 |
| (c) TS | 0.083 / 0.133 / 0.717 | 0.107 / 0.167 / 0.713 | 0.060 / 0.097 / 0.853 | 0.093 / 0.140 / 0.820 |
| (d1) single pre-registered lag 1 (true), C | 0.093 / 0.197 / 0.940 | 0.140 / 0.227 / 0.883 | 0.077 / 0.203 / 0.980 | 0.100 / 0.170 / 0.950 |
| (d1) FB | 0.093 / 0.207 / 0.940 | 0.127 / 0.230 / 0.853 | 0.073 / 0.200 / 0.983 | 0.097 / 0.170 / 0.940 |
| (d1) TS | 0.097 / 0.200 / 0.940 | 0.137 / 0.230 / 0.883 | 0.080 / 0.203 / 0.980 | 0.100 / 0.170 / 0.950 |
| (d2) single lag 2 (wrong), C | 0.067 / 0.070 / 0.197 | 0.110 / 0.090 / 0.083 | 0.073 / 0.090 / 0.200 | 0.117 / 0.117 / 0.087 |
| (d3) single lag 3 (wrong), C | 0.060 / 0.057 / 0.067 | 0.070 / 0.073 / 0.073 | 0.047 / 0.060 / 0.073 | 0.047 / 0.050 / 0.060 |
| (e) max\|t\| over 1..7, classical | 0.090 / 0.123 / 0.743 | 0.117 / 0.163 / 0.753 | 0.060 / 0.090 / 0.870 | 0.070 / 0.110 / 0.877 |
| (e) max\|t\| over 1..7, HAC | 0.093 / 0.133 / 0.750 | 0.130 / 0.187 / 0.773 | 0.077 / 0.120 / 0.887 | 0.080 / 0.130 / 0.877 |

For (d2) and (d3), FB and TS are within 0.02 of C in every cell; all values are in the summary.

Two diagnostics come from the size cells:

- Ljung-Box(7) does not reject in 95-98 % of replications in every cell and block, under iid and AR(1) errors alike.
- BIC chose q_gov < 3 in 22 (iid) and 64 (AR(1)) of 300 replications at T = 200, and in 5 and 19 at T = 274.

Reading:

- **A single pre-registered lag is the most powerful test when the lag is right, and almost powerless when it is wrong.** At the true lag 1, power at β2 = 0.20 is 0.94 (T = 200) and 0.98 (T = 274) with iid errors. Its size is slightly above nominal: 0.093 and 0.077, about 3.4 and 2.1 SE above 0.05. At lag 2, power at β2 = 0.20 drops to about 0.20, and to 0.08-0.09 with AR(1) errors. At lag 3 it is at the level of the size. So a single lag needs an a-priori justification for the lag itself.
- **max|t| over 1..7 is robust to not knowing the lag.** Its size is 0.060-0.093 with iid errors. Its power at β2 = 0.20 is 0.74 (T = 200) and 0.87 (T = 274), slightly above the joint Wald (0.72 and 0.86) and far above a wrong single lag.
- **VAR(7) is the only procedure whose size did not move under AR(1) errors** (0.063 and 0.070 in both processes). Its power at β2 = 0.20 is 0.63-0.68 at T = 200 and 0.80-0.83 at T = 274.
- **AR(1) errors raise the size of every ARDL procedure.** At T = 200, (d1)-C goes from 0.093 to 0.140, (d2)-C from 0.067 to 0.110 and (c)-C from 0.083 to 0.107. Yet Ljung-Box almost always passes, because the own lags of S_mass whiten the residuals. The increase coincides with more frequent under-selection of the S_gov order (22 -> 64 of 300 at T = 200). That suggests the cause is lag selection, not residual autocorrelation; the grid did not decompose this. FB does not remove the increase.
- **(f) is dropped (2026-10-13).** The pre-test passes in 95-98 % of replications even under AR(1) errors, so the two-step rule does not discriminate. No new data-generating process will be built for it. The TS rows stay in the table as a record only. The finding behind the decision:
- **The two-step rule (f) was again not really tested.** The pre-test passes in 95-98 % of replications in every cell, so TS behaves like C under both error processes. AR(1) errors with ρ = 0.3 did not create a regime where the pre-test matters, because the own lags absorb them. For the joint test at T = 200 with iid errors, FB-always has a higher size than TS (0.123 against 0.083); for the single lag the two are equal (0.093 and 0.097). Under AR(1) errors FB-always neither restores the nominal level nor clearly beats TS. For the joint test it is 0.133 against 0.107. For the single lag it is 0.127 against 0.137, with lower power (0.853 against 0.883). A real contrast would need autocorrelation that own lags 1..7 cannot absorb. That was not run.
- **Power gain at T = 274 against T = 200, at β2 = 0.20:** VAR(7) 0.68 -> 0.83, joint Wald 0.72 -> 0.86, max|t| 0.74 -> 0.87, true single lag 0.94 -> 0.98. At β2 = 0.05 every procedure stays at or below 0.23.

Expectations set before the run that were missed:

- power at β2 = 0.20 for (d2) and (d3): 0.197 and 0.067, against >= 0.20 and >= 0.08;
- power at β2 = 0.20 for (e): 0.74, against >= 0.85;
- size of (e)-HAC: 0.093, against 0.10-0.18 (better than expected);
- at T = 274, power at β2 = 0.05 for (c)-C (0.097) and size of (c)-FB (0.070): below their expected ranges;
- under AR(1), the size shift exceeded ±0.03 for (d1) and (d2), and for (c)-C at T = 274 (+0.033).

**(g) ARDL without lag selection** (grid re-run, 2026-10-13)

The author's rationale: under AR(1) errors, the size inflation of the ARDL procedures coincides with BIC under-selecting the S_gov lags (22 -> 64 of 300). That is the omitted-driver mechanism of the Granger finding, and VAR(7) is size-robust because it always contains all S_gov lags.

The procedures:

- (g): S_mass on its own lags 1..7, S_gov lags 1..7 and S_blog lags 1..7, all always included, with no selection; 22 regressors, n = 193 or 267. Blogger influence is tested by max|t| over the 7 S_blog lags, with the data-driven critical value described for (e), from the matching covariance estimate (classical or HAC).
- (g1): the same regression, t-test of S_blog lag 1 only, at 1.96.
- (g1′): the other reading of "the same ARDL", added by me - a model with own and S_gov lags 1..7 but S_blog lag 1 only, t-test.

The run used the same grid and seeds as above (284 s). The summary `logs/estimation_mc/granger_procedures.json` replaces the earlier one, which is kept as `granger_procedures_2071f5c.json`. The run reproduced every count of the earlier procedures in all 12 cells. Run identity: HEAD 2071f5c plus the uncommitted (g) code, committed together with this record.

Cells read size (β2 = 0) / power at 0.05 / power at 0.20:

| procedure | T = 200, iid | T = 200, AR(1) | T = 274, iid | T = 274, AR(1) |
|---|---|---|---|---|
| (b) VAR(7) | 0.063 / 0.080 / 0.677 | 0.063 / 0.087 / 0.630 | 0.070 / 0.123 / 0.830 | 0.070 / 0.120 / 0.803 |
| (d1) lag 1, orders by BIC, C | 0.093 / 0.197 / 0.940 | 0.140 / 0.227 / 0.883 | 0.077 / 0.203 / 0.980 | 0.100 / 0.170 / 0.950 |
| (e) max\|t\|, orders by BIC, C | 0.090 / 0.123 / 0.743 | 0.117 / 0.163 / 0.753 | 0.060 / 0.090 / 0.870 | 0.070 / 0.110 / 0.877 |
| (e) HAC | 0.093 / 0.133 / 0.750 | 0.130 / 0.187 / 0.773 | 0.077 / 0.120 / 0.887 | 0.080 / 0.130 / 0.877 |
| **(g) max\|t\|, no selection, C** | **0.063** / 0.077 / 0.690 | **0.057** / 0.077 / 0.680 | 0.043 / 0.080 / 0.850 | 0.043 / 0.090 / 0.850 |
| (g) HAC | 0.087 / 0.123 / 0.727 | 0.087 / 0.120 / 0.723 | 0.060 / 0.110 / 0.860 | 0.060 / 0.113 / 0.863 |
| **(g1) lag 1 in the full model, C** | **0.043** / 0.143 / 0.873 | **0.043** / 0.143 / 0.877 | 0.053 / 0.193 / 0.963 | 0.053 / 0.193 / 0.960 |
| (g1) HAC | 0.060 / 0.153 / 0.870 | 0.063 / 0.150 / 0.870 | 0.067 / 0.183 / 0.960 | 0.067 / 0.180 / 0.960 |
| (g1′) model with lag 1 only, C | 0.057 / 0.157 / 0.913 | 0.053 / 0.140 / 0.853 | 0.060 / 0.183 / 0.980 | 0.053 / 0.160 / 0.957 |
| (g1′) HAC | 0.070 / 0.167 / 0.910 | 0.067 / 0.153 / 0.863 | 0.057 / 0.190 / 0.980 | 0.060 / 0.177 / 0.960 |

Ljung-Box(7) on the residuals of (g) does not reject in 100 % of replications in every cell.

Reading:

- **The rationale is supported: without lag selection the size inflation under AR(1) errors disappears.** At T = 200, from iid to AR(1): (g)-C 0.063 -> 0.057 and (g1)-C 0.043 -> 0.043. With BIC selection: (d1)-C 0.093 -> 0.140 and (e)-C 0.090 -> 0.117. With all own and S_gov lags 1..7 in the model the residuals are white (Ljung-Box passes in 100 % of replications). This is consistent with the inflation coming from under-selected S_gov lags - the omitted-driver mechanism - rather than from error autocorrelation as such.
- **Classical inference in (g) is at or near nominal:** 0.043-0.063 for (g) and (g1). HAC is above nominal at T = 200 - 0.087 for (g), about 2.9 SE above 0.05 - and 0.060-0.067 at T = 274. With white residuals it adds size without a benefit in this process. As recorded above, the specification must not assume white residuals for real data.
- **The cost of no selection is power under iid errors.** At β2 = 0.20, (g1)-C gives 0.87 / 0.96 (T = 200 / 274) against 0.94 / 0.98 for (d1). Under AR(1) errors the two have the same power at T = 200 (0.877 and 0.883), but only (g1) keeps the nominal size. (g)-C gives 0.69 / 0.85, close to VAR(7) (0.68 / 0.83) and slightly below (e) (0.74 / 0.87).
- **(g1), with all blogger lags in the model, is preferable to (g1′).** Under AR(1) errors (g1′) loses power (0.913 -> 0.853 at T = 200) while (g1) does not (0.873 -> 0.877). This is consistent with the AR(1) error adding a lag-2 blogger term (-ρβ2*S_blog(t-2)) that the one-lag model omits; it was not decomposed.
- **At β2 = 0.05 power stays at or below 0.23 for every procedure.** The highest value, 0.227, is (d1) under AR(1) errors, whose size there is 0.140.

Expectations set before the run that were missed:

- (g)-C power at β2 = 0.05, T = 200: 0.077, against >= 0.08;
- (g1)-C size: 0.043, against >= 0.05 (more conservative than expected);
- (g1′) power at β2 = 0.20 under AR(1): 0.853 (T = 200) and 0.957 (T = 274), below the expected 0.90-0.96 and 0.96-1.00;
- (g) size at T = 274 (C 0.043, HAC 0.060): below the expected ranges, i.e. better than expected.

**Measurement noise in the daily series** (grid, 2026-10-13, T = 274)

Source: `tests/_noise_mc.py`; components checked in E13; summary `logs/estimation_mc/noise_grid.json`. The run took 260 s. Its run identity is HEAD 545c1e8 plus uncommitted code, committed together with this record. No regression was run on real series. Only two kinds of aggregates come from the data: daily counts and label variances.

Inputs from the data:

| layer | n_t = Σ p_on_topic (v0) per day: median / weekend mean | days with n_t < 5 / < 10 | Kish n / Σp, median | σ² of on-topic labels (documents) |
|---|---|---|---|---|
| government | 23.3 / 10.1-12.2 | 3 / 43 | 1.73 | 0.291 (52) |
| blogger | 65.2 / 13.6-17.2 | 0 / 9 | 1.60 | 0.110 (96) |
| mass | 95.3 / 30.9-41.7 | 0 / 1 | 2.40 | 0.336 (85) |

No layer has an empty day, so S_gov carry-forward is implemented but never triggered. The pooled label variance is 0.390; it exceeds every layer's own variance because the layer means differ (+0.44, -0.07, -0.61).

*Correction (2026-10-13): an earlier version said here that both inputs overstate the noise, so the attenuation is an upper bound. That was wrong.* The inputs pull in opposite directions, and their net effect is not known:

- **v0 over-estimates p_on_topic in the keyword-rejected region** (mean 0.197 against 0.133 observed in the recall check). Real on-topic counts are therefore lower than Σp of v0, and real noise is higher. The run with n x 0.7 covers this; its results are below.
- **The relevant count for a p-weighted mean is the Kish effective count (Σp)²/Σp²** (Kish 1965), which is 1.6-2.4 times Σp here. Using Σp overstates the noise.
- **The label variance σ²_layer misstates the noise of a series built from predicted S** (next paragraph).
- **The p-weighted mean includes off-topic documents with weight p.** That adds a membership-uncertainty variance term and dilutes the signal (derivation below). The Gaussian σ²/Σp noise of this grid ignores both.

**Which way σ²_layer from discrete labels biases the noise of a series of predicted S.** The daily series averages the predicted score S_i = P(+1) - P(-1). For a calibrated model S_i = E[y_i | text_i], and the law of total variance gives Var(y) = Var(E[y | text]) + E[Var(y | text)]. So the document-to-document variance of S is the label variance minus the average residual uncertainty. **The label variance therefore overstates the sampling noise of a daily mean of S**, by more the weaker the model.

The label variance also omits two errors of the predicted series:

- classifier errors that do not average out within a day (a miscalibration that depends on the day's topic mix, an error that does not shrink with n);
- under-reaction of a weak model to true daily shifts, which compresses the signal rather than adding noise.

So σ² from labels is an upper bound only for the sampling part.

Design:

- **Days.** The actual sequence of the 274 days from 2025-12-01, with the per-layer n_t of each day (v0, and a sensitivity run with v0 x 0.7). The article's structural process is unchanged.
- **Noise.** Observed series = true + noise, with Var = m*σ²_layer / n_t, for all three series. The noise multiplier m ∈ {0, 1, 4, 16, 64} is equivalent to a signal scale c = 1/√m. Using m instead of rescaling the signal avoids clipping at ±1. Reliability per layer = Var(true) / (Var(true) + m*σ²*mean(1/n_t)).
- **Halves.** Each day's documents form two independent halves A and B, each with noise variance 2mσ²/n_t; the full series is their mean.
- **Model.** All regressions use observed series, including the observed lagged S_mass. The model is (g): own, S_gov and S_blog lags 1..7, n = 267, dependent variable the full observed S_mass. β1 is the S_gov(t-3) coefficient, β2 the S_blog(t-1) coefficient, "own" the S_mass(t-1) coefficient.
- **Estimators:**
  - OLS with classical, HC3 and HAC (Newey-West) covariances;
  - WLS with weights n_mass,t;
  - 2SLS A|B: half-A lags as regressors, half-B lags as instruments;
  - symmetric IV, in two forms: "avg" averages A|B and B|A; "stacked" is a single 2SLS on stacked data with a pooled first stage and day-clustered SEs;
  - 2SLS and OLS with the minimum-n rule;
  - a weekly model: S_mass(w) on S_mass(w-1), S_gov(w), S_gov(w-1), S_blog(w), S_blog(w-1); 39 rows.
- **Tests.** (g) is max|t| over the S_blog lags with the data-driven critical value of the matching covariance; (g1) is |t| of S_blog lag 1 against 1.96. The weekly model uses max|t| over its two S_blog terms.
- **Minimum-n rule, pre-defined:** drop row t if any layer has n < 5 on any day t-7..t.
- **Grid.** Bias: β2 = 0.20, iid errors, m ∈ {0, 1, 4, 16, 64}. Size and power: β2 ∈ {0, 0.05, 0.20}, iid and AR(1) ρ = 0.3 errors, m ∈ {1, 16}. Both n scenarios; 300 replications per cell on the shared seeds 8000-8299.
- **Reading IV results.** Just-identified 2SLS has no finite moments, so IV results are read as median and interquartile range (IQR); the means and SDs in the summary are dominated by outliers.

Bias: median [IQR] at β2 = 0.20, iid errors, n = v0. The true values are β1 = 0.25, β2 = 0.20, own = 0.

| m (signal scale c) | reliability gov / blog / mass | OLS β1 | OLS β2 | OLS own | 2SLS A\|B β1 | 2SLS A\|B β2 | symmetric (avg) β1 |
|---|---|---|---|---|---|---|---|
| 0 (no noise) | 1 / 1 / 1 | 0.256 [0.22, 0.29] | 0.201 | -0.009 | = OLS | = OLS | = OLS |
| 1 (c = 1, article scale) | 0.78 / 0.93 / 0.84 | **0.166** [0.13, 0.20] (-34 %) | 0.207 (+3.5 %) | 0.001 | **0.241** [0.16, 0.34] | 0.201 [0.14, 0.26] | 0.252 [0.18, 0.32] |
| 4 (c = ½) | 0.47 / 0.76 / 0.56 | 0.095 (-62 %) | 0.193 (-3.5 %) | 0.009 | 0.163 [-0.07, 0.38] | 0.240 [0.06, 0.41] | 0.151 [-0.01, 0.31] |
| 16 (c = ¼) | 0.18 / 0.44 / 0.24 | 0.045 (-82 %) | 0.132 (-34 %) | 0.007 | 0.095 [-0.24, 0.47] | 0.164 [-0.37, 0.64] | 0.087 [-0.23, 0.45] |
| 64 (c = ⅛) | 0.05 / 0.17 / 0.07 | 0.019 (-92 %) | 0.065 (-68 %) | -0.001 | 0.051 [-0.30, 0.34] | 0.039 [-0.89, 0.77] | 0.021 [-0.25, 0.31] |

Sensitivity n = v0 x 0.7 (this run; median [IQR], same columns):

| m | reliability gov / blog / mass | OLS β1 | OLS β2 | OLS own | 2SLS A\|B β1 | symmetric (avg) β1 |
|---|---|---|---|---|---|---|
| 1 | 0.72 / 0.90 / 0.78 | 0.148 (-41 %) | 0.207 (+3.5 %) | 0.004 | 0.238 [0.13, 0.35] | 0.251 [0.15, 0.34] |
| 4 | 0.39 / 0.69 / 0.47 | 0.080 (-68 %) | 0.180 (-10 %) | 0.009 | 0.123 [-0.15, 0.37] | 0.111 [-0.10, 0.33] |
| 16 | 0.14 / 0.36 / 0.18 | 0.037 (-85 %) | 0.112 (-44 %) | 0.004 | 0.097 [-0.33, 0.41] | 0.052 [-0.25, 0.35] |
| 64 | 0.04 / 0.12 / 0.05 | 0.016 (-94 %) | 0.053 (-74 %) | -0.003 | 0.034 [-0.33, 0.46] | 0.004 [-0.23, 0.37] |

WLS is within 0.01 of OLS everywhere. OLS with the minimum-n rule is within 0.01 of OLS. The stacked symmetric IV at m = 1 gives β1 0.273 [0.19, 0.37], no narrower than A|B.

First-stage strength of 2SLS A|B: Sanderson-Windmeijer conditional F per instrumented regressor. It is independently checked only for one regressor, where it equals the usual first-stage F. Values are medians over lags 1..7, with the share of replications below 10:

| cell | S_mass lags | S_gov lags | S_blog lags |
|---|---|---|---|
| n = v0, m = 1 | 56-87 (6 %) | 23-33 (16 %) | 69-93 (7 %) |
| n = v0 x 0.7, m = 1 | 24-34 (22 %) | 11-15 (42 %) | 27-37 (22 %) |
| n = v0, m = 4 | 0.9-1.1 (92 %) | 0.7-0.8 (96 %) | 0.8-1.2 (91 %) |
| m = 16 | ~ 0.06 (100 %) | ~ 0.06 (100 %) | ~ 0.06 (100 %) |

With 21 lagged regressors partialled against each other, each lag's own instrument variation is small, so the first stage collapses as soon as reliability falls below about 0.5.

Rows lost under the minimum-n rule, out of 267:

| | n = v0 | n = v0 x 0.7 |
|---|---|---|
| n_min = 5 | 24 | 113 |
| n_min = 10 | 204 | 262 |

With lags 1..7 almost every 8-day window contains a low government weekend day.

Size / power at β2 = 0.05 / power at β2 = 0.20, n = v0. Cells: m = 1 iid; m = 1 AR(1); m = 16 iid:

| procedure | (g) max\|t\|: m = 1 iid | m = 1 AR(1) | m = 16 iid | (g1) lag 1: m = 1 iid | m = 16 iid |
|---|---|---|---|---|---|
| OLS classical | 0.05 / 0.14 / 0.86 | 0.05 / 0.14 / 0.85 | 0.07 / 0.11 / 0.27 | 0.10 / 0.29 / 0.95 | 0.14 / 0.20 / 0.48 |
| OLS HC3 | 0.05 / 0.11 / 0.83 | 0.03 / 0.12 / 0.79 | 0.06 / 0.07 / 0.21 | 0.08 / 0.26 / 0.94 | 0.10 / 0.16 / 0.39 |
| OLS HAC | 0.07 / 0.16 / 0.86 | 0.07 / 0.16 / 0.83 | 0.08 / 0.12 / 0.28 | 0.12 / 0.29 / 0.96 | 0.13 / 0.16 / 0.43 |
| WLS (n_mass) | 0.13 / 0.22 / 0.86 | 0.12 / 0.19 / 0.85 | 0.10 / 0.15 / 0.39 | 0.14 / 0.33 / 0.95 | 0.17 / 0.22 / 0.57 |
| 2SLS A\|B | 0.02 / 0.03 / 0.36 | 0.02 / 0.04 / 0.33 | 0.00 / 0.00 / 0.00 | 0.03 / 0.08 / 0.62 | 0.00 / 0.00 / 0.00 |
| 2SLS symmetric (stacked) | 0.06 / 0.07 / 0.49 | 0.05 / 0.07 / 0.46 | 0.00 / 0.00 / 0.00 | 0.06 / 0.12 / 0.72 | 0.00 / 0.00 / 0.00 |
| 2SLS, minimum-n | 0.02 / 0.02 / 0.28 | 0.02 / 0.03 / 0.29 | 0.00 / 0.00 / 0.00 | 0.02 / 0.06 / 0.57 | 0.00 / 0.00 / 0.00 |
| OLS, minimum-n | 0.06 / 0.12 / 0.81 | 0.06 / 0.12 / 0.79 | 0.07 / 0.09 / 0.25 | 0.09 / 0.24 / 0.93 | 0.14 / 0.19 / 0.43 |
| weekly, max\|t\| over 2 terms | 0.17 / 0.27 / 0.64 | 0.14 / 0.20 / 0.51 | 0.12 / 0.17 / 0.34 | 0.23 / 0.34 / 0.71 | 0.18 / 0.23 / 0.44 |

With n = v0 x 0.7 (size / power at β2 = 0.05 / power at β2 = 0.20):

| procedure | (g): m = 1 iid | m = 1 AR(1) | m = 16 iid | m = 16 AR(1) | (g1): m = 1 iid | m = 16 iid |
|---|---|---|---|---|---|---|
| OLS classical | 0.07 / 0.15 / 0.83 | 0.06 / 0.14 / 0.80 | 0.07 / 0.10 / 0.21 | 0.08 / 0.09 / 0.18 | 0.11 / 0.30 / 0.95 | 0.10 / 0.17 / 0.34 |
| OLS HC3 | 0.05 / 0.13 / 0.79 | 0.04 / 0.13 / 0.76 | 0.06 / 0.07 / 0.13 | 0.06 / 0.07 / 0.13 | 0.09 / 0.28 / 0.93 | 0.07 / 0.12 / 0.27 |
| OLS HAC | 0.09 / 0.17 / 0.83 | 0.08 / 0.17 / 0.80 | 0.10 / 0.11 / 0.21 | 0.11 / 0.11 / 0.20 | 0.13 / 0.30 / 0.93 | 0.09 / 0.14 / 0.31 |
| WLS | 0.12 / 0.21 / 0.86 | 0.13 / 0.19 / 0.84 | 0.08 / 0.12 / 0.25 | 0.08 / 0.11 / 0.25 | 0.16 / 0.35 / 0.95 | 0.14 / 0.20 / 0.47 |
| 2SLS A\|B | 0.01 / 0.02 / 0.21 | 0.01 / 0.01 / 0.18 | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.02 / 0.05 / 0.42 | 0.00 / 0.00 / 0.00 |
| OLS, minimum-n | 0.06 / 0.11 / 0.51 | 0.05 / 0.09 / 0.50 | 0.07 / 0.09 / 0.15 | 0.07 / 0.08 / 0.14 | 0.09 / 0.16 / 0.73 | 0.10 / 0.14 / 0.26 |
| weekly | 0.18 / 0.27 / 0.63 | 0.13 / 0.20 / 0.50 | 0.12 / 0.16 / 0.30 | 0.10 / 0.14 / 0.28 | 0.22 / 0.33 / 0.71 | 0.15 / 0.19 / 0.37 |

The minimum-n rows lose much more power here (0.51 against 0.83 for OLS at β2 = 0.20), because 113 rows are dropped. AR(1) errors change little throughout.

**Standard errors for (g) max|t| under this heteroskedastic noise (for the specification).** Across the eight cells above and in the main table (n x 1 and x 0.7, m = 1 and 16, iid and AR(1)):

| covariance | size range | mean size | power at β2 = 0.20 (m = 1 / m = 16) |
|---|---|---|---|
| HC3 | 0.03-0.06 | ~ 0.05 | 0.76-0.83 / 0.13-0.21 |
| classical | 0.05-0.08 | ~ 0.065 | 0.80-0.86 / 0.18-0.27 |
| HAC (Newey-West) | 0.07-0.11 | ~ 0.085 | 0.80-0.86 / 0.20-0.28 |

HC3 holds the size closest to nominal, at a power cost of about 0.03-0.08 against classical. (g1) shows the same ordering, but even with HC3 it stays above nominal (0.06-0.10).

**Decision (2026-10-13): HC3 standard errors for the primary test; classical and HAC (Newey-West) as secondary.** This was measured under the Gaussian σ²/Σp noise; the document-level grid below re-checks it under the derived noise.

Reading:

- **Attenuation hits the S_gov coefficient hardest.** β1 loses a third (-34 %) already at the article's signal scale, where the government series has reliability 0.78, and -62 % at reliability 0.47. β2 is hardly affected while blogger reliability stays high (>= 0.76): it is +3.5 % at m = 1, pushed up slightly because the noisy S_gov leaves part of the common-driver path to S_blog(t-1). It is attenuated only at lower reliability (-34 % at 0.44). The own-lag coefficient stays at 0 (<= 0.01 in absolute value) in every cell. The β1 here is the coefficient at the true lag only; how much of the effect moves to neighbouring S_gov lags was not measured.
- **Noise makes the single-lag test oversized; the max|t| test is not.** (g1) rejects falsely in 0.10 at m = 1 and 0.14 at m = 16, against 0.053 without noise in the earlier grid. This is consistent with residual confounding through the noisy S_gov. (g) max|t| stays at 0.05-0.08. HC3 lowers (g1) to 0.08-0.10 but does not remove the excess.
- **Power:** noise at the article's scale costs almost no power ((g) 0.86, (g1) 0.95 at β2 = 0.20), while at m = 16 power collapses ((g) 0.27, (g1) 0.48).
- **WLS with weights n_mass,t is oversized (0.12-0.13 for (g))** and is not an option. The residual variance is dominated by the structural error, not by the measurement noise of S_mass, so the weights and their classical SEs are wrong.
- **Split-half 2SLS removes the attenuation only while the instruments are strong, and it costs a lot.** At m = 1 with n = v0 the median β1 is 0.241 against 0.166 for OLS, with an IQR 2.6 times wider. The tests are conservative (size 0.02) and lose power at β2 = 0.20: (g) 0.36 against 0.86, (g1) 0.62 against 0.95. With n x 0.7 the S_gov first stage is marginal (median F 11-15; 42 % below 10). From m = 4 on (government reliability 0.47) the instruments are weak (F <= 1): the medians move only part of the way to the truth and the IQRs include 0.
  - The averaged symmetric version narrows the IQR of β1 by about 20 %. The stacked version with a pooled first stage does not, though its tests are less conservative (0.06 / 0.49).
  - The minimum-n IV adds nothing: it loses rows, and its first stage was not measured separately.
- **The minimum-n rule has no bias benefit.** OLS with the rule stays within 0.01 of OLS. At n_min = 5 it costs 24 rows (113 with n x 0.7). At n_min = 10 it removes almost the whole sample, because the government weekends fall into every lag window.
- **Weekly aggregation is not a safe alternative.** Across all cells its size is 0.10-0.18 for the two-term max|t| and 0.15-0.23 for the single term; power at β2 = 0.20 is 0.50-0.64 at m = 1. With 39 rows and the lag structure folded into the week, the S_gov control is coarse.

For the specification (record):

- **Estimate the real reliability of each daily series by split-half** (2026-10-13). Randomly split each day's documents into two halves, correlate the two half-day means across days, and apply the Spearman-Brown correction r_full = 2r / (1 + r). Report it per layer, and separately for weekdays and weekends, because n_t differs by weekday.
- **That estimate decides how much attenuation matters and whether the split-half IV is usable.** Here the IV needed government reliability near 0.8 to have F above 10 with 21 lagged regressors, and even then cost most of the power. The article's signal scale is arbitrary, so the real reliability, not this simulation, places the study on the table above.
- **Measurement noise biases the government-blogger comparison towards "bloggers matter more"** (2026-10-13). The government series is the noisiest, so its coefficients are attenuated much more than the blogger coefficients: β1 -34 % against β2 +3.5 % at m = 1; -82 % against -34 % at m = 16. Comparing government and blogger influence - the core two-step-flow question - is therefore biased towards a stronger blogger role even when the true effects are equal. The specification must correct for this, or state it as a directional bias.
- **(g1) cannot serve as a secondary confirmatory test without a correction.** Under this noise it rejects falsely in 0.10-0.14 of replications, consistent with residual confounding through the noisy S_gov.

**Estimand, proposed for pre-registration (request, 2026-10-13).** With 7 lags per series, "β1 against β2" is not defined.

- **Primary quantity: the cumulative 7-day direct effect**, i.e. the sum of the lag coefficients 1..7 of a series in model (g): C_gov = Σ_{k=1..7} β_gov,k and C_blog = Σ_{k=1..7} β_blog,k. In the article's process C_gov = 0.25 and C_blog = β2.
- **Comparison quantity:** the difference C_blog - C_gov, used for the test of equal effects. The ratio C_blog / C_gov is reported, but it is not tested, because a ratio has no finite moments when C_gov can be near 0.
- **Why not the long-run multiplier** C / (1 - Σ own-lag coefficients): it divides by a quantity that is unstable when own-lag persistence is high, and it equals the cumulative effect when the own lags sum to about 0, as in the article's process. It is a secondary robustness quantity.
- **Primary scale: raw units.** All three series are on the same S scale in [-1, 1], so C is "the change in mass sentiment within 7 days per unit change in government (blogger) sentiment".
- **Secondary scale: standardized**, C x sd(x) / sd(y). Its SDs are themselves inflated by noise, so it is secondary. It is reported because it removes layer-specific constant scaling such as the dilution derived below.
- The grid below reports the estimated ratio across reliabilities when the true ratio is fixed (0.8 at β2 = 0.20, 1.0 at β2 = 0.25).

Expectations set before the run that were missed:

- reliability of the blogger series at m = 16: 0.44, against 0.45-0.65;
- OLS bias at m = 1: β1 -34 %, against -10 to -25 %; β2 +3.5 %, against -2 to -10 % (wrong sign);
- the own-lag coefficient did not move, against an expected +0.01 to +0.06 (m = 1) and +0.05 to +0.20 (m = 16);
- size of (g) OLS: 0.05 at m = 1, against 0.06-0.12, and 0.07 at m = 16, against 0.20-0.50, so the max|t| test is far more robust than expected;
- 2SLS size: 0.02 (m = 1) against 0.04-0.08, and 0.00 (m = 16) against 0.08-0.25; 2SLS (g) power 0.36 against 0.40-0.70;
- the stacked symmetric IV did not narrow the spread;
- the weekly model: size 0.10-0.18 against 0.04-0.10, power at m = 1 0.50-0.64 against 0.15-0.45;
- WLS size 0.12-0.13 against "as OLS";
- (g) OLS power at m = 1: 0.86, against 0.75-0.85;
- at m = 16 the first stage was weak for every layer, not only S_gov.

**Variance and expectation of the daily estimate under the planned aggregation rule** (derivation, 2026-10-13)

The rule is R_t = Σ_i p_i S_i / Σ_i p_i over the layer's documents of day t, with weights p_i = p_on_topic.

Assumptions: document i is on-topic with probability q_i (q_i = p_i if p is calibrated). Its predicted score S_i has mean μ_on,t and variance σ²_on if it is on-topic, and mean μ_off and variance σ²_off if not. Documents are independent given p.

- **Expectation:** E[R_t] = a_t μ_on,t + (1 - a_t) μ_off, with a_t = Σ p_i q_i / Σ p_i (= Σp²/Σp when q = p). The p-weighted mean is a mixture: unless off-topic documents carry the same daily sentiment, the on-topic signal is diluted by a_t, which varies by day and by layer.
- **Variance (linearization of the ratio):** Var(R_t) ~ Σ p_i² v_i / (Σ p_i)², with v_i = q_i σ²_on + (1 - q_i) σ²_off + q_i(1 - q_i)(μ_on,t - μ_off)². The last term is the uncertainty of on-topic membership. With a common v it reduces to v / n_eff, where n_eff = (Σp)² / Σp² is the Kish (1965) effective count.
- **Plug-in estimator from the day's documents:** V̂_t = [n_t / (n_t - 1)] Σ p_i² (S_i - R_t)² / (Σ p_i)², with n_t the number of documents. It includes the membership term. It is slightly conservative, because documents with different q_i have different means.
- **One formula throughout.** It is used for the noise of the simulation below (the series are built from simulated documents, so the noise and the dilution arise from the rule itself), for the split-half reliability (half-day means by the same rule) and for SIMEX (V̂_t).
- **Checks.** E14 confirms the variance and the expectation by simulation: the simulated variance over the derived formula is 0.98, and E[R] matches a*μ_on.

On the real v0 weights the dilution is strong and varies by day. a_t has median 0.58 for government (5-95 %: 0.36-0.72), 0.63 for bloggers (0.43-0.70) and 0.42 for mass (0.31-0.50). The minimum number of documents per day is 34 / 39 / 105.

**Attenuation corrections on series built from documents** (grid, 2026-10-13, T = 274)

Source: `tests/_correction_mc.py`; components checked in E14 (10 mutations caught). Point estimates: summary `logs/estimation_mc/correction_point.json` (510 s). Run identity: HEAD 3364663 plus the uncommitted code, committed together with this record.

Design:

- **Documents.** All 283,093 v5 documents with their day, layer and v0 p_i. Each is on-topic with probability q_i = p_i, or q_i = 0.7*p_i (the v0 over-estimation). On-topic S_i = μ_layer + the article-process signal of that layer and day + √m*σ_layer*e. Off-topic S_i = 0 + √m*σ_layer*e. The off-topic mean μ_off = 0, i.e. no economic sentiment signal, is an **assumption**. μ_layer and σ²_layer are the on-topic label means (+0.442 / -0.073 / -0.612) and variances (0.291 / 0.110 / 0.336).
- **Series.** The daily series is R_t by the rule above. The estimand is defined on the on-topic series without noise or dilution: C_gov = 0.25, C_blog = β2.
- **Estimators on model (g):**
  - OLS;
  - EIV method of moments (Fuller 1987) with Σ_uu = (1 - r̂_SB)*Var(R) for every lag of each series, including the own lag of S_mass; r̂_SB is the split-half reliability (Spearman-Brown) estimated in the same replication;
  - SIMEX (Cook and Stefanski 1994): λ ∈ {0.5, 1, 1.5, 2}, 20 pseudo-replicates each, quadratic extrapolant, per-entry noise variance V̂ from the within-day spread.
- **Cells:** β2 ∈ {0, 0.05, 0.20, 0.25 (equal effects)}, m ∈ {1, 4, 16}, q ∈ {p, 0.7p}, iid errors; 300 replications; seeds 8000-8299.
- **Tests in this run.**
  - OLS: z-tests of C_blog = 0 and C_blog - C_gov = 0 (classical and HC3), and (g) max|t|.
  - Corrected estimators: these need the bootstrap; that run is pending (command below).

Reliability and dilution at m = 1 (gov / blog / mass):

| q | split-half reliability | reliability against the true on-topic series | mean dilution a |
|---|---|---|---|
| p | 0.66 / 0.88 / 0.67 | 0.61 / 0.87 / 0.57 | 0.57 / 0.60 / 0.41 |
| 0.7p | 0.48 / 0.79 / 0.50 | 0.45 / 0.78 / 0.43 | 0.40 / 0.42 / 0.29 |

Split-half reliability overstates the reliability against the on-topic series by 0.01-0.10, most for mass, because a day-varying dilution looks like signal to both halves. At m = 4 the reliabilities are 0.35 / 0.67 / 0.38 (q = p); at m = 16, 0.12 / 0.34 / 0.13.

Estimand at β2 = 0.20 (true C_gov 0.25, C_blog 0.20, ratio 0.80; standardized true ratio 0.70), q = p; median [IQR], with the MC SD of C_gov:

| m | estimator | C_gov | C_blog | ratio C_blog / C_gov | SD of C_gov | standardized ratio |
|---|---|---|---|---|---|---|
| 1 | OLS | 0.134 [0.09, 0.18] | 0.150 [0.08, 0.22] | **1.05** [0.44, 1.99] | 0.070 | 0.80 |
| 1 | EIV (split-half) | 0.143 [0.07, 0.22] | 0.139 [0.04, 0.23] | 0.71 [0.02, 1.74] | 0.414 | 0.62 |
| 1 | SIMEX (within-day V̂) | 0.148 [0.09, 0.21] | 0.144 [0.07, 0.23] | 0.88 [0.25, 1.99] | 0.091 | 0.78 |
| 4 | OLS | 0.108 | 0.141 | 1.08 [0.20, 2.33] | 0.079 | 0.71 |
| 4 | EIV | 0.122 [-0.16, 0.47] | 0.158 | -0.22 [-1.32, 0.75] | 15.6 | -0.20 |
| 4 | SIMEX | 0.141 | 0.159 | 0.75 [-0.06, 1.92] | 0.123 | 0.65 |
| 16 | OLS | 0.072 | 0.099 | 0.55 [-0.69, 1.92] | 0.088 | 0.30 |
| 16 | SIMEX | 0.105 | 0.145 | 0.28 [-0.84, 1.60] | 0.157 | 0.32 |

With q = 0.7p at m = 1 the ratios are: OLS 1.07, EIV 0.07 (unstable), SIMEX 0.83.

The share of replications where Mxx - Σ_uu is not positive definite, so that EIV is not defined:

| | m = 1 | m = 4 | m = 16 |
|---|---|---|---|
| q = p | 11 % | 93 % | 100 % |
| q = 0.7p | 64 % | 100 % | 100 % |

Equal true effects, β2 = 0.25 (true ratio 1.0, standardized 0.88; true difference 0):

| cell | ratio: OLS / EIV / SIMEX | difference C_blog - C_gov: OLS / EIV / SIMEX |
|---|---|---|
| q = p, m = 1 | **1.23** / 0.90 / 1.08 | +0.042 / +0.024 / +0.030 |
| q = p, m = 4 | 1.28 / -0.14 / 0.94 | +0.056 / +0.025 / +0.046 |
| q = 0.7p, m = 1 | 1.24 / 0.19 / 1.00 | +0.048 / -0.024 / +0.026 |

OLS tests: size at β2 = 0 / power at 0.05 / 0.20 / 0.25. For the difference test, β2 = 0.25 is its size (equal effects), and β2 = 0 and 0.05 are its power (differences -0.25 and -0.20):

| cell | (g) max\|t\| HC3 | (g) max\|t\| classical | (g) max\|t\| HAC | C_blog = 0, HC3 | C_blog - C_gov = 0, HC3 |
|---|---|---|---|---|---|
| q = p, m = 1 | 0.06 / 0.13 / 0.68 / 0.86 | 0.06 / 0.14 / 0.73 / 0.88 | 0.09 / 0.17 / 0.74 / 0.89 | 0.05 / 0.06 / 0.33 / 0.41 | 0.11 / 0.07 / 0.05 / **0.04** |
| q = p, m = 4 | 0.05 / 0.08 / 0.35 / 0.49 | 0.06 / 0.10 / 0.41 / 0.56 | 0.09 / 0.13 / 0.43 / 0.59 | 0.05 / 0.08 / 0.18 / 0.24 | 0.06 / 0.05 / 0.05 / 0.06 |
| q = p, m = 16 | 0.04 / 0.05 / 0.09 / 0.10 | 0.06 / 0.07 / 0.11 / 0.12 | 0.06 / 0.08 / 0.11 / 0.14 | 0.07 / 0.06 / 0.10 / 0.10 | 0.05 / 0.05 / 0.06 / 0.06 |
| q = 0.7p, m = 1 | 0.08 / 0.10 / 0.52 / 0.68 | 0.08 / 0.13 / 0.60 / 0.73 | 0.11 / 0.15 / 0.60 / 0.74 | 0.04 / 0.07 / 0.25 / 0.33 | 0.07 / 0.06 / 0.05 / 0.05 |

Reading:

- **The ratio is biased towards "bloggers matter more", as recorded above.** With true ratio 0.80 OLS gives 1.05; with equal effects it gives 1.23. On the standardized scale the bias is smaller (0.80 against 0.70; 0.94 against 0.88), because standardizing removes the layer-specific dilution scale but not the noise.
- **SIMEX with the estimated within-day variance is the only correction that stays usable.** It moves the ratio most of the way back (0.88 against 0.80; 1.08 against 1.00) at an SD 1.3 times that of OLS at m = 1. At m = 4 and below its IQR spans zero. It corrects noise, not dilution.
- **The method-of-moments correction is not usable at these reliabilities.** Even at m = 1 its moment matrix is not positive definite in 11 % of replications (64 % with q = 0.7p), with an SD of C_gov six times that of OLS. From m = 4 on it is undefined in 93-100 % of replications. With 21 lagged regressors, subtracting Σ_uu leaves too little signal.
- **The test of equal effects has almost no power at T = 274.** It rejects a difference of 0.25 in only 0.11 of replications at m = 1. That is why the OLS bias towards bloggers produces few false rejections (0.04): the bias of the point estimate (+0.04) is real, but the cumulative 7-day sums are too imprecise to detect it or the true differences. The blogger test on C_blog also has modest power (0.33 at β2 = 0.20, m = 1), well below (g) max|t| (0.68).
- **HC3 again holds the size closest to nominal** under the derived noise: max|t| 0.04-0.08, the C_blog test 0.04-0.07; HAC 0.06-0.11.
- **Dilution is a second, separate distortion.** Raw-unit coefficients are scaled by roughly a_mass / a_layer, which here is 0.72 for government and 0.68 for bloggers. Noise corrections do not remove it. It depends on the off-topic assumption μ_off = 0 and on the calibration of p. A specification that compares layers on the raw scale needs either standardized coefficients or a dilution correction (for example, rescaling each daily series by its estimated a_t). Neither was measured.

**Pending: tests after correction (bootstrap).** This needs a block bootstrap of rows. **Since 2026-10-13 it is the circular block bootstrap** (Politis and Romano 1992), decision, replacing the moving-block bootstrap before the run. The Politis-White rule with the circular-block constant D_CB = (4/3)ĝ(0)² applies to it directly, and the Patton-Politis-White (2009) correction does not change that constant.

The block length is the maximum of the rule over the three observed series. B = 199 resamples, with r̂ and V̂ re-estimated in every resample; tests use 95 % percentile intervals. E14 guards the constant (the stationary-bootstrap constant is caught) and the circular indexing (blocks wrap around the end of the series). The run (~ 2.7 h) is part of the overnight command below and writes `logs/estimation_mc/correction_boot.json`. *Done 2026-10-14: results under "Overnight run: results (2026-10-14)" below.*

**References** (bibliographic data verified on 2026-10-13; content notes as stated):

| reference | verified | used for |
|---|---|---|
| W. A. Fuller, *Measurement Error Models*, Wiley, 1987 (ISBN 0-471-86187-1) | catalogue record; content not read | method-of-moments correction with known error variance |
| J. R. Cook and L. A. Stefanski, "Simulation-extrapolation estimation in parametric measurement error models," *JASA* 89, 1314-1328, 1994 | bibliographic; content not read | SIMEX |
| H. R. Künsch, "The jackknife and the bootstrap for general stationary observations," *Ann. Statist.* 17(3), 1217-1241, 1989, doi 10.1214/aos/1176347265 | Project Euclid record; abstract | block bootstrap for dependent data (background) |
| D. N. Politis and J. P. Romano, "A circular block-resampling procedure for stationary data," in *Exploring the Limits of Bootstrap*, R. LePage and L. Billard, Eds. New York, NY, USA: Wiley, 1992, pp. 263-270 | zbMATH Open, Zbl 0845.62036: the chapter record gives the title and pp. 263-270; the editors come from the book record, Zbl 0833.00039. Checked in the browser by the author on 2026-10-14; the flag of 2026-10-13 is removed. The meeting place is omitted: zbMATH gives "East Lansing, UK", a database error (East Lansing is in Michigan, USA). The chapter was first located through C. F. Baum and J. Otero, "Bootstrapping time-dependent stationary processes," 2026 Stata Conference, Stata Users Group (RePEc boc:usug26:25) | circular block bootstrap (used since 2026-10-13) |
| D. N. Politis and H. White, "Automatic block-length selection for the dependent bootstrap," *Econometric Reviews* 23(1), 53-70, 2004, doi 10.1081/ETC-120028836 | RePEc record; content not read | block-length rule |
| A. Patton, D. N. Politis and H. White, "Correction to 'Automatic block-length selection for the dependent bootstrap' by D. Politis and H. White," *Econometric Reviews* 28(4), 372-375, 2009, doi 10.1080/07474930802459016 | RePEc record and abstract; full text not retrieved (host unreachable); a search-index excerpt states the corrected stationary-bootstrap constant D_SB = 2g²(0) and an unchanged circular-block-bootstrap method | confirms that the circular-block constant used here is unaffected by the correction |
| L. Kish, *Survey Sampling*. New York: Wiley, 1965 | cited by the book (2026-10-13); page of the effective-count formula not verified | effective count (Σw)²/Σw² |

The implementation follows the `arch` package (`optimal_block_length`, which cites both Politis-White papers) for the constants. It follows Politis-White's definition for m̂: the K_N autocorrelations after lag m̂. It is checked against the analytic AR(1) block length (77.3 against 80.8 at φ = 0.6, n = 10⁵); the stationary-bootstrap constant would give -16 % and is caught.

Expectations set before this run that were missed:

- reliability against the true series at m = 1: government 0.61 and bloggers 0.87, slightly above the expected 0.4-0.6 and 0.7-0.85; split-half exceeded it by 0.01 for bloggers, against 0.05-0.15;
- the OLS ratio at m = 16: 0.55, against 1.5-3 (both sums shrink towards 0 and the ratio becomes unstable);
- EIV C_gov at m = 1: 0.143, against about 0.18; and EIV was unusable from m = 4, not only at m = 16;
- the SIMEX ratio at m = 1: 0.88, against 0.9-1.1;
- OLS false rejection of equal effects: 0.04-0.06, against 0.15-0.35 (m = 1) and 0.3-0.7 (m = 16), because the test has almost no power.

**Estimands across lag structures** (2026-10-13; grid `tests/_estimand_mc.py`, overnight run; components in E15)

The article's lags (government at 3, bloggers at 1) were invented, so an estimand must not be chosen because it wins only there.

- **True shapes for both effects** (weights over lags 1..7 summing to 1): L1 (all at lag 1), L5 (all at lag 5), U (uniform), G (geometric 0.6^(k-1)).
- **One common truth for every estimand:** the true total effect over lags 1-7. Bias is measured against it for C3 as well.
- **Cells, at m ∈ {1, 4}:**
  - same shape for both layers x totals (0.25, 0.25) and (0.25, 0.05) - power;
  - different shapes at equal totals - the size of the equality test: (gov L5, blog L1), (L1, L5), (U, L1), (G, L5).

  Series are built from documents with q = p; 300 replications; seeds 8000-8299.
- **Estimands:** C3 and C7 (lag sums of model (g)); LRM = C7 / (1 - Σ own-lag coefficients); Almon C7, i.e. C7 when the S_gov and S_blog lags are constrained to a quadratic polynomial (own lags unconstrained).
- **Methods:**
  - OLS with HC3 and a z-test of the difference;
  - SIMEX with a circular-block-bootstrap percentile test (B = 199). In SIMEX the noise is added to the full lag matrix before the Almon columns are formed, so their noise correlation is kept.
- **Minimum detectable difference at 80 % power:** MDD80 = (z₀.₉₇₅ + z₀.₈) x the median SE of the difference (HC3 for OLS, bootstrap SD for SIMEX).

Expectations, set before the run (m = 1, OLS unless stated):

| estimand | bias vs the total (gov / blog) | power of the equality test at a difference of -0.20 | MDD80 | size at equal totals, different shapes |
|---|---|---|---|---|
| C7 | -40 to -50 % / -20 to -35 % for every shape | 0.08-0.15 | 0.30-0.45 | 0.04-0.10 |
| C3 | ~ C7 for L1; about -19 % more for G; -57 % more for U; ~ -100 % for L5 | L1 0.20-0.40, G 0.15-0.30, U 0.05-0.12, L5 at size | 0.20-0.30 | (L5, L1): 0.20-0.50; (L1, L5): 0.10-0.30 |
| LRM | ~ C7 (own lags ~ 0), SD 5-15 % larger | ~ C7 | 0.30-0.50 | ~ C7 |
| Almon C7 | within ±10 % of C7 for U and G; ±15 % for spikes; SD 20-40 % smaller | 0.10-0.25 | 0.25-0.40 | 0.05-0.15 |
| SIMEX (all) | gov C7 -20 to -35 % | <= OLS | larger than OLS | 0.03-0.08 |

At m = 4, the MDD80 values are 1.3-1.6 times the m = 1 values.

**Dilution and a persistent common off-topic mood** (2026-10-13; grid `tests/_dilution_mc.py`, overnight run; components in E16)

The p-weighted daily mean mixes on- and off-topic sentiment. Off-topic sentiment that moves all layers together creates spurious cross-layer associations only if it is persistent, because every regressor is lagged by at least one day.

- **The mood process.** Off-topic documents of all layers carry a common mood: AR(1) with ρ ∈ {0.5, 0.8} and SD 0.2, plus episodes of 3-7 days with amplitude ±0.4, starting on average once in 30 days. These imitate mourning or prolonged incidents.
- **Calibration:** q = p, or the v0 miscalibration in the keyword-rejected region, q = 0.675*p (0.133 / 0.197).
- **Cells:** β2 ∈ {0 (size), 0.20 (power)}, with the article's lags; m = 1; 300 replications.
- **Series compared:**
  - (a) plain p-weighted;
  - (b) deconvolution of the on-topic mean from the p- and (1 - p)-weighted means under calibrated p: ((1 - b)*R_p - (1 - a)*R_{1-p}) / (a - b), where a = Σp²/Σp and b = Σp(1 - p)/Σ(1 - p). The gap a - b is reported, because the estimator is unstable when it is small;
  - (c) a high-precision hard threshold, p >= 0.7. Its expected precision is 0.83-0.86 under calibration. Empty layer-days at τ = 0.7 on the real v0 weights: government 4, bloggers 0, mass 1. **Empty days are carried forward in the regressors only.** The row whose dependent S_mass is empty is dropped (266 of 267 rows), because carrying the dependent series forward would inflate its own-lag coefficient. The version committed in be80e1d still carried S_mass; this was corrected before the overnight run, and E16 guards it;
  - (d) the plain series plus an off-topic control: the daily mean score of documents with p < 0.05 per layer, at lags 1..7;
  - (d′) the same control from a daily random sample of min(50, N) off-topic documents per layer-day;
  - an oracle on the true on-topic series as reference.
- **Reported:** HC3 blogger test ((g) max|t|), z-tests of C7_blog = 0 and C7_blog - C7_gov = 0, and the bias of C7 and of the difference.

The sentiment model is not validated on off-topic texts. Variant (d) is therefore an **off-topic control, not a measure of mood**.

Expectations, set before the run (size of the blogger test / power at β2 = 0.20):

| series | ρ = 0.5 | ρ = 0.8 | v0 miscalibration |
|---|---|---|---|
| (a) plain | 0.06-0.12 / ~ 0.7 | 0.08-0.20 / ~ 0.7 | +0.02 to +0.05 on size |
| (b) deconvolution | 0.05-0.08; SD of C7 1.5-3 times plain | same | size between (a) and nominal |
| (c) threshold p >= 0.7 | 0.05-0.10 / 0.4-0.6 | 0.05-0.10 | about the same |
| (d) off-topic control | 0.05-0.08; power 0.05-0.15 below plain | same | same |
| (d′) sampled control | within ±0.03 of (d) | same | same |

The gap a - b should be at least 0.2 on every day (median 5th percentile 0.3-0.5). *Missed before the run:* a and b depend only on p, so the gap is already known. Its minimum is 0.17 / 0.20 / 0.18 (gov / blog / mass) and its 5th percentile 0.26 / 0.31 / 0.25, both below the expectation.

The sampled control differs from the full one only for mass: the government and blogger pools have fewer than 50 documents on 239 and 206 of 274 days, against 0 days for mass.

**For the specification (record, no action now; author, 2026-10-13):**

- **The hard-threshold value τ = 0.7 for series (c) was chosen after looking at the daily counts.** That is acceptable for the simulation. The specification must pre-register the threshold and a sensitivity range before any real results.
- **A threshold series carries empty days forward only in the regressors, never in S_mass.** This was confirmed after a correction before the overnight run (see (c) above).

- **(b) and (d) need sentiment scores for low-p (off-topic) documents.** That conflicts with a sentiment-scoring floor on p_on_topic (§8).
- **For (d), a sample may be enough.** A daily random sample of clearly off-topic documents per layer (50 per layer-day, or all where fewer exist, with known inclusion probability) may suffice instead of scoring the whole corpus. The overnight grid reports whether the sampled control performs like the full one.
- **Scoring time of the whole corpus, by candidate model** (283,093 documents; projections from §6 and the relevance v0 logs):

  | model | time |
  |---|---|
  | `tfidf_lr` | ~ 0.08 h |
  | `e5_lr` | minutes: the e5-small embeddings of all v5 documents already exist (§10) |
  | `bilstm` | ~ 0.23 h |
  | `mbert_ft` | ~ 35.6 h |
  | `xlmr_ft` | ~ 30.4 h |

  Sampling therefore matters only if a fine-tuned transformer is selected.
- **The series construction and the scoring scope must be decided together.**

**Overnight run (2026-10-13), estimated time from the smoke runs:**

| run | per replication | time |
|---|---|---|
| `_dilution_mc.py` (8 cells x 300) | ~ 0.12 s | ~ 5 min |
| `_correction_mc.py --boot` (24 x 300) | ~ 1.33 s | ~ 2.7 h |
| `_estimand_mc.py --boot` (24 x 300) | ~ 2.1 s | ~ 4.2 h |
| **total** | | **~ 7.0 h**, within the 8-hour night with about one hour of margin |

No replication count was reduced.

**Overnight run: results (2026-10-14)**

The transcript `logs/run_overnight_2026-10-13.txt` ends with ALL DONE; only the three summaries were read. Each records run identity HEAD 53725ff (the carry-forward fix) with a clean tree: `git_dirty` false, no dirty or untracked paths. Durations: dilution 259 s, correction bootstrap 9,228 s, estimands bootstrap 14,773 s (6.8 h against the 7.0 h estimated). 300 replications per cell.

Monte Carlo standard errors (MCSE): for a rejection rate at R = 300, √(p(1 - p)/300) is 0.013 at 0.05, 0.023 at 0.80 and 0.029 at 0.50; for a median, about 1.25*SD/√300 = 0.072*SD. Every cell of every grid uses seeds 8000-8299, so cells are paired (common random numbers). They cannot be pooled as independent replications. Differences between cells are more precise than the per-cell MCSE, by an amount the summaries cannot give: they store no per-replication results.

*Dilution and mood* (m = 1, HC3, (g) max|t| blogger test; size at β2 = 0 / power at β2 = 0.20; MCSE 0.010-0.015 for sizes, 0.021-0.029 for power):

| series | ρ 0.5, calibrated | ρ 0.5, v0 | ρ 0.8, calibrated | ρ 0.8, v0 |
|---|---|---|---|---|
| oracle (on-topic series without noise) | 0.033 / 0.813 | 0.033 / 0.813 | 0.033 / 0.813 | 0.033 / 0.813 |
| (a) plain | 0.223 / 0.610 | 0.210 / 0.543 | 0.337 / 0.783 | 0.370 / 0.767 |
| (b) deconvolution | 0.070 / 0.620 | 0.070 / 0.600 | 0.070 / 0.617 | 0.067 / 0.593 |
| (c) threshold p >= 0.7 | 0.073 / 0.420 | 0.070 / 0.423 | 0.073 / 0.420 | 0.067 / 0.430 |
| (d) off-topic control | 0.060 / 0.233 | 0.047 / 0.163 | 0.070 / 0.337 | 0.060 / 0.263 |
| (d′) sampled control | 0.050 / 0.260 | 0.043 / 0.203 | 0.060 / 0.357 | 0.057 / 0.323 |

Bias of the comparison C7_blog - C7_gov: median minus truth; positive means towards bloggers. The truth is -0.25 at β2 = 0 and -0.05 at β2 = 0.20; MCSE 0.013-0.021.

| series | β2 = 0: ρ 0.5 cal / v0; ρ 0.8 cal / v0 | β2 = 0.20, same order |
|---|---|---|
| oracle | -0.002 in all four | +0.001 in all four |
| (a) plain | +0.279 / +0.294; +0.328 / +0.345 | +0.138 / +0.154; +0.169 / +0.184 |
| (b) deconvolution | +0.099 / +0.131; +0.099 / +0.138 | +0.057 / +0.076; +0.056 / +0.078 |
| (c) threshold | +0.158 / +0.194; +0.175 / +0.228 | +0.076 / +0.101; +0.098 / +0.126 |
| (d) control | +0.144 / +0.126; +0.148 / +0.148 | +0.043 / +0.040; +0.056 / +0.058 |
| (d′) sampled control | +0.130 / +0.152; +0.154 / +0.171 | +0.044 / +0.047; +0.060 / +0.063 |

Reading:

- **The 0.07 of (b) and (c) is not distinguishable from 0.05.** 21 rejections in 300: the exact one-sided binomial p is 0.078, the Clopper-Pearson 95 % CI 0.044-0.105. The four cells are not four confirmations, because they share seeds; the oracle column is identical in all of them. Detecting 0.07 against 0.05 (one-sided 5 %, power 0.8) would need about 820 independent replications. On the same seeds the oracle series gives 0.033.
- **(d′) has more power than (d) because it removes less mood, not because it is more precise.** From (d) to (d′) both C7 move towards the plain values: blogger +0.002 to +0.013, government -0.007 to -0.016. Their SDs are equal within 0.002, and the size does not rise (-0.003 to -0.010). The 50-document sample measures the mood with sampling error, so less of it is absorbed. In this process the remaining mood confounding pushes the blogger coefficient up (plain series at β2 = 0: C7_blog +0.11 to +0.16), in the direction of the simulated effect, and that shows as power. On real data its sign is unknown, so this advantage of (d′) is not one to rely on. The max|t| gain (+0.020 to +0.060) cannot be decomposed further: per-lag estimates and paired outcomes are not stored. The z-test of C7_blog moves less (0.000 to +0.020).
- **(b) keeps its size under the v0 miscalibration, but its comparison is biased more.** The bias towards bloggers rises from +0.056/+0.057 to +0.076/+0.078 at β2 = 0.20, and from +0.099 to +0.131/+0.138 at β2 = 0. C7_gov is -22 % under v0 against -15 to -16 % calibrated; C7_blog is +8 to +11 % in both. The mechanism: with q ≠ p, (b) returns k*(μ + signal) + (1 - k)*mood, with k = [(1 - b)a′ - (1 - a)b′] / (a - b), where a′ = Σpq/Σp and b′ = Σ(1 - p)q/Σ(1 - p) are the true on-topic shares; k = 1 only if q = p. The signal is rescaled by a layer- and day-specific k, and mood leaks in with weight 1 - k, so the raw coefficients scale by about k_mass / k_layer. Calibrated (b) is not unbiased either (+0.06 to +0.10): its S_gov noise is amplified by 1/(a - b).
- **The simulated mood is as large as the signal.** Its stationary SD is 0.25 (AR part 0.20; episodes cover 15 % of days), with lag-1 autocorrelation 0.61 (ρ = 0.5) and 0.79 (ρ = 0.8). The SDs of the on-topic signal are 0.25 (government), 0.22 (bloggers) and 0.16-0.18 (mass). In the plain series the mood enters with weight 1 - a (a ~ 0.57 / 0.60 / 0.41): about 0.11 / 0.10 / 0.15, against a signal of a*SD ~ 0.14 / 0.13 / 0.07. In S_mass the simulated mood is twice the signal. The grid is a strong-mood scenario, not a calibrated one.

*Attenuation corrections with bootstrap tests* (q = p or 0.7p; split-half reliability of S_gov / S_blog). "Per replication" is the median over replications of C_blog / C_gov, as in the console lines; "of medians" is median C_blog / median C_gov. Difference bias: MCSE 0.010-0.025.

| cell | reliability gov / blog | equal effects (true ratio 1, difference 0): per replication OLS / SIMEX | of medians OLS / SIMEX | difference bias OLS / SIMEX | true ratio 0.8 (difference -0.05): per replication | of medians | difference bias | OLS C_gov, lower quartile, equal effects |
|---|---|---|---|---|---|---|---|---|
| q = p, m = 1 | 0.66 / 0.88 | 1.23 / 1.08 | 1.35 / 1.16 | +0.042 / +0.030 | 1.05 / 0.88 | 1.12 / 0.98 | +0.063 / +0.047 | +0.094 |
| q = 0.7p, m = 1 | 0.48 / 0.79 | 1.24 / 1.00 | 1.45 / 1.21 | +0.048 / +0.026 | 1.07 / 0.83 | 1.26 / 1.04 | +0.073 / +0.046 | +0.080 |
| q = p, m = 4 | 0.35 / 0.67 | 1.28 / 0.94 | 1.49 / 1.28 | +0.056 / +0.046 | 1.08 / 0.75 | 1.30 / 1.12 | +0.088 / +0.066 | +0.059 |
| q = 0.7p, m = 4 | 0.21 / 0.50 | 1.09 / 0.72 | 1.51 / 1.39 | +0.058 / +0.057 | 0.82 / 0.55 | 1.33 / 1.22 | +0.091 / +0.081 | +0.039 |
| q = p, m = 16 | 0.12 / 0.34 | 0.61 / 0.42 | 1.52 / 1.54 | +0.045 / +0.062 | 0.55 / 0.28 | 1.39 / 1.39 | +0.084 / +0.092 | +0.015 |
| q = 0.7p, m = 16 | 0.05 / 0.19 | 0.36 / 0.33 | 1.63 / 1.42 | +0.025 / +0.034 | 0.20 / 0.24 | 1.54 / 1.29 | +0.064 / +0.073 | -0.002 |

Tests: circular-block-bootstrap percentile tests, OLS / SIMEX. The blogger test is C_blog = 0; the equality test is C_blog - C_gov = 0, whose size is at β2 = 0.25 and whose power is at β2 = 0 (difference -0.25) and 0.05 (-0.20). The last column, for reference, is the HC3 (g) max|t| power at β2 = 0.20.

| cell | blogger: size | power, β2 = 0.20 | power, β2 = 0.25 | equality: size | power at -0.25 | power at -0.20 | (g) max\|t\| |
|---|---|---|---|---|---|---|---|
| q = p, m = 1 | 0.063 / 0.037 | 0.380 / 0.220 | 0.503 / 0.287 | 0.087 / 0.043 | 0.120 / 0.103 | 0.097 / 0.077 | 0.683 |
| q = 0.7p, m = 1 | 0.080 / 0.033 | 0.317 / 0.167 | 0.403 / 0.213 | 0.073 / 0.050 | 0.120 / 0.083 | 0.080 / 0.063 | 0.520 |
| q = p, m = 4 | 0.067 / 0.053 | 0.253 / 0.117 | 0.317 / 0.170 | 0.083 / 0.057 | 0.100 / 0.063 | 0.070 / 0.053 | 0.353 |
| q = 0.7p, m = 4 | 0.077 / 0.053 | 0.153 / 0.083 | 0.203 / 0.110 | 0.073 / 0.047 | 0.077 / 0.053 | 0.067 / 0.060 | 0.167 |
| q = p, m = 16 | 0.077 / 0.053 | 0.137 / 0.083 | 0.140 / 0.083 | 0.083 / 0.057 | 0.067 / 0.053 | 0.060 / 0.050 | 0.087 |
| q = 0.7p, m = 16 | 0.080 / 0.043 | 0.093 / 0.060 | 0.110 / 0.063 | 0.073 / 0.057 | 0.067 / 0.053 | 0.070 / 0.050 | 0.053 |

The EIV bootstrap tests reject in 0.000-0.007 of replications in every cell.

Reading:

- **The per-replication median ratio is not a usable measure of bias once C_gov approaches 0.** The apparent SIMEX over-correction at reliability 0.21 (0.72 and 0.55 against 1.0 and 0.8) and the apparent reversal of the OLS bias at m = 16 (0.61 and 0.36 against 1.0) appear only in that statistic. At m = 16 the lower quartile of C_gov is at 0, so about a quarter of the denominators are at or below 0. On the ratio of medians and on the difference both estimators stay biased towards bloggers in all 24 cells. This supports testing the difference, not the ratio.
- **On the difference, SIMEX is less biased than OLS down to reliability 0.21, and more biased below.** At 0.21 SIMEX is ahead in all four β2 cells, but with equal effects only by 0.001 (+0.057 against +0.058). At 0.12 and 0.05 it is behind for β2 >= 0.20. C_gov alone is less attenuated under SIMEX in all 24 cells; C_blog is mixed (slightly further from the truth under SIMEX at m = 1 for β2 >= 0.20, closer at m >= 4).
- **The leaked blogger effect at a true ratio of 0 does not vanish at higher noise.** C_blog under OLS is 0.029-0.051 in all six cells (MCSE 0.007-0.012). What falls is C_gov (0.128 -> 0.039), so the per-replication ratio collapses towards 0 once its denominator straddles 0. Two forces offset each other: a noisier S_gov loses more of its effect, and a noisier S_blog stands in for S_gov less well. SIMEX removes part of the leak at m = 1 (0.021 and 0.032) but not at higher noise (0.046-0.057).
- **SIMEX holds the size of both bootstrap tests (0.033-0.057); the OLS bootstrap is slightly oversized** (blogger 0.063-0.080; equality 0.073-0.087, the latter from its bias towards bloggers). The equality test has power <= 0.12 everywhere, at most about twice its size. The C_blog test loses to (g) max|t| (OLS 0.38 against 0.68 at m = 1), because the true blogger effect sits on one lag.
- **SIMEX costs precision.** Its SD is 1.2-1.8 times that of OLS, and its RMSE for the difference is larger than OLS in all 24 cells. Its case is bias and the size of the tests, not accuracy.

*Estimands with bootstrap* (q = p; OLS: HC3 z-test; SIMEX: circular-block-bootstrap percentile test). Size is over the 8 equal-total cells; power is the equality test at a difference of -0.20. MDD80 = 2.80 x the median SE of the difference (HC3 for OLS, bootstrap SD for SIMEX); in brackets, 2.80 x the Monte Carlo SD. MCSE of the rates 0.010-0.029.

| estimand | m | OLS size | OLS power | OLS MDD80 | SIMEX size | SIMEX power | SIMEX MDD80 | corr(Ĉ_gov, Ĉ_blog), OLS |
|---|---|---|---|---|---|---|---|---|
| C3 | 1 | 0.037-0.450 (different shapes 0.147-0.450) | 0.037-0.167 | 0.25-0.26 | 0.037-0.310 | 0.050-0.170 | 0.34-0.35 (0.29-0.30) | -0.10 to -0.15 |
| C7 | 1 | 0.043-0.067 | 0.073-0.097 | 0.39-0.41 | 0.043-0.060 | 0.080-0.087 | 0.54-0.57 (0.49-0.52) | -0.39 to -0.48 |
| LRM | 1 | 0.050-0.073 | 0.067-0.090 | 0.42-0.44 | 0.043-0.057 | 0.080-0.087 | 0.63-0.67 (0.55-0.58) | -0.43 to -0.54 |
| Almon C7 | 1 | 0.047-0.073 | 0.083-0.117 | 0.38-0.40 | 0.053-0.063 | 0.090-0.103 | 0.55-0.58 (0.50-0.53) | -0.40 to -0.48 |
| C3 | 4 | 0.043-0.280 (different shapes 0.060-0.280) | 0.037-0.070 | 0.29 | 0.040-0.210 | 0.047-0.070 | 0.45-0.46 (0.40-0.41) | -0.10 to -0.14 |
| C7 | 4 | 0.033-0.067 | 0.050-0.070 | 0.44-0.46 | 0.047-0.063 | 0.060-0.073 | 0.71-0.74 (0.66-0.68) | -0.33 to -0.38 |
| LRM | 4 | 0.030-0.077 | 0.047-0.077 | 0.45-0.46 | 0.047-0.063 | 0.060-0.070 | 0.88-0.95 (0.73-0.75) | -0.35 to -0.42 |
| Almon C7 | 4 | 0.043-0.087 | 0.050-0.080 | 0.44-0.45 | 0.043-0.060 | 0.073-0.083 | 0.71-0.75 (0.67-0.69) | -0.33 to -0.37 |

Reading:

- **C3 is excluded.** It measures the effect over lags 1-3 only. When shapes differ at equal totals its difference is a true difference in C3, not in the total effect, so it rejects in 0.15-0.45 of replications at m = 1 and 0.06-0.28 at m = 4; for L5 its bias against the total is -100 %.
- **C7, LRM and Almon C7 hold the size (0.030-0.087) but have no power for a difference of 0.20** (0.047-0.117, in several cells at the level of the size). HC3 is calibrated (MDD80 ~ 2.80 x MC SD); the SIMEX bootstrap SD exceeds the MC SD by 8-26 %, so the SIMEX tests are conservative.
- **MDD80 is on the attenuated scale.** A true difference is shrunk first: in the L1/L1 cell (m = 1, OLS C7) a true -0.20 is estimated at -0.087, i.e. by a factor of 0.43. The true difference needed for 80 % power is therefore larger than MDD80. The OLS MDD80 grows only 1.06-1.14 times from m = 1 to m = 4, because attenuation shrinks the estimates and their SEs together.
- **How the correlation of S_gov and S_blog drives the variance of the difference.** In the noise-free process the 7-day lag sums of S_gov and S_blog correlate at 0.52, because S_blog responds to S_gov at lag 2 (3-day sums 0.33, same day 0.17, S_gov(t-2) with S_blog(t) 0.49; 300 seeds). Positively correlated regressors make the coefficient estimates negatively correlated: corr(Ĉ_gov, Ĉ_blog) is -0.39 to -0.48 for C7 at m = 1. Noise lowers the regressor correlation, so it is -0.33 to -0.38 at m = 4, and -0.57 (β2 = 0) and -0.47 (β2 = 0.20) on the noise-free oracle series of the dilution grid (β2 = 0.20 value added 2026-10-14). Since Var(Ĉ_blog - Ĉ_gov) = Var(Ĉ_gov) + Var(Ĉ_blog) - 2*corr*SD_gov*SD_blog, a negative correlation inflates the variance of the difference and deflates that of the sum. In the L1/L1 cell, Var(difference) is 1.44 times Var(Ĉ_gov) + Var(Ĉ_blog), and the SD of the difference is 0.142 against 0.089 for the sum. For two regressors with correlation r, the SD of the difference scales as 1/√(1 - r); at r ~ 0.45 it is about 1.35 times its value for uncorrelated regressors of the same variance.
- **Approximate decomposition of the lost power** (normal approximation; L1/L1, m = 1, OLS C7, true difference -0.20, the measured SD held fixed): uncorrelated and not attenuated 0.48; correlated, not attenuated 0.29; correlated and attenuated (estimate -0.087) 0.094, against 0.097 observed. Without any measurement noise the limit remains: on the oracle series of the dilution grid the SD of the difference is 0.175, the power 0.34 at a difference of 0.25, and MDD80 ~ 0.49.

Expectations set before the run that were missed:

- Estimands, OLS at m = 1 unless stated:
  - C7 blogger bias: -39 % for L1 and -18 % for L5, against -20 to -35 % (U -24 % and G -33 % within; government -48 to -49 %, within);
  - C3: the extra bias over C7 is smaller than expected for G (-12 points against -19) and U (-29 against -57), because truncation and attenuation multiply rather than add; C3 power is 0.167 for L1 against 0.20-0.40, and 0.110 for G against 0.15-0.30;
  - C7 power at -0.20: 0.077 for L5 and 0.073 for U, against 0.08-0.15;
  - Almon C7: the SD of the difference is 1-3 % larger than for C7, against 20-40 % smaller; power 0.083 for L5 and 0.093 for U, against 0.10-0.25;
  - SIMEX: government C7 bias -41 to -45 %, against -20 to -35 %; power above OLS for L5 (0.083 against 0.077) and U (0.087 against 0.073), against <= OLS (within the MCSE); the size of SIMEX C3 is 0.107-0.310 at different shapes, against 0.03-0.08;
  - MDD80 at m = 4: 1.06-1.14 times the m = 1 values for OLS, against 1.3-1.6 (SIMEX 1.30-1.41, within).
- Dilution:
  - (a) plain size: 0.210-0.223 at ρ = 0.5 and 0.337-0.370 at ρ = 0.8, against 0.06-0.12 and 0.08-0.20; the v0 effect on its size is -0.013 at ρ = 0.5, against +0.02 to +0.05 (+0.033 at ρ = 0.8, within); its power at ρ = 0.5 is 0.54-0.61, against about 0.7;
  - (b): the SD of C7 is 0.72-0.91 times that of plain, against 1.5-3 times. This is consistent with the mood in the plain series adding more coefficient variance than the 1/(a - b) amplification adds to (b);
  - (d): power 0.38-0.50 below plain, against 0.05-0.15 below; size 0.047 in one cell, against 0.05-0.08;
  - (d′): power 0.040 and 0.060 above (d) in the v0 cells, against within ±0.03.

**What the simulations imply for the specification** (memo, 2026-10-14; options only, nothing chosen)

*1. Series construction.* Measured at m = 1 under the strong simulated mood:

| option | size / power of the blogger test | bias of the comparison towards bloggers | requires | open risk |
|---|---|---|---|---|
| (a) plain p-weighted | 0.21-0.37 / not interpretable | +0.14 to +0.35 | nothing beyond §8 | spurious lagged associations if real off-topic mood is common and persistent; nominal without mood (earlier grids) |
| (b) deconvolution | 0.07 / 0.59-0.62 (oracle 0.81) | +0.06 to +0.10 calibrated; +0.08 to +0.14 under v0 | p calibrated in every p region; scores for all documents; a - b large on every day | noise ∝ 1/(a - b); miscalibration rescales the layers differently |
| (c) threshold p >= τ | 0.07 / 0.42-0.43 | +0.08 to +0.23 | τ and a sensitivity range pre-registered; the carry-forward rule; no low-p scoring | discards documents; empty days |
| (d), (d′) off-topic control | 0.04-0.07 / 0.16-0.36 | +0.04 to +0.17 | scores for low-p documents (all, or a sample of 50 per layer-day) | the model is not validated on off-topic text; (d′) absorbs less mood |

To be measured on real data before choosing, from scores only, with no regression, and with the decision thresholds fixed before the numbers are computed:

- **Mood strength.** O_layer,t = the mean score of documents with p < 0.05 per layer-day (or of the sample). Its between-day variance net of the within-day sampling variance, against the same quantity for the on-topic series (p >= 0.7).
- **Commonality.** Cross-layer correlations of O, disattenuated by their split-half reliabilities, and the variance share of their first principal component.
- **Persistence.** The autocorrelations of O and of its common component at lags 1-7 (only persistent mood creates spurious lagged associations), and runs beyond ±2 SD (episodes).
- **a - b per layer-day under the final relevance classifier, and its calibration in the keyword-rejected region.** The v0 miscalibration caused (b)'s extra bias.

Off-topic gold documents are coded Neutral by the codebook, so labels cannot measure the mood. O measures what the sentiment model does on off-topic text, which is exactly what enters the plain series.

*2. Attenuation.*

- **Option: SIMEX (within-day V̂) for C and for the difference, used only if split-half reliability reaches a pre-registered threshold.** The reliability is either the lower of S_gov and S_blog, or the lowest of the three series; in this grid S_mass is within 0.03 of S_gov, so the choice changes nothing here. Candidate threshold: **0.35**. At every grid point at or above 0.35, SIMEX was less biased than OLS for the difference, held the size of both bootstrap tests and moved the ratio of medians towards the truth. On the difference the crossing lies between 0.12 and 0.21, not between 0.21 and 0.35: that bracket came from the per-replication median ratio.
- **Pre-registering 0.35 needs no finer grid.** A finer grid is needed only to use SIMEX below 0.35. It would be a point-estimate run (no bootstrap, about 20 s per cell) at m between 4 and 16 that stores paired per-replication estimates. Unpaired, the OLS-SIMEX gaps at 0.21 (0.001-0.040) are within about two MCSE.
- **SIMEX corrects noise, not dilution, and only part of the noise.** Government C7 is -41 to -45 % under SIMEX against -48 to -49 % under OLS (estimand grid, m = 1).
- **SIMEX's main gain here is the size of the tests; its bias reduction is modest** (2026-10-14). The bootstrap blogger test has size 0.033-0.053 under SIMEX against 0.063-0.080 under OLS; the equality test 0.043-0.057 against 0.073-0.087. The bias of the difference at equal effects falls from 0.042 to 0.030 at reliability 0.66 and not at all at 0.21 (0.058 -> 0.057). With a larger true difference the reduction at 0.21 is larger (0.229 -> 0.189 at a difference of -0.25). The size control held at every reliability in the grid, including below 0.35; the threshold above concerns bias only.
- **Below the threshold, options:** (i) OLS-HC3 as the primary estimate, labelled as attenuated, with the measured reliabilities and the direction of the bias, and SIMEX as a sensitivity analysis; (ii) the same, with the comparison reported only descriptively. In neither is there a confirmatory claim about the difference.
- **Direction of the attenuation bias (record).** It points towards the layer with the higher reliability: bloggers in all 24 cells, because S_gov is the noisiest series. The reversal suggested at very high noise (per-replication ratio 0.61 and 0.36 at a true 1.0, m = 16) is an artifact of the ratio statistic: there the ratio of medians (1.52 and 1.63) and the difference (+0.045 and +0.025) still point towards bloggers. At very high noise the comparison is not reversed but uninformative, because both sums shrink towards 0. If on real data the government series were the more reliable one, the bias would point towards the government.

*3. Primary question: government against bloggers.*

- **The comparison cannot be a confirmatory test at T = 274.** For a difference of 0.20 the equality test has power 0.05-0.12 (C7, LRM, Almon C7; OLS and SIMEX). MDD80 is 0.38-0.46 for OLS and 0.54-0.95 for SIMEX, on the attenuated scale.
- **Any MDD reported in the dissertation must be on the true scale** (2026-10-14). The OLS MDD80 is on the attenuated scale. In the L1/L1 cell (m = 1, C7) a true -0.20 is estimated at -0.087. With proportional shrinkage, the minimum detectable true difference is therefore 0.40 / 0.434 ~ 0.92. The conversion is not unique, for two reasons:
  - the estimate at equal effects is +0.023, not 0;
  - the layers shrink differently (government x0.49, bloggers x0.61 in this cell).

  A linear conversion through the two cells gives 0.77 for a government advantage and 0.69 for a blogger advantage. **The SIMEX MDD80 is not on the true scale either.** SIMEX removes the noise only in part and the dilution not at all: a true -0.20 is estimated at -0.102, and the true-scale MDD is 0.85-1.08 (proportional 1.08; linear 0.93 for a government advantage, 0.85 for a blogger advantage). Every reported MDD must therefore be explicitly converted, with the conversion stated. A SIMEX-based figure is not on the true scale by itself.
- **Three causes, measured above:**
  - the collinearity of S_gov and S_blog, which the two-step flow hypothesis itself implies (S_blog follows S_gov): corr(Ĉ_gov, Ĉ_blog) ~ -0.45;
  - differential attenuation: the noisiest series, S_gov, loses the most, which shrinks a government advantage;
  - T = 274 with the process's residual variance: the noise-free series still gives MDD80 ~ 0.49.

  Collinearity is a likely cause but not the only one. At m = 1 the attenuation costs more power (0.29 -> 0.09) than the collinearity (0.48 -> 0.29).
- **Even with perfect measurement the comparison would not be confirmatory** (2026-10-14). On the noise-free oracle series (dilution grid, article lags, T = 274) the SD of the difference is 0.175. So MDD80 ~ 0.49, the measured power at a difference of 0.25 is 0.34 (MCSE 0.027), and the normal-approximation power at 0.20 is 0.21. Collinearity is not the only cause there either. Without the oracle's correlation of the estimates (-0.47 to -0.57), MDD80 would be 0.32-0.36 and the power at 0.20 0.35-0.42, still far from confirmatory. The remaining limit is T = 274 with the process's residual variance. The 0.29 in the previous point is a different quantity: the noisy L1/L1 cell with its attenuation bias removed, not the noise-free series.
- **Options:**
  - (i) Confirm each effect separately (≠ 0) and report the comparison descriptively, with its point estimate, CI, MDD80 and the direction of the attenuation bias. Which blogger test is confirmatory is an open decision (below); C7_blog stays the reported magnitude with its CI. The government test was not part of these grids.
  - (ii) A channel-level panel. It changes the estimand: the reaction of a channel's own, self-selected commenters to that channel's posts, not the reaction of the mass layer to the government and blogger layers. Four news channels have no comments. It is therefore not a power fix for the same question.
  - (iii) Test the two-step chain instead of a contest. Path 1 is government -> bloggers (the planned second equation: S_blog on its own lags and the S_gov lags). Path 2 is bloggers -> mass given government (model (g)). Inference is by the joint significance of both paths and/or the product of the path effects (MacKinnon et al. 2002). That study is cross-sectional, so a lagged time-series version must be simulated first. In a lag model the indirect effect at horizon h is the convolution of the two lag polynomials. The product of the two 7-day sums equals the total indirect effect only over a horizon that covers both windows (up to 14 days), so the horizon is part of the estimand.

  What the (iii) simulation would need (not run):
  - a DGP with both paths: path 1 as in the article (S_blog = 0.35*S_gov(t-2)), path 2 at β2 ∈ {0, 0.05, 0.20, 0.45};
  - size under the composite null: path 1 = 0 with path 2 ≠ 0, path 1 ≠ 0 with path 2 = 0, and both 0, with the size taken as the maximum. The cell "path 1 ≠ 0, path 2 = 0" with a noisy S_gov is the critical one: the correction grid shows a spurious C_blog of 0.03-0.05 there;
  - power at the article's magnitudes and at the smaller β2;
  - the measurement noise and dilution of these grids (m, q, the chosen series construction, mood if (a)), for OLS and SIMEX. In path 1, the noise of S_blog is in the dependent variable (no attenuation), but the noise of S_gov is in the regressor (attenuation);
  - the tests: joint significance (both p < 0.05); the product with a circular-block-bootstrap percentile interval; for comparison, the first-order delta-method z of the product; HC3; T = 274.

Reference: D. P. MacKinnon, C. M. Lockwood, J. M. Hoffman, S. G. West and V. Sheets, "A comparison of methods to test mediation and other intervening variable effects," *Psychological Methods*, vol. 7, no. 1, pp. 83-104, 2002, doi 10.1037/1082-989X.7.1.83 (Crossref record; content not read).

**Open decision: the confirmatory blogger-influence test** (2026-10-14; one more grid is required; it is not built or run)

- **The confirmatory blogger test is not fixed yet.** The 0.85 power of (g) at T = 274 was measured with the blogger effect concentrated at lag 1 and without measurement noise. max|t| is strongest for a concentrated effect, and the sum for a spread one. Choosing (g) from that figure would tune the test to the article's invented lag.
- **The same test serves path 2 of option (iii).** The grid is therefore needed for any primary question.
- **The C7 sum stays the reported magnitude, with its CI,** whichever test is chosen.

The grid (to be built with tests and pre-set expectations; runtime estimated from a smoke run; not run before the approval):

- **Tests:**
  - (g) max|t| with the data-driven critical value;
  - the joint Wald test of S_blog lags 1-7 (HC3);
  - the C7 sum;
  - Almon C7.
- **Blogger lag shapes:** L1, L5, U, G.
- **Noise and series:** realistic noise (m = 1, q ∈ {1.0, 0.7}); the plain and the deconvolution series. *The q scenarios are replaced by decision 3 below.*
- **Size** under the null with a **nonzero government effect.** The OLS bootstrap C_blog test showed 0.063-0.080 from the leak through the noisy S_gov.
- **Power** at a total blogger effect of 0.20.
- **R ~ 1000 per cell,** so that the MCSE of a size of 0.05 is about 0.007. At R = 300 a valid test can exceed 0.075 in some null cell by chance alone.

**Selection rule, stated before the run and applied mechanically to the results:**

1. **Size criterion.** Keep the tests whose size is <= 0.075 in every null cell of the deconvolution series. The plain-series cells are reported but excluded from the rule, because their size failure comes from the mood, not from the test.
2. **Maximin power.** Among those tests, choose the one with the highest minimum power across the four lag shapes.
3. **Tie.** If the maximin powers of the best tests differ by less than 2 Monte Carlo SE, choose the joint Wald test as the standard default.
4. **No test passes.** Choose the one with the smallest maximum size, and report the distortion.
5. **Re-application.** The size criterion uses the deconvolution cells now. If the specification later selects a different series construction (threshold or off-topic control), the whole rule - size criterion and maximin power - is re-applied on that series before finalizing, because the power ranking can change too. The rule applied to the final series governs.

Not fixed by the author; to be proposed with the grid code and confirmed before the run:

- **the mood in the DGP** (the plain cells fail on size only if the mood is present): ρ = 0.5, 0.8 or both, and its magnitude;
- **the government effect in the null cells:** total 0.25 as in every grid so far; its lag shape (the article's lag 3, or the four shapes);
- **q = 0.7 for the deconvolution series:** (b) assumes calibrated p, so q = 0.7p makes it miscalibrated in every p region. That is stronger than the v0 pattern (0.675p in the keyword-rejected region only). Either it is a deliberate stress cell, or the v0 pattern is used instead;
- **the precise reading of the rule:**
  - "minimum power across the four lag shapes": proposed as the minimum over shapes x q on the deconvolution series;
  - "differ by less than 2 Monte Carlo SE": proposed as 2*√(p̂(1 - p̂)/R) with p̂ the best maximin power. The tie set is the passing tests within that distance of the best;
  - the joint Wald test is chosen if it is in the tie set; if it is not (or failed the size criterion), the best maximin test is chosen.

**Decisions for the blogger-test grid** (2026-10-14; recorded before the grid was built; they settle the open points above)

1. **Mood: ρ = 0.8 only,** so that R ~ 1000 stays affordable. On the deconvolution series both ρ gave the same size (0.067-0.070). The mood SD and the episodes are as in the dilution grid.
2. **Government effect:** a total of 0.25 in all four lag shapes in the null cells. In the power cells the government shape equals the blogger shape.
3. **Calibration: two scenarios for both series,** calibrated (q = p) and the real v0 pattern (q = 0.675*p in the keyword-rejected region, q = p elsewhere). **The uniform 0.7p stress was considered and dropped.** The author's "q ∈ {1.0, 0.7}" meant the n x 0.7 noise sensitivity of the correction grid. For the deconvolution series it becomes a miscalibration in every p region, and the evidence supports only the v0 pattern: 0.133 observed against 0.197 predicted, in the keyword-rejected region only (recall check).
4. **Reading of the rule:**
   - the maximin is taken over the lag shapes x {calibrated, v0 pattern} on the deconvolution series;
   - 2 MCSE = 2*√(p̂(1 - p̂)/R), with p̂ the best maximin power;
   - the tie set is all tests (that pass the size criterion) within 2 MCSE of the best maximin. If the joint Wald test is in the tie set, it is chosen; otherwise the best maximin test is chosen;
   - if no test passes, the test with the smallest maximum size over the deconvolution null cells is chosen.

   This single-test MCSE is wider than the paired SE of a difference (all tests share seeds and replications), so ties are somewhat more likely. That is accepted as a conservative choice.
5. **One noise level (m = 1) in this grid.** The follow-up is planned but is not part of this run. After the rule selects a test, that test runs once at m = 4 with the same null cells (deconvolution series, four government shapes x {calibrated, v0 pattern}), R ~ 1000.
   - Pre-set criterion: size <= 0.075 in every null cell. Power is reported descriptively only; it falls at higher noise for any test, through attenuation.
   - If the size criterion fails at m = 4, it is recorded as a limitation.
   - If the selected test is not the joint Wald test, the joint Wald test is reported alongside as a robustness check. If it is, only the size distortion is reported.
   - **The primary test is not changed after seeing these results.**

6. **Reference distributions: the same asymptotic references for all four tests** (2026-10-14; pre-run choice).
   - The joint Wald test uses χ²(7); C7 and Almon C7 use N(0, 1); max|t| uses the data-driven critical value from the multivariate normal.
   - This is statsmodels' default for a robust covariance: `use_t` is False unless `cov_type` is nonrobust. That was checked in the installed statsmodels 0.15.0: nonrobust True, HC3 False, HAC False.
   - It is also the convention of every robust (HC3, HAC) test in the earlier grids, so the results stay comparable. The exceptions in those grids are the VAR Granger tests with classical covariance, which used F (`kind="f"`, which is statsmodels' nonrobust default as well), and the fixed-b rows, which used a simulated critical value.
   - Finite-sample references (F, t, multivariate t) were considered and not adopted. Mixing references across the four tests is not allowed, because the rule compares the tests with each other.

Resulting grid: 8 process configurations (4 null, 4 power) x 2 calibration scenarios = 16 cells. Each replication builds both the plain and the deconvolution series from the same documents, so there are 32 series cells. R = 1000, seeds 8000-8999, T = 274, m = 1.

Expectations, set before the run and before the smoke run. They are based on the dilution grid (government L3, ρ = 0.8, deconvolution: max|t| size 0.067-0.070, C7 z-test size 0.070-0.073, C7_blog bias at the null +0.055 to +0.071; power at a blogger L1 effect of 0.20: max|t| 0.59-0.62, C7 0.32-0.34) and on the noise-free procedure grid (joint Wald 0.86 against max|t| 0.87 at β2 = 0.20).

| | max\|t\| | joint Wald | C7 | Almon C7 |
|---|---|---|---|---|
| size, deconvolution, per null cell | 0.05-0.09 | 0.05-0.09 | 0.06-0.10; highest for government L5 and U, whose lags S_blog proxies most directly | 0.06-0.10, as C7 |
| size, plain | 0.30-0.40 | 0.30-0.50 | 0.12-0.20 | 0.12-0.20 |
| power, deconvolution, calibrated: L1 / L5 / U / G | 0.50-0.65 / 0.45-0.65 / 0.10-0.20 / 0.20-0.35 | 0.45-0.62 / 0.40-0.60 / 0.10-0.25 / 0.20-0.35 | 0.28-0.40 in every shape | 0.28-0.40 in every shape |
| maximin, deconvolution | 0.10-0.20 (U) | 0.10-0.25 (U) | 0.28-0.38 | 0.28-0.40 |

- The v0 pattern changes size by at most ±0.01 and lowers power by 0 to 0.05 against calibrated.
- C7_blog bias at the null on deconvolution: +0.04 to +0.08, largest for government L5.
- **Expected outcome of the rule:** C7 or Almon C7 if they pass the size criterion, because U caps the maximin of max|t| and of the Wald test. They are expected to fail it in at least one null cell (leakage at 0.07-0.10 against a limit of 0.075 with MCSE 0.007). In that case the joint Wald test is chosen, either as the best maximin or within the tie.
- Runtime: about 0.12 s per replication (the dilution grid's rate), i.e. about 0.5 h for 16 x 1000 replications; expected range 0.4-1.0 h.

**Grid built, not run** (2026-10-14)

Code:
- `tests/_blogtest_mc.py`: the cells, the replication, the summary with sanity counts, and the rule inputs (deconvolution cells only). Summary: `logs/estimation_mc/blogtest.json`.
- In `tests/test_sentiment_estimate.py`:
  - `blog_tests`: the four tests on model (g) with HC3;
  - `select_blog_test`: the rule, which the grid applies mechanically to the deconvolution cells;
  - group E17: 16 checks.

E17 checks:
- the Wald statistic, C7 and Almon C7 with their HC3 SEs against statsmodels, with the restriction and contrast built in the test;
- the max|t| and C7 decisions against `blog_test_c7` (30 replications);
- every decision against the tabulated χ²(7) 14.0671 and z 1.960 (300 null replications);
- the size of all four tests on noise-free series with a government effect: <= 0.10, measured 0.05-0.06;
- the power at β2 = 0.45: >= 0.90, measured 0.95-1.00;
- short, empty and NaN series -> ValueError;
- the rule on hand-written cases: 0.075 passes and 0.076 fails; a tie goes to Wald; Wald failing size; no test passing; exact ties; invalid inputs;
- the grid's cells and parameters against the decisions above;
- the rule inputs (deconvolution only).

**Negative controls: 15 in-memory mutations, all caught:**
- Wald df K - 1;
- classical instead of HC3 in the main and in the Almon model;
- the C7 SE without covariances;
- a wrong Almon C7 vector;
- < instead of <=;
- the mean instead of the minimum;
- a tie width of 1 MCSE;
- the default ignored;
- the no-pass branch taking the best maximin;
- the NaN guard and the length guard removed;
- the power cells' government shape fixed at L3;
- the rule applied to the plain series;
- a uniform 0.7 instead of the v0 pattern.

The first version missed the df mutation; the check against the tabulated critical values was added for it.

Implementation details beyond the author's wording, needed for a mechanical rule (agreed by the author, 2026-10-14):
- an exact tie in the maximin is broken by the lower maximum size, then by the order max|t|, Wald, C7, Almon C7;
- in the no-pass branch, an exact tie is broken by the higher maximin, then by the same order;
- a size of exactly 0.075 passes (<=, with a 10⁻¹² floating-point tolerance).

**Smoke run** (5 replications, uncommitted code): 0.10 s per replication, so 1,600 s ~ 0.44 h projected for 16 x 1000, within the expected range. Sanity counts:
- 283,093 documents, with no nulls in `actor_type`, `language`, `p_on_topic` and `keyword_pass`;
- counts by layer and language in the summary;
- 267 rows in every regression.

Its rejection rates come from 5 replications and are not results.

**Full run:** after the commit, on a clean tree, with the approval: `venv\Scripts\python tests\_blogtest_mc.py`, which writes `logs/estimation_mc/blogtest.json`.

Suite: 2,050 checks in both modes (pytest and script mode), up from 2,034 by the 16 E17 checks; ruff clean.

**Blogger-test grid: results** (run 2026-10-14 on a clean tree at `ed253f5`; `logs/estimation_mc/blogtest.json`; R = 1,000, T = 274, 0.10 s per replication, 1,613 s in total; recorded 2026-10-19)

The rule, applied mechanically to the deconvolution cells, **selected gmax** (max|t| with the data-driven critical value). It was the only test that passed the size criterion, so the tie set is {gmax} and the reason is the highest maximin.

| test | maximum size, deconvolution null cells (cell) | margin over 0.075 in MCSE of that cell | null cells above 0.075 (of 8) | maximin power (cell) |
|---|---|---|---|---|
| **gmax** | **0.060** (government L5, calibrated; MCSE 0.0075) | -2.0 | 0 | **0.087** (U, v0 pattern) |
| joint Wald | 0.082 (government L5, v0 pattern; MCSE 0.0087) | **+0.81** | 2: government L5 calibrated 0.081 (+0.70 MCSE) and v0 pattern 0.082 | 0.19 (U, calibrated) |
| C7 | 0.098 (government L5, v0 pattern; MCSE 0.0094) | +2.45 | 2 | 0.233 (L1, v0 pattern) |
| Almon C7 | 0.106 (government L5, v0 pattern; MCSE 0.0097) | +3.18 | 3 | 0.251 (L1, v0 pattern) |

- **Wald failed the criterion by less than one MCSE,** in the two government-L5 cells only. With R = 1,000, such an excess is within Monte Carlo error: in a single cell, a test of true size exactly 0.075 reaches 0.082 or more with probability 0.216 (binomial, R = 1,000). The rule was fixed before the run and is applied as written. gmax stays the primary test, and the result is not re-opened after seeing the numbers.
- **What the choice costs.** Wald's maximin power (0.19) is more than twice that of gmax (0.087). As decision 5 provides, the joint Wald test is reported alongside gmax as a robustness check, with its size distortion stated.
- The m = 4 follow-up of decision 5 has not been run.

**Reference audit (2026-10-14; author's note of 2026-10-13, done after the run)**

Each field was checked against a located record: Crossref API (DOI metadata), zbMATH Open, Open Library, RePEc/IDEAS and the arXiv API. The content of the works was not read. The reference table of 2026-10-13 above is kept as written; this audit supersedes its "verified" column. yes = confirmed by the record named.

| reference | authors | title | venue | volume (issue) | pages | year | identifier | record | not confirmed |
|---|---|---|---|---|---|---|---|---|---|
| [1] Lütkepohl | yes | yes | yes *J. Econometrics* | yes 19 (2-3) | yes 367-378 | yes 1982 | doi 10.1016/0304-4076(82)90011-2 (found; not in §11) | Crossref | - |
| Fuller | yes Wayne A. Fuller | yes | yes Wiley | - | - | yes 1987 | yes ISBN 0-471-86187-1 (978-0-471-86187-4); online edition doi 10.1002/9780470316665 | Crossref; Open Library | - |
| Cook, Stefanski | yes | yes | yes *JASA* | yes 89; issue **428**, missing in the table above | yes 1314-1328 | yes 1994 | doi 10.1080/01621459.1994.10476871 | Crossref | - |
| Künsch | yes | yes | yes *Ann. Statist.* | yes 17 (3) | yes 1217-1241 (zbMATH; Crossref gives no pages) | yes 1989 | yes doi 10.1214/aos/1176347265 | Crossref; zbMATH Open | - |
| Politis, Romano | yes | **"A circular block-resampling procedure for stationary data"** (new) | yes in R. LePage and L. Billard (eds.), *Exploring the Limits of Bootstrap*, New York: Wiley, Wiley Series in Probability and Mathematical Statistics | - | **263-270** (new) | yes 1992 | Zbl 0845.62036; book ISBN 0-471-53631-8 | zbMATH Open (chapter and book records, editors from the book record) | - : zbMATH is kept as the verification record and the flag is removed (2026-10-14); the meeting place is omitted (database error) |
| Politis, White | yes | yes | yes | yes 23 (1) | yes 53-70 | yes 2004 | yes | Crossref | - |
| Patton, Politis, White | yes | yes | yes | yes 28 (4) | yes 372-375 | yes 2009 | yes | Crossref | - |
| Kish | yes Leslie Kish | yes | yes New York: J. Wiley | - | - | yes 1965 | - | Open Library | the page of the effective-count formula |
| Baum, Otero (secondary source for Politis-Romano) | yes C. F. Baum; J. Otero. IDEAS gives "Kit Baum; Jesús Otero"; EconPapers gives "Christopher Baum and Jesus Otero", and the series is maintained by "Christopher F Baum" | yes | yes 2026 Stata Conference, Stata Users Group | - | - | yes 2026 | yes RePEc boc:usug26:25 | RePEc/IDEAS; EconPapers (in the browser, 2026-10-14; re-fetched the same day) | - |
| MacKinnon et al. (new, memo above) | yes all five | yes | yes *Psychological Methods* | yes 7 (1) | yes 83-104 | yes 2002 | yes doi 10.1037/1082-989X.7.1.83 | Crossref | - |
| ForeComp (named in the fixed-b note, not cited) | yes Minchul Shin; Nathan Schor | "ForeComp: An R Package for Comparing Predictive Accuracy Using Fixed-Smoothing Asymptotics" | arXiv | - | - | yes 2026 | yes arXiv 2603.07458 | arXiv API | - |

Not audited, because §11 gives no bibliographic fields for them: Kiefer and Vogelsang (2005), named only as cited by ForeComp, and the methods named after their authors (Newey-West, Ljung-Box, Spearman-Brown, Sanderson-Windmeijer, Almon). Any of them cited in the article needs a located record first.

**Deconvolution (b) and the final relevance classifier (record; author's note of 2026-10-13).** The noise of (b) grows as 1/(a - b), and a and b depend only on p, i.e. on the separation of the relevance classifier. Its bias under miscalibration depends on that classifier's calibration (k above). Every conclusion about (b) in this section was computed with the v0 weights: the gap a - b, the size, the power, the bias and the v0 cells. Each must be recomputed with the final relevance classifier before (b) is chosen or rejected. The expectations set before the run stay as written; the missed a - b expectation stays a dated addendum.

**Carry-forward rule for the specification (record; author's note of 2026-10-13).** Empty layer-days are carried forward (last non-empty value) in the regressors, including the own lags of S_mass. A row whose dependent S_mass is empty is dropped; the dependent S_mass is never carried forward. The grids implement this (`_carry`, `blog_test_c7(y_raw=...)`, guarded by E16). The library does not implement it yet. `scripts/sentiment_series.py` carries only S_gov (`CARRY_LAYERS`), and `scripts/sentiment_estimate.py` refuses empty periods inside the window and leaves their treatment to the specification. **Leading empty days are truncated, never back-filled** (2026-10-14), because back-filling uses future information. The library already does this; the grids do not. They back-fill leading empty days with the first non-empty value (`_carry`). Whether any of the τ = 0.7 empty days in the dilution grid (government 4, mass 1) is a leading day was not checked.

**Open code task before any real regression:** implement the rule in `scripts/sentiment_series.py` and `scripts/sentiment_estimate.py`, with tests:
- carry-forward for every series used as a regressor, including the own lags of S_mass, not only S_gov;
- drop the rows whose dependent S_mass is empty;
- truncate leading empty days.

**Test thresholds changed after the first run (2026-10-12).** Three statistical thresholds in `tests/test_sentiment_estimate.py` failed on the first run and were changed. In each case the independent recomputation and the code were correct; the threshold was the problem. All other thresholds were set before the first run and kept.

| check | first version | first run | change and reason | now |
|---|---|---|---|---|
| E6 Granger, size of the true-null directions | R = 100, rejection <= 0.12 | S_mass -> S_gov 0.13 | Over 1,000 replications the same test rejects at 0.054, and the single-equation F at 0.051, so 0.13 was a sampling fluctuation. Changed to R = 300, <= 0.10 (nominal + about 4 binomial SD) | 0.047, 0.077, 0.043 |
| E5 VAR order | modal BIC order = 3 | BIC: order 1 in 83, order 2 in 17 of 100 | This is a property of BIC here (penalty of k² = 9 parameters per lag), not a code error. Replaced by an independent recomputation of the AIC/BIC/HQIC choice (log det Σ on a common sample). The BIC distribution is reported as an observation | 100 of 100 agree |
| E7 Ljung-Box power | S_blog without its own lag rejected >= 0.80 | 0.74 | The 0.80 had no derivation. Replaced by a residual with known strong autocorrelation (S_gov without its own lag, ρ₁ ~ 0.6, n*Σρ_k² ~ 110 at χ²(14), power ~ 1): >= 0.95. The S_blog case is reported as an observation | 1.00; S_blog 0.74 |

**Open specification decision: rule (e) and the training target** (2026-10-16; recorded, nothing decided)

Rule (e) of the codebook says: in a government channel, the evaluative speech of a listed Kazakhstani official is the channel's position. From v1.2.3 it covers direct speech and indirect speech explicitly attributed to a named person (codebook §3.3; `docs/WAVE2_DECISIONS_2026-10-05.md`).

**What the current design trains on.** §1 trains on `label_sentiment` of on-topic documents from gold, recall and wave 2. In the government layer these are not the same quantity:
- **gold:** labelled with the channel visible. Rule (e) of v1.2 (direct speech of the body's own official) is already inside the label. There is no raw label and no tag.
- **wave 2:** labelled blind. The label is the author's own evaluation (raw). Rule (e) of v1.2.3 is to be applied in post-processing, from the `OFFICIAL_QUOTE` tag and the layer.

So the planned training set mixes post-processed gold labels with raw wave-2 labels. The series is built from model predictions on the whole corpus, not from labels, so rule (e) can enter S_gov only through the model.

**Candidates.** Markers of attributed speech or any quotation mark, `scripts/wave2_recheck_markers.py`; the author chose the list with quotation marks on 2026-10-17. Counts only, 2026-10-17:

| documents | government | blogger | mass |
|---|---|---|---|
| gold, on-topic (214) | 41 of 47 | 51 of 85 | 5 of 82 |
| wave-2 sample, all 1,482 (on-topic not known until labelled) | 188 of 302 | 252 of 347 | 47 of 833 |

- A marker is not a tag: these counts are upper bounds, and the recheck decides each document.
- The recheck lists only documents the primary annotator labelled on-topic, in all layers, without layer information. On-topic candidates are 97 in gold. In wave 2 they are 75 among the 717 items labelled so far; the projection for all 1,502 is about 157 (95 % interval about 133-181). The labelling order is random, so the labelled part is a random subsample.
- No wave-2 document has a tag yet: 2 of the 717 labelled items have any note.

**Options.**

| option | what the series measures | tagged examples needed | what can be checked on gold and wave 2 |
|---|---|---|---|
| (a) train on raw labels; rule (e) stays out of the series | the authors' own evaluation in every layer, including government channels | none for training. Gold needs a raw label wherever the official's speech set the gold label (gold recheck; at most 41 government on-topic candidates) | how many government labels differ between raw and post-processed, in gold and in wave 2: the size of what (a) leaves out of S_gov |
| (b) train on post-processed labels, with the layer as a model input, or a separate government-layer model | rule (e) inside S_gov, learned from text and layer | a tag decision for every government on-topic training document with a marker (gold <= 41; wave 2 <= 188 of all sampled government documents, on-topic share not known yet) and raw labels in gold. A government-only model trains on government on-topic documents only: gold 47 plus wave-2 government on-topic (302 sampled, on-topic count not known yet) | CV within the government layer; on tagged documents, whether the predictions follow the post-processed label rather than the raw one |
| (c) a second target: the sign of the official's quoted evaluation, predicted for every document and applied in post-processing to government-layer predictions | rule (e) applied explicitly, as in the codebook | tags with a sign from all layers, since the tag depends on who speaks, not on the channel: on-topic candidates gold 97, wave 2 about 157 (projection). The number of tags of each sign is known only after the recheck, and both signs must occur | CV accuracy of the sign classifier on gold and wave-2 tags; agreement of the post-processed prediction with the post-processed label in the government layer |

How many tags are enough for (b) or (c) is not set here. It depends on the tag counts after the recheck, which are not known yet.

**Rule (e): the sensitivity analysis for option (a) is planned work** (2026-10-19). It is no longer optional: in wave 2, 72 of the 92 on-topic government documents contain official-speech markers, and the labels are almost never negative (-1 / 0 / +1 = 1 / 68 / 23). Dropping the officials' quoted evaluations may therefore change S_gov materially. Rule (e) concerns only the government layer, so the queues contain government-layer documents only. Queues, the separate field for the official's evaluation, the commands and the counts to report: `docs/WAVE2_DECISIONS_2026-10-05.md`, section "Rule (e) sensitivity: preparation (2026-10-19)". Option (a) stays the planned choice of 2026-10-18; it is not final.

**Primary question: option (iii), the two-step chain** (supervisor, approved 2026-10-19; recorded by the author)

- The supervisor approved option (iii) of the memo above ("3. Primary question") as the primary question. The chain is tested: path 1, government -> bloggers; path 2, bloggers -> mass given government. There is no government-against-bloggers contest.
- **The comparison of effect sizes (C7_gov against C7_blog) is reported descriptively only.** Point estimate, CI and MDD80, the MDD on the true scale with the conversion stated (rule of 2026-10-14). The current grid figures are in the memo: OLS 0.92 proportional, 0.77 for a government advantage and 0.69 for a blogger advantage (linear); SIMEX 0.85-1.08. They are recomputed on the final series construction and the final relevance classifier.
- Inference for the chain, and its simulation: the design below. Nothing has been run.

**Chain simulation: design** (2026-10-19; design only. No code is written and nothing is run. It waits for the approval.)

*1. Equations.* The S_blog and S_mass rows of a VAR(7), estimated by OLS equation by equation. Both use the same regressors: a constant and lags 1-7 of S_gov, S_blog and S_mass. HC3; deconvolution series; 267 rows at T = 274.
- **Path 2** (the mass equation, model (g)): the selected blogger test. The rule of 2026-10-14 applied to the grid run (`logs/estimation_mc/blogtest.json`, code `ed253f5`, clean tree) selected **gmax**: max|t| over the 7 S_blog lags, with the data-driven critical value from the multivariate normal (N_Z = 5,000 draws). It was the only test that passed the size criterion: maximum size 0.060, maximin power 0.087.
- **Path 1** (the bloggers equation): the analogous test, gmax over the 7 S_gov lags. **The S_mass lags 1-7 are controls.** The information set is that of the VAR(7), so path 1 cannot be produced by an omitted mass -> bloggers channel.
- **Direct effect** government -> mass given bloggers: gmax over the 7 S_gov lags in model (g).
- **p-values.** The gmax p-value is the share of the N_Z draws with max|z| >= the observed max|t|, under the HC3 correlation of the tested coefficients. Holm needs it. The reference distributions follow decision 6 of the blogger grid.

*2. Inference* (fixed before any run).
- **The chain is supported only if both paths reject at 0.05.** The chain null is the union {path 1 = 0} ∪ {path 2 = 0}, and the alternative is "both ≠ 0". This is an intersection-union test (Berger 1982): if each component test has level α, the test that rejects only when every component rejects has level α for the union null.
  - The reason in one line: at every point of the null at least one component null is true. The chain rejects only if that component test rejects, and that has probability <= α.
  - **So no multiplicity correction applies to the chain claim.** The cost is conservativeness: the size is about α² where both paths are 0, and the power is at most that of the weaker path.
  - The IUT p-value is max(p₁, p₂).
- **Path 1 and path 2 are reported as components of the chain,** each with its p-value, not as separate confirmatory claims. If either is claimed on its own, it joins the Holm family below.
- **Holm family** (family-wise α = 0.05): {H_chain, with p = max(p₁, p₂); H_direct, government -> mass given bloggers}. The smaller p-value is tested at 0.025; if it rejects, the larger is tested at 0.05.
- **Outside every family, descriptive only:** the product of the path effects, the comparison of effect sizes, the reverse and feedback directions, and all diagnostics.
- **Secondary: the product of the path effects** (MacKinnon et al. 2002, reference audit above).
  - θ̂ = Ĉ7_P1 * Ĉ7_P2, the sums of the 7 tested coefficients of the two equations. Its value in the DGP is A1 * B2.
  - The paper is cross-sectional, so this is a time-series adaptation. The product of the two 7-day sums is the indirect effect cumulated over 14 days without own-lag propagation, so the horizon is part of the estimand (memo above).
  - Interval: a 95 % circular-block-bootstrap percentile interval with B = 199. The block length is the correction grid's rule. Both equations are re-estimated on the same resampled rows, which keeps the cross-equation dependence.
  - For comparison, the first-order delta-method z: Var(θ̂) ~ Ĉ7_P2²*Var(Ĉ7_P1) + Ĉ7_P1²*Var(Ĉ7_P2) + 2*Ĉ7_P1*Ĉ7_P2*Cov. The cross-equation covariance comes from the shared regressor matrix and the product of the two HC3-scaled residual vectors.

*3. DGP.* An extension of `dgp_shapes`, with the same innovations, clipping and burn-in. k = 1...7.
- S_gov(t) = clip(0.6*S_gov(t-1) + η_t), η ~ N(0, 0.20²)
- S_blog(t) = clip(0.3*S_blog(t-1) + A1*Σ_k a_k*S_gov(t-k) + F*Σ_k f_k*S_mass(t-k) + ν_t), ν ~ N(0, 0.18²)
- S_mass(t) = clip(0.05 + G*Σ_k g_k*S_gov(t-k) + B2*Σ_k b_k*S_blog(t-k) + u_t), u ~ N(0, 0.15²), iid

Further settings:
- **Shapes.** a = b = g = `lag_shape(s)`, s ∈ {L1, L5, U, G}; the feedback shape f = G is fixed.
- **Guard.** With a = L2, A1 = 0.35, F = 0 and the same seed, the DGP must reproduce `dgp_shapes` exactly.
- **Measurement as in the blogger grid:** v5 documents (day, layer, p, keyword_pass); `doc_series_mood` with mood ρ = 0.8 (SD and episodes of the dilution grid); m = 1; calibration q = p or the v0 pattern. Plain and deconvolution series from the same documents; the decisions use the deconvolution series, and the plain series is reported.
- R = 1,000; seeds 9000-9999, shared by all cells.

*4. Cells.*

| config | A1 (path 1) | B2 (path 2) | G (direct) | F (mass -> bloggers) | role |
|---|---|---|---|---|---|
| N0 | 0 | 0 | 0.25 | 0 | chain null, both paths 0 |
| N1 | 0 | 0.20 | 0.25 | 0 | chain null, path 1 = 0 |
| **N2** | 0.35 | 0 | 0.25 | 0 | chain null, path 2 = 0. **The key cell:** a spurious path 2 from the noisy S_gov (the S_blog lags proxy for the true S_gov) |
| P | 0.35 | 0.20 | 0.25 | 0 | chain power |
| N1f | 0 | 0.20 | 0.25 | 0.30 | path-1 null with mass -> bloggers feedback |
| N2f | 0.35 | 0 | 0.25 | 0.30 | key cell with feedback |
| Pf | 0.35 | 0.20 | 0.25 | 0.30 | chain power with feedback |
| M | 0.35 | 0.20 | 0 | 0 | full mediation: the direct-effect null; chain power |

- **The full cross is too slow.** Separate shapes for path 1, path 2 and the direct effect x 8 configurations x 2 calibrations make 1,024 cells, about 34 h at 0.12 s per replication without the bootstrap.
- **Proposed subset:**
  - one common shape s for path 1, path 2 and the direct effect, as in the blogger grid's power cells;
  - **Part A:** the 8 configurations x 4 shapes, calibrated, with the product bootstrap: 32 cells;
  - **Part B:** the v0 pattern for the six null-relevant configurations (N0, N1, N2, N1f, N2f, M) x 4 shapes, without the bootstrap: 24 cells. In the blogger grid, the v0 pattern changed the gmax size by at most 0.004 and lowered its power by at most 0.08.
  - Total: 56 cells, 56,000 replications.
- **Feedback F = 0.30 is a proposed stress level,** to be confirmed by the author. The mass-bloggers loop gain with B2 = 0.20 is 0.06.
- **Per replication** on the deconvolution series: P1, P2, the direct test, the chain, Holm, the product (CBB in Part A only, the delta method everywhere). Also, as a diagnostic, P1 without the S_mass lags. On the plain series: P1 and P2 only.

*5. Expectations,* set before any code or run. They are based on the blogger grid of 2026-10-14. Its null cells are this grid's N2 with path 1 at lag 2: gmax size 0.041-0.060, and gmax power at a blogger total of 0.20 of 0.41 / 0.38 / 0.09 / 0.13 for L1 / L5 / U / G (calibrated). The path-1 ranges are rough: no grid has measured a test over S_gov lags.

| quantity (deconvolution) | expected |
|---|---|
| P2 size in N2, N2f | 0.04-0.07 |
| P1 size in N0, N1 | 0.04-0.07 |
| P1 size in N1f, with the S_mass controls | 0.05-0.10: the noisy S_mass controls leave part of the mass channel, the mirror of the key cell |
| P1 size in N1f, without the S_mass controls (diagnostic) | 0.10-0.40 |
| direct-test size in M | 0.05-0.10 (leakage through the noisy S_blog) |
| P1 power, L1 / L5 / U / G | 0.60-0.95 / 0.60-0.95 / 0.10-0.35 / 0.20-0.50 |
| P2 power, L1 / L5 / U / G | 0.41 / 0.38 / 0.09 / 0.13 ± 0.05, as the blogger grid |
| chain size, N2 and N2f (~ P1 power x P2 size) | 0.03-0.06 |
| chain size, N1 and N1f (~ P1 size x P2 power) | <= 0.04 |
| chain size, N0 | <= 0.01 |
| chain power, P: L1 / L5 / U / G | 0.25-0.40 / 0.25-0.40 / 0.01-0.08 / 0.03-0.10 |
| product median, true A1*B2 = 0.07 | 0.03-0.07 (Ĉ7_P1 attenuated by the noisy S_gov; Ĉ7_blog near 0.20 on the deconvolution series in the blogger grid) |
| coverage of the 95 % CBB interval of the product | 0.80-0.95 |

*6. Decision rule,* applied mechanically to the results.
- **R1, chain size.**
  - Criterion: the chain's rejection rate <= 0.075 in every chain-null cell (N0, N1, N2, N1f, N2f x 4 shapes x both calibrations: 40 cells).
  - Also the component sizes <= 0.075 where the other path is nonzero: P2 in N2 and N2f, P1 in N1 and N1f. There the chain's size approaches the component's as the other path's power grows; Berger's bound is reached only in that limit.
  - Pass -> the chain test stands as specified.
  - Fail -> the test is not changed (no re-selection after seeing the results). The maximum size, its cell and its component are reported as a limitation wherever the chain result is stated.
- **R2, direct test.** Size <= 0.075 in the M cells (both calibrations) -> it enters the Holm family as specified; otherwise it is a limitation, as in R1.
- **R3, power.** Descriptive only, per shape. The minimum over shapes is stated with the chain result. No power threshold.
- **R4, product.** Descriptive only: median bias against A1*B2, the coverage of the CBB interval, and the rejection rates of the CBB and delta tests in every Part A cell. If the coverage is < 0.90 in any Part A cell with A1*B2 ≠ 0, the text labels the product interval unreliable. No decision depends on the product.
- **R5, diagnostic.** P1 without the S_mass lags in N1f is expected to over-reject. If it stays <= 0.075, the feedback stress was too weak to show an omitted-channel problem; this is reported, and the controls stay in the specification.
- **R6, re-application.** If the specification later selects another series construction, R1 and R2 are re-applied on that series before finalizing (as rule 5 of the blogger test).
- **R7, thresholds.** 0.075 with an MCSE of about 0.007 at R = 1,000. A size of exactly 0.075 passes (<=, with a 10⁻¹² tolerance), as in E17.

*7. Runtime estimate* (no smoke run yet, because there is no code).
- Series construction and four tests: about 0.12 s per replication. The blogger grid measured 0.10 s for the series and four tests on two series.
- The CBB with B = 199 and two OLS fits per resample adds about 0.15-0.30 s.
- Part A: 32,000 replications x 0.27-0.42 s ~ 2.4-3.7 h. Part B: 24,000 x 0.12 s ~ 0.8 h.
- **Total ~ 3.2-4.5 h; expected range 2.5-6 h.** A smoke run (5 replications per cell) measures the rate once the code exists.

*8. Before the run.*
- Code: `tests/_chain_mc.py`, and `dgp_chain` and `chain_tests` in `tests/test_sentiment_estimate.py` (group E18), with tests: the `dgp_shapes` reproduction; the statistics against statsmodels; the p-value against the critical value; the IUT and Holm decisions on hand-written cases; degenerate input.
- Negative controls (in-memory mutations): P1 without the S_mass lags; gmax over the wrong block; the IUT replaced by "either rejects"; Holm replaced by unadjusted tests; feedback ignored in the DGP; the product of the wrong sums; the bootstrap fitting the two equations on different rows.
- Then a smoke run, a commit on a clean tree, and the approval of the full run.
- **Decisions needed before the code:** F = 0.30 with feedback shape G; the common-shape subset with Parts A and B; B = 199.

*Reference* (each field checked on 2026-10-19 against the Crossref record of doi 10.1080/00401706.1982.10487790; content not read; the level property is cited as the paper's result): R. L. Berger, "Multiparameter hypothesis testing and acceptance sampling," *Technometrics*, vol. 24, no. 4, pp. 295-300, 1982 (print issue November 1982), doi 10.1080/00401706.1982.10487790.
- Crossref fields: author Roger L. Berger (sole author); title "Multiparameter Hypothesis Testing and Acceptance Sampling"; container *Technometrics*; volume 24; issue 4; pages 295-300; published-print 1982-11; publisher Informa UK Limited; ISSN 0040-1706, 1537-2723.
- The same article also has the JSTOR DOI 10.2307/1267823 (Crossref, same title, volume, issue and first page 295).

**Chain simulation: decisions and code** (2026-10-19; smoke run only. The full grid runs only after the author's "yes".)

**Decisions (2026-10-19).** The design above is approved:
- feedback F = 0.30 (shape G), plus the no-feedback cells;
- the proposed subset: one common lag shape, Part A (32 cells, calibrated, with the bootstrap) and Part B (24 cells, v0 pattern, without it);
- B = 199 bootstrap samples, for the secondary product-of-effects statistic only.

**Code** (tests first; the E18 group failed with a `NameError` before the functions existed):
- `tests/_chain_mc.py`: the 56 cells, the replication, the summary with sanity counts, and the R1-R2 inputs (deconvolution series only). Summary: `logs/estimation_mc/chain.json`.
- In `tests/test_sentiment_estimate.py`:
  - `dgp_chain`: the process.
  - `chain_tests`: P1, P2, D, P1 without the S_mass lags, the chain, Holm, the product with the delta method, and the CBB.
  - `holm2`: Holm for two hypotheses.
  - `chain_rule`: R1-R2, applied mechanically.
  - Group E18: 23 checks, listed below.
- **Decision and p-value.**
  - A path rejects when max|t| exceeds `maxt_cv`, exactly as the selected blogger test. Its p-value is the share of the same draws with max|z| >= max|t|.
  - The chain decision uses the two test decisions. The IUT p-value and Holm use the p-values.
  - The two can differ only at the boundary of the interpolated quantile: 3 of 3,600 noise-free null decisions.

**E18 checks:**
- **Process.** `dgp_chain` with path 1 = 0.35 at lag 2 and F = 0 equals `dgp_shapes` exactly (3 processes). At T = 20,000, OLS (statsmodels) recovers path 1, the feedback and the own lag within 0.03.
- **Tests against statsmodels (HC3).** Agreement with statsmodels:
  - max|t| of P1, P2, D and of P1 without the S_mass lags;
  - the C7 sums;
  - the p-values, recomputed from the statsmodels correlation with the same draws;
  - the product and its delta-method z, against a row-by-row SUR sandwich computed with Kronecker products.
- **Chain and Holm on the same series.** chain = P1 and P2; p_chain = max(p₁, p₂); Holm over {chain, D}.
- **P2 is the selected test.** It equals `blog_tests` gmax in 30 of 30 replications.
- **CBB.** Both equations are fitted on the same rows; the block length is the maximum of the Politis-White rule over the three series; the interval equals an independent recomputation.
- **Noise-free size** (R = 300; limit 0.05 + 4 binomial SD = 0.100):
  - P2 in N2: 0.040;
  - P1 in N1: 0.043;
  - P1 in N1f with the S_mass controls: 0.043;
  - D in M: 0.040.
- **Noise-free power** (R = 100): P1 at 0.35*L1, P2 at 0.45*L1 and the chain: 1.00 each.
- **Degenerate input.** Short, empty or NaN series, and p-values that are NaN, > 1 or < 0, raise ValueError.
- **Hand-written cases.**
  - Holm, six cases.
  - The rule: 0.075 passes and 0.076 fails, with the cell and the measure named. A component failure fails R1; a direct-effect failure fails R2 only. Power cells and components outside their null cells do not count; invalid input is refused.
  - The rule reads only its four rates. This check was added after the first smoke run stopped at the rule on the grid's full summary (MCSE and medians next to the rates): the check failed first, then the fix.
- **Grid cells and parameters** against the decisions: Part A 8 x 4 calibrated with the bootstrap, Part B 6 x 4 v0 without it, the configuration table, F shape G, B = 199, seeds 9000..., R = 1,000, T = 274. The rule inputs use the deconvolution series only.

**Negative controls: 16 in-memory mutations, all caught** (each makes at least one E18 check fail):
- P1 without the S_mass lags;
- gmax for P1 over the S_blog block;
- the IUT replaced by "either rejects";
- Holm replaced by unadjusted tests;
- feedback ignored in the DGP;
- the path-1 lag shifted;
- the product of the wrong sums;
- the delta method without the cross-equation covariance;
- the bootstrap fitting the two equations on different rows;
- the block length from one series;
- p-values from different draws;
- < instead of <= in the rule;
- the component check removed;
- the direct-effect check removed;
- Part B with the bootstrap;
- the feedback shape U.

**Observation before any grid run (E18, noise-free; dated addendum, the expectations above stay as written).**
- Without the S_mass lags, P1 in N1f rejects at **0.053** (R = 300). In the noise-free process, the omitted mass channel at F = 0.30 is weak.
- So the expectation for this diagnostic (0.10-0.40) may be too high. If the grid confirms that, R5 reports the feedback stress as too weak, and the S_mass controls stay in the specification.
- Whether to raise F before the full run is the decision. Nothing has been changed.

**Smoke run** (5 replications per cell, uncommitted code, so `code_clean` false; 2026-10-19). Its rejection rates come from 5 replications and are not results.
- Rate: Part A (with the CBB) 0.194 s per replication, Part B 0.138 s. Total 49 s.
- **Projected full run: 2.64 h** (32,000 x 0.194 s + 24,000 x 0.138 s). That is inside the expected range 2.5-6 h and below the point estimate of 3.2-4.5 h.
- Sanity counts:
  - 283,093 documents, with no nulls in `actor_type`, `language`, `p_on_topic` and `keyword_pass`;
  - by layer: government 26,977, blogger 44,374, mass 211,742; counts by layer x language are in the summary;
  - 56 cells (A 32, B 24), 112 series cells;
  - 267 rows in every regression; no non-finite series;
  - median CBB block length 7.

**Full run**: only after the author's "yes", after the commit, and on a clean tree. `run_identity` counts untracked or modified files in `scripts/` and `tests/` as unclean code, so the uncommitted files of parallel work make the run unclean too.

```powershell
venv\Scripts\python tests\_chain_mc.py
```

It writes `logs/estimation_mc/chain.json`.

**Addendum: feedback stress F = 0.60** (2026-10-19; recorded before the full run. The existing expectations and rule above are unchanged.)
- **Decision.** F = 0.30 stays. F = 0.60 is added for the feedback cells only, as a stress test:
  - Part A: N1f6, N2f6 and Pf6 (as N1f, N2f and Pf, with F = 0.60) x 4 shapes, calibrated, with the bootstrap: +12 cells;
  - Part B: N1f6 and N2f6 x 4 shapes, v0 pattern: +8 cells;
  - the grid now has **76 cells** (A 44, B 32).
- **Stationarity, checked before the run.** The largest eigenvalue modulus of the companion matrix of the linear part of the DGP (without clipping and the constant; 21 x 21; E18):

  | cells | largest modulus |
  |---|---:|
  | F = 0 | 0.600 (S_gov's own AR 0.6) |
  | F = 0.30 | 0.742 |
  | F = 0.60 | 0.804 |

  - All 76 cells are inside the unit circle.
  - The matrix was checked against the process recursion (a noise-free impulse, 32 steps) and against hand-written positions.
  - An explosive control (F = 0.9 and path 2 = 1.5 at lag 1) gives 1.322.
- **Rule.** The F = 0.60 cells are a stress test.
  - They do not enter R1 or R2, so the confirmatory rule stays as pre-set on the F = 0.30 and no-feedback cells.
  - `chain_rule` reports them separately: the largest stress size and every stress rate above 0.075 (chain in N1f6 and N2f6, P1 in N1f6, P2 in N2f6).
  - If any exceeds 0.075, it is reported as a limitation of the chain test under strong feedback. The test is not changed.
  - R5 is read in N1f6 as well.
- **Code** (tests first; the new E18 checks failed on the previous code with an unknown configuration).
  - E18 gains 4 checks, 27 in total: the stress rule; the companion matrix against hand-written positions; the companion matrix against the process recursion; all 76 cells stationary, plus the explosive control.
  - 4 more in-memory mutations, all caught: the stress cells counted in R1; the feedback in the wrong cell; no own S_blog lag; Part B without N1f6.
- **Noise-free reference** (E18 processes, U shapes, R = 300; not the grid):
  - P1 with the S_mass controls: 0.043 at F = 0.30, 0.047 at F = 0.60;
  - P1 without them: 0.053 at F = 0.30, **0.080** at F = 0.60.
- **Expectations, set before the run** (deconvolution series):

  | quantity | expected |
  |---|---|
  | P1 size in N1f6, with the S_mass controls | 0.05-0.10 |
  | P1 size in N1f6, without the S_mass controls (R5 diagnostic) | 0.06-0.18 |
  | P2 size in N2f6 | 0.04-0.08 |
  | chain size in N1f6 (~ P1 size x P2 power) | <= 0.05 |
  | chain size in N2f6 (~ P1 power x P2 size) | 0.03-0.07 |
  | P1, P2 and chain power in Pf6 | as in Pf, ± 0.05 |
  | product in Pf6: median; CBB coverage | 0.03-0.07; 0.80-0.95 |

- **Smoke run** (5 replications per cell, uncommitted code, 2026-10-19):
  - rate: Part A 0.180 s per replication, Part B 0.124 s; 62 s in total;
  - sanity counts: 76 cells, 152 series cells, 267 rows in every regression, no non-finite series.
  - **Projected full run: 3.30 h** (44,000 x 0.180 s + 32,000 x 0.124 s).
- **Full run (2026-10-19).** From a clean git worktree at the committed HEAD, with the v5 parquet hard-linked. The parallel session's uncommitted files then do not make the run unclean. It starts only after the author's "yes".

**Chain grid: results** (full run, 2026-10-19, 16:37-19:49, 3.2 h)
- **Run.**
  - Commit 95f6f91; `code_clean` true; seeds 9000...9999; T = 274; 267 rows in every regression; no non-finite series.
  - R = 1,000 replications x 76 cells (Part A 44, Part B 32).
  - Summary: `logs/estimation_mc/chain.json` (gitignored, not in git), SHA-256 `86e44caf6707c670896bea1f406f257a2d526ee7ae1be4212467c2aeee7dbc3b`.
- **Rule (deconvolution series, 0.075):**

  | criterion | outcome | largest rate |
  |---|---|---:|
  | R1: chain size, and component size where the other path ≠ 0 | **pass** | 0.046 (N1f, L5, P1) |
  | R2: direct-effect size | **pass** | 0.047 (M, L5, v0 pattern, D) |
  | stress F = 0.60 (outside R1-R2) | no rate above 0.075 | 0.055 (N1f6, L5, P1) |

- **Size in the null cells** (deconvolution; shapes L1, L5, U, G; Parts A and B alike):
  - chain (IUT) in N0, N1, N2, N1f, N2f: 0.000-0.034;
  - P1 in N1, N1f: 0.039-0.046;
  - P2 in N2, N2f: 0.033-0.045;
  - D in M: 0.037-0.047.
- **Power** (Part A, calibrated, deconvolution):

  | | L1 | L5 | U | G |
  |---|---:|---:|---:|---:|
  | chain (IUT) in P | 0.40 | 0.33 | 0.01 | 0.05 |
  | chain in Pf / Pf6 | 0.42 / 0.43 | 0.34 / 0.33 | 0.01 / 0.02 | 0.05 / 0.05 |
  | P1 / P2 in P | 0.85 / 0.47 | 0.82 / 0.39 | 0.22 / 0.07 | 0.40 / 0.13 |
  | D in N0 | 0.54 | 0.42 | 0.12 | 0.19 |

  With diffuse lags (U, G), the chain test has almost no power at these effects. The weaker link is P2.
- **Product of effects** (secondary statistic, CBB, B = 199; Part A):
  - CBB size: up to 0.069 in N2 and up to 0.072 in N2f (U shape); 0.000-0.025 in N0, N1, N1f;
  - CBB rejection in P: 0.22-0.37;
  - coverage of θ in P: 0.90-0.93 (nominal 0.95);
  - median θ in P: 0.043-0.055, against the true 0.070 (attenuated).
- **Plain series** (outside the rule; for comparison): it would fail R1-R2. P2 reaches 0.28 in N2, the chain 0.12 in N2, P1 0.086 in N1, and D 0.14 in M.
- **Pre-set items reported with the results:**
  - **R5 diagnostic** (P1 without the S_mass lags):
    - N1f (F = 0.30): 0.049-0.063, so <= 0.075. As pre-set, the feedback stress at F = 0.30 was too weak to show an omitted-channel problem.
    - N1f6 (F = 0.60): 0.067-0.098, above 0.075 in L1 and L5. With the controls, P1 stays at 0.043-0.055 there. The S_mass controls stay in the specification.
  - **F = 0.60 expectations** (set before the run):
    - inside the expected ranges: P1 without the controls 0.067-0.098 (0.06-0.18); chain size in N1f6 <= 0.015 (<= 0.05); Pf6 power within ± 0.05 of Pf; product in Pf6, median 0.052-0.063 (0.03-0.07) and CBB coverage 0.91-0.93 (0.80-0.95);
    - below the expected ranges, that is, smaller sizes than expected: P1 with the controls 0.043-0.055 (0.05-0.10); P2 in N2f6 0.031-0.040 (0.04-0.08); chain in N2f6 0.009-0.034 (0.03-0.07).

**Chain power by series length: a supplementary result** (2026-10-19; not a pre-registered criterion. It does not enter R1-R2 and decides nothing.)
- **Run.**
  - `tests/_chain_length_mc.py` at commit d9c9a51, `code_clean` true, 1.37 h.
  - Cells: P, N1 and N2 of Part A (calibrated) x shapes L1, L5, U, G x T = 274, 335, 365. That is 36 cells x 1,000 replications, seeds 9000....
  - Same DGP, tests and deconvolution series as the chain grid, without the bootstrap: the test decisions do not depend on it.
  - Labels from git at 95f6f91: gold c25bb1e5..., recall ae541557....
  - Summary: `logs/estimation_mc/chain_length.json` (gitignored, not in git), SHA-256 `c3946cbf2059db39c7ba637d7cef9f1df5576b7e62f76e708ce272f5b38b7f17`.
- **T = 274 reproduces `chain.json`.** Every rate of both series in the 12 cells is equal: 0 mismatches. The first replication of each cell equals `_chain_mc.replicate`.
- **Replication assumption.**
  - The days after day 274 repeat the documents of days 1...T-274, shifted by 273 days (39 weeks, so the weekday is kept). T = 335 adds 61,512 documents; T = 365 adds 96,869.
  - So September-November get the volume and measurement quality of December-February.
  - **The figures are an upper bound for a real extension.** They contain no classifier drift on the new months and no truncated comment threads at the window edge.
- **Power in P** (deconvolution series; shapes L1 / L5 / U / G):

  | T | rows per regression | chain (IUT) | P1 | P2 |
  |---|---:|---|---|---|
  | 274 | 267 | 0.403 / 0.334 / 0.011 / 0.048 | 0.849 / 0.824 / 0.216 / 0.395 | 0.472 / 0.394 / 0.070 / 0.131 |
  | 335 | 328 | 0.541 / 0.480 / 0.022 / 0.072 | 0.951 / 0.906 / 0.232 / 0.511 | 0.569 / 0.534 / 0.106 / 0.147 |
  | 365 | 358 | 0.605 / 0.494 / 0.027 / 0.089 | 0.965 / 0.920 / 0.267 / 0.566 | 0.625 / 0.534 / 0.094 / 0.151 |

- **Largest size** (deconvolution series):

  | T | chain in N1, N2 | P1 in N1 | P2 in N2 |
  |---|---|---|---|
  | 274 | 0.029 (N2, L1) | 0.043 (N1, L5) | 0.042 (N2, U) |
  | 335 | 0.047 (N2, L1) | 0.042 (N1, L5) | 0.051 (N2, G) |
  | 365 | 0.044 (N2, L1) | 0.050 (N1, G) | 0.048 (N2, L5) |

- **Simulation noise.** The largest MCSE of a rate is 0.016, so differences below about 0.03 are within simulation noise. Two examples: the chain at L5 from T = 335 to 365 (0.480 -> 0.494), and P2 at U (0.106 -> 0.094).
- **Reading** (descriptive, under the assumption above):
  - the longer window raises the chain power at L1 from 0.40 to 0.54 and 0.61;
  - at L5 it rises from 0.33 to 0.48-0.49;
  - with diffuse lags (U, G) it stays at or below 0.09;
  - every size stays at or below 0.051.

**Robustness variants** (list for the specification; created 2026-10-21, author. Each variant re-runs the primary analysis on a changed S_gov and reports whether the conclusions hold; none is a confirmatory test.)

1. **Government bodies only** (reference; recorded in codebook §9, v1.1, and unchanged there).
   - S_gov from @KZgovernment, @aqorda_resmi and @nationalbankkz only (3,348 documents in v4), instead of all 7 government-layer channels.
   - The series is built by weekdays or by weeks: on weekends it is too sparse for a daily series (codebook §9; `docs/RECALL_CHECK_2026-09-29.md` §D).
2. **S_gov without charity and CSR posts** (2026-10-21; `docs/WAVE2_DECISIONS_2026-10-05.md`, under agreement 4, §3.6).
   - Purpose: to show that the results do not rest on these posts. Under the §3.6 clarification of 2026-10-21, a benefit named for a stated group of people counts as +1 in social and charity projects too, with no charity exception.
   - The posts are identified by markers fixed before any count: `благотвор|марафон|инклюзи|қайырымдылық|демеушілік|charity|samruk-kazyna trust` (Python `re`, case-insensitive).
   - «марафон» also removes races that are not for charity. That is acceptable for a robustness check: it removes more, not less.

Robustness reports recorded earlier in §11 stay where they are: the other two information criteria (VAR order), Granger results across orders, and the joint Wald test alongside gmax.
