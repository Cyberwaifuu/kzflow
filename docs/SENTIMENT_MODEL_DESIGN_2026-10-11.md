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

> *Limitation (revised).* In the calibration study, the Granger test of S_blog -> S_mass rejected the null hypothesis in 66.0 % of replications under the null scenario (β₂ = 0, T = 200). An earlier version of this text attributed this to small-sample size distortion. Re-simulating the same data-generating process does not support that interpretation. In this process S_gov drives S_blog at lag 2 and S_mass at lag 3, so S_blog(t-1) carries information on S_gov(t-3), which drives S_mass(t). When S_gov is omitted, S_blog Granger-causes S_mass in the bivariate information set although it has no effect on S_mass. The rejections therefore reflect an omitted common driver, not a distortion of the test's size. With 300 replications at T = 200 and a nominal level of 5 %, a bivariate VAR test of S_blog -> S_mass rejected in 69.0 % of replications at lag order p = 1 (95 % CI 63.8-74.2 %, normal approximation), close to the reported 66.0 %, and in 57.7 %, 51.3 % and 48.7 % at p = 2, 3 and 4. In a three-variable VAR that includes S_gov, with an order at least as long as the longest lag in the process, the rejection rate was at the nominal level: 3.7 % at p = 3 and 5.3 % at p = 4. In a control process without a common driver (β₁ = β₂ = 0), the bivariate test rejected in 4.0 % of replications (p = 3). The three-variable test also over-rejected when its order was shorter than the lag of S_gov (58.0 % at p = 1, 32.7 % at p = 2). The lag order used in the original calibration was not recorded, so the match at p = 1 is indicative rather than a reconstruction. Granger results in this study are therefore interpreted only as descriptive evidence, conditional on the full system and on a sufficient lag order.

The last sentence depends on the specification and may change with it.

**Under-fitted VAR order (finding for the specification).** In this process, the Granger test of S_blog -> S_mass in the three-variable VAR over-rejects when the VAR order is below the longest true lag of *any* variable in the system. Here that lag is S_gov(t-3), not a lag of the variable under test: 0.580 at p = 1, 0.327 at p = 2, nominal at p >= 3 (table above). A rule "order >= longest lag under test" would not prevent the problem, because the tested blogger lag is 1.

**End-to-end comparison of test procedures for S_blog -> S_mass** (E11, 2026-10-13). Each procedure runs from order selection to the test decision. Both rates come from the same 300 seeds: the false-rejection rate in scenario A (β2 = 0) and the power on the article's full process (β2 = 0.45). Settings: T = 200, 5 % level, lag range 1..7. That range was assumed for this comparison; the specification pre-registers the actual one. Expectations were written down before the run.

| procedure | expected false rejection | false rejection (β2 = 0) | power (β2 = 0.45) | selected orders, scenario A (of 300) |
|---|---|---|---|---|
| (a) three-variable VAR, order by BIC | 0.45-0.60 | **0.577** | 1.000 | p = 1: 222, 2: 76, 3: 2 |
| (a) three-variable VAR, order by HQIC | 0.15-0.45 | **0.307** | 1.000 | 1: 47, 2: 156, 3: 97 |
| (a) three-variable VAR, order by AIC | 0.05-0.20 | **0.137** | 1.000 | 2: 60, 3: 223, 4: 14, 5: 2, 6: 1 |
| (b) three-variable VAR at the upper bound, p = 7 | 0.03-0.08 | **0.063** | 1.000 | - |
| (c) ARDL for S_mass: lags of S_gov and S_mass by BIC (1..7 each); S_blog lags 1..7 not selected, tested jointly by HAC Wald, χ²(7) | 0.06-0.15 | **0.173** | 1.000 | q_gov = 3: 267, < 3: 22, > 3: 11 |
| (c′) cautionary: the S_blog order is also selected by BIC, then the selected lags are tested (post-selection) | above (c) | **0.127** | 1.000 | q_blog = 1: 292, 2: 5, 3: 3 |

Selected VAR orders on the full process differ by at most 7 per cell (BIC identical); the ARDL orders are identical, because the S_blog lags are in every candidate model.

Reading:

- **Power does not separate the procedures at β2 = 0.45**: every procedure rejects in all replications. A smaller effect would be needed to compare power; the article's own calibration used β = 0.05 and 0.20. This was not run.
- **Order selection is the main hazard in (a).** BIC under-fits the VAR (order 1 or 2 in 298 of 300 replications) and rejects falsely in 57.7 % of replications. AIC under-fits less often and still rejects falsely in 13.7 %. Only the upper-bound VAR (b) stays near the nominal level. The "largest order chosen by any criterion" was not measured separately.
- **(c) is above its expectation, mainly because of the HAC Wald test, not the selection.** When BIC chose q_gov < 3 (22 replications), the false-rejection rate was 0.50. When it chose q_gov >= 3 (278 replications), the rate was 0.147. With the true orders imposed (q_mass = 1, q_gov = 3), the HAC Wald test of the 7 S_blog lags rejects falsely in 0.140 of replications, against 0.053 for the classical Wald test. With one S_blog lag the two tests give 0.063 and 0.057. So the HAC Wald with 7 joint restrictions over-rejects at n = 193. The process has iid errors, so the classical Wald test is valid here; real series may not have them.
- **(c′) is below (c), against the expectation.** BIC kept a single S_blog lag in 292 of 300 replications, so (c′) usually tests one restriction. The post-selection effect is barely visible in this process. Its lower rate does not make it valid in general.

For the specification:

- Do not select the Granger VAR order by BIC or HQIC: use the upper bound of the pre-registered range, as in (b).
- If the ARDL route is used for blogger influence, the joint HAC Wald with many lags needs a small-sample remedy, chosen in the specification. Candidates: fixed-b critical values (Kiefer-Vogelsang), a bootstrap, or fewer pre-registered blogger lags. None of these was measured.
- Ljung-Box as a gate before testing was not measured. Granger results across orders remain a robustness report.

**Test thresholds changed after the first run (2026-10-12).** Three statistical thresholds in `tests/test_sentiment_estimate.py` failed on the first run and were changed. In each case the independent recomputation and the code were correct; the threshold was the problem. All other thresholds were set before the first run and kept.

| check | first version | first run | change and reason | now |
|---|---|---|---|---|
| E6 Granger, size of the true-null directions | R = 100, rejection <= 0.12 | S_mass -> S_gov 0.13 | Over 1,000 replications the same test rejects at 0.054, and the single-equation F at 0.051, so 0.13 was a sampling fluctuation. Changed to R = 300, <= 0.10 (nominal + about 4 binomial SD) | 0.047, 0.077, 0.043 |
| E5 VAR order | modal BIC order = 3 | BIC: order 1 in 83, order 2 in 17 of 100 | This is a property of BIC here (penalty of k² = 9 parameters per lag), not a code error. Replaced by an independent recomputation of the AIC/BIC/HQIC choice (log det Σ on a common sample). The BIC distribution is reported as an observation | 100 of 100 agree |
| E7 Ljung-Box power | S_blog without its own lag rejected >= 0.80 | 0.74 | The 0.80 had no derivation. Replaced by a residual with known strong autocorrelation (S_gov without its own lag, ρ₁ ~ 0.6, n*Σρ_k² ~ 110 at χ²(14), power ~ 1): >= 0.95. The S_blog case is reported as an observation | 1.00; S_blog 0.74 |
