# Sentiment model: design, feasibility plan and selection rule (2026-10-11)

**Status: checkpoint 1 reviewed by the author on 2026-10-11.** Nothing here has been trained or cross-validated. The selection rule (code: `scripts/sentiment_select.py`) was accepted with two changes (§5) and is committed before any CV result is seen. The fine-tuning option is decided after the feasibility measurement (§6). Items marked **Author** are open decisions.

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
| `mbert_ft` | fine-tuned mBERT (plan of the earlier report) | `google-bert/bert-base-multilingual-cased` @3f076fdb; AdamW lr 2e-5, weight decay 0.01, linear schedule with 10 % warm-up, 4 epochs (no early stopping), effective batch 16 (micro-batch 4 x accumulation 4), weighted CE, seed 42; max length and frozen layers per the feasibility decision (**Author**) |
| `xlmr_ft` | fine-tuned XLM-R base (if feasible) | `FacebookAI/xlm-roberta-base` @e73636d4; same protocol as `mbert_ft` |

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

## 7. Dry run (after checkpoint 1)

All five models through the same outer CV on the 233 documents; outputs: OOF probabilities, the selection-rule report and timings. Its purpose is to prove the code end to end. Its numbers are not used to choose a model, a threshold or a setting. Checkpoint 2 follows it.

## 8. Open items

- **Author**: fine-tuning option A, B or D (§6), max length 256 vs 512, frozen layers, XLM-R in or out - after the feasibility measurement.
- Near-duplicate groups over wave 2 labels: recomputed before the final CV (§2).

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
