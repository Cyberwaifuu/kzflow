# Relevance classifier v0: report draft (2026-10-01)

> **Superseded (2026-10-21).** Every result below was computed on the labels of 2026-10-01: gold and recall under codebook v1.1 (gold blob `8edec17`, recall blob `7bd83f9`).
> - The training labels are now the v1.3 versions of three files, pinned in `data/annotation/training_labels_manifest.json`: gold `de70b29c...`, recall `f718ef34...`, wave 2 `b4809ed9...`; text from the pinned v5.
> - Model selection follows the clarification of rule item 9 (`docs/WAVE2_DECISIONS_2026-10-05.md`, «Model selection with three evaluation frames»): G+R decide, W is the independent check.
> - The figures here stay as the record of v0; they are not the results of the relevance classifier. v0 `p_on_topic` stays ranking only.
> - New runs write to `logs/relevance_v1/`, `models/relevance_v1/` and `data/filtered/all_documents_v5_scored_v1.parquet`. Nothing of v0 is overwritten.

Status (2026-10-04): **v5 scored with v0 (§C3): every verify check passed. In every layer and in total the share above the threshold lies inside its pre-set CI but below the point estimate; §C3.1 explains why. No action. Next: the annotation wave 2 sampling design, after the author's go-ahead.**
- Items 4-9 of the checkpoint-2 review are answered in §C2.0a-C2.12.
- Commits:
  - pre-check erratum 1e8f5ee;
  - commit (d) 942a741 and bc9b88a: the code and tests that produced every CV summary;
  - 869d25e: the checkpoint-2 renderer blocks;
  - bff294f: the pre-scoring diagnostics;
  - the scoring code: hash in the identity table and in §C3;
  - b60be09: the post-scoring gap diagnostic and the §C3 renderer blocks; the gap summary was re-run on this commit.
- This report is commit (e), together with the fact audit of 2026-10-04 and the errata at the end.

**Every figure in this report is rendered from a summary file produced by code.** `scripts/relevance_report.py render` fills the blocks `<!-- gen:... -->` from `logs/relevance_v0/*.json` and from code constants. `check` reports stale blocks and any number typed in prose.
Source of facts: `docs/CLASSIFIER_PRECHECK_2026-10-01.md`, which carries the erratum of 2026-10-02. The author's task specification is not in the repository.

Run identity of every summary (commit, tracked files dirty, code clean):
<!-- gen:c2.identity -->
| summary | commit | tracked files dirty | code clean |
|---|---|---|---|
| `checkpoint1_summary.json` | `bc9b88a` | no | yes |
| `oov_bilstm.json` | `bc9b88a` | no | yes |
| `cv_m1.json` | `bc9b88a` | no | yes |
| `encode_labse.json` | `bc9b88a` | no | yes |
| `encode_e5-base.json` | `bc9b88a` | no | yes |
| `encode_e5-small.json` | `bc9b88a` | no | yes |
| `cv_m3_labse.json` | `bc9b88a` | no | yes |
| `cv_m3_e5-base.json` | `bc9b88a` | no | yes |
| `cv_m3_e5-small.json` | `bc9b88a` | no | yes |
| `cv_m2.json` | `bc9b88a` | no | yes |
| `selection.json` | `bc9b88a` | no | yes |
| `diagnostics.json` | `ef3edac` | no | yes |
| `final_model.json` | `ef3edac` | no | yes |
| `scoring_run.json` | `ef3edac` | no | yes |
| `scoring_finalize.json` | `ef3edac` | no | yes |
| `scoring.json` | `ef3edac` | no | yes |
| `scoring_gap.json` | `b60be09` | no | yes |
<!-- /gen -->

## Checkpoint 0: housekeeping (committed)

| item | commit |
|---|---|
| `.gitignore`: `models/`, `data/filtered/*_scored.parquet`; `.gitattributes` pins it to LF | ed357e8 |
| pre-check document | d4b5361 |
| `split_parallel` + its tests + untracked-data marker (`SP_FULL_RUN`, `[NOT RUN]` tallied apart from PASS) | 2bccd3b |
| pre-check erratum (recall mass on-topic cell) | 1e8f5ee |

Open item: the specification folder is git-ignored (58fd9dc). It must be un-ignored before the model specification is written there.

Detector errors found so far (a lower bound from one narrow check over the v5 `parallel` posts; pinned in `tests/test_split_parallel.py` as `KNOWN_DETECTOR_KZ_HALF`):

| doc | v5 label | type |
|---|---|---|
| `@bessimptomno:36775` | parallel | false parallel: Russian post, name list read as kz |
| `@bessimptomno:34915` | parallel | false parallel: Russian post, "region - name" list read as kz |
| `@tv24kz_kaz:52594` | parallel | false parallel: Kazakh post, name line becomes ru after proper-noun masking |
| `@qazaqstantv:57599` | parallel | false or borderline: short Kazakh header + schedule line |
| `@KZgovernment:25152` | kz | missed parallel (known, `RECALL_CHECK_2026-09-29.md:319`): a translation followed by a long Russian list; accepted decision. Not split, so it reaches a length-limited model whole |

Two more hits of the check are true translations whose short Kazakh title has no Kazakh-specific letters (`@aqorda_resmi:32884`, `@aqorda_resmi:32900`).

## Checkpoint 1: before any training

Source: `logs/relevance_v0/checkpoint1_summary.json` (`relevance_v0.py prepare`), smoke files `smoke_<encoder>.json`, `oov_bilstm.json`.

### C1.1 Labels

Loader casts each file to LABEL_ARROW_TYPES and asserts before concatenating; join on `doc_id_v3` (the uuid key raises).
<!-- gen:c1.labels -->
| source | documents | on-topic | on-topic by confidence |
|---|---|---|---|
| gold | 500 | 214 | conf 2 -> 133, conf 3 -> 81 |
| recall | 120 | 19 | conf 2 -> 8, conf 3 -> 11 |
| all | 620 | 233 |  |

| joined to v5 | parallel documents | training units | posts (parent null -> 0) | stored layer ≠ v5 layer | stored language ≠ v5 language |
|---|---|---|---|---|---|
| 620 | 25 | 645 | 305 | 0 | 48 |
<!-- /gen -->

### C1.2 Labelled documents: v5 language x layer x source

<!-- gen:c1.lang_layer_source -->
| source | layer | ru (on / off) | kz (on / off) | parallel (on / off) | mixed (on / off) | other (on / off) |
|---|---|---|---|---|---|---|
| gold | government | 31 / 22 | - | 16 / 5 | 0 / 1 | - |
| gold | blogger | 64 / 47 | 21 / 17 | - | 0 / 1 | - |
| gold | mass | 53 / 125 | 26 / 43 | - | 3 / 25 | - |
| recall | government | 3 / 25 | 0 / 8 | 2 / 2 | - | - |
| recall | blogger | 8 / 20 | 3 / 9 | - | - | - |
| recall | mass | 2 / 23 | 1 / 11 | - | 0 / 3 | - |
<!-- /gen -->

No on-topic Kazakh-only government document exists in the labelled data.

### C1.3 Frame G weights (gold; evaluation only)

π_i = m_d / c_d, exactly, from the sampler code (`build_annotation_sample.select_by_day_roundrobin`). m_d is the round-robin count of day d and depends only on k_h and the day counts. Within a day every document is equally likely. This is exact when no deficit fill runs (checked in code) and the channel cap never binds (Monte-Carlo below). Zeros: when k_h is smaller than the number of days, the passes end before the late days; languages outside `STRATUM_LANGS` get no target.
<!-- gen:c1.frame_g -->
| stratum | N_h | n_h | days (reached) | π min-max | π = 0 units | π = 0 share, days |
|---|---|---|---|---|---|---|
| blogger_kz | 184 | 38 | 33 (33) | 0.0909-1 | 0 | 0.0 % |
| blogger_mixed | 6 | 6 | 6 (6) | 1-1 | 0 | 0.0 % |
| blogger_ru | 1,190 | 106 | 94 (94) | 0.02-1 | 0 | 0.0 % |
| government_kz | 284 | 19 | 48 (19) | 0-1 | 261 | 91.9 %, 2026-04-22...2026-05-25 |
| government_mixed | 4 | 4 | 4 (4) | 1-1 | 0 | 0.0 % |
| government_ru | 108 | 52 | 22 (22) | 0.1765-1 | 0 | 0.0 % |
| mass_kz | 179 | 69 | 39 (39) | 0.0833-1 | 0 | 0.0 % |
| mass_mixed | 36 | 36 | 23 (23) | 1-1 | 0 | 0.0 % |
| mass_other | 7 | 0 | 5 (0) | 0-0 | 7 | 100.0 %, 2026-04-10...2026-05-25 |
| mass_ru | 3,322 | 170 | 97 (97) | 0.0061-1 | 0 | 0.0 % |

| fact | value |
|---|---|
| eligible v1 documents | 5,320 |
| population with π > 0 (Frame G) | 5,052 |
| coverage gap (π = 0) by stratum | government_kz 261, mass_other 7 |
| gold weights 1/π, min / max / sum | 1 / 165 / 5,052 |
| Kish n_eff by layer / all | government 53.8, blogger 68.6, mass 56.5 / 102.3 |
| Monte-Carlo runs, seconds | 2,000, 209.0 |
| share \|z\| > 3 (normal) | 0.0026 (0.0027) |
| max \|z\|; max \|freq - π\| (max MC SE) | 4.25; 0.0475 (0.0112) |
| π = 0 units ever selected; π = 1 units not always selected | 0; 0 |
| largest channel in any run / cap | 83 / 100 |
<!-- /gen -->

### C1.4 Frame R weights (keyword-rejected; evaluation only)

Population: the v4 keyword-rejected pool, pre-dedup, old detector (`RECALL_CHECK_2026-09-29.md:98`). Weight = N_h / n_h. **Equal probability within a stratum is an assumption**: the recall sampler code is not in the repository. The URL rule differs from gold.
<!-- gen:c1.frame_r -->
| layer | ru N/n (w) | kz N/n (w) | mixed N/n (w) | other (gap) | Kish n_eff |
|---|---|---|---|---|---|
| government | 6,596 / 24 (274.8) | 12,274 / 12 (1,022.8) | 318 / 4 (79.5) | 12 | 25.6 |
| blogger | 20,548 / 24 (856.2) | 4,611 / 12 (384.2) | 415 / 4 (103.8) | 6 | 33.7 |
| mass | 62,398 / 24 (2,599.9) | 4,279 / 12 (356.6) | 854 / 4 (213.5) | 62 | 27.8 |

All recall documents: Kish n_eff 63.8.
<!-- /gen -->

Frames G and R are never added together; v0 has no v5-level weighted estimate.

### C1.5 Folds

StratifiedGroupKFold, <!-- gen:const.n_folds -->5<!-- /gen --> folds, seed <!-- gen:const.fold_seed -->42<!-- /gen -->, on label x source x stored layer. A cell under <!-- gen:const.min_cell -->5<!-- /gen --> documents joins the same layer's cell with the same label from the other source; otherwise the same source with the other label. Groups: the near-duplicate groups and each parallel document's two halves.
<!-- gen:c1.fold_merge -->
| merged cell | into | documents | target before | target after | documents merged |
|---|---|---|---|---|---|
| on\|recall\|mass | on\|gold\|mass | 3 | 82 | 85 | `tgcomment_@kursivm:27590` (ru), `tgcomment_@kursivm:15627` (ru), `tgcomment_@atamekenbusiness_qaz:295284` (kz) |

Smallest cell after merging: on|recall|government = 5. Group violations: 0.
<!-- /gen -->

*Correction:* the first checkpoint-1 draft gave a wrong size for the merged cell. It was copied by hand from a pre-recheck figure; the code was right. The block above reads the size from the summary.
<!-- gen:c1.folds -->
| fold | n | on | gold / recall | gov / blog / mass | on: gov / blog / mass | ru / kz / parallel / mixed | units |
|---|---|---|---|---|---|---|---|
| 0 | 125 | 47 | 101 / 24 | 24 / 38 / 63 | 11 / 19 / 17 | 86 / 32 / 4 / 3 | 129 |
| 1 | 124 | 47 | 99 / 25 | 24 / 38 / 62 | 11 / 19 / 17 | 85 / 26 / 5 / 8 | 129 |
| 2 | 124 | 46 | 101 / 23 | 23 / 38 / 63 | 10 / 19 / 17 | 85 / 30 / 4 / 5 | 128 |
| 3 | 124 | 46 | 99 / 25 | 22 / 38 / 64 | 10 / 19 / 17 | 81 / 26 / 7 / 10 | 131 |
| 4 | 123 | 47 | 100 / 23 | 22 / 38 / 63 | 10 / 20 / 17 | 86 / 25 / 5 / 7 | 128 |
<!-- /gen -->

### C1.6 Features and keyword sets

- Inputs are only `text`, `n_keywords_self` and `parent_keyword_pass` (null for posts, read as zero). A forbidden-feature test (R8) checks that features do not depend on channel, layer, source, date, document type or stratum.
- Three keyword sets (`relevance_v0.KEYWORD_SETS`):
  - self+parent;
  - self;
  - none: text only. The ablation (review item 7) is tested with a permutation check and a negative control.

### C1.7 Model configs

<!-- gen:c1.model_config -->
| model | item | value |
|---|---|---|
| M1 | features | TF-IDF word 1-2 (min_df 2, sublinear) + char_wb 3-5 (min_df 2, sublinear) [+ keyword set: log1p(n_keywords_self) [+ parent_keyword_pass]] |
| M1 | model | LogisticRegression(C=1.0, class_weight='balanced', solver='liblinear') |
| M1 | length_limit | None |
| M2 | tokenizer | FacebookAI/xlm-roberta-base@e73636d4f797dec63c3081bb6ed5c7b0bb3f2089 |
| M2 | embedding | full XLM-R input-embedding matrix (250,002 x 768), float16, frozen; read from safetensors by plain file reads (same rows in CV and v5 scoring) |
| M2 | encoder | BiLSTM 1 layer, hidden 128 per direction, dropout 0.3, masked mean+max pooling |
| M2 | head | concat keyword set (self+parent or self) -> Linear -> logit |
| M2 | loss | BCEWithLogits, pos_weight = n_neg/n_pos (class weighting only) |
| M2 | optim | Adam lr 1e-3, batch 32, max 30 epochs, early stopping patience 4 on val loss |
| M2 | validation | one of 7 group-aware splits (~14 %) of the training fold, seed 42; picks the threshold and fits Platt |
| M2 | length_limit | 256 |
| M3 | encoders | labse: sentence-transformers/LaBSE @ 836121a0, prefix ""; e5-base: intfloat/multilingual-e5-base @ d1287505, prefix "query: "; e5-small: intfloat/multilingual-e5-small @ 614241f6, prefix "query: " |
| M3 | features | frozen sentence embedding (normalised) [+ keyword set] |
| M3 | long_texts | (a) truncate at 256 tokens; (b) truncate at 512; (c) 256-token chunks, mean of chunk embeddings, L2-normalised |
| M3 | model | StandardScaler -> LogisticRegression(C=1.0, class_weight='balanced', lbfgs) |
| M3 | trust_remote_code | False |
| M3 | length_limit | 256 |
| all | threshold | on-topic recall >= 0.90 unweighted, chosen inside each outer training fold (inner 5-fold CV for M1/M3, validation split for M2) |
| all | calibration | Platt on the same inner out-of-fold scores; reliability and Brier on OOF before/after |
| all | training_weights | none (class weighting only); evaluation weights never reach a training call |
| all | keyword sets | self+parent: {'with_self': True, 'with_parent': True}; self: {'with_self': True, 'with_parent': False}; none: {'with_self': False, 'with_parent': False} |
<!-- /gen -->

### C1.8-C1.9 Truncation, memory and time (checkpoint-1 smoke, other programs open)

<!-- gen:c1.smoke -->
| encoder | v5 docs | peak working set MB | units/s | all v5, hours | labelled units truncated at max tokens | v5 units truncated (estimate) |
|---|---|---|---|---|---|---|
| labse | 100 | 3,774 | 7.55 | 10.49 | 96 of 645 (blogger 53/190, government 38/140, mass 5/315) | blogger 16,798 / government 4,449 / mass 598 |
| e5-base | 100 | 2,706 | 7.89 | 10.03 | 115 of 645 (blogger 64/190, government 46/140, mass 5/315) | blogger 19,523 / government 5,554 / mass 780 |
| e5-small | 100 | 1,932 | 22.67 | 3.49 | 115 of 645 (blogger 64/190, government 46/140, mass 5/315) | blogger 19,523 / government 5,554 / mass 780 |
<!-- /gen -->

## R. Checkpoint-1 review - applied

- **Leakage (item 3).** `scripts/relevance_cv.py` builds a new pipeline at every fit (`make_m1`, `make_m3`). It trains only on `train_mask` rows: inner fits on the training fold minus one inner fold, the final fit on the whole training fold. `fit_model` is the only training call. Test V3 checks three things independently: a fold-marker token in the TF-IDF vocabulary, `StandardScaler.mean_` against numpy, and a spy on the fitted rows. Negative control: training on all rows.
- **BiLSTM vocabulary (item 4).** The full XLM-R matrix is used in float16, so CV and v5 scoring run under the same conditions. OOV on a v5 sample, before and after:
<!-- gen:r.oov -->
| vocabulary | rows | OOV tokens | units with >= 1 OOV token | gov / blog / mass |
|---|---|---|---|---|
| before: tokens of the labelled units | 11,402 | 7.17 % | 89.4 % | 6.6 % / 7.5 % / 8.3 % |
| after: full matrix | 250,002 | 0.00 % | - | 0.0 % / 0.0 % / 0.0 % |

Sample: 3,000 v5 documents (3,066 units, 371,651 tokens). Tokenizer's own `<unk>`: 0.15 %.
<!-- /gen -->
- **Tests before CV (item 5):** threshold isolation, folds and groups, no weights in training, parallel variants - each with a negative control.
- **Thresholds and tuning (item 7 of that review).** C and min_df are fixed for v0 (no nested tuning). Nested tuning would pick them inside each outer training fold, so the outer fold stays untouched. **It would not bias the out-of-fold metrics.** The M2 threshold comes from a small validation split; its spread across folds is in §C2.6 and is a limitation.

## C2. Checkpoint 2

### C2.0 Commands for the author

Before running: close other programs, plug in, disable sleep, pause Windows Update. Run from the project root, one block at a time. Each script writes a summary with `run_identity`.

```powershell
# 1. Checkpoint-1 summary and OOV with run identity (deterministic)
venv\Scripts\python scripts\relevance_v0.py prepare
venv\Scripts\python scripts\relevance_bilstm.py oov

# 2. M1 cross-validation
venv\Scripts\python scripts\relevance_cv.py cv --model m1

# 3. M3: encode the labelled units and the fixed v5 sample with variants a, b, c, then cross-validate
foreach ($e in 'e5-small', 'e5-base', 'labse') { venv\Scripts\python scripts\relevance_encoders.py encode --encoder $e; venv\Scripts\python scripts\relevance_cv.py cv --model m3 --encoder $e }

# 4. M2: BiLSTM cross-validation. After an interruption run the same command: finished folds are read from logs\relevance_v0\cv_m2_parts\
venv\Scripts\python scripts\relevance_bilstm.py cv

# 5. Selection by the fixed rule
venv\Scripts\python scripts\relevance_select.py
```

Run time per step, planned before the run and recorded in the summaries:
<!-- gen:c2.run_times -->
| step | command | planned before the run | run time recorded in the summaries |
|---|---|---|---|
| 1 | checkpoint-1 summary and OOV | about 6 min | not recorded in the summaries |
| 2 | M1 cross-validation | about 3 min | 1.5 min |
| 3 | M3: encode, then cross-validate | about 1 h in total | 35.0 min |
| 4 | M2: BiLSTM cross-validation | about 1-3 h | 1.15 h |
| 5 | selection | about 1 min | not recorded in the summaries |
<!-- /gen -->

The author ran all five blocks on 2026-10-02 without a stop; console log `logs/run_checkpoint2.txt`.

### C2.0a Run checks (2026-10-02)

- **Commit and tree.** Every summary (table at the top), every M2 fold part in `logs/relevance_v0/cv_m2_parts/` and every embedding cache in `models/relevance_v0/embeddings/` records HEAD `bc9b88a`, no dirty tracked file and clean code. All of them were written during the run. Embedding caches are written by `encode` and read by `cv` only through `require_current`. M2 fold parts are reused only when `artifact_is_current` holds; the log has no "не переиспользуется" warning, and each part was written when its fold finished training. The smoke artifacts sit in `logs/relevance_v0/2026-10-02_smoke` and `models/relevance_v0/embeddings_2026-10-02_smoke`, and no step reads them.
- **Network drop ("getaddrinfo failed").** sentence-transformers asks the Hub for `./config_sentence_transformers.json`. The file does not exist in that repository, and the cache already holds a "does not exist" marker for it at the pinned revision. A HEAD request still went out; the leading `./` in the requested path evidently bypasses the marker. The request failed while the network was down, and the load continued. Model files come from `snapshots/<revision>/` in the local Hugging Face cache. Each repository there has exactly one snapshot, the pinned revision: e5-small `614241f6`, e5-base `d1287505`, LaBSE `836121a0`, XLM-R `e73636d4`. No file in the cache changed after 2026-10-01, so nothing was downloaded during the run.
- **"Token indices sequence length is longer than ...".** The warning comes from the token count (`full_ids`, `truncation=False`). transformers prints it once per tokenizer, at the first long text: a labelled post for the e5 tokenizers, and a v5-sample post for LaBSE, which has no labelled unit over the limit. The check re-tokenised every labelled and v5-sample unit on 2026-10-02. No model input in (a) or (c) exceeds <!-- gen:const.max_tokens -->256<!-- /gen --> tokens, and none in (b) exceeds <!-- gen:const.long_tokens -->512<!-- /gen -->. The (a) and (b) inputs equal the tokenizer's own truncation; the (c) chunk bodies join into the full text; per-cell token totals equal the run's. A longer input would also have stopped the run with an index error in the position embeddings. Long v5 posts lose their tail in (b) (see Limitations).
- **Cost: why (a) took longer than (b) in the log.** The seconds in the log differ in coverage:
  - (a) encodes every unit;
  - (b) and (c) re-encode only the units longer than <!-- gen:const.max_tokens -->256<!-- /gen --> tokens and reuse (a) for the rest (`encode_variant`).

  Model load is timed apart (`load_s`), and a self-check passes through the model before (a). The M3 v5 hours used by both rules (`v5_hours`, then `v5_hours_estimate` in every M3 cv summary) come only from the v5-sample blocks: per cell, the short units timed in (a) plus the long units timed in the variant, post-stratified to v5 units. The labelled set, encoded first in every variant, is not part of the estimate.

  In the table below, the first timed block of each variant is within a few percent of the median block or faster, so no warm-up enters the cost. The first block belongs to the labelled set in any case. As a check, hours are recomputed from the median throughput of v5-sample blocks with at least <!-- gen:const.cost_min_block -->20<!-- /gen --> units. M1 and M2 hours are model scoring time per v5-sample unit (`v5_hours_from_sample`).
<!-- gen:c2.cost -->
| encoder | variant | v5-sample units encoded | tokens | seconds | tokens/s overall | tokens/s first timed block (labelled set) | tokens/s median v5-sample block | v5 hours recorded (selection input) | v5 hours at median throughput |
|---|---|---|---|---|---|---|---|---|---|
| labse | a | 1,850 | 227,005 | 292.3 | 777 | 905 | 805 | 6.29 | 5.98 |
| labse | b | 395 | 156,832 | 189.6 | 827 | 829 | 829 | 7.30 | 6.94 |
| labse | c | 395 | 176,570 | 202.7 | 871 | 858 | 876 | 7.49 | 7.09 |
| e5-base | a | 1,850 | 241,685 | 276.2 | 875 | 890 | 885 | 6.34 | 5.94 |
| e5-base | b | 441 | 178,442 | 213.5 | 836 | 833 | 839 | 7.71 | 7.23 |
| e5-base | c | 441 | 206,036 | 234.7 | 878 | 871 | 877 | 8.02 | 7.53 |
| e5-small | a | 1,850 | 241,685 | 87.8 | 2,754 | 3,174 | 2,755 | 2.02 | 1.91 |
| e5-small | b | 441 | 178,442 | 71.8 | 2,486 | 2,472 | 2,495 | 2.53 | 2.37 |
| e5-small | c | 441 | 206,036 | 72.9 | 2,825 | 2,850 | 2,821 | 2.53 | 2.38 |

Long-text choice with recorded vs steady costs: labse: (a) recorded, (a) steady - unchanged; e5-base: (a) recorded, (a) steady - unchanged; e5-small: (b) recorded, (b) steady - unchanged. Selection with steady costs: `m3|e5-small|long=b|kw=self+parent|par=ru` - unchanged.
<!-- /gen -->
- **Why the prepare line is logged at WARNING.** `relevance_v0.py prepare` raises the console level to WARNING to silence the sampler's INFO line for every Monte-Carlo run, then logs its summary path at that level (`relevance_v0.py:703-707`). Nothing went wrong.

### C2.1 Keyword evidence reproduces the sample source (review item 7)

<!-- gen:c2.keyword_evidence -->
| source | documents | n_keywords_self > 0 only | parent pass only | both | neither |
|---|---|---|---|---|---|
| gold | 500 | 265 | 191 | 40 | 4 |
| recall | 120 | 0 | 0 | 0 | 120 |

Gold documents with neither: `tgpost_@halykfinance:4639` (off), `tgcomment_@halykfinance:1618` (off), `tgpost_@halykfinance:4438` (off), `tgcomment_@halykfinance:1906` (off).
<!-- /gen -->

So every M1 and M3 variant also runs with **no keyword evidence** (keyword set "none"). The ablation is judged by k/K **together with** the false positives among keyword-rejected documents (§C2.7), never by k/K alone.

### C2.2 Fixed v5 sample

<!-- gen:const.v5_sample_per_cell -->300<!-- /gen --> documents per cell (layer x keyword gate), labelled documents excluded, fixed seed. Each outer fold's final model scores it. A document counts as above the threshold when its score passes that fold's threshold. Shares are post-stratified to the v5 cell sizes.
<!-- gen:c2.sample -->
| cell (layer \| keyword gate) | sample documents | v5 documents (labelled excluded) |
|---|---|---|
| blogger\|kw | 300 | 16,869 |
| blogger\|nokw | 300 | 27,315 |
| government\|kw | 300 | 6,878 |
| government\|nokw | 300 | 19,984 |
| mass\|kw | 300 | 63,351 |
| mass\|nokw | 300 | 148,076 |

Seed 42; 1,800 documents, 1,850 units; v5 build `2026-10-01_042952_19a349`.
<!-- /gen -->

### C2.3 M3 encoders: input length, memory, cost

<!-- gen:c2.encoders -->
| encoder | max input (tokens) | max_position_embeddings | ST default max_seq_length | labelled units > max tokens | > long tokens | self-check max \|diff\| | v5 hours a / b / c | load s |
|---|---|---|---|---|---|---|---|---|
| labse | 512 | 512 | 256 | 96 (49 on) | 0 | 0.0e+00 | 6.29 / 7.3 / 7.49 | 21.0 |
| e5-base | 512 | 514 | 512 | 115 (63 on) | 3 | 0.0e+00 | 6.34 / 7.71 / 8.02 | 14.8 |
| e5-small | 512 | 512 | 512 | 115 (63 on) | 3 | 0.0e+00 | 2.02 / 2.53 / 2.53 | 22.8 |

Memory, MB (working set / private):

| encoder | free RAM at start | before load | load peak | steady peak (a) | steady peak (b) | steady peak (c) | batch |
|---|---|---|---|---|---|---|---|
| labse | 4902 | 412 / 876 | 3,506 / 4,003 | 2,795 / 3,372 | 2,971 / 3,638 | 2,781 / 3,425 | 16 |
| e5-base | 4603 | 410 / 877 | 2,022 / 2,519 | 2,206 / 2,799 | 2,402 / 3,084 | 2,206 / 2,823 | 16 |
| e5-small | 4663 | 396 / 876 | 1,356 / 1,870 | 1,448 / 2,040 | 1,587 / 2,217 | 1,502 / 2,099 | 16 |
<!-- /gen -->

- Steady peak = the maximum working set sampled while encoding that variant. Load peak = the same during model load.
- Private bytes during load include Windows' copy-on-write charge for the memory-mapped weight file, which needs no RAM.
- Fit is judged on the steady working-set peak against <!-- gen:const.memory_limit_gb -->2.6<!-- /gen --> GB.

### C2.4 Long texts (M3), rule fixed before results

Variants:
- (a) truncate at <!-- gen:const.max_tokens -->256<!-- /gen --> tokens;
- (b) truncate at <!-- gen:const.long_tokens -->512<!-- /gen --> tokens, the maximum input of all three encoders;
- (c) chunks of <!-- gen:const.max_tokens -->256<!-- /gen --> tokens, mean of the chunk embeddings, L2-normalised.

Rule:
- choose (a) unless the lower bound of the paired bootstrap CI of ΔAP on the long units is above zero for (b) or (c);
- if both qualify, take the cheaper one that fits in memory;
- evaluated on keyword set "self" (declared in code, `LONG_RULE_KW`), applied by code (`apply_long_rule`).
<!-- gen:c2.long_texts -->
| encoder | variant | AP all units | AP long units | macro-F1 long @thr | on-recall long @thr | unit threshold (folds) | ΔAP long vs (a) [95 % CI] | rule |
|---|---|---|---|---|---|---|---|---|
| labse | a | 0.860 | 0.912 | 0.757 | 0.857 | 0.03-0.10 | - | **selected** |
| labse | b | 0.866 | 0.925 | 0.766 | 0.898 | 0.02-0.11 | +0.013 [-0.016, +0.050] |  |
| labse | c | 0.862 | 0.905 | 0.786 | 0.939 | 0.01-0.15 | -0.007 [-0.053, +0.041] |  |
| e5-base | a | 0.805 | 0.922 | 0.769 | 0.936 | 0.01-0.05 | - | **selected** |
| e5-base | b | 0.814 | 0.913 | 0.777 | 0.952 | 0.02-0.07 | -0.009 [-0.035, +0.013] |  |
| e5-base | c | 0.810 | 0.917 | 0.769 | 0.936 | 0.02-0.07 | -0.006 [-0.037, +0.024] |  |
| e5-small | a | 0.839 | 0.931 | 0.674 | 0.921 | 0.01-0.08 | - |  |
| e5-small | b | 0.840 | 0.951 | 0.751 | 0.984 | 0.02-0.10 | +0.020 [+0.001, +0.042] | **selected** |
| e5-small | c | 0.848 | 0.951 | 0.787 | 0.952 | 0.03-0.14 | +0.020 [-0.013, +0.053] |  |
<!-- /gen -->

Applied by code, not overridden:
- e5-small takes (b): its lower bound is above zero, but only just; (c) does not qualify.
- e5-base and LaBSE keep (a): neither (b) nor (c) qualifies.
- Cost decided nothing. It enters only when both (b) and (c) qualify, which happened for no encoder (§C2.0a shows the choice is the same with steady-state costs).
- LaBSE (b) and (c) exceed the memory limit (§C2.3); this did not matter.

### C2.5 Results at the chosen threshold - accuracy

Every figure is at the configuration's own operating point: the threshold chosen inside each training fold for on-topic recall >= <!-- gen:const.recall_target -->0.90<!-- /gen -->, shown in each row. macro-F1 at <!-- gen:const.fixed_threshold -->0.5<!-- /gen --> is a secondary column only.
<!-- gen:c2.results_accuracy -->
| configuration | threshold (folds) | threshold (all 620) | precision on [95 % CI] | precision by fold | recall on | macro-F1 @thr | macro-F1 @0.5 | AP | Frame G precision [95 % CI] |
|---|---|---|---|---|---|---|---|---|---|
| M1 kw=self+parent mean | 0.23-0.27 | 0.24 | 0.484 [0.437, 0.532] | 0.450-0.506 | 0.901 | 0.599 | 0.761 | 0.757 | 0.482 [0.380, 0.582] |
| M1 kw=self+parent ru | 0.23-0.26 | 0.24 | 0.484 [0.437, 0.532] | 0.450-0.506 | 0.901 | 0.599 | 0.761 | 0.759 | 0.482 [0.380, 0.582] |
| M1 kw=self mean | 0.24-0.26 | 0.25 | 0.512 [0.464, 0.562] | 0.478-0.548 | 0.897 | 0.640 | 0.750 | 0.751 | 0.535 [0.426, 0.639] |
| M1 kw=self ru | 0.24-0.26 | 0.25 | 0.512 [0.464, 0.562] | 0.478-0.548 | 0.897 | 0.640 | 0.750 | 0.753 | 0.535 [0.426, 0.639] |
| M1 kw=none mean | 0.35-0.36 | 0.35 | 0.453 [0.407, 0.499] | 0.427-0.471 | 0.893 | 0.549 | 0.742 | 0.756 | 0.425 [0.337, 0.523] |
| M1 kw=none ru | 0.35-0.36 | 0.35 | 0.453 [0.407, 0.499] | 0.427-0.471 | 0.893 | 0.549 | 0.742 | 0.757 | 0.425 [0.337, 0.523] |
| M3 labse (a) kw=self+parent mean | 0.02-0.07 | 0.07 | 0.645 [0.593, 0.700] | 0.554-0.712 | 0.858 | 0.766 | 0.810 | 0.849 | 0.656 [0.529, 0.783] |
| M3 labse (a) kw=self+parent ru | 0.02-0.07 | 0.07 | 0.645 [0.593, 0.700] | 0.554-0.712 | 0.858 | 0.766 | 0.810 | 0.849 | 0.656 [0.529, 0.783] |
| M3 labse (a) kw=self mean | 0.02-0.08 | 0.06 | 0.652 [0.598, 0.707] | 0.562-0.712 | 0.867 | 0.772 | 0.812 | 0.848 | 0.690 [0.561, 0.798] |
| M3 labse (a) kw=self ru | 0.02-0.08 | 0.06 | 0.652 [0.598, 0.707] | 0.562-0.712 | 0.867 | 0.772 | 0.812 | 0.849 | 0.690 [0.561, 0.798] |
| M3 labse (a) kw=none mean | 0.02-0.08 | 0.07 | 0.658 [0.603, 0.709] | 0.606-0.696 | 0.858 | 0.775 | 0.810 | 0.844 | 0.638 [0.498, 0.765] |
| M3 labse (a) kw=none ru | 0.02-0.08 | 0.07 | 0.658 [0.603, 0.709] | 0.606-0.696 | 0.858 | 0.775 | 0.812 | 0.845 | 0.638 [0.498, 0.765] |
| M3 labse (b) kw=self+parent mean | 0.02-0.09 | 0.08 | 0.664 [0.612, 0.722] | 0.597-0.709 | 0.884 | 0.785 | 0.809 | 0.856 | 0.652 [0.522, 0.772] |
| M3 labse (b) kw=self+parent ru | 0.02-0.09 | 0.08 | 0.664 [0.612, 0.722] | 0.597-0.709 | 0.884 | 0.785 | 0.811 | 0.857 | 0.652 [0.522, 0.772] |
| M3 labse (b) kw=self mean | 0.02-0.09 | 0.08 | 0.661 [0.610, 0.718] | 0.606-0.709 | 0.880 | 0.782 | 0.811 | 0.855 | 0.650 [0.521, 0.770] |
| M3 labse (b) kw=self ru | 0.02-0.09 | 0.08 | 0.661 [0.610, 0.718] | 0.606-0.709 | 0.880 | 0.782 | 0.813 | 0.856 | 0.650 [0.521, 0.770] |
| M3 labse (b) kw=none mean | 0.01-0.09 | 0.08 | 0.668 [0.616, 0.721] | 0.588-0.714 | 0.888 | 0.789 | 0.817 | 0.854 | 0.652 [0.525, 0.772] |
| M3 labse (b) kw=none ru | 0.01-0.09 | 0.08 | 0.668 [0.616, 0.721] | 0.588-0.714 | 0.888 | 0.789 | 0.817 | 0.854 | 0.652 [0.525, 0.772] |
| M3 labse (c) kw=self+parent mean | 0.01-0.10 | 0.05 | 0.671 [0.617, 0.727] | 0.644-0.737 | 0.875 | 0.788 | 0.799 | 0.855 | 0.692 [0.571, 0.812] |
| M3 labse (c) kw=self+parent ru | 0.01-0.10 | 0.05 | 0.671 [0.617, 0.727] | 0.644-0.737 | 0.875 | 0.788 | 0.799 | 0.857 | 0.692 [0.571, 0.812] |
| M3 labse (c) kw=self mean | 0.01-0.11 | 0.06 | 0.671 [0.616, 0.726] | 0.638-0.741 | 0.884 | 0.790 | 0.799 | 0.854 | 0.693 [0.571, 0.810] |
| M3 labse (c) kw=self ru | 0.01-0.11 | 0.06 | 0.671 [0.616, 0.726] | 0.638-0.741 | 0.884 | 0.790 | 0.799 | 0.855 | 0.693 [0.571, 0.810] |
| M3 labse (c) kw=none mean | 0.01-0.13 | 0.05 | 0.683 [0.629, 0.739] | 0.667-0.737 | 0.880 | 0.798 | 0.801 | 0.853 | 0.729 [0.617, 0.828] |
| M3 labse (c) kw=none ru | 0.01-0.13 | 0.05 | 0.683 [0.629, 0.739] | 0.667-0.737 | 0.880 | 0.798 | 0.802 | 0.855 | 0.729 [0.617, 0.828] |
| M3 e5-base (a) kw=self+parent mean | 0.01-0.04 | 0.02 | 0.610 [0.558, 0.661] | 0.584-0.647 | 0.914 | 0.747 | 0.762 | 0.798 | 0.617 [0.498, 0.733] |
| M3 e5-base (a) kw=self+parent ru | 0.01-0.04 | 0.02 | 0.610 [0.558, 0.661] | 0.584-0.647 | 0.914 | 0.747 | 0.762 | 0.795 | 0.617 [0.498, 0.733] |
| M3 e5-base (a) kw=self mean | 0.01-0.04 | 0.02 | 0.612 [0.561, 0.664] | 0.584-0.647 | 0.914 | 0.749 | 0.760 | 0.798 | 0.618 [0.498, 0.733] |
| M3 e5-base (a) kw=self ru | 0.01-0.04 | 0.02 | 0.612 [0.561, 0.664] | 0.584-0.647 | 0.914 | 0.749 | 0.760 | 0.796 | 0.618 [0.498, 0.733] |
| M3 e5-base (a) kw=none mean | 0.01-0.04 | 0.02 | 0.588 [0.538, 0.638] | 0.573-0.603 | 0.893 | 0.723 | 0.754 | 0.786 | 0.591 [0.470, 0.706] |
| M3 e5-base (a) kw=none ru | 0.01-0.04 | 0.02 | 0.586 [0.535, 0.637] | 0.573-0.597 | 0.888 | 0.722 | 0.752 | 0.784 | 0.591 [0.470, 0.706] |
| M3 e5-base (b) kw=self+parent mean | 0.02-0.06 | 0.06 | 0.608 [0.556, 0.661] | 0.569-0.646 | 0.893 | 0.742 | 0.777 | 0.807 | 0.599 [0.481, 0.715] |
| M3 e5-base (b) kw=self+parent ru | 0.02-0.06 | 0.06 | 0.610 [0.559, 0.663] | 0.569-0.646 | 0.893 | 0.744 | 0.777 | 0.805 | 0.602 [0.484, 0.716] |
| M3 e5-base (b) kw=self mean | 0.02-0.06 | 0.07 | 0.614 [0.562, 0.668] | 0.580-0.646 | 0.893 | 0.747 | 0.777 | 0.808 | 0.609 [0.493, 0.725] |
| M3 e5-base (b) kw=self ru | 0.02-0.06 | 0.07 | 0.614 [0.562, 0.668] | 0.580-0.646 | 0.888 | 0.747 | 0.777 | 0.806 | 0.612 [0.497, 0.730] |
| M3 e5-base (b) kw=none mean | 0.01-0.05 | 0.07 | 0.597 [0.546, 0.650] | 0.556-0.656 | 0.884 | 0.731 | 0.771 | 0.800 | 0.569 [0.449, 0.693] |
| M3 e5-base (b) kw=none ru | 0.01-0.05 | 0.07 | 0.599 [0.546, 0.652] | 0.556-0.656 | 0.884 | 0.733 | 0.771 | 0.798 | 0.569 [0.449, 0.695] |
| M3 e5-base (c) kw=self+parent mean | 0.02-0.07 | 0.05 | 0.608 [0.555, 0.662] | 0.547-0.635 | 0.871 | 0.738 | 0.787 | 0.805 | 0.638 [0.521, 0.746] |
| M3 e5-base (c) kw=self+parent ru | 0.02-0.07 | 0.05 | 0.605 [0.553, 0.659] | 0.547-0.635 | 0.867 | 0.735 | 0.787 | 0.800 | 0.638 [0.521, 0.746] |
| M3 e5-base (c) kw=self mean | 0.02-0.07 | 0.04 | 0.607 [0.555, 0.661] | 0.545-0.635 | 0.875 | 0.739 | 0.784 | 0.805 | 0.607 [0.484, 0.731] |
| M3 e5-base (c) kw=self ru | 0.02-0.07 | 0.04 | 0.604 [0.553, 0.658] | 0.545-0.635 | 0.871 | 0.735 | 0.784 | 0.801 | 0.607 [0.483, 0.731] |
| M3 e5-base (c) kw=none mean | 0.02-0.06 | 0.04 | 0.601 [0.549, 0.653] | 0.553-0.629 | 0.871 | 0.732 | 0.783 | 0.797 | 0.624 [0.509, 0.730] |
| M3 e5-base (c) kw=none ru | 0.02-0.06 | 0.04 | 0.598 [0.545, 0.651] | 0.553-0.629 | 0.867 | 0.729 | 0.783 | 0.793 | 0.624 [0.509, 0.730] |
| M3 e5-small (a) kw=self+parent mean | 0.01-0.08 | 0.04 | 0.610 [0.558, 0.661] | 0.571-0.678 | 0.893 | 0.744 | 0.807 | 0.835 | 0.580 [0.449, 0.705] |
| M3 e5-small (a) kw=self+parent ru | 0.01-0.08 | 0.04 | 0.606 [0.554, 0.658] | 0.571-0.645 | 0.897 | 0.741 | 0.807 | 0.837 | 0.580 [0.449, 0.703] |
| M3 e5-small (a) kw=self mean | 0.01-0.08 | 0.04 | 0.604 [0.553, 0.655] | 0.557-0.645 | 0.897 | 0.739 | 0.810 | 0.832 | 0.581 [0.448, 0.707] |
| M3 e5-small (a) kw=self ru | 0.01-0.08 | 0.04 | 0.604 [0.553, 0.655] | 0.557-0.645 | 0.897 | 0.739 | 0.810 | 0.834 | 0.581 [0.448, 0.707] |
| M3 e5-small (a) kw=none mean | 0.01-0.09 | 0.03 | 0.605 [0.555, 0.656] | 0.562-0.656 | 0.893 | 0.739 | 0.808 | 0.824 | 0.562 [0.431, 0.694] |
| M3 e5-small (a) kw=none ru | 0.01-0.09 | 0.03 | 0.605 [0.555, 0.656] | 0.562-0.656 | 0.893 | 0.739 | 0.810 | 0.827 | 0.562 [0.431, 0.694] |
| M3 e5-small (b) kw=self+parent mean | 0.02-0.11 | 0.05 | 0.620 [0.569, 0.671] | 0.571-0.656 | 0.910 | 0.755 | 0.813 | 0.837 | 0.598 [0.470, 0.726] |
| M3 e5-small (b) kw=self+parent ru | 0.02-0.11 | 0.05 | 0.620 [0.569, 0.671] | 0.571-0.656 | 0.910 | 0.755 | 0.815 | 0.838 | 0.598 [0.470, 0.726] |
| M3 e5-small (b) kw=self mean | 0.02-0.09 | 0.04 | 0.612 [0.562, 0.663] | 0.566-0.646 | 0.893 | 0.745 | 0.815 | 0.834 | 0.573 [0.447, 0.702] |
| M3 e5-small (b) kw=self ru | 0.02-0.09 | 0.04 | 0.612 [0.562, 0.663] | 0.566-0.646 | 0.893 | 0.745 | 0.817 | 0.835 | 0.573 [0.447, 0.702] |
| M3 e5-small (b) kw=none mean | 0.02-0.09 | 0.04 | 0.614 [0.562, 0.666] | 0.594-0.632 | 0.901 | 0.749 | 0.810 | 0.827 | 0.606 [0.475, 0.741] |
| M3 e5-small (b) kw=none ru | 0.02-0.09 | 0.04 | 0.614 [0.562, 0.666] | 0.594-0.632 | 0.901 | 0.749 | 0.810 | 0.828 | 0.606 [0.475, 0.741] |
| M3 e5-small (c) kw=self+parent mean | 0.02-0.12 | 0.03 | 0.629 [0.579, 0.683] | 0.569-0.672 | 0.901 | 0.761 | 0.815 | 0.844 | 0.634 [0.516, 0.745] |
| M3 e5-small (c) kw=self+parent ru | 0.02-0.12 | 0.03 | 0.629 [0.579, 0.683] | 0.569-0.672 | 0.901 | 0.761 | 0.813 | 0.845 | 0.634 [0.516, 0.745] |
| M3 e5-small (c) kw=self mean | 0.02-0.12 | 0.03 | 0.624 [0.574, 0.677] | 0.554-0.667 | 0.906 | 0.758 | 0.808 | 0.843 | 0.631 [0.514, 0.742] |
| M3 e5-small (c) kw=self ru | 0.02-0.12 | 0.03 | 0.624 [0.574, 0.677] | 0.554-0.667 | 0.906 | 0.758 | 0.807 | 0.844 | 0.631 [0.514, 0.742] |
| M3 e5-small (c) kw=none mean | 0.02-0.12 | 0.02 | 0.639 [0.589, 0.691] | 0.568-0.678 | 0.906 | 0.771 | 0.803 | 0.839 | 0.671 [0.554, 0.781] |
| M3 e5-small (c) kw=none ru | 0.02-0.12 | 0.02 | 0.639 [0.589, 0.691] | 0.568-0.678 | 0.906 | 0.771 | 0.802 | 0.840 | 0.671 [0.554, 0.781] |
| M2 kw=self+parent mean | 0.11-0.34 | - | 0.534 [0.484, 0.584] | 0.483-0.593 | 0.880 | 0.666 | 0.726 | 0.757 | 0.550 [0.435, 0.658] |
| M2 kw=self+parent ru | 0.11-0.34 | - | 0.534 [0.484, 0.584] | 0.483-0.593 | 0.880 | 0.666 | 0.726 | 0.758 | 0.550 [0.435, 0.658] |
| M2 kw=self mean | 0.13-0.40 | - | 0.560 [0.507, 0.612] | 0.478-0.654 | 0.863 | 0.693 | 0.718 | 0.739 | 0.595 [0.464, 0.713] |
| M2 kw=self ru | 0.13-0.40 | - | 0.561 [0.508, 0.614] | 0.478-0.654 | 0.863 | 0.695 | 0.720 | 0.738 | 0.595 [0.464, 0.713] |
<!-- /gen -->

Unweighted and per-frame weighted precision and recall with bootstrap confidence intervals, for the selection candidates (M1 and M2: every keyword set; M3: the long-text variant chosen by its rule), at each configuration's thresholds. Frame G = gold weighted by inverse inclusion probability; Frame R = recall sample weighted to the keyword-rejected pool. The two frames are never added together.
<!-- gen:c2.results_frames -->
| configuration | threshold (folds) | precision [95 % CI] | recall [95 % CI] | macro-F1 @thr [95 % CI] | Frame G precision | Frame G recall | Frame R precision | Frame R recall |
|---|---|---|---|---|---|---|---|---|
| M1 kw=self+parent mean | 0.23-0.27 | 0.484 [0.437, 0.532] | 0.901 [0.865, 0.939] | 0.599 [0.559, 0.634] | 0.482 [0.380, 0.582] | 0.899 [0.802, 0.971] | 0.385 [0.144, 0.701] | 0.371 [0.129, 0.704] |
| M1 kw=self+parent ru | 0.23-0.26 | 0.484 [0.437, 0.532] | 0.901 [0.865, 0.939] | 0.599 [0.559, 0.634] | 0.482 [0.380, 0.582] | 0.899 [0.802, 0.971] | 0.385 [0.144, 0.701] | 0.371 [0.129, 0.704] |
| M1 kw=self mean | 0.24-0.26 | 0.512 [0.464, 0.562] | 0.897 [0.860, 0.934] | 0.640 [0.602, 0.677] | 0.535 [0.426, 0.639] | 0.884 [0.788, 0.955] | 0.225 [0.092, 0.406] | 0.455 [0.204, 0.824] |
| M1 kw=self ru | 0.24-0.26 | 0.512 [0.464, 0.562] | 0.897 [0.860, 0.934] | 0.640 [0.602, 0.677] | 0.535 [0.426, 0.639] | 0.884 [0.788, 0.955] | 0.225 [0.092, 0.406] | 0.455 [0.204, 0.824] |
| M1 kw=none mean | 0.35-0.36 | 0.453 [0.407, 0.499] | 0.893 [0.852, 0.931] | 0.549 [0.508, 0.588] | 0.425 [0.337, 0.523] | 0.728 [0.555, 0.924] | 0.149 [0.069, 0.237] | 0.593 [0.320, 0.963] |
| M1 kw=none ru | 0.35-0.36 | 0.453 [0.407, 0.499] | 0.893 [0.852, 0.931] | 0.549 [0.508, 0.588] | 0.425 [0.337, 0.523] | 0.728 [0.555, 0.924] | 0.149 [0.069, 0.237] | 0.593 [0.320, 0.963] |
| M3 labse (a) kw=self+parent mean | 0.02-0.07 | 0.645 [0.593, 0.700] | 0.858 [0.813, 0.901] | 0.766 [0.732, 0.801] | 0.656 [0.529, 0.783] | 0.902 [0.838, 0.948] | 0.415 [0.211, 0.657] | 0.704 [0.419, 0.992] |
| M3 labse (a) kw=self+parent ru | 0.02-0.07 | 0.645 [0.593, 0.700] | 0.858 [0.813, 0.901] | 0.766 [0.732, 0.801] | 0.656 [0.529, 0.783] | 0.902 [0.838, 0.948] | 0.415 [0.211, 0.657] | 0.704 [0.419, 0.992] |
| M3 labse (a) kw=self mean | 0.02-0.08 | 0.652 [0.598, 0.707] | 0.867 [0.821, 0.909] | 0.772 [0.739, 0.807] | 0.690 [0.561, 0.798] | 0.908 [0.848, 0.953] | 0.415 [0.211, 0.657] | 0.704 [0.419, 0.992] |
| M3 labse (a) kw=self ru | 0.02-0.08 | 0.652 [0.598, 0.707] | 0.867 [0.821, 0.909] | 0.772 [0.739, 0.807] | 0.690 [0.561, 0.798] | 0.908 [0.848, 0.953] | 0.415 [0.211, 0.657] | 0.704 [0.419, 0.992] |
| M3 labse (a) kw=none mean | 0.02-0.08 | 0.658 [0.603, 0.709] | 0.858 [0.810, 0.900] | 0.775 [0.744, 0.809] | 0.638 [0.498, 0.765] | 0.899 [0.829, 0.948] | 0.415 [0.211, 0.657] | 0.704 [0.419, 0.992] |
| M3 labse (a) kw=none ru | 0.02-0.08 | 0.658 [0.603, 0.709] | 0.858 [0.810, 0.900] | 0.775 [0.744, 0.809] | 0.638 [0.498, 0.765] | 0.899 [0.829, 0.948] | 0.415 [0.211, 0.657] | 0.704 [0.419, 0.992] |
| M3 e5-base (a) kw=self+parent mean | 0.01-0.04 | 0.610 [0.558, 0.661] | 0.914 [0.876, 0.951] | 0.747 [0.713, 0.782] | 0.617 [0.498, 0.733] | 0.957 [0.926, 0.982] | 0.407 [0.212, 0.641] | 0.924 [0.757, 1.000] |
| M3 e5-base (a) kw=self+parent ru | 0.01-0.04 | 0.610 [0.558, 0.661] | 0.914 [0.876, 0.951] | 0.747 [0.713, 0.782] | 0.617 [0.498, 0.733] | 0.957 [0.926, 0.982] | 0.407 [0.212, 0.641] | 0.924 [0.757, 1.000] |
| M3 e5-base (a) kw=self mean | 0.01-0.04 | 0.612 [0.561, 0.664] | 0.914 [0.876, 0.951] | 0.749 [0.715, 0.784] | 0.618 [0.498, 0.733] | 0.957 [0.926, 0.982] | 0.418 [0.218, 0.649] | 0.924 [0.757, 1.000] |
| M3 e5-base (a) kw=self ru | 0.01-0.04 | 0.612 [0.561, 0.664] | 0.914 [0.876, 0.951] | 0.749 [0.715, 0.784] | 0.618 [0.498, 0.733] | 0.957 [0.926, 0.982] | 0.418 [0.218, 0.649] | 0.924 [0.757, 1.000] |
| M3 e5-base (a) kw=none mean | 0.01-0.04 | 0.588 [0.538, 0.638] | 0.893 [0.850, 0.934] | 0.723 [0.689, 0.759] | 0.591 [0.470, 0.706] | 0.945 [0.910, 0.972] | 0.401 [0.209, 0.630] | 0.924 [0.757, 1.000] |
| M3 e5-base (a) kw=none ru | 0.01-0.04 | 0.586 [0.535, 0.637] | 0.888 [0.844, 0.930] | 0.722 [0.686, 0.756] | 0.591 [0.470, 0.706] | 0.944 [0.909, 0.972] | 0.401 [0.209, 0.630] | 0.924 [0.757, 1.000] |
| M3 e5-small (b) kw=self+parent mean | 0.02-0.11 | 0.620 [0.569, 0.671] | 0.910 [0.874, 0.946] | 0.755 [0.721, 0.787] | 0.598 [0.470, 0.726] | 0.923 [0.853, 0.971] | 0.430 [0.220, 0.627] | 0.949 [0.826, 1.000] |
| M3 e5-small (b) kw=self+parent ru | 0.02-0.11 | 0.620 [0.569, 0.671] | 0.910 [0.874, 0.946] | 0.755 [0.721, 0.787] | 0.598 [0.470, 0.726] | 0.923 [0.853, 0.971] | 0.430 [0.220, 0.627] | 0.949 [0.826, 1.000] |
| M3 e5-small (b) kw=self mean | 0.02-0.09 | 0.612 [0.562, 0.663] | 0.893 [0.851, 0.930] | 0.745 [0.711, 0.778] | 0.573 [0.447, 0.702] | 0.810 [0.649, 0.939] | 0.439 [0.226, 0.640] | 0.949 [0.826, 1.000] |
| M3 e5-small (b) kw=self ru | 0.02-0.09 | 0.612 [0.562, 0.663] | 0.893 [0.851, 0.930] | 0.745 [0.711, 0.778] | 0.573 [0.447, 0.702] | 0.810 [0.649, 0.939] | 0.439 [0.226, 0.640] | 0.949 [0.826, 1.000] |
| M3 e5-small (b) kw=none mean | 0.02-0.09 | 0.614 [0.562, 0.666] | 0.901 [0.862, 0.938] | 0.749 [0.715, 0.783] | 0.606 [0.475, 0.741] | 0.906 [0.829, 0.959] | 0.432 [0.231, 0.623] | 0.974 [0.892, 1.000] |
| M3 e5-small (b) kw=none ru | 0.02-0.09 | 0.614 [0.562, 0.666] | 0.901 [0.862, 0.938] | 0.749 [0.715, 0.783] | 0.606 [0.475, 0.741] | 0.906 [0.829, 0.959] | 0.432 [0.231, 0.623] | 0.974 [0.892, 1.000] |
| M2 kw=self+parent mean | 0.11-0.34 | 0.534 [0.484, 0.584] | 0.880 [0.842, 0.919] | 0.666 [0.626, 0.703] | 0.550 [0.435, 0.658] | 0.848 [0.692, 0.958] | 0.345 [0.170, 0.508] | 0.795 [0.525, 1.000] |
| M2 kw=self+parent ru | 0.11-0.34 | 0.534 [0.484, 0.584] | 0.880 [0.842, 0.919] | 0.666 [0.626, 0.703] | 0.550 [0.435, 0.658] | 0.848 [0.692, 0.958] | 0.345 [0.170, 0.508] | 0.795 [0.525, 1.000] |
| M2 kw=self mean | 0.13-0.40 | 0.560 [0.507, 0.612] | 0.863 [0.821, 0.906] | 0.693 [0.657, 0.729] | 0.595 [0.464, 0.713] | 0.911 [0.852, 0.957] | 0.402 [0.204, 0.595] | 0.969 [0.883, 1.000] |
| M2 kw=self ru | 0.13-0.40 | 0.561 [0.508, 0.614] | 0.863 [0.821, 0.906] | 0.695 [0.657, 0.731] | 0.595 [0.464, 0.713] | 0.911 [0.852, 0.957] | 0.402 [0.204, 0.595] | 0.969 [0.883, 1.000] |
<!-- /gen -->

Confusion matrix (out-of-fold, documents) and calibration per candidate:
<!-- gen:c2.confusion_calibration -->
| configuration | threshold (folds) | TP | FP | FN | TN | Brier raw -> Platt | ECE raw -> Platt |
|---|---|---|---|---|---|---|---|
| M1 kw=self+parent mean | 0.23-0.27 | 210 | 224 | 23 | 163 | 0.166 -> 0.161 | 0.071 -> 0.043 |
| M1 kw=self+parent ru | 0.23-0.26 | 210 | 224 | 23 | 163 | 0.166 -> 0.160 | 0.071 -> 0.047 |
| M1 kw=self mean | 0.24-0.26 | 209 | 199 | 24 | 188 | 0.168 -> 0.163 | 0.070 -> 0.018 |
| M1 kw=self ru | 0.24-0.26 | 209 | 199 | 24 | 188 | 0.168 -> 0.163 | 0.071 -> 0.019 |
| M1 kw=none mean | 0.35-0.36 | 208 | 251 | 25 | 136 | 0.185 -> 0.163 | 0.142 -> 0.039 |
| M1 kw=none ru | 0.35-0.36 | 208 | 251 | 25 | 136 | 0.185 -> 0.163 | 0.139 -> 0.042 |
| M3 labse (a) kw=self+parent mean | 0.02-0.07 | 200 | 110 | 33 | 277 | 0.150 -> 0.124 | 0.131 -> 0.043 |
| M3 labse (a) kw=self+parent ru | 0.02-0.07 | 200 | 110 | 33 | 277 | 0.150 -> 0.124 | 0.128 -> 0.040 |
| M3 labse (a) kw=self mean | 0.02-0.08 | 202 | 108 | 31 | 279 | 0.150 -> 0.124 | 0.132 -> 0.041 |
| M3 labse (a) kw=self ru | 0.02-0.08 | 202 | 108 | 31 | 279 | 0.149 -> 0.124 | 0.129 -> 0.042 |
| M3 labse (a) kw=none mean | 0.02-0.08 | 200 | 104 | 33 | 283 | 0.150 -> 0.126 | 0.129 -> 0.028 |
| M3 labse (a) kw=none ru | 0.02-0.08 | 200 | 104 | 33 | 283 | 0.149 -> 0.126 | 0.128 -> 0.026 |
| M3 e5-base (a) kw=self+parent mean | 0.01-0.04 | 213 | 136 | 20 | 251 | 0.181 -> 0.144 | 0.176 -> 0.058 |
| M3 e5-base (a) kw=self+parent ru | 0.01-0.04 | 213 | 136 | 20 | 251 | 0.181 -> 0.144 | 0.176 -> 0.059 |
| M3 e5-base (a) kw=self mean | 0.01-0.04 | 213 | 135 | 20 | 252 | 0.181 -> 0.144 | 0.173 -> 0.062 |
| M3 e5-base (a) kw=self ru | 0.01-0.04 | 213 | 135 | 20 | 252 | 0.181 -> 0.144 | 0.173 -> 0.061 |
| M3 e5-base (a) kw=none mean | 0.01-0.04 | 208 | 146 | 25 | 241 | 0.188 -> 0.148 | 0.183 -> 0.059 |
| M3 e5-base (a) kw=none ru | 0.01-0.04 | 207 | 146 | 26 | 241 | 0.189 -> 0.149 | 0.183 -> 0.055 |
| M3 e5-small (b) kw=self+parent mean | 0.02-0.11 | 212 | 130 | 21 | 257 | 0.142 -> 0.126 | 0.119 -> 0.032 |
| M3 e5-small (b) kw=self+parent ru | 0.02-0.11 | 212 | 130 | 21 | 257 | 0.142 -> 0.126 | 0.119 -> 0.025 |
| M3 e5-small (b) kw=self mean | 0.02-0.09 | 208 | 132 | 25 | 255 | 0.144 -> 0.127 | 0.122 -> 0.023 |
| M3 e5-small (b) kw=self ru | 0.02-0.09 | 208 | 132 | 25 | 255 | 0.144 -> 0.127 | 0.124 -> 0.030 |
| M3 e5-small (b) kw=none mean | 0.02-0.09 | 210 | 132 | 23 | 255 | 0.146 -> 0.129 | 0.117 -> 0.026 |
| M3 e5-small (b) kw=none ru | 0.02-0.09 | 210 | 132 | 23 | 255 | 0.146 -> 0.129 | 0.119 -> 0.026 |
| M2 kw=self+parent mean | 0.11-0.34 | 205 | 179 | 28 | 208 | 0.172 -> 0.166 | 0.073 -> 0.049 |
| M2 kw=self+parent ru | 0.11-0.34 | 205 | 179 | 28 | 208 | 0.171 -> 0.166 | 0.073 -> 0.051 |
| M2 kw=self mean | 0.13-0.40 | 201 | 158 | 32 | 229 | 0.174 -> 0.167 | 0.069 -> 0.056 |
| M2 kw=self ru | 0.13-0.40 | 201 | 157 | 32 | 230 | 0.174 -> 0.166 | 0.069 -> 0.053 |
<!-- /gen -->

### C2.6 Results at the chosen threshold - guards and corpus

- precision and recall: unweighted, on the documents with labels, at the same thresholds (repeated here so that every k/K stands next to them).
- k/K: on-topic keyword-rejected documents caught.
- Recall sample: off-topic keyword-rejected documents flagged.
- Frame R: weighted share of the keyword-rejected pool flagged, and the weighted share that is flagged but off-topic.
- v5 sample: post-stratified share above the threshold.
<!-- gen:c2.results_guards -->
| configuration | threshold (folds) | precision @thr | recall @thr | k/K | k/K conf 3 | recall sample: off-topic flagged | Frame R: pool share flagged [95 % CI] | Frame R: false-positive share [95 % CI] | v5 sample above threshold, mean (fold range) | v5 scoring hours |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 kw=self+parent mean | 0.23-0.27 | 0.484 | 0.901 | 9/19 | 8/11 | 11/101 | 0.128 [0.064, 0.208] | 0.079 [0.026, 0.153] | 0.291 (0.259-0.401) | 0.09 |
| M1 kw=self+parent ru | 0.23-0.26 | 0.484 | 0.901 | 9/19 | 8/11 | 11/101 | 0.128 [0.064, 0.208] | 0.079 [0.026, 0.153] | 0.292 (0.263-0.401) | 0.09 |
| M1 kw=self mean | 0.24-0.26 | 0.512 | 0.897 | 11/19 | 8/11 | 23/101 | 0.269 [0.168, 0.384] | 0.208 [0.115, 0.313] | 0.394 (0.343-0.434) | 0.08 |
| M1 kw=self ru | 0.24-0.26 | 0.512 | 0.897 | 11/19 | 8/11 | 23/101 | 0.269 [0.168, 0.384] | 0.208 [0.115, 0.313] | 0.395 (0.344-0.434) | 0.08 |
| M1 kw=none mean | 0.35-0.36 | 0.453 | 0.893 | 14/19 | 10/11 | 59/101 | 0.530 [0.418, 0.657] | 0.452 [0.342, 0.584] | 0.516 (0.480-0.592) | 0.08 |
| M1 kw=none ru | 0.35-0.36 | 0.453 | 0.893 | 14/19 | 10/11 | 59/101 | 0.530 [0.418, 0.657] | 0.452 [0.342, 0.584] | 0.516 (0.480-0.592) | 0.08 |
| M3 labse (a) kw=self+parent mean | 0.02-0.07 | 0.645 | 0.858 | 15/19 | 10/11 | 16/101 | 0.226 [0.134, 0.322] | 0.132 [0.056, 0.217] | 0.217 (0.188-0.262) | 6.29 |
| M3 labse (a) kw=self+parent ru | 0.02-0.07 | 0.645 | 0.858 | 15/19 | 10/11 | 16/101 | 0.226 [0.134, 0.322] | 0.132 [0.056, 0.217] | 0.217 (0.188-0.262) | 6.29 |
| M3 labse (a) kw=self mean | 0.02-0.08 | 0.652 | 0.867 | 15/19 | 10/11 | 16/101 | 0.226 [0.134, 0.322] | 0.132 [0.056, 0.217] | 0.216 (0.181-0.267) | 6.29 |
| M3 labse (a) kw=self ru | 0.02-0.08 | 0.652 | 0.867 | 15/19 | 10/11 | 16/101 | 0.226 [0.134, 0.322] | 0.132 [0.056, 0.217] | 0.217 (0.184-0.267) | 6.29 |
| M3 labse (a) kw=none mean | 0.02-0.08 | 0.658 | 0.858 | 15/19 | 10/11 | 16/101 | 0.226 [0.134, 0.322] | 0.132 [0.056, 0.217] | 0.222 (0.196-0.276) | 6.29 |
| M3 labse (a) kw=none ru | 0.02-0.08 | 0.658 | 0.858 | 15/19 | 10/11 | 16/101 | 0.226 [0.134, 0.322] | 0.132 [0.056, 0.217] | 0.222 (0.195-0.276) | 6.29 |
| M3 labse (b) kw=self+parent mean | 0.02-0.09 | 0.664 | 0.884 | 16/19 | 11/11 | 14/101 | 0.223 [0.133, 0.323] | 0.122 [0.048, 0.203] | 0.207 (0.182-0.256) | 7.30 |
| M3 labse (b) kw=self+parent ru | 0.02-0.09 | 0.664 | 0.884 | 16/19 | 11/11 | 14/101 | 0.223 [0.133, 0.323] | 0.122 [0.048, 0.203] | 0.207 (0.182-0.256) | 7.30 |
| M3 labse (b) kw=self mean | 0.02-0.09 | 0.661 | 0.880 | 16/19 | 11/11 | 14/101 | 0.223 [0.133, 0.323] | 0.122 [0.048, 0.203] | 0.210 (0.185-0.265) | 7.30 |
| M3 labse (b) kw=self ru | 0.02-0.09 | 0.661 | 0.880 | 16/19 | 11/11 | 14/101 | 0.223 [0.133, 0.323] | 0.122 [0.048, 0.203] | 0.210 (0.185-0.265) | 7.30 |
| M3 labse (b) kw=none mean | 0.01-0.09 | 0.668 | 0.888 | 17/19 | 11/11 | 15/101 | 0.234 [0.139, 0.339] | 0.125 [0.054, 0.209] | 0.216 (0.192-0.273) | 7.30 |
| M3 labse (b) kw=none ru | 0.01-0.09 | 0.668 | 0.888 | 17/19 | 11/11 | 15/101 | 0.234 [0.139, 0.339] | 0.125 [0.054, 0.209] | 0.216 (0.192-0.272) | 7.30 |
| M3 labse (c) kw=self+parent mean | 0.01-0.10 | 0.671 | 0.875 | 15/19 | 11/11 | 12/101 | 0.194 [0.110, 0.287] | 0.095 [0.036, 0.168] | 0.210 (0.169-0.274) | 7.49 |
| M3 labse (c) kw=self+parent ru | 0.01-0.10 | 0.671 | 0.875 | 15/19 | 11/11 | 12/101 | 0.194 [0.110, 0.287] | 0.095 [0.036, 0.168] | 0.210 (0.169-0.273) | 7.49 |
| M3 labse (c) kw=self mean | 0.01-0.11 | 0.671 | 0.884 | 15/19 | 11/11 | 12/101 | 0.194 [0.110, 0.287] | 0.095 [0.036, 0.168] | 0.220 (0.170-0.288) | 7.49 |
| M3 labse (c) kw=self ru | 0.01-0.11 | 0.671 | 0.884 | 15/19 | 11/11 | 12/101 | 0.194 [0.110, 0.287] | 0.095 [0.036, 0.168] | 0.219 (0.170-0.288) | 7.49 |
| M3 labse (c) kw=none mean | 0.01-0.13 | 0.683 | 0.880 | 15/19 | 11/11 | 12/101 | 0.194 [0.110, 0.287] | 0.095 [0.036, 0.168] | 0.218 (0.168-0.288) | 7.49 |
| M3 labse (c) kw=none ru | 0.01-0.13 | 0.683 | 0.880 | 15/19 | 11/11 | 12/101 | 0.194 [0.110, 0.287] | 0.095 [0.036, 0.168] | 0.217 (0.168-0.288) | 7.49 |
| M3 e5-base (a) kw=self+parent mean | 0.01-0.04 | 0.610 | 0.914 | 17/19 | 11/11 | 22/101 | 0.302 [0.196, 0.411] | 0.179 [0.092, 0.270] | 0.265 (0.247-0.303) | 6.34 |
| M3 e5-base (a) kw=self+parent ru | 0.01-0.04 | 0.610 | 0.914 | 17/19 | 11/11 | 22/101 | 0.302 [0.196, 0.411] | 0.179 [0.092, 0.270] | 0.265 (0.246-0.303) | 6.34 |
| M3 e5-base (a) kw=self mean | 0.01-0.04 | 0.612 | 0.914 | 17/19 | 11/11 | 21/101 | 0.294 [0.187, 0.403] | 0.171 [0.082, 0.261] | 0.265 (0.240-0.305) | 6.34 |
| M3 e5-base (a) kw=self ru | 0.01-0.04 | 0.612 | 0.914 | 17/19 | 11/11 | 21/101 | 0.294 [0.187, 0.403] | 0.171 [0.082, 0.261] | 0.264 (0.239-0.305) | 6.34 |
| M3 e5-base (a) kw=none mean | 0.01-0.04 | 0.588 | 0.893 | 17/19 | 11/11 | 24/101 | 0.307 [0.201, 0.415] | 0.184 [0.095, 0.275] | 0.280 (0.253-0.311) | 6.34 |
| M3 e5-base (a) kw=none ru | 0.01-0.04 | 0.586 | 0.888 | 17/19 | 11/11 | 24/101 | 0.307 [0.201, 0.415] | 0.184 [0.095, 0.275] | 0.280 (0.251-0.310) | 6.34 |
| M3 e5-base (b) kw=self+parent mean | 0.02-0.06 | 0.608 | 0.893 | 16/19 | 11/11 | 22/101 | 0.276 [0.171, 0.382] | 0.157 [0.074, 0.245] | 0.266 (0.222-0.296) | 7.71 |
| M3 e5-base (b) kw=self+parent ru | 0.02-0.06 | 0.610 | 0.893 | 16/19 | 11/11 | 22/101 | 0.276 [0.171, 0.382] | 0.157 [0.074, 0.245] | 0.265 (0.222-0.296) | 7.71 |
| M3 e5-base (b) kw=self mean | 0.02-0.06 | 0.614 | 0.893 | 16/19 | 11/11 | 22/101 | 0.276 [0.171, 0.382] | 0.157 [0.074, 0.245] | 0.263 (0.220-0.294) | 7.71 |
| M3 e5-base (b) kw=self ru | 0.02-0.06 | 0.614 | 0.888 | 16/19 | 11/11 | 22/101 | 0.276 [0.171, 0.382] | 0.157 [0.074, 0.245] | 0.261 (0.220-0.289) | 7.71 |
| M3 e5-base (b) kw=none mean | 0.01-0.05 | 0.597 | 0.884 | 16/19 | 11/11 | 24/101 | 0.307 [0.198, 0.420] | 0.188 [0.101, 0.282] | 0.273 (0.240-0.305) | 7.71 |
| M3 e5-base (b) kw=none ru | 0.01-0.05 | 0.599 | 0.884 | 16/19 | 11/11 | 24/101 | 0.307 [0.198, 0.420] | 0.188 [0.101, 0.282] | 0.272 (0.239-0.300) | 7.71 |
| M3 e5-base (c) kw=self+parent mean | 0.02-0.07 | 0.608 | 0.871 | 15/19 | 11/11 | 19/101 | 0.249 [0.159, 0.352] | 0.131 [0.064, 0.212] | 0.296 (0.245-0.330) | 8.02 |
| M3 e5-base (c) kw=self+parent ru | 0.02-0.07 | 0.605 | 0.867 | 15/19 | 11/11 | 20/101 | 0.259 [0.165, 0.363] | 0.140 [0.072, 0.224] | 0.295 (0.244-0.330) | 8.02 |
| M3 e5-base (c) kw=self mean | 0.02-0.07 | 0.607 | 0.875 | 15/19 | 11/11 | 19/101 | 0.249 [0.159, 0.352] | 0.131 [0.064, 0.212] | 0.296 (0.244-0.334) | 8.02 |
| M3 e5-base (c) kw=self ru | 0.02-0.07 | 0.604 | 0.871 | 15/19 | 11/11 | 20/101 | 0.259 [0.165, 0.363] | 0.140 [0.072, 0.224] | 0.296 (0.243-0.334) | 8.02 |
| M3 e5-base (c) kw=none mean | 0.02-0.06 | 0.601 | 0.871 | 15/19 | 11/11 | 22/101 | 0.264 [0.173, 0.367] | 0.145 [0.077, 0.230] | 0.302 (0.249-0.345) | 8.02 |
| M3 e5-base (c) kw=none ru | 0.02-0.06 | 0.598 | 0.867 | 15/19 | 11/11 | 23/101 | 0.273 [0.182, 0.375] | 0.154 [0.086, 0.240] | 0.302 (0.248-0.344) | 8.02 |
| M3 e5-small (a) kw=self+parent mean | 0.01-0.08 | 0.610 | 0.893 | 16/19 | 11/11 | 22/101 | 0.272 [0.184, 0.384] | 0.147 [0.084, 0.227] | 0.254 (0.218-0.285) | 2.02 |
| M3 e5-small (a) kw=self+parent ru | 0.01-0.08 | 0.606 | 0.897 | 16/19 | 11/11 | 23/101 | 0.273 [0.186, 0.385] | 0.148 [0.084, 0.227] | 0.254 (0.218-0.284) | 2.02 |
| M3 e5-small (a) kw=self mean | 0.01-0.08 | 0.604 | 0.897 | 16/19 | 11/11 | 28/101 | 0.292 [0.203, 0.411] | 0.167 [0.100, 0.251] | 0.265 (0.227-0.304) | 2.02 |
| M3 e5-small (a) kw=self ru | 0.01-0.08 | 0.604 | 0.897 | 16/19 | 11/11 | 28/101 | 0.292 [0.203, 0.411] | 0.167 [0.100, 0.251] | 0.264 (0.226-0.303) | 2.02 |
| M3 e5-small (a) kw=none mean | 0.01-0.09 | 0.605 | 0.893 | 16/19 | 11/11 | 29/101 | 0.294 [0.204, 0.406] | 0.169 [0.102, 0.251] | 0.271 (0.234-0.325) | 2.02 |
| M3 e5-small (a) kw=none ru | 0.01-0.09 | 0.605 | 0.893 | 16/19 | 11/11 | 29/101 | 0.294 [0.204, 0.406] | 0.169 [0.102, 0.251] | 0.270 (0.233-0.325) | 2.02 |
| M3 e5-small (b) kw=self+parent mean | 0.02-0.11 | 0.620 | 0.910 | 17/19 | 11/11 | 25/101 | 0.293 [0.200, 0.400] | 0.167 [0.098, 0.250] | 0.238 (0.202-0.258) | 2.53 |
| M3 e5-small (b) kw=self+parent ru | 0.02-0.11 | 0.620 | 0.910 | 17/19 | 11/11 | 25/101 | 0.293 [0.200, 0.400] | 0.167 [0.098, 0.250] | 0.238 (0.201-0.257) | 2.53 |
| M3 e5-small (b) kw=self mean | 0.02-0.09 | 0.612 | 0.893 | 17/19 | 11/11 | 25/101 | 0.287 [0.196, 0.398] | 0.161 [0.092, 0.241] | 0.247 (0.224-0.268) | 2.53 |
| M3 e5-small (b) kw=self ru | 0.02-0.09 | 0.612 | 0.893 | 17/19 | 11/11 | 25/101 | 0.287 [0.196, 0.398] | 0.161 [0.092, 0.241] | 0.247 (0.224-0.267) | 2.53 |
| M3 e5-small (b) kw=none mean | 0.02-0.09 | 0.614 | 0.901 | 18/19 | 11/11 | 27/101 | 0.300 [0.207, 0.410] | 0.170 [0.101, 0.254] | 0.265 (0.237-0.291) | 2.53 |
| M3 e5-small (b) kw=none ru | 0.02-0.09 | 0.614 | 0.901 | 18/19 | 11/11 | 27/101 | 0.300 [0.207, 0.410] | 0.170 [0.101, 0.254] | 0.264 (0.237-0.290) | 2.53 |
| M3 e5-small (c) kw=self+parent mean | 0.02-0.12 | 0.629 | 0.901 | 18/19 | 11/11 | 23/101 | 0.275 [0.184, 0.385] | 0.143 [0.077, 0.218] | 0.257 (0.208-0.286) | 2.53 |
| M3 e5-small (c) kw=self+parent ru | 0.02-0.12 | 0.629 | 0.901 | 18/19 | 11/11 | 23/101 | 0.275 [0.184, 0.385] | 0.143 [0.077, 0.218] | 0.256 (0.208-0.286) | 2.53 |
| M3 e5-small (c) kw=self mean | 0.02-0.12 | 0.624 | 0.906 | 18/19 | 11/11 | 25/101 | 0.286 [0.192, 0.397] | 0.154 [0.088, 0.230] | 0.267 (0.210-0.297) | 2.53 |
| M3 e5-small (c) kw=self ru | 0.02-0.12 | 0.624 | 0.906 | 18/19 | 11/11 | 25/101 | 0.286 [0.192, 0.397] | 0.154 [0.088, 0.230] | 0.267 (0.210-0.296) | 2.53 |
| M3 e5-small (c) kw=none mean | 0.02-0.12 | 0.639 | 0.906 | 18/19 | 11/11 | 25/101 | 0.281 [0.190, 0.389] | 0.148 [0.080, 0.223] | 0.276 (0.220-0.315) | 2.53 |
| M3 e5-small (c) kw=none ru | 0.02-0.12 | 0.639 | 0.906 | 18/19 | 11/11 | 25/101 | 0.281 [0.190, 0.389] | 0.148 [0.080, 0.223] | 0.275 (0.220-0.314) | 2.53 |
| M2 kw=self+parent mean | 0.11-0.34 | 0.534 | 0.880 | 16/19 | 10/11 | 32/101 | 0.307 [0.218, 0.412] | 0.201 [0.124, 0.292] | 0.323 (0.195-0.529) | 0.23 |
| M2 kw=self+parent ru | 0.11-0.34 | 0.534 | 0.880 | 16/19 | 10/11 | 32/101 | 0.307 [0.218, 0.412] | 0.201 [0.124, 0.292] | 0.323 (0.194-0.529) | 0.23 |
| M2 kw=self mean | 0.13-0.40 | 0.560 | 0.863 | 17/19 | 10/11 | 30/101 | 0.320 [0.222, 0.436] | 0.192 [0.115, 0.281] | 0.262 (0.167-0.368) | 0.23 |
| M2 kw=self ru | 0.13-0.40 | 0.561 | 0.863 | 17/19 | 10/11 | 30/101 | 0.320 [0.222, 0.436] | 0.192 [0.115, 0.281] | 0.261 (0.167-0.368) | 0.23 |
<!-- /gen -->

v5 sample share above the threshold by cell (mean over the fold models):
<!-- gen:c2.v5_cells -->
| configuration | threshold (folds) | gov kw | gov no kw | blog kw | blog no kw | mass kw | mass no kw |
|---|---|---|---|---|---|---|---|
| M1 kw=self+parent mean | 0.23-0.27 | 1.000 | 0.140 | 1.000 | 0.163 | 0.664 | 0.061 |
| M1 kw=self+parent ru | 0.23-0.26 | 1.000 | 0.147 | 1.000 | 0.165 | 0.665 | 0.063 |
| M1 kw=self mean | 0.24-0.26 | 1.000 | 0.283 | 1.000 | 0.275 | 0.505 | 0.287 |
| M1 kw=self ru | 0.24-0.26 | 1.000 | 0.289 | 1.000 | 0.275 | 0.505 | 0.287 |
| M1 kw=none mean | 0.35-0.36 | 0.909 | 0.673 | 0.905 | 0.650 | 0.541 | 0.397 |
| M1 kw=none ru | 0.35-0.36 | 0.910 | 0.678 | 0.905 | 0.650 | 0.541 | 0.397 |
| M3 labse (a) kw=self+parent mean | 0.02-0.07 | 0.680 | 0.177 | 0.632 | 0.246 | 0.303 | 0.111 |
| M3 labse (a) kw=self+parent ru | 0.02-0.07 | 0.677 | 0.175 | 0.632 | 0.246 | 0.303 | 0.111 |
| M3 labse (a) kw=self mean | 0.02-0.08 | 0.675 | 0.175 | 0.627 | 0.246 | 0.293 | 0.115 |
| M3 labse (a) kw=self ru | 0.02-0.08 | 0.673 | 0.173 | 0.629 | 0.247 | 0.295 | 0.115 |
| M3 labse (a) kw=none mean | 0.02-0.08 | 0.670 | 0.190 | 0.617 | 0.265 | 0.299 | 0.120 |
| M3 labse (a) kw=none ru | 0.02-0.08 | 0.665 | 0.188 | 0.617 | 0.265 | 0.299 | 0.120 |
| M3 labse (b) kw=self+parent mean | 0.02-0.09 | 0.667 | 0.167 | 0.611 | 0.236 | 0.297 | 0.101 |
| M3 labse (b) kw=self+parent ru | 0.02-0.09 | 0.667 | 0.165 | 0.612 | 0.236 | 0.298 | 0.101 |
| M3 labse (b) kw=self mean | 0.02-0.09 | 0.667 | 0.163 | 0.609 | 0.237 | 0.298 | 0.107 |
| M3 labse (b) kw=self ru | 0.02-0.09 | 0.663 | 0.161 | 0.609 | 0.237 | 0.298 | 0.107 |
| M3 labse (b) kw=none mean | 0.01-0.09 | 0.665 | 0.183 | 0.602 | 0.263 | 0.299 | 0.112 |
| M3 labse (b) kw=none ru | 0.01-0.09 | 0.660 | 0.181 | 0.602 | 0.263 | 0.299 | 0.112 |
| M3 labse (c) kw=self+parent mean | 0.01-0.10 | 0.665 | 0.172 | 0.583 | 0.222 | 0.302 | 0.109 |
| M3 labse (c) kw=self+parent ru | 0.01-0.10 | 0.661 | 0.172 | 0.583 | 0.223 | 0.302 | 0.109 |
| M3 labse (c) kw=self mean | 0.01-0.11 | 0.667 | 0.179 | 0.583 | 0.229 | 0.305 | 0.125 |
| M3 labse (c) kw=self ru | 0.01-0.11 | 0.662 | 0.178 | 0.583 | 0.229 | 0.305 | 0.125 |
| M3 labse (c) kw=none mean | 0.01-0.13 | 0.651 | 0.186 | 0.568 | 0.237 | 0.305 | 0.121 |
| M3 labse (c) kw=none ru | 0.01-0.13 | 0.647 | 0.185 | 0.568 | 0.237 | 0.305 | 0.121 |
| M3 e5-base (a) kw=self+parent mean | 0.01-0.04 | 0.781 | 0.295 | 0.717 | 0.347 | 0.364 | 0.129 |
| M3 e5-base (a) kw=self+parent ru | 0.01-0.04 | 0.780 | 0.289 | 0.717 | 0.347 | 0.364 | 0.129 |
| M3 e5-base (a) kw=self mean | 0.01-0.04 | 0.779 | 0.293 | 0.716 | 0.345 | 0.360 | 0.130 |
| M3 e5-base (a) kw=self ru | 0.01-0.04 | 0.777 | 0.287 | 0.716 | 0.345 | 0.360 | 0.130 |
| M3 e5-base (a) kw=none mean | 0.01-0.04 | 0.769 | 0.331 | 0.711 | 0.385 | 0.372 | 0.143 |
| M3 e5-base (a) kw=none ru | 0.01-0.04 | 0.767 | 0.326 | 0.711 | 0.386 | 0.373 | 0.143 |
| M3 e5-base (b) kw=self+parent mean | 0.02-0.06 | 0.767 | 0.292 | 0.709 | 0.343 | 0.359 | 0.134 |
| M3 e5-base (b) kw=self+parent ru | 0.02-0.06 | 0.764 | 0.286 | 0.709 | 0.343 | 0.358 | 0.134 |
| M3 e5-base (b) kw=self mean | 0.02-0.06 | 0.763 | 0.286 | 0.708 | 0.338 | 0.355 | 0.133 |
| M3 e5-base (b) kw=self ru | 0.02-0.06 | 0.756 | 0.279 | 0.704 | 0.333 | 0.353 | 0.131 |
| M3 e5-base (b) kw=none mean | 0.01-0.05 | 0.754 | 0.316 | 0.703 | 0.371 | 0.357 | 0.141 |
| M3 e5-base (b) kw=none ru | 0.01-0.05 | 0.750 | 0.310 | 0.701 | 0.369 | 0.357 | 0.141 |
| M3 e5-base (c) kw=self+parent mean | 0.02-0.07 | 0.777 | 0.301 | 0.709 | 0.333 | 0.391 | 0.178 |
| M3 e5-base (c) kw=self+parent ru | 0.02-0.07 | 0.772 | 0.295 | 0.709 | 0.333 | 0.391 | 0.178 |
| M3 e5-base (c) kw=self mean | 0.02-0.07 | 0.777 | 0.299 | 0.709 | 0.335 | 0.391 | 0.179 |
| M3 e5-base (c) kw=self ru | 0.02-0.07 | 0.772 | 0.293 | 0.709 | 0.335 | 0.391 | 0.179 |
| M3 e5-base (c) kw=none mean | 0.02-0.06 | 0.763 | 0.321 | 0.693 | 0.360 | 0.391 | 0.185 |
| M3 e5-base (c) kw=none ru | 0.02-0.06 | 0.758 | 0.316 | 0.693 | 0.360 | 0.391 | 0.185 |
| M3 e5-small (a) kw=self+parent mean | 0.01-0.08 | 0.760 | 0.282 | 0.733 | 0.363 | 0.339 | 0.115 |
| M3 e5-small (a) kw=self+parent ru | 0.01-0.08 | 0.759 | 0.275 | 0.735 | 0.363 | 0.340 | 0.115 |
| M3 e5-small (a) kw=self mean | 0.01-0.08 | 0.765 | 0.292 | 0.735 | 0.372 | 0.324 | 0.139 |
| M3 e5-small (a) kw=self ru | 0.01-0.08 | 0.764 | 0.285 | 0.735 | 0.372 | 0.324 | 0.139 |
| M3 e5-small (a) kw=none mean | 0.01-0.09 | 0.743 | 0.308 | 0.718 | 0.402 | 0.337 | 0.140 |
| M3 e5-small (a) kw=none ru | 0.01-0.09 | 0.741 | 0.303 | 0.718 | 0.402 | 0.337 | 0.140 |
| M3 e5-small (b) kw=self+parent mean | 0.02-0.11 | 0.749 | 0.269 | 0.721 | 0.336 | 0.324 | 0.101 |
| M3 e5-small (b) kw=self+parent ru | 0.02-0.11 | 0.749 | 0.263 | 0.721 | 0.338 | 0.325 | 0.101 |
| M3 e5-small (b) kw=self mean | 0.02-0.09 | 0.751 | 0.274 | 0.723 | 0.344 | 0.315 | 0.119 |
| M3 e5-small (b) kw=self ru | 0.02-0.09 | 0.752 | 0.266 | 0.723 | 0.344 | 0.315 | 0.119 |
| M3 e5-small (b) kw=none mean | 0.02-0.09 | 0.742 | 0.305 | 0.718 | 0.388 | 0.331 | 0.134 |
| M3 e5-small (b) kw=none ru | 0.02-0.09 | 0.741 | 0.299 | 0.718 | 0.388 | 0.331 | 0.134 |
| M3 e5-small (c) kw=self+parent mean | 0.02-0.12 | 0.742 | 0.265 | 0.695 | 0.297 | 0.361 | 0.131 |
| M3 e5-small (c) kw=self+parent ru | 0.02-0.12 | 0.741 | 0.261 | 0.695 | 0.297 | 0.361 | 0.131 |
| M3 e5-small (c) kw=self mean | 0.02-0.12 | 0.744 | 0.273 | 0.701 | 0.301 | 0.353 | 0.152 |
| M3 e5-small (c) kw=self ru | 0.02-0.12 | 0.743 | 0.269 | 0.701 | 0.301 | 0.353 | 0.152 |
| M3 e5-small (c) kw=none mean | 0.02-0.12 | 0.720 | 0.294 | 0.683 | 0.337 | 0.358 | 0.159 |
| M3 e5-small (c) kw=none ru | 0.02-0.12 | 0.717 | 0.291 | 0.683 | 0.337 | 0.358 | 0.159 |
| M2 kw=self+parent mean | 0.11-0.34 | 0.944 | 0.529 | 0.920 | 0.597 | 0.326 | 0.146 |
| M2 kw=self+parent ru | 0.11-0.34 | 0.941 | 0.527 | 0.920 | 0.597 | 0.326 | 0.146 |
| M2 kw=self mean | 0.13-0.40 | 0.871 | 0.429 | 0.874 | 0.501 | 0.263 | 0.096 |
| M2 kw=self ru | 0.13-0.40 | 0.871 | 0.425 | 0.874 | 0.501 | 0.263 | 0.096 |
<!-- /gen -->

**k/K against overall recall (spec §6 flag, review item 6).** The author decides this; the rule is unchanged.
- M1 with keyword features catches far fewer keyword-rejected on-topic documents than its overall recall: with both features k/K is about half of recall. Flagged.
- M1 without keyword evidence and LaBSE are a few documents below their recall.
- e5-small, e5-base and M2 are at or near their recall.

At the e5 thresholds, k/K is not bought by flagging everything. The same rows show the recall-sample off-topic flags and the Frame R false-positive share, and these are far below those of M1 without keyword evidence.

### C2.6a Keyword-evidence ablation (review item 7)

Each keyword set against self+parent within the same model, encoder and long-text variant, judged by k/K together with false positives among keyword-rejected documents:
<!-- gen:c2.ablation -->
Parallel variant `ru`; the other variant is in the tables above.

| configuration | threshold (folds) | precision @thr | recall @thr | k/K | recall sample: off-topic flagged | Frame R false-positive share [95 % CI] | Δ precision vs self+parent | Δ Frame R FP share vs self+parent |
|---|---|---|---|---|---|---|---|---|
| M1 kw=self+parent ru | 0.23-0.26 | 0.484 | 0.901 | 9/19 | 11/101 | 0.079 [0.026, 0.153] | ref | ref |
| M1 kw=self ru | 0.24-0.26 | 0.512 | 0.897 | 11/19 | 23/101 | 0.208 [0.115, 0.313] | +0.028 | +0.129 |
| M1 kw=none ru | 0.35-0.36 | 0.453 | 0.893 | 14/19 | 59/101 | 0.452 [0.342, 0.584] | -0.031 | +0.373 |
| M3 labse (a) kw=self+parent ru | 0.02-0.07 | 0.645 | 0.858 | 15/19 | 16/101 | 0.132 [0.056, 0.217] | ref | ref |
| M3 labse (a) kw=self ru | 0.02-0.08 | 0.652 | 0.867 | 15/19 | 16/101 | 0.132 [0.056, 0.217] | +0.006 | +0.000 |
| M3 labse (a) kw=none ru | 0.02-0.08 | 0.658 | 0.858 | 15/19 | 16/101 | 0.132 [0.056, 0.217] | +0.013 | +0.000 |
| M3 e5-base (a) kw=self+parent ru | 0.01-0.04 | 0.610 | 0.914 | 17/19 | 22/101 | 0.179 [0.092, 0.270] | ref | ref |
| M3 e5-base (a) kw=self ru | 0.01-0.04 | 0.612 | 0.914 | 17/19 | 21/101 | 0.171 [0.082, 0.261] | +0.002 | -0.008 |
| M3 e5-base (a) kw=none ru | 0.01-0.04 | 0.586 | 0.888 | 17/19 | 24/101 | 0.184 [0.095, 0.275] | -0.024 | +0.005 |
| M3 e5-small (b) kw=self+parent ru | 0.02-0.11 | 0.620 | 0.910 | 17/19 | 25/101 | 0.167 [0.098, 0.250] | ref | ref |
| M3 e5-small (b) kw=self ru | 0.02-0.09 | 0.612 | 0.893 | 17/19 | 25/101 | 0.161 [0.092, 0.241] | -0.008 | -0.006 |
| M3 e5-small (b) kw=none ru | 0.02-0.09 | 0.614 | 0.901 | 18/19 | 27/101 | 0.170 [0.101, 0.254] | -0.006 | +0.003 |
| M2 kw=self+parent ru | 0.11-0.34 | 0.534 | 0.880 | 16/19 | 32/101 | 0.201 [0.124, 0.292] | ref | ref |
| M2 kw=self ru | 0.13-0.40 | 0.561 | 0.863 | 17/19 | 30/101 | 0.192 [0.115, 0.281] | +0.028 | -0.009 |
<!-- /gen -->

Verdict:
- **M1.** Removing keyword evidence raises k/K only by flagging a much larger share of keyword-rejected off-topic documents, and precision drops. That k/K gain is the trivial kind of review item 4. With the features, M1 largely reproduces the keyword gate.
- **M3, all three encoders, and M2.** Keyword features move precision, k/K and false positives only marginally; the signal comes from the text.
- **Decision.** The fixed rule kept self+parent (§C2.7), and the author kept it (§C2.12). Keyword status is a sampling stratification variable: the features let the model learn the different base rates of the keyword-passed and keyword-rejected regions. Whether they do is checked on calibration in §C2.13.

### C2.6b Parallel posts: the two halves side by side

Out-of-fold probability of the Kazakh and the Russian half of each parallel post (unit scores), per candidate configuration:
<!-- gen:c2.parallel_halves -->
| configuration | parallel documents | mean p kz half | mean p ru half | mean kz - ru | documents kz > ru | max \|kz - ru\| | mean kz - ru, on-topic | mean kz - ru, off-topic |
|---|---|---|---|---|---|---|---|---|
| M1 kw=self+parent | 25 | 0.647 | 0.691 | -0.043 | 4 | 0.184 | -0.054 | -0.014 |
| M1 kw=self | 25 | 0.658 | 0.700 | -0.042 | 4 | 0.185 | -0.053 | -0.013 |
| M1 kw=none | 25 | 0.608 | 0.648 | -0.041 | 5 | 0.124 | -0.053 | -0.008 |
| M3 labse (a) kw=self+parent | 25 | 0.791 | 0.798 | -0.007 | 9 | 0.672 | -0.033 | +0.060 |
| M3 labse (a) kw=self | 25 | 0.792 | 0.799 | -0.007 | 9 | 0.670 | -0.033 | +0.061 |
| M3 labse (a) kw=none | 25 | 0.782 | 0.786 | -0.004 | 9 | 0.658 | -0.033 | +0.072 |
| M3 e5-base (a) kw=self+parent | 25 | 0.771 | 0.762 | +0.009 | 12 | 0.276 | +0.018 | -0.016 |
| M3 e5-base (a) kw=self | 25 | 0.771 | 0.762 | +0.009 | 12 | 0.277 | +0.018 | -0.015 |
| M3 e5-base (a) kw=none | 25 | 0.764 | 0.758 | +0.006 | 12 | 0.378 | +0.019 | -0.029 |
| M3 e5-small (b) kw=self+parent | 25 | 0.732 | 0.737 | -0.006 | 9 | 0.619 | -0.009 | +0.004 |
| M3 e5-small (b) kw=self | 25 | 0.728 | 0.737 | -0.009 | 9 | 0.602 | -0.014 | +0.002 |
| M3 e5-small (b) kw=none | 25 | 0.729 | 0.739 | -0.010 | 10 | 0.574 | -0.018 | +0.010 |
| M2 kw=self+parent | 25 | 0.702 | 0.679 | +0.023 | 12 | 0.224 | -0.009 | +0.104 |
| M2 kw=self | 25 | 0.655 | 0.669 | -0.014 | 13 | 0.482 | -0.049 | +0.077 |
<!-- /gen -->

- **M3 and M2: no systematic gap.** The mean difference is close to zero, and the Kazakh half scores higher in roughly a third to a half of posts. Single posts can differ strongly (max column).
- **LaBSE and M2:** the Kazakh half of off-topic posts scores higher on average. There are few off-topic parallel posts.
- **e5-small (selected encoder):** no gap in either group.
- **M1: a small but consistent gap.** The Russian half scores higher in most posts, as expected for TF-IDF trained mostly on Russian text.

The two document-scoring variants give almost identical metrics (§C2.5-C2.6), so the rule's preference for `ru` (one half, simpler) costs nothing measurable.

### C2.7 Selection (review item 9; rule fixed in code before the runs)

1. The primary criterion is out-of-fold precision at the threshold that gives on-topic recall >= <!-- gen:const.recall_target -->0.90<!-- /gen --> (unweighted).
2. Configurations whose paired bootstrap CI of the precision difference with the winner has a lower bound at or below zero are indistinguishable. The CI uses the same documents, whole groups, strata by source, and <!-- gen:const.bootstrap_b -->1,000<!-- /gen --> resamples. Among the winner and those, the cheapest and simplest is chosen: v5 scoring hours, then fewer keyword features, then the Russian-half variant before the mean.
3. k/K and the Frame R false-positive share are guard metrics. If a close runner-up is clearly better than the selected one (lower bound of the paired CI of the difference above zero), it is flagged for the author; the selection does not change.

Candidates:
- M1 and M2: every keyword set x parallel variant;
- M3: the long-text variant chosen by its rule x keyword sets x parallel variants.

The rule is applied by `scripts/relevance_select.py` and not overridden.
<!-- gen:c2.selection -->
| candidate | precision @thr | recall @thr | macro-F1 @thr | k/K | Frame R FP share | v5 hours | keyword features | precision vs winner (95 % CI of difference) |
|---|---|---|---|---|---|---|---|---|
| m3\|labse\|long=a\|kw=none\|par=mean | 0.658 | 0.858 | 0.775 | 15/19 | 0.132 | 6.29 | 0 | indistinguishable [0.000, 0.000] |
| m3\|labse\|long=a\|kw=none\|par=ru | 0.658 | 0.858 | 0.775 | 15/19 | 0.132 | 6.29 | 0 | winner |
| m3\|labse\|long=a\|kw=self\|par=mean | 0.652 | 0.867 | 0.772 | 15/19 | 0.132 | 6.29 | 1 | indistinguishable [-0.010, 0.022] |
| m3\|labse\|long=a\|kw=self\|par=ru | 0.652 | 0.867 | 0.772 | 15/19 | 0.132 | 6.29 | 1 | indistinguishable [-0.010, 0.022] |
| m3\|labse\|long=a\|kw=self+parent\|par=mean | 0.645 | 0.858 | 0.766 | 15/19 | 0.132 | 6.29 | 2 | indistinguishable [-0.005, 0.030] |
| m3\|labse\|long=a\|kw=self+parent\|par=ru | 0.645 | 0.858 | 0.766 | 15/19 | 0.132 | 6.29 | 2 | indistinguishable [-0.005, 0.030] |
| m3\|e5-small\|long=b\|kw=self+parent\|par=mean | 0.620 | 0.910 | 0.755 | 17/19 | 0.167 | 2.53 | 2 | indistinguishable [-0.005, 0.080] |
| **m3\|e5-small\|long=b\|kw=self+parent\|par=ru** | 0.620 | 0.910 | 0.755 | 17/19 | 0.167 | 2.53 | 2 | indistinguishable [-0.005, 0.080] |
| m3\|e5-small\|long=b\|kw=none\|par=mean | 0.614 | 0.901 | 0.749 | 18/19 | 0.170 | 2.53 | 0 |  |
| m3\|e5-small\|long=b\|kw=none\|par=ru | 0.614 | 0.901 | 0.749 | 18/19 | 0.170 | 2.53 | 0 |  |
| m3\|e5-base\|long=a\|kw=self\|par=mean | 0.612 | 0.914 | 0.749 | 17/19 | 0.171 | 6.34 | 1 |  |
| m3\|e5-base\|long=a\|kw=self\|par=ru | 0.612 | 0.914 | 0.749 | 17/19 | 0.171 | 6.34 | 1 |  |
| m3\|e5-small\|long=b\|kw=self\|par=mean | 0.612 | 0.893 | 0.745 | 17/19 | 0.161 | 2.53 | 1 |  |
| m3\|e5-small\|long=b\|kw=self\|par=ru | 0.612 | 0.893 | 0.745 | 17/19 | 0.161 | 2.53 | 1 |  |
| m3\|e5-base\|long=a\|kw=self+parent\|par=mean | 0.610 | 0.914 | 0.747 | 17/19 | 0.179 | 6.34 | 2 |  |
| m3\|e5-base\|long=a\|kw=self+parent\|par=ru | 0.610 | 0.914 | 0.747 | 17/19 | 0.179 | 6.34 | 2 |  |
| m3\|e5-base\|long=a\|kw=none\|par=mean | 0.588 | 0.893 | 0.723 | 17/19 | 0.184 | 6.34 | 0 |  |
| m3\|e5-base\|long=a\|kw=none\|par=ru | 0.586 | 0.888 | 0.722 | 17/19 | 0.184 | 6.34 | 0 |  |
| m2\|kw=self\|par=ru | 0.561 | 0.863 | 0.695 | 17/19 | 0.192 | 0.23 | 1 |  |
| m2\|kw=self\|par=mean | 0.560 | 0.863 | 0.693 | 17/19 | 0.192 | 0.23 | 1 |  |
| m2\|kw=self+parent\|par=mean | 0.534 | 0.880 | 0.666 | 16/19 | 0.201 | 0.23 | 2 |  |
| m2\|kw=self+parent\|par=ru | 0.534 | 0.880 | 0.666 | 16/19 | 0.201 | 0.23 | 2 |  |
| m1\|kw=self\|par=mean | 0.512 | 0.897 | 0.640 | 11/19 | 0.208 | 0.08 | 1 |  |
| m1\|kw=self\|par=ru | 0.512 | 0.897 | 0.640 | 11/19 | 0.208 | 0.08 | 1 |  |
| m1\|kw=self+parent\|par=mean | 0.484 | 0.901 | 0.599 | 9/19 | 0.079 | 0.09 | 2 |  |
| m1\|kw=self+parent\|par=ru | 0.484 | 0.901 | 0.599 | 9/19 | 0.079 | 0.09 | 2 |  |
| m1\|kw=none\|par=mean | 0.453 | 0.893 | 0.549 | 14/19 | 0.452 | 0.08 | 0 |  |
| m1\|kw=none\|par=ru | 0.453 | 0.893 | 0.549 | 14/19 | 0.452 | 0.08 | 0 |  |

Winner by precision: `m3|labse|long=a|kw=none|par=ru`. **Selected: `m3|e5-small|long=b|kw=self+parent|par=ru`.** Guard flags: none. Candidates: 28; bootstrap B = 1,000.
<!-- /gen -->

**The selected configuration's figures are optimistic:** it was chosen among many on the same documents. The independent check is annotation wave 2.

Applied as fixed, not overridden. LaBSE (a) without keyword evidence has the highest precision. e5-small (b) with both keyword features is indistinguishable from it and cheaper in v5 hours, so it is selected. No guard flag: no runner-up in the pool is clearly better on k/K or on the Frame R false-positive share.

**Weakness of the selection rule (2026-10-02).** Comparing precision at each configuration's own threshold favours configurations that fall short of the recall target out-of-fold, as the winner here does (§C2.12). For the final classifier after annotation wave 2, configurations are to be compared on precision at equal out-of-fold recall. The selection is not re-run.

For the author (none of this changes the selection):
1. **The winner misses the recall target out-of-fold.** Its threshold reaches the target inside the training folds, but its out-of-fold recall is below it (§C2.5, §C2.12). Part of its precision lead is therefore bought with recall. Its weighted Frame R recall and its k/K are lower too. The selected configuration meets the target.
2. **Cost decides between the two.** The lower bound of the paired CI of the precision difference is only just below zero (table above).
3. **The selected configuration uses both keyword features.** Its no-keyword counterpart has practically the same precision, k/K and false positives (§C2.6a, §C2.12). It falls outside the pool only because its paired CI against the winner stays above zero.

### C2.8 Selected configuration: by layer, language, source

<!-- gen:c2.breakdowns -->
`m3|e5-small|long=b|kw=self+parent|par=ru`, threshold (folds) 0.02-0.11:

| by | value | documents | on-topic | precision @thr | recall @thr | macro-F1 @thr | AP |
|---|---|---|---|---|---|---|---|
| layer | blogger | 190 | 96 | 0.693 | 0.917 | 0.745 | 0.895 |
| layer | government | 115 | 52 | 0.694 | 0.962 | 0.790 | 0.925 |
| layer | mass | 315 | 85 | 0.517 | 0.871 | 0.725 | 0.713 |
| v5 language | kz | 139 | 51 | 0.558 | 0.843 | 0.696 | 0.780 |
| v5 language | mixed | 33 | 3 | 0.333 | 1.000 | 0.694 | 0.792 |
| v5 language | parallel | 25 | 18 | 0.850 | 0.944 | 0.781 | 0.891 |
| v5 language | ru | 423 | 161 | 0.631 | 0.925 | 0.765 | 0.848 |
| source | gold | 500 | 214 | 0.650 | 0.911 | 0.752 | 0.852 |
| source | recall | 120 | 19 | 0.405 | 0.895 | 0.703 | 0.707 |
<!-- /gen -->

Per layer, language and source for the best candidate of each model family (out-of-fold, each at its own thresholds):
<!-- gen:c2.breakdowns_families -->
Best candidate of each family by out-of-fold precision - M1: `m1|kw=self|par=ru`, threshold (folds) 0.24-0.26; M3 labse: `m3|labse|long=a|kw=none|par=ru`, threshold (folds) 0.02-0.08; M3 e5-base: `m3|e5-base|long=a|kw=self|par=ru`, threshold (folds) 0.01-0.04; M3 e5-small: `m3|e5-small|long=b|kw=self+parent|par=ru`, threshold (folds) 0.02-0.11; M2: `m2|kw=self|par=ru`, threshold (folds) 0.13-0.40.

| by | value | documents | on-topic | M1: precision / recall | M3 labse: precision / recall | M3 e5-base: precision / recall | M3 e5-small: precision / recall | M2: precision / recall |
|---|---|---|---|---|---|---|---|---|
| layer | blogger | 190 | 96 | 0.562 / 0.948 | 0.711 / 0.844 | 0.672 / 0.917 | 0.693 / 0.917 | 0.597 / 0.958 |
| layer | government | 115 | 52 | 0.612 / 1.000 | 0.739 / 0.981 | 0.735 / 0.962 | 0.694 / 0.962 | 0.591 / 1.000 |
| layer | mass | 315 | 85 | 0.410 / 0.776 | 0.562 / 0.800 | 0.503 / 0.882 | 0.517 / 0.871 | 0.491 / 0.671 |
| v5 language | kz | 139 | 51 | 0.483 / 0.863 | 0.672 / 0.804 | 0.587 / 0.863 | 0.558 / 0.843 | 0.526 / 0.784 |
| v5 language | mixed | 33 | 3 | 0.133 / 0.667 | 0.250 / 1.000 | 0.375 / 1.000 | 0.333 / 1.000 | 0.250 / 0.333 |
| v5 language | parallel | 25 | 18 | 0.783 / 1.000 | 0.857 / 1.000 | 0.857 / 1.000 | 0.850 / 0.944 | 0.818 / 1.000 |
| v5 language | ru | 423 | 161 | 0.520 / 0.901 | 0.657 / 0.857 | 0.607 / 0.919 | 0.631 / 0.925 | 0.555 / 0.882 |
| source | gold | 500 | 214 | 0.529 / 0.925 | 0.678 / 0.865 | 0.632 / 0.916 | 0.650 / 0.911 | 0.592 / 0.860 |
| source | recall | 120 | 19 | 0.324 / 0.579 | 0.484 / 0.789 | 0.447 / 0.895 | 0.405 / 0.895 | 0.362 / 0.895 |
<!-- /gen -->

kz, parallel and mixed results are descriptive (small n). The labelled data contain no on-topic Kazakh-only government document, so no model has seen economic government text in Kazakh.

### C2.9 Calibration (review item 5)

<!-- gen:c2.calibration -->
`m3|e5-small|long=b|kw=self+parent|par=ru`: Brier 0.142 -> 0.126 after Platt; ECE 0.119 -> 0.025.

| scores | bin | documents | mean predicted | observed on-topic |
|---|---|---|---|---|
| raw | 0.0-0.1 | 314 | 0.012 | 0.092 |
| raw | 0.1-0.2 | 36 | 0.148 | 0.306 |
| raw | 0.2-0.3 | 13 | 0.238 | 0.462 |
| raw | 0.3-0.4 | 13 | 0.350 | 0.231 |
| raw | 0.4-0.5 | 9 | 0.468 | 0.444 |
| raw | 0.5-0.6 | 8 | 0.554 | 0.500 |
| raw | 0.6-0.7 | 12 | 0.654 | 0.333 |
| raw | 0.7-0.8 | 15 | 0.749 | 0.600 |
| raw | 0.8-0.9 | 18 | 0.852 | 0.667 |
| raw | 0.9-1.0 | 182 | 0.985 | 0.830 |
| platt | 0.0-0.1 | 187 | 0.036 | 0.048 |
| platt | 0.1-0.2 | 84 | 0.148 | 0.143 |
| platt | 0.2-0.3 | 63 | 0.254 | 0.206 |
| platt | 0.3-0.4 | 38 | 0.343 | 0.316 |
| platt | 0.4-0.5 | 30 | 0.447 | 0.467 |
| platt | 0.5-0.6 | 33 | 0.547 | 0.606 |
| platt | 0.6-0.7 | 37 | 0.649 | 0.622 |
| platt | 0.7-0.8 | 33 | 0.750 | 0.848 |
| platt | 0.8-0.9 | 51 | 0.848 | 0.843 |
| platt | 0.9-1.0 | 64 | 0.953 | 0.922 |

`m3|e5-small|long=b|kw=self+parent|par=mean`: Brier 0.142 -> 0.126 after Platt; ECE 0.119 -> 0.032.

| scores | bin | documents | mean predicted | observed on-topic |
|---|---|---|---|---|
| raw | 0.0-0.1 | 314 | 0.012 | 0.092 |
| raw | 0.1-0.2 | 35 | 0.147 | 0.286 |
| raw | 0.2-0.3 | 13 | 0.238 | 0.462 |
| raw | 0.3-0.4 | 13 | 0.350 | 0.231 |
| raw | 0.4-0.5 | 11 | 0.467 | 0.545 |
| raw | 0.5-0.6 | 8 | 0.554 | 0.500 |
| raw | 0.6-0.7 | 12 | 0.654 | 0.333 |
| raw | 0.7-0.8 | 15 | 0.748 | 0.600 |
| raw | 0.8-0.9 | 18 | 0.858 | 0.667 |
| raw | 0.9-1.0 | 181 | 0.985 | 0.829 |
| platt | 0.0-0.1 | 190 | 0.037 | 0.053 |
| platt | 0.1-0.2 | 80 | 0.148 | 0.138 |
| platt | 0.2-0.3 | 64 | 0.253 | 0.203 |
| platt | 0.3-0.4 | 36 | 0.343 | 0.306 |
| platt | 0.4-0.5 | 33 | 0.446 | 0.485 |
| platt | 0.5-0.6 | 31 | 0.546 | 0.613 |
| platt | 0.6-0.7 | 37 | 0.649 | 0.595 |
| platt | 0.7-0.8 | 35 | 0.752 | 0.857 |
| platt | 0.8-0.9 | 50 | 0.847 | 0.840 |
| platt | 0.9-1.0 | 64 | 0.952 | 0.922 |
<!-- /gen -->

Reliability curve per model family (Brier and ECE for every candidate are in §C2.5):
<!-- gen:c2.reliability -->
Observed on-topic share (documents) per bin of predicted score; best candidate of each model family by out-of-fold precision.

| family | configuration | scores | 0.0-0.1 | 0.1-0.2 | 0.2-0.3 | 0.3-0.4 | 0.4-0.5 | 0.5-0.6 | 0.6-0.7 | 0.7-0.8 | 0.8-0.9 | 0.9-1.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M1 | `m1\|kw=self\|par=ru` | raw | - | 0.103 (97) | 0.151 (179) | 0.267 (45) | 0.333 (51) | 0.516 (64) | 0.590 (61) | 0.679 (56) | 0.857 (49) | 1.000 (18) |
| M1 | `m1\|kw=self\|par=ru` | platt | 0.087 (46) | 0.144 (229) | 0.256 (43) | 0.318 (44) | 0.456 (57) | 0.636 (44) | 0.608 (51) | 0.690 (42) | 0.860 (43) | 0.952 (21) |
| M3 labse | `m3\|labse\|long=a\|kw=none\|par=ru` | raw | 0.105 (333) | 0.316 (19) | 0.182 (11) | 0.333 (9) | 0.636 (11) | 0.400 (5) | 0.562 (16) | 0.615 (13) | 0.625 (16) | 0.807 (187) |
| M3 labse | `m3\|labse\|long=a\|kw=none\|par=ru` | platt | 0.033 (214) | 0.212 (66) | 0.264 (53) | 0.273 (33) | 0.548 (31) | 0.559 (34) | 0.625 (40) | 0.692 (39) | 0.857 (42) | 0.956 (68) |
| M3 e5-base | `m3\|e5-base\|long=a\|kw=self\|par=ru` | raw | 0.141 (326) | 0.435 (23) | 0.333 (15) | 0.375 (8) | 0.333 (9) | 0.111 (9) | 0.143 (14) | 0.467 (15) | 0.250 (12) | 0.810 (189) |
| M3 e5-base | `m3\|e5-base\|long=a\|kw=self\|par=ru` | platt | 0.035 (172) | 0.148 (88) | 0.418 (67) | 0.375 (40) | 0.235 (34) | 0.300 (30) | 0.686 (35) | 0.792 (48) | 0.875 (48) | 0.862 (58) |
| M3 e5-small | `m3\|e5-small\|long=b\|kw=self+parent\|par=ru` | raw | 0.092 (314) | 0.306 (36) | 0.462 (13) | 0.231 (13) | 0.444 (9) | 0.500 (8) | 0.333 (12) | 0.600 (15) | 0.667 (18) | 0.830 (182) |
| M3 e5-small | `m3\|e5-small\|long=b\|kw=self+parent\|par=ru` | platt | 0.048 (187) | 0.143 (84) | 0.206 (63) | 0.316 (38) | 0.467 (30) | 0.606 (33) | 0.622 (37) | 0.848 (33) | 0.843 (51) | 0.922 (64) |
| M2 | `m2\|kw=self\|par=ru` | raw | 0.064 (110) | 0.105 (86) | 0.214 (56) | 0.339 (59) | 0.444 (45) | 0.469 (49) | 0.500 (46) | 0.466 (58) | 0.759 (54) | 0.895 (57) |
| M2 | `m2\|kw=self\|par=ru` | platt | 0.067 (164) | 0.182 (88) | 0.339 (62) | 0.432 (44) | 0.457 (46) | 0.571 (42) | 0.435 (46) | 0.651 (43) | 0.787 (47) | 0.947 (38) |
<!-- /gen -->

### C2.10 Low out-of-fold scores of on-topic documents, e5-small (review item 5)

The cutoff is the configuration's highest fold threshold. Documents below it are on-topic documents that at least one fold's threshold had to admit.
<!-- gen:c2.low_scores -->
| configuration | cutoff = max fold threshold | on-topic below cutoff | on-topic score quantiles | below: by layer | below: by source | below: by language |
|---|---|---|---|---|---|---|
| m3\|e5-small\|long=b\|kw=self+parent\|par=mean | 0.107 | 30 of 233 | 0: 0.0, 0.05: 0.0046, 0.1: 0.0442, 0.25: 0.6102, 0.5: 0.985 | mass 15, blogger 13, government 2 | gold 28, recall 2 | ru 17, kz 11, parallel 1, mixed 1 |
| m3\|e5-small\|long=b\|kw=self+parent\|par=ru | 0.107 | 30 of 233 | 0: 0.0, 0.05: 0.0046, 0.1: 0.0449, 0.25: 0.6879, 0.5: 0.9832 | mass 15, blogger 13, government 2 | gold 28, recall 2 | ru 17, kz 11, parallel 1, mixed 1 |
| m3\|e5-small\|long=b\|kw=self\|par=mean | 0.0918 | 28 of 233 | 0: 0.0, 0.05: 0.0042, 0.1: 0.0356, 0.25: 0.6287, 0.5: 0.9864 | mass 14, blogger 12, government 2 | gold 26, recall 2 | ru 16, kz 11, parallel 1 |
| m3\|e5-small\|long=b\|kw=self\|par=ru | 0.0918 | 28 of 233 | 0: 0.0, 0.05: 0.0042, 0.1: 0.0356, 0.25: 0.654, 0.5: 0.9863 | mass 14, blogger 12, government 2 | gold 26, recall 2 | ru 16, kz 11, parallel 1 |
| m3\|e5-small\|long=b\|kw=none\|par=mean | 0.0877 | 30 of 233 | 0: 0.0, 0.05: 0.0046, 0.1: 0.0354, 0.25: 0.6046, 0.5: 0.9853 | mass 15, blogger 13, government 2 | gold 28, recall 2 | ru 19, kz 10, parallel 1 |
| m3\|e5-small\|long=b\|kw=none\|par=ru | 0.0877 | 30 of 233 | 0: 0.0, 0.05: 0.0046, 0.1: 0.0354, 0.25: 0.6073, 0.5: 0.9853 | mass 15, blogger 13, government 2 | gold 28, recall 2 | ru 19, kz 10, parallel 1 |

Detail for `m3|e5-small|long=b|kw=self+parent|par=mean`. Score histogram (on / off):

| bin | 0-0.01 | 0.01-0.02 | 0.02-0.05 | 0.05-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 |
|---|---|---|---|---|---|---|---|
| on-topic | 16 | 3 | 5 | 5 | 10 | 15 | 179 |
| off-topic | 211 | 21 | 34 | 19 | 25 | 22 | 55 |

| fold | threshold | on-topic | below cutoff | below own threshold |
|---|---|---|---|---|
| 0 | 0.0268 | 47 | 5 | 4 |
| 1 | 0.0491 | 47 | 6 | 5 |
| 2 | 0.107 | 46 | 7 | 7 |
| 3 | 0.0237 | 46 | 7 | 2 |
| 4 | 0.0219 | 47 | 5 | 3 |

| doc | layer | source | language | words | fold | score | score after Platt | fold threshold |
|---|---|---|---|---|---|---|---|---|
| `tgcomment_@tengri_live:61931` | mass | gold | kz | 10 | 1 | 0.000 | 0.014 | 0.049 |
| `tgpost_@halykfinance:4611` | blogger | gold | ru | 21 | 2 | 0.000 | 0.017 | 0.107 |
| `tgcomment_@zakonkz:3683636` | mass | gold | kz | 12 | 2 | 0.000 | 0.030 | 0.107 |
| `tgpost_@kursivm:44254` | blogger | gold | ru | 75 | 1 | 0.000 | 0.043 | 0.049 |
| `tgpost_@ulysmedia:25525` | blogger | recall | kz | 25 | 4 | 0.001 | 0.079 | 0.022 |
| `tgpost_@vlastkz:22285` | blogger | gold | ru | 66 | 0 | 0.001 | 0.060 | 0.027 |
| `tgcomment_@tengenomika:26653` | mass | gold | ru | 113 | 1 | 0.002 | 0.074 | 0.049 |
| `tgcomment_@qumash_kz:2788020` | mass | gold | ru | 17 | 2 | 0.002 | 0.069 | 0.107 |
| `tgcomment_@atamekenbusiness:582813` | mass | gold | ru | 11 | 3 | 0.002 | 0.123 | 0.024 |
| `tgpost_@atamekenbusiness_qaz:26201` | blogger | gold | kz | 97 | 2 | 0.003 | 0.079 | 0.107 |
| `tgcomment_@qumash_kz:2784954` | mass | gold | ru | 23 | 4 | 0.003 | 0.123 | 0.022 |
| `tgpost_@ForbesKaz:23107` | blogger | gold | ru | 185 | 1 | 0.004 | 0.098 | 0.049 |
| `tgcomment_@tengenomika:26591` | mass | gold | ru | 52 | 3 | 0.005 | 0.148 | 0.024 |
| `tgcomment_@atamekenbusiness_qaz:298876` | mass | gold | kz | 22 | 0 | 0.005 | 0.117 | 0.027 |
| `tgcomment_@atamekenbusiness_qaz:299934` | mass | gold | kz | 17 | 1 | 0.007 | 0.114 | 0.049 |
| `tgcomment_@tengri_live:61980` | mass | gold | kz | 19 | 4 | 0.009 | 0.163 | 0.022 |
| `tgpost_@halykfinance:4960` | blogger | recall | kz | 10 | 0 | 0.011 | 0.145 | 0.027 |
| `tgpost_@atamekenbusiness:32453` | blogger | gold | ru | 81 | 2 | 0.012 | 0.127 | 0.107 |
| `tgpost_@aqorda_resmi:32812` | government | gold | ru | 111 | 0 | 0.018 | 0.169 | 0.027 |
| `tgcomment_@LSnews:75587` | mass | gold | ru | 15 | 4 | 0.022 | 0.204 | 0.022 |
| `tgcomment_@atamekenbusiness_qaz:300013` | mass | gold | kz | 21 | 0 | 0.029 | 0.193 | 0.027 |
| `tgpost_@vlastkz:22277` | blogger | gold | ru | 19 | 4 | 0.029 | 0.217 | 0.022 |
| `tgcomment_@atamekenbusiness:583838` | mass | gold | ru | 57 | 3 | 0.032 | 0.228 | 0.024 |
| `tgcomment_@commentariuskz:96467` | mass | gold | ru | 26 | 2 | 0.040 | 0.187 | 0.107 |
| `tgpost_@KZgovernment:23728` | government | gold | parallel | 139 | 2 | 0.060 | 0.212 | 0.107 |
| `tgpost_@atamekenbusiness_qaz:26216` | blogger | gold | kz | 98 | 3 | 0.070 | 0.272 | 0.024 |
| `tgpost_@vlastkz:22483` | blogger | gold | ru | 69 | 3 | 0.088 | 0.285 | 0.024 |
| `tgpost_@atamekenbusiness_qaz:26321` | blogger | gold | kz | 63 | 1 | 0.093 | 0.262 | 0.049 |
| `tgpost_@ForbesKaz:23183` | blogger | gold | ru | 114 | 3 | 0.094 | 0.289 | 0.024 |
| `tgcomment_@qumash_kz:2784808` | mass | gold | mixed | 37 | 3 | 0.104 | 0.296 | 0.024 |
<!-- /gen -->

Explanation (from the blocks above and §C2.9). The low thresholds have three causes:
- **Calibration (the main cause).** The raw M3 scores are overconfident at both ends. Most documents get a raw score near zero or near one. The lowest raw bin still holds on-topic documents at several times the predicted rate, and the top bin holds off-topic ones. A cut that keeps on-topic recall at the target therefore lies very low on the raw scale. Platt scaling removes most of the miscalibration (Brier and ECE before and after, §C2.9); the documents listed above have Platt scores well above their raw scores. This is not specific to e5-small: e5-base and LaBSE thresholds are as low (§C2.5). M1 and M2, whose scores are less extreme, have higher thresholds.
- **Hard positives.** To reach the recall target, the threshold must admit roughly the lowest tenth of on-topic scores (quantiles), and that tail sits inside the bulk of off-topic documents (histogram). The on-topic documents below the cutoff are mostly gold mass comments and blogger posts, many of them short (word counts in the list). Kazakh documents are over-represented among them relative to their share of on-topic documents (by-language column against §C1.2).
- **Folds.** No single fold drives the minimum: three folds have thresholds close to it. One fold's threshold is several times the others'. Each threshold is chosen on the inner out-of-fold scores of that fold's training data, not on its own documents. So this only says that the lowest tenth of on-topic scores lay higher in that training data.

The low threshold does not make k/K trivial. At it, the selected configuration flags a minority of the keyword-rejected off-topic documents in the recall sample, and its Frame R false-positive share is moderate (§C2.6). M1 without keyword evidence, by contrast, flags more than half of them.

### C2.11 What the selected configuration lets through (review item 8)

Out-of-fold, at its fold thresholds; <!-- gen:const.list_n -->20<!-- /gen --> random documents each, first <!-- gen:const.snippet -->150<!-- /gen --> characters (for parallel posts, of the first half).
<!-- gen:c2.lists -->
Off-topic labelled documents flagged: 130; random 20:

| doc | layer | source | language | score | fold threshold | first characters |
|---|---|---|---|---|---|---|
| `tgpost_@KZgovernment:23708` | government | recall | ru | 0.033 | 0.022 | В ноябре Казахстан может получить разрешение на авиарейсы в США  📌 В сентябре текущего года ожидается визит экспертов FAA IASA в рамках процедуры по п |
| `tgpost_@atamekenbusiness_qaz:26099` | blogger | gold | kz | 0.873 | 0.027 | Еуропалық Одақ алғаш рет Қырғызстанға Ресейге көмектескені үшін санкция салды.   Жаңа, жиырмасыншы санкциялар пакеті аясында Брюссель арнайы механизм  |
| `tgpost_@atamekenbusiness_qaz:26360` | blogger | gold | kz | 0.220 | 0.024 | Президент: Алтын Орда жылнамасы – адамзатқа ортақ тарих  Негізгі тезистер:  ⏺Алтын Орда – Еуразияның ұлан-ғайыр аумағын еркін жайлап, Ұлы дала төсінде |
| `tgpost_@bessimptomno:32036` | blogger | recall | ru | 0.211 | 0.044 | IATA ввела новые правила провоза пауэрбанков на авиарейсах  Ранее некоторые зарубежные авиакомпании, в том числе AJet, Emirates, Pegasus Airlines, уже |
| `tgpost_@commentariuskz:16148` | blogger | gold | ru | 0.718 | 0.027 | 🇹🇷 Четыре дня назад Турция анонсировала пакет налоговых стимулов, который может стать одним из самых агрессивных на рынке релокации капитала: обсуждае |
| `tgpost_@halykfinance:4467` | blogger | gold | ru | 0.028 | 0.022 | 📌Утренний обзор 18.02.2026📌  🎯Во вторник американские фондовые индексы закрылись небольшим ростом, каждый прибавив примерно 0,1%. Dow Jones Industrial |
| `tgpost_@orda_kz:114991` | blogger | recall | ru | 0.363 | 0.027 | Снег и туман — прогноз погоды на 5 декабря   По прогнозу «Казгидромета», в пятницу туман накроет большую часть территории Казахстана. В восточных, сев |
| `tgpost_@tv24kz_rus:25628` | government | gold | ru | 0.108 | 0.022 | 🚇 Маршрут LRT в Астане официально появился в 2ГИС!  В преддверии долгожданного запуска, картографический сервис добавил ветку легкорельсового транспор |
| `tgpost_@ulysmediatg:23258` | blogger | recall | ru | 0.955 | 0.022 | Кому простят штрафы и сократят сроки?  В МВД Казахстана рассказали, кого может коснуться готовящаяся уголовная и административная амнистия.  📌 Детали  |

v5 sample documents outside the keyword gate flagged by the majority of fold models: 204 of 900; random 20:

| doc | layer | doc type | language | share of folds flagging | first characters |
|---|---|---|---|---|---|
| `tgcomment_@qumash_kz:2739837` | mass | telegram_comment | ru | 0.6 | и мы про тоже |
| `tgpost_@KZgovernment:22702` | government | telegram_post | ru | 0.6 | Олжас Бектенов пригласил международные компании открывать в Казахстане свои исследовательские хабы  Премьер-министр Олжас Бектенов в своем выступлении |
| `tgpost_@KZgovernment:22726` | government | telegram_post | parallel | 0.6 | 📍Сейсенбі, 31 наурыз күні, 10:00-де Үкімет үйінде Үкімет отырысы өтеді.  Күн тәртібі — инновацияларды дамыту мәселесі.  Отырыс қорытындысы бойынша өте |
| `tgpost_@KZgovernment:24732` | government | telegram_post | ru | 1.0 | 10 тыс. км автодорог и 124 железнодорожных вокзала модернизируют в Казахстане  📌 В рамках реализации поручений Президента по развитию транзитно-трансп |
| `tgpost_@atamekenbusiness_qaz:24099` | blogger | telegram_post | kz | 1.0 | Токио Қазақстан Президентінің сапарына дайындалып жатыр  Бізге жазылыңыз -> t.me/atamekenbusiness_qaz |
| `tgpost_@bessimptomno:30351` | blogger | telegram_post | ru | 0.8 | Жанр Milf стал самым популярным запросом на Pornhub среди казахстанцев  Эта категория была востребована в Канаде и странах Европы.  🗣Что произошло  Се |
| `tgpost_@bessimptomno:34392` | blogger | telegram_post | ru | 1.0 | В КТЖ не ждут потери транзита из-за новой железной дороги Китая и Кыргызстана  Глава нацкомпании заверил, что объёма перевозок хватит для всех.  🗣Что  |
| `tgpost_@halykfinance:5392` | blogger | telegram_post | ru | 0.6 | Рынки за неделю — прямые эфиры с аналитиками Halyk Finance Каждый понедельник, 12:00 (время Алматы). Первый выпуск — 17 августа.  Уважаемые клиенты!   |
| `tgpost_@kursivm:40013` | blogger | telegram_post | ru | 0.8 | 📺Warner Bros. отказались от слияния с Paramount, выбрав Netflix  Как сообщает CNN, в совете директоров заявили, что предложение Paramount выглядело сл |
| `tgpost_@kursivm:43381` | blogger | telegram_post | ru | 0.6 | 🚗 В Алматы хотят запустить систему Trade-In и выкупа старых авто  На межведомственном совете по экологии обсудили меры по обновлению автопарка и сниже |
| `tgpost_@qazaqstantv:51518` | government | telegram_post | kz | 0.6 | ❗️Кентаудағы жарылыс: Зардап шеккен тағы бір адам ауруханада көз жұмды  1 қаңтарда КТүркістан облысы Кентау қаласында кафеде болған жарылыстан зардап  |
| `tgpost_@qazaqstantv:54134` | government | telegram_post | kz | 1.0 | ⛽️Қазақстан әлемдегі жанармай бағасының қолжетімділігі бойынша 9-орында  Global Petrol Prices дереккөзінің мәліметінше, 2026 жылғы 16 наурыздағы жағда |
| `tgpost_@samrukkazynaofficial:8255` | government | telegram_post | parallel | 0.8 | 📍«Самұрық-Қазына» басшысы Нұрлан Жақыпов 13 желтоқсанда Л.Н. Гумилев атындағы Еуразия ұлттық университетінде өткен Мәскеу мемлекеттік халықаралық қаты |
| `tgpost_@tv24kz_kaz:52227` | government | telegram_post | kz | 1.0 | ❗️Оралда «Шаған» өзенінде жүк тиелген «Газель» мұздың  астына  түсіп кетті  Оқиға элиталы Самал-3 шағынауданынан Октябрьский кентіне өтетін аспалы көп |
| `tgpost_@tv24kz_rus:22138` | government | telegram_post | ru | 1.0 | ⚡️Бизнес в Казахстане: вызовы и возможности  📌 Нурлан Сакуов, экономист  Подробнее 🔁 |
| `tgpost_@ulysmedia:25117` | blogger | telegram_post | kz | 0.8 | Басты тақырыптар  1. Алдағы үш күнде жаңбыр жауып, аптап ыстық қайтады  2. «ҚазТАГ» соты: Қаржылық құпия және қабылданбаған өтінішхат |
| `tgpost_@ulysmediatg:21809` | blogger | telegram_post | ru | 1.0 | После родов в Астане женщина осталась без ребёнка и матки  30-летняя жительница столицы Енлик Исатай обвиняет врачей городской многопрофильной больниц |
| `tgpost_@vlastkz:23214` | blogger | telegram_post | ru | 1.0 | АО «Самрук-Қазына» сообщило, что 4 августа государственный пакет акций Eurasian Resources Group в размере 40% перешел в собственность фонда. 40% акций |
<!-- /gen -->

Read from the random lists (not a measured rate):
- The off-topic labelled documents it flags are mostly mass comments near economic topics: payments, laws, demography. There is also finance news about foreign markets.
- The flagged v5 documents outside the keyword gate mix two kinds of text:
  - economic news the dictionary missed: transport, fuel prices, company deals;
  - plainly off-topic news: accidents, a medical case, an adult-content item.

### C2.12 Proposal (waiting for the author's go; v5 not scored)

The selected configuration next to the winner by precision and the selected configuration without keyword evidence, each at its own thresholds:
<!-- gen:c2.proposal -->
| metric | selected | winner by precision | selected, no keyword evidence |
|---|---|---|---|
| configuration | `m3\|e5-small\|long=b\|kw=self+parent\|par=ru` | `m3\|labse\|long=a\|kw=none\|par=ru` | `m3\|e5-small\|long=b\|kw=none\|par=ru` |
| threshold (folds) | 0.0219-0.1070 | 0.0151-0.0783 | 0.0192-0.0877 |
| threshold (all 620, inner CV) | 0.0505 | 0.0666 | 0.0378 |
| precision @thr [95 % CI] | 0.620 [0.569, 0.671] | 0.658 [0.603, 0.709] | 0.614 [0.562, 0.666] |
| recall @thr [95 % CI] | 0.910 [0.874, 0.946] | 0.858 [0.810, 0.900] | 0.901 [0.862, 0.938] |
| macro-F1 @thr [95 % CI] | 0.755 [0.721, 0.787] | 0.775 [0.744, 0.809] | 0.749 [0.715, 0.783] |
| Frame G precision [95 % CI] | 0.598 [0.470, 0.726] | 0.638 [0.498, 0.765] | 0.606 [0.475, 0.741] |
| Frame G recall [95 % CI] | 0.923 [0.853, 0.971] | 0.899 [0.829, 0.948] | 0.906 [0.829, 0.959] |
| Frame R precision [95 % CI] | 0.430 [0.220, 0.627] | 0.415 [0.211, 0.657] | 0.432 [0.231, 0.623] |
| k/K; conf 3 | 17/19; 11/11 | 15/19; 10/11 | 18/19; 11/11 |
| recall sample: off-topic flagged | 25/101 | 16/101 | 27/101 |
| Frame R recall [95 % CI] | 0.949 [0.826, 1.000] | 0.704 [0.419, 0.992] | 0.974 [0.892, 1.000] |
| Frame R false-positive share [95 % CI] | 0.167 [0.098, 0.250] | 0.132 [0.056, 0.217] | 0.170 [0.101, 0.254] |
| v5 sample above threshold | 0.238 | 0.222 | 0.264 |
| Brier raw -> Platt | 0.142 -> 0.126 | 0.149 -> 0.126 | 0.146 -> 0.129 |
| v5 scoring hours | 2.53 | 6.29 | 2.53 |
| keyword features | 2 | 0 | 0 |
| precision vs winner (95 % CI of difference) | indistinguishable [-0.005, 0.080] | winner | outside the pool |
<!-- /gen -->

Proposed, as the fixed rules select it:

| item | proposal |
|---|---|
| model | M3: frozen encoder + logistic regression |
| encoder | `intfloat/multilingual-e5-small` at the pinned revision, prefix `query: ` |
| long texts | (b): truncate at the long-token limit (§C2.4) |
| parallel posts | `ru`: score the Russian half |
| features | sentence embedding + `log1p(n_keywords_self)` + `parent_keyword_pass` (keyword set self+parent) |
| threshold | the "inner CV" threshold row above: re-selected on all labelled documents by the same rule, next to the per-fold spread |

Reasoning:
- Selected by the rule fixed before the runs (§C2.7). Out-of-fold it meets the recall target, which the winner does not.
- k/K is close to its recall, at a moderate false-positive share among keyword-rejected documents (§C2.6).
- It is calibrated by Platt (§C2.9).
- It is the cheapest M3 candidate in v5 hours (§C2.0a) and fits memory with a wide margin (§C2.3).
- M1 trails on precision, and with keyword features it reproduces the gate (§C2.6). M2 trails M3 on precision and has a wide threshold spread across folds (§C2.5); this weak BiLSTM result is reportable.

At scoring, the threshold applies to the raw logistic-regression score. `p_on_topic` is the Platt-calibrated score, which is monotone in the raw score. The cutoff on the calibrated scale is therefore the Platt image of the same threshold, and decisions do not change.

Decisions (2026-10-02):
1. **M1 k/K flag** (§C2.6): no action.
2. **The winner's recall shortfall** (§C2.7): no action now. The weakness of the selection rule is recorded in §C2.7. After wave 2, compare configurations on precision at equal out-of-fold recall. The selection is not re-run.
3. **Keyword set: keep self+parent**, as the rule selected. Keyword status is a sampling stratification variable; including it lets the model learn the base rates of the keyword-passed and keyword-rejected regions.
   - Layer was a stratification variable too (gold quotas by layer), but it is forbidden as a feature. Probabilities may therefore be miscalibrated by layer in the population.
   - Both points are checked before scoring (§C2.13). If self+parent is not better calibrated per region, or calibration differs materially by layer, the author decides. A per-layer recalibration would not violate the layer-feature ban: it adjusts only the base rate within a layer, and the series are built per layer anyway.
4. **Commit** of the report generator and its tests: 869d25e. This report stays out of git until commit (e).

Decisions after the diagnostics (2026-10-02):

5. **No region-specific recalibration in v0.** The v0 scored output is used only for ranking: candidate selection for annotation wave 2, and diagnostics. A single monotone map does not change the ranking. A per-region map would change the ranking across regions, and it would rest on the few keyword-rejected positives of the recall sample.
   - Daily series will be built from the final classifier retrained on the wave 2 labels.
   - Its calibration will be checked and, if needed, corrected per keyword_pass region, layer and language, with design-weighted fitting on far more keyword-rejected labels.
   - **Requirement recorded for the final classifier:**
<!-- gen:c2.v0_limits -->
v0 `p_on_topic` over-estimates in the keyword-rejected region: Frame R CITL +0.064 [+0.009, +0.123], mean p 0.197 vs observed on-topic 0.133; recall sample unweighted CITL +0.070 [+0.021, +0.120]. v0 `p_on_topic` must not be used as weights for any series, and sums of v0 `p_on_topic` must not be reported as counts of on-topic documents.
<!-- /gen -->
6. **Commits:** the diagnostics and its tests (bff294f). The diagnostics were then re-run on the clean commit; the identity table shows the diagnostics summary with code clean = yes.
7. **Go for scoring v5.** The author runs it, after a smoke test on a hundred documents (§C3).

**Note for the specification (no action now).** Daily sentiment series will be aggregated with `p_on_topic` of the *final* classifier as weights, not with a hard threshold. That classifier is retrained on the wave 2 labels, never v0 (the no-recalibration decision above). The threshold serves sampling for annotation wave 2 and diagnostics.

### C2.13 Before scoring v5: calibration by region and layer; v5 against the keyword gate

From the existing out-of-fold outputs, without new training (`scripts/relevance_diagnostics.py`). For every group, calibration-in-the-large (CITL) is the mean predicted p minus the observed on-topic rate, with a bootstrap CI: groups resampled within source strata, as for the frame metrics. "Materially different" means the CI excludes zero.

Rule for the flags, fixed in code before the computation:
- **Keyword flag.** In each region, self+parent counts as better calibrated only if the paired CI of |CITL without keywords| - |CITL self+parent| lies wholly above zero. The flag is raised if that fails in any region.
- **Layer flag.** Raised if the selected configuration's CITL differs materially from zero in any Frame G layer. Frame R layers have few on-topic documents and are descriptive only.
<!-- gen:c2.calibration_regions -->
Inputs: selection, cv summary and OOF of run `bc9b88a`; diagnostics written by `ef3edac`, code clean: yes. Cross-check with the cv summary: Brier after Platt 0.1256 vs 0.1256, ECE 0.0252 vs 0.0252, share above threshold by cell max |diff| 0.0.

Selected `m3|e5-small|long=b|kw=self+parent|par=ru`, Platt-calibrated out-of-fold p:

| group | role | design-weighted | documents | on-topic | mean p | observed on-topic | CITL [95 % CI] | CITL ≠ 0 | Brier | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| source gold | region | no | 500 | 214 | 0.410 | 0.428 | -0.018 [-0.049, +0.014] | no | 0.135 | 0.029 |
| source recall | region | no | 120 | 19 | 0.229 | 0.158 | +0.070 [+0.021, +0.120] | **yes** | 0.086 | 0.071 |
| Frame G | region | yes | 500 | 214 | 0.344 | 0.363 | -0.019 [-0.100, +0.056] | no | 0.129 | 0.076 |
| Frame R | region | yes | 120 | 19 | 0.197 | 0.133 | +0.064 [+0.009, +0.123] | **yes** | 0.073 | 0.091 |
| Frame G \| government | layer (judged) | yes | 75 | 47 | 0.591 | 0.607 | -0.017 [-0.124, +0.087] | no | 0.139 | 0.084 |
| Frame G \| blogger | layer (judged) | yes | 150 | 85 | 0.515 | 0.541 | -0.026 [-0.104, +0.044] | no | 0.118 | 0.121 |
| Frame G \| mass | layer (judged) | yes | 275 | 82 | 0.268 | 0.284 | -0.016 [-0.123, +0.099] | no | 0.133 | 0.115 |
| Frame R \| government | layer (descriptive) | yes | 40 | 5 | 0.194 | 0.150 | +0.044 [-0.065, +0.142] | no | 0.064 | 0.139 |
| Frame R \| blogger | layer (descriptive) | yes | 40 | 11 | 0.339 | 0.254 | +0.085 [-0.031, +0.205] | no | 0.136 | 0.197 |
| Frame R \| mass | layer (descriptive) | yes | 40 | 3 | 0.144 | 0.082 | +0.062 [-0.014, +0.144] | no | 0.051 | 0.105 |

With and without keyword features (`m3|e5-small|long=b|kw=none|par=ru`), per region:

| region | CITL self+parent [95 % CI] | CITL no keywords [95 % CI] | \|CITL no keywords\| - \|CITL self+parent\| [95 % CI] | Brier self+parent / none | ECE self+parent / none | self+parent |
|---|---|---|---|---|---|---|
| source gold | -0.018 [-0.049, +0.014] | -0.025 [-0.056, +0.008] | +0.007 [-0.007, +0.010] | 0.135 / 0.138 | 0.029 / 0.038 | not shown better |
| source recall | +0.070 [+0.021, +0.120] | +0.095 [+0.046, +0.146] | +0.025 [+0.020, +0.030] | 0.086 / 0.091 | 0.071 / 0.095 | better |
| Frame G | -0.019 [-0.100, +0.056] | -0.027 [-0.107, +0.048] | +0.008 [-0.011, +0.011] | 0.129 / 0.129 | 0.076 / 0.078 | not shown better |
| Frame R | +0.064 [+0.009, +0.123] | +0.086 [+0.030, +0.147] | +0.022 [+0.016, +0.027] | 0.073 / 0.077 | 0.091 / 0.101 | better |

Keyword flag: **raised** - self+parent not shown better calibrated than no keyword features in source gold, Frame G. Regions where the selected configuration's CITL ≠ 0: source recall, Frame R. Layer flag: not raised - no Frame G layer with CITL ≠ 0. Frame R layers with CITL ≠ 0 (descriptive): none.
<!-- /gen -->

Reading:
- **Keyword-passed region (gold, Frame G).** Both configurations are calibrated in the large, and self+parent is not shown better. This alone raises the keyword flag.
- **Keyword-rejected region (recall, Frame R).** The selected configuration over-predicts materially; without keyword features the over-prediction is larger. The keyword features move the base rate in the right direction, but not far enough. The Platt map is one map for both regions, fitted on training folds where gold documents are the majority.
- **Layers within Frame G.** No layer differs materially, so the layer flag is not raised. All Frame R layers lean towards over-prediction, in line with the region result; they are descriptive.
- **Consequence.** v0 `p_on_topic` overstates the on-topic rate in the keyword-rejected region, which holds most of v5 (table below). By the author's no-recalibration decision (§C2.12), v0 is not recalibrated: it serves ranking only, and its sums are not counts.
- Frame R weights assume equal probability within strata (Limitations); the Frame R estimates carry that assumption.

Precision at the chosen threshold, design-weighted (true on-topic among flagged documents): Frame G and Frame R rows of §C2.12.

The fixed v5 sample, scaled to v5, next to the keyword gate. Shares of v0 `p_on_topic` sums or means are not shown (no-recalibration decision, §C2.12).
- The classifier keeps a larger share than the gate in the blogger and government layers and a smaller share in mass; overall it keeps less.
- Among keyword-passed mass documents, only a minority pass the threshold.
- The confidence intervals of the layer and total rows are the reference for the check after scoring (§C3). They were fixed in code and rendered here before the run.
<!-- gen:c2.v5_gate -->
Selected configuration, parallel variant `ru`: each fold model at its own threshold, mean over the fold models; v5 documents exclude the labelled ones. 95 % CI: documents of the sample resampled within each cell and one fold model drawn per replicate (sampling and model spread).

| layer | keyword gate | v5 documents | share kept by the keyword gate | share above threshold [95 % CI] | fold range | v5 documents above threshold |
|---|---|---|---|---|---|---|
| blogger | passed | 16,869 | 1.000 | 0.721 [0.663, 0.780] | 0.700-0.740 | 12,168 |
| blogger | rejected | 27,315 | 0.000 | 0.338 [0.240, 0.450] | 0.270-0.417 | 9,232 |
| **blogger** | all | 44,184 | 0.382 | 0.484 [0.418, 0.561] | - | 21,401 |
| government | passed | 6,878 | 1.000 | 0.749 [0.637, 0.827] | 0.667-0.800 | 5,149 |
| government | rejected | 19,984 | 0.000 | 0.263 [0.150, 0.357] | 0.173-0.323 | 5,249 |
| **government** | all | 26,862 | 0.256 | 0.387 [0.280, 0.470] | - | 10,398 |
| mass | passed | 63,351 | 1.000 | 0.325 [0.263, 0.393] | 0.300-0.353 | 20,568 |
| mass | rejected | 148,076 | 0.000 | 0.101 [0.050, 0.150] | 0.070-0.123 | 14,906 |
| **mass** | all | 211,427 | 0.300 | 0.168 [0.125, 0.210] | - | 35,474 |
| **all** | all | 282,473 | 0.308 | 0.238 [0.190, 0.273] | - | 67,273 |
<!-- /gen -->

## C3. Scoring v5 with v0 (go, 2026-10-02)

What the run writes:
- `data/filtered/all_documents_v5_scored.parquet` = v5 + `p_on_topic` + `in_training`. `p_on_topic` is float32: the Platt-calibrated score, a single map for both keyword regions. `in_training` is bool: the labelled documents, by doc_id. v5 itself is only read.
- The schema metadata key `relevance_v0` records:
  - the commit, whether the code was clean, and the training commit;
  - the selected configuration, the encoder repository and revision, its prefix;
  - the long-text variant, the parallel variant and the keyword set;
  - the threshold on the raw score and on `p_on_topic`, and the Platt parameters;
  - the calibration flag `v0_single_map_platt` and the usage restriction (ranking only; not weights; sums are not counts);
  - the sha256 of v5 and of the model.
- The final model sits in `models/relevance_v0/final/` (`head.npz` without pickle, `model.json`), trained on all labelled documents. Its threshold and Platt map come from inner CV on all of them, by the same rule as in CV.
- Scored batches go to `models/relevance_v0/scoring_parts/`. Each part records the hash of the exact model: the `model.json` file, which holds the head hash, the threshold and the Platt calibration. A part is reused only if that hash matches the current model, and only for the same commit with clean code, the same v5 and the same documents. Otherwise it is rescored.
- **A restart does not retrain.** `train` returns the existing model if its `model.json` comes from the same commit with clean code and the same configuration. Its input files must also have the same hashes: the selection, the cv summary, the label files and v5. Re-encoding the labelled documents differs from earlier runs by numerical noise, so a retrained head would hash differently and would invalidate every finished part. After an interruption, re-run the same block.

Built-in checks:
- **Training stops** if:
  - the code is not committed;
  - the threshold differs from the one in the cv summary;
  - the exported head differs from sklearn;
  - the embeddings differ from the CV-run cache.
- **Scoring first checks** that every parallel post splits into two halves.
- **Loaded code.** `train`, `score`, `finalize` and the diagnostics inspect the modules loaded in the process. A project `.py` file that is untracked stops the step. So does one added after the commit of the input run, except the consumers `relevance_score`, `relevance_diagnostics` and `relevance_report`, whose own version is recorded in their summaries. Every untracked file is recorded, loaded or not.
- **The final file is refused** if:
  - a part comes from another model, another v5 or another commit;
  - a document is missing or duplicated.

  The file is written atomically, and its schema is checked after writing.

Verification after the run (`verify`, fixed before the run):
1. Row count and doc_id set equal to v5, with no duplicates.
2. Exactly two new columns with pinned types; the v5 fields are unchanged; the metadata is complete.
3. The number of `in_training` documents equals the labelled documents found in v5.
4. For each layer and overall, the share above the threshold lies within the reference confidence interval of §C2.13. The share is taken among documents not in training.

The same step reports retention against the keyword gate (task §7): per layer, keyword-rejected documents that enter, and keyword-passed documents that drop out. It does the same for documents outside the labelled word range (extrapolated).

Smoke test (a random subset of v5 including parallel posts; separate model and output folders; verify without the share check):
<!-- gen:c3.smoke -->
Model: `e5-small` @ `614241f6`, long-text (b), parallel `ru`, keyword set self+parent; trained by `642a79f`, code clean: yes. Threshold 0.0505 on the raw score = 0.2387 on `p_on_topic`. Checks at training: threshold vs the cv summary 0.0505 vs 0.0505; head vs sklearn max |diff| 0.0e+00; embeddings vs the CV-run cache max |diff| 6.7e-08. Scoring: 100 documents in 1 batches (1 computed, 0 reused), 5.9 s, peak working set 1,431 MB. Encoding and model time per document 0.059 s; projected for all 283,093 v5 rows: 4.64 h. Finalize: 100 rows. Verify (structure only, no share check on a subset): all checks passed.
<!-- /gen -->

Commands for the author. Run from the project root, with scripts/ and tests/ committed and clean. Before running, close other programs, plug in, disable sleep and pause Windows Update. The block stops at the first failing step; after an interruption, run the same block again.

```powershell
Start-Transcript -Path logs\run_scoring.txt -Append
try {
    foreach ($step in @("train", "score", "finalize", "verify")) {
        Write-Host "=== $step ==="
        venv\Scripts\python scripts\relevance_score.py $step
        if ($LASTEXITCODE -ne 0) { Write-Host "=== STOPPED at $step (exit code $LASTEXITCODE) ==="; break }
    }
    if ($LASTEXITCODE -eq 0) { Write-Host "=== ALL DONE ===" }
} finally { Stop-Transcript }
```

Results of the author's run (log `logs/run_scoring.txt`: ALL DONE):
<!-- gen:c3.scoring -->
Model: `e5-small` @ `614241f6`, long-text (b), parallel `ru`, keyword set self+parent; trained by `ef3edac`, code clean: yes. Threshold 0.0505 on the raw score = 0.2387 on `p_on_topic`. Checks at training: threshold vs the cv summary 0.0505 vs 0.0505; head vs sklearn max |diff| 0.0e+00; embeddings vs the CV-run cache max |diff| 6.7e-08. Scoring: 283,093 documents in 142 batches (142 computed, 0 reused), 8405.5 s, peak working set 1,802 MB. Scored file: 283,093 rows, written by `ef3edac`. **All checks passed.**

| check | result | detail |
|---|---|---|
| columns | OK | {"extra": [], "missing": []} |
| v5_fields | OK | null |
| types | OK | {"p_on_topic": "float", "in_training": "bool"} |
| metadata | OK | {"missing": [], "commit": "ef3edacee383c9c0da22ab223981e1390bda1173", "code_clean": true} |
| rows | OK | {"scored": 283093, "v5": 283093} |
| doc_id_set | OK | {"duplicates": 0, "missing": 0, "extra": 0} |
| p_range | OK | {"nulls": 0} |
| in_training | OK | {"flagged": 620, "expected": 620} |
| share_above:blogger | OK | {"share": 0.4644, "ci": [0.4185, 0.5612]} |
| share_above:government | OK | {"share": 0.3588, "ci": [0.2797, 0.4703]} |
| share_above:mass | OK | {"share": 0.1409, "ci": [0.1246, 0.2099]} |
| share_above:total | OK | {"share": 0.2122, "ci": [0.19, 0.2726]} |

Share above the threshold against the reference fixed before the run (§C2.13):

| layer | share above threshold, v5 | reference 95 % CI | within |
|---|---|---|---|
| blogger | 0.464 | [0.418, 0.561] | yes |
| government | 0.359 | [0.280, 0.470] | yes |
| mass | 0.141 | [0.125, 0.210] | yes |
| total | 0.212 | [0.190, 0.273] | yes |

Retention against the keyword gate, by layer x keyword_pass:

| layer | keyword gate | v5 documents (not in training) | share kept by the keyword gate | share above threshold | documents above threshold | keyword-rejected entering (share of rejected) | keyword-passed dropping out (share of passed) |
|---|---|---|---|---|---|---|---|
| blogger | passed | 16,869 | 1.000 | 0.722 | 12,186 | - | 4,683 (0.278) |
| blogger | rejected | 27,315 | 0.000 | 0.305 | 8,334 | 8,334 (0.305) | - |
| **blogger** | all | 44,184 | 0.382 | 0.464 | 20,520 | 8,334 (0.305) | 4,683 (0.278) |
| government | passed | 6,878 | 1.000 | 0.730 | 5,021 | - | 1,857 (0.270) |
| government | rejected | 19,984 | 0.000 | 0.231 | 4,618 | 4,618 (0.231) | - |
| **government** | all | 26,862 | 0.256 | 0.359 | 9,639 | 4,618 (0.231) | 1,857 (0.270) |
| mass | passed | 63,351 | 1.000 | 0.292 | 18,522 | - | 44,829 (0.708) |
| mass | rejected | 148,076 | 0.000 | 0.076 | 11,269 | 11,269 (0.076) | - |
| **mass** | all | 211,427 | 0.300 | 0.141 | 29,791 | 11,269 (0.076) | 44,829 (0.708) |
| **all** | all | 282,473 | 0.308 | 0.212 | 59,950 | 24,221 (0.124) | 51,369 (0.590) |

Documents outside 10-280 words, by layer x keyword_pass (no labelled examples of that length; extrapolated):

| layer | keyword gate | v5 documents (not in training) | share kept by the keyword gate | share above threshold | documents above threshold | keyword-rejected entering (share of rejected) | keyword-passed dropping out (share of passed) |
|---|---|---|---|---|---|---|---|
| blogger | passed | 2,749 | 1.000 | 0.690 | 1,896 | - | 853 (0.310) |
| blogger | rejected | 1,778 | 0.000 | 0.312 | 554 | 554 (0.312) | - |
| **blogger** | all | 4,527 | 0.607 | 0.541 | 2,450 | 554 (0.312) | 853 (0.310) |
| government | passed | 1,012 | 1.000 | 0.925 | 936 | - | 76 (0.075) |
| government | rejected | 857 | 0.000 | 0.368 | 315 | 315 (0.368) | - |
| **government** | all | 1,869 | 0.541 | 0.669 | 1,251 | 315 (0.368) | 76 (0.075) |
| mass | passed | 28,649 | 1.000 | 0.207 | 5,929 | - | 22,720 (0.793) |
| mass | rejected | 80,525 | 0.000 | 0.060 | 4,853 | 4,853 (0.060) | - |
| **mass** | all | 109,174 | 0.262 | 0.099 | 10,782 | 4,853 (0.060) | 22,720 (0.793) |
| **all** | all | 115,570 | 0.280 | 0.125 | 14,483 | 5,722 (0.069) | 23,649 (0.730) |
<!-- /gen -->

Reading the retention tables:
- Within each layer, the keyword-passed row shows what the classifier drops from the gate, and the keyword-rejected row shows what it adds.
- In blogger and government the classifier keeps more than the gate: more keyword-rejected documents enter than keyword-passed documents drop out. In mass it keeps less: most keyword-passed mass documents drop out.
- Outside the labelled word range the classifier keeps less than the gate in blogger and mass and more in government. These rows are extrapolation: no labelled document has that length.

### C3.1 Why every layer and the total are below the §C2.13 point estimate (question, 2026-10-03; no action)

The §C2.13 point estimate and the v5 share differ in three ways at once. The table below moves from one to the other one step at a time:
1. the §C2.13 point estimate: the fold models on the fixed v5 sample, each at its own threshold, averaged over folds;
2. the same fold models at the final model's threshold;
3. the final model, trained on all labelled documents, on the same sample documents;
4. the final model on all v5 documents outside training: the verify result.

The steps are computed by `venv\Scripts\python scripts\relevance_diagnostics.py --scoring-gap`. It only reads the OOF outputs, the scored file and v5; the model, the threshold and the scored file are unchanged. A column "(k) - (j)" is the step between the two.
<!-- gen:c3.gap -->
Inputs: OOF of run `bc9b88a`, scored file of `ef3edac`; written by `b60be09`, code clean: yes. Fold thresholds on the raw score (folds 0, 1, 2, 3, 4): 0.0268, 0.0444, 0.1070, 0.0237, 0.0219; the final model's threshold 0.0505 is above 4 of 5. Cross-checks: (1) against the §C2.13 reference max |diff| 0.0e+00; (4) against verify, layers and total, max |diff| 0.0e+00.

| layer | keyword gate | v5 documents | (1) fold models, own thresholds | (2) fold models, final threshold (fold range) | (3) final model, sample [95 % CI] | (4) final model, v5 | threshold (2)-(1) | model (3)-(2) | sample (4)-(3) | total (4)-(1) |
|---|---|---|---|---|---|---|---|---|---|---|
| blogger | passed | 16,869 | 0.721 | 0.707 (0.673-0.727) | 0.690 [0.637, 0.743] | 0.722 | -0.015 | -0.017 | +0.032 | +0.001 |
| blogger | rejected | 27,315 | 0.338 | 0.323 (0.290-0.363) | 0.300 [0.250, 0.353] | 0.305 | -0.015 | -0.023 | +0.005 | -0.033 |
| **blogger** | all | 44,184 | 0.484 | 0.470 | 0.449 [0.414, 0.486] | 0.464 | -0.015 | -0.021 | +0.016 | -0.020 |
| government | passed | 6,878 | 0.749 | 0.738 (0.707-0.760) | 0.740 [0.690, 0.783] | 0.730 | -0.011 | +0.002 | -0.010 | -0.019 |
| government | rejected | 19,984 | 0.263 | 0.244 (0.197-0.283) | 0.230 [0.183, 0.277] | 0.231 | -0.019 | -0.014 | +0.001 | -0.032 |
| **government** | all | 26,862 | 0.387 | 0.370 | 0.361 [0.322, 0.396] | 0.359 | -0.017 | -0.010 | -0.002 | -0.028 |
| mass | passed | 63,351 | 0.325 | 0.301 (0.280-0.330) | 0.293 [0.243, 0.347] | 0.292 | -0.024 | -0.007 | -0.001 | -0.032 |
| mass | rejected | 148,076 | 0.101 | 0.101 (0.073-0.117) | 0.090 [0.060, 0.123] | 0.076 | -0.000 | -0.011 | -0.014 | -0.025 |
| **mass** | all | 211,427 | 0.168 | 0.161 | 0.151 [0.125, 0.179] | 0.141 | -0.007 | -0.010 | -0.010 | -0.027 |
| **all** | all | 282,473 | 0.238 | 0.229 | 0.217 [0.197, 0.237] | 0.212 | -0.009 | -0.011 | -0.005 | -0.026 |

Total gap -0.026: threshold -0.009 (36 % of the gap), model -0.011 (44 % of the gap), sample -0.005 (20 % of the gap). (3) within the fold range at the final threshold: 6 of 6 cells. (4) within the 95 % CI of (3): 6 of 6 cells, 3 of 3 layers, total: yes.
<!-- /gen -->

Reading:
- **Threshold step.** The final threshold is re-selected on all labelled documents by the same rule, and it lies above most fold thresholds (first line above). At the final threshold those fold models flag fewer documents, so the step is negative in almost every cell. This is the author's explanation, and it accounts for part of the gap, not all of it.
- **Model step.** At the same threshold and on the same documents, the final model flags fewer documents than the mean of the fold models in almost every cell. It stays inside the fold-model range in every cell, so it behaves like one more draw from the fold-model spread. The §C2.13 CI covers that spread, because it draws one fold model per replicate. In the total this is the largest of the three steps.
- **Sample step.** In every cell, layer and the total, the final model's share on all of v5 lies inside the CI of its share on the fixed sample. The difference between sample and population is therefore within sampling error, and its sign differs by layer.
- **Why every layer is below the estimate.** The threshold and model steps have the same direction in almost every cell. Both are properties of the final model against the fold models, not of v5.
- **Why mass sits near its lower bound.** In mass all three steps point down. In blogger the sample step partly offsets the other two. Mass also has the narrowest reference CI of the three layers, so a gap of similar size brings it closer to the bound.
- **No action** (2026-10-03). The model, the threshold and the scored file stay as they are. v0 serves ranking for wave 2 sampling and diagnostics (§C2.12); a share above a threshold is diagnostic only.

## Notes for the annotation wave 2 design (2026-10-02; recorded, no action)

- **Foreign economic news as negatives.** Flagged off-topic labelled examples are dominated by foreign economic news: cruise lines, US indices, Turkish tax incentives, Uzbek solar, EU sanctions. This is economic language without Kazakhstan, which the codebook excludes. Wave 2 needs such negatives so that the model learns the Kazakhstan-relevance rule.
- **Short texts.** Texts below the labelled word range are scored with no labelled examples of that length. A comment of a few words (`tgcomment_@qumash_kz:2739837`) was flagged on-topic. Wave 2 needs a quota of short texts. The scale is in the "outside the word range" table of §C3.
- **Re-review list (not the kappa subsample).** Two gold documents look possibly mislabelled as off_topic, judged from the first characters only. They go to a separate re-review list, NOT into the kappa subsample: kappa must come from a random sample. Do not relabel now.
  - `tgcomment_@atamekenbusiness_qaz:298749`: QR payments across banks.
  - `tgcomment_@tengenomika:26574`: evaluation of state programmes by the Accounts Committee.
- **Retraining before any series.** The relevance classifier is retrained on the wave 2 labels before any series is built (plan below).

## Plan: from v0 to the daily series

The project has no separate timeline document. This sequence stands for it until the specification is written in the specification folder (open item, Checkpoint 0).
1. **v0 scoring of v5** (§C3): ranking only. Done; verify passed.
2. **Wave 2 sampling** directly from v5, with a recorded nonzero inclusion probability for every unit. The v0 ranking is used for candidate selection. The notes above add foreign-economy negatives and short texts; the kappa subsample is random, and the re-review list is separate.
3. **Wave 2 annotation.**
4. **Retrain the relevance classifier** on gold, recall and wave 2 - the final classifier. Compare configurations on precision at equal out-of-fold recall (§C2.7). Check its calibration and, if needed, correct it per keyword_pass region, layer and language, with design-weighted fitting (§C2.12).
5. **Score v5 with the final classifier.**
6. **Build the daily sentiment series** per layer, weighted by the final classifier's `p_on_topic`. v0 `p_on_topic` is never used as a weight or summed as a count.

## Limitations

- The labelled data are small, and gold comes from the v1 frame. Months, channels and the documents outside the labelled length range are extrapolation.
- Gold inclusion probabilities include zeros in government_kz; Frame G estimates exclude them.
- The recall sampler code is missing, so Frame R weights assume equal probability within strata.
- No on-topic Kazakh-only government example exists; kz, parallel and mixed results are descriptive.
- In the labelled data the keyword features almost reproduce the sample source (§C2.1). Configurations that use them can learn the sampling design rather than the topic.
- The selected configuration is the best of many on the same data (§C2.7). The pick turned on cost, against a winner whose precision CI lower bound was only just below zero.
- The e5-small choice of (b) rests on a lower bound only just above zero (§C2.4).
- The selection rule compares precision at each configuration's own threshold, which favours configurations that fall short of the recall target out-of-fold (§C2.7). After wave 2, compare at equal out-of-fold recall.
- v0 `p_on_topic` over-predicts in the keyword-rejected region (§C2.13); one Platt map serves both regions. It is for ranking only: never weights for a series, and its sums are not counts of on-topic documents (§C2.12, no-recalibration decision).
- In (b), v5 posts longer than the long-token limit lose their tail; the v5 sample has such posts in the blogger and government layers. In (c) they would be chunked, but (c) did not qualify for e5-small.
- Wave 2 should sample directly from v5 with a recorded, nonzero inclusion probability for every unit, so that a v5-level estimate becomes possible.

## Errata (2026-10-05)

<!-- errata 2026-10-05 -->
Appended after the fact audit of 2026-10-04 (`docs/FACT_AUDIT_2026-10-04.md`). The text above is unchanged; line numbers below are as audited. `relevance_report.py render` rewrites only `gen` blocks; `check` accepts typed numbers only inside this marked errata block, because errata quote figures of other documents that no summary renders.

- **Line 1304, "economic language without Kazakhstan, which the codebook excludes".** Codebook v1.0 and v1.1 have no Kazakhstan-relevance rule; §3.5 excludes only non-economic documents. The note therefore describes a rule that is not yet written. Before wave 2, the codebook gets it: global economic content without Kazakhstan -> `off_topic`, also under a Kazakhstani parent post.
- **Line 1093, "observed on-topic 0.428" for source gold.** This is the unweighted on-topic share of the gold sample (214/500; the row says "design-weighted: no"). It is not the precision of the keyword gate. The repository's figure for that precision is 37.6 %, an approximate weighted estimate (RECALL_CHECK_2026-09-29.md, line 461, and its erratum E4).
<!-- /errata -->
