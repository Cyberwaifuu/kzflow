# Rebuild and run: the commands code and tests rely on

This file is the neutral, tracked source of the operational commands. The registry of data not in git (`tests/_untracked_data.py`) points here; `tests/test_untracked_data.py` checks that every registry path and rebuild command below appears verbatim.

All commands run from the project root. They are written for Windows PowerShell (`venv\Scripts\python`); on macOS use `venv/bin/python` and `/` in paths.

## Environment

- Python 3.14.2 in `venv\`; exact versions in `requirements.txt` (a `pip freeze` snapshot; install torch first from the PyTorch index, see the file header).
- System program for tests (not a Python package): Node.js, `node` on PATH, for `tests/test_annotation_ui_save_hotkey.py` (group J).

## Tests and lint

- pytest: `$env:SP_FULL_RUN = "1"; venv\Scripts\python -m pytest tests -q`
- script mode, every `tests/test_*.py` as its own process: `$env:SP_FULL_RUN = "1"; venv\Scripts\python tests\_run_script_mode.py`
- Both print `PASS n, FAIL n, NOT RUN n`. `SP_FULL_RUN=1` is the full local run: data not in git is required (missing -> FAIL). Without the variable (a clean clone) such groups print `[NOT RUN]` with the rebuild command from the table below.
- Lint: `venv\Scripts\ruff check scripts tests` (ruff 0.16.9, `ruff.toml`).

## Pipeline chain (input -> output)

1. `venv\Scripts\python scripts\parse_telegram.py`: `data/sources.json` -> `data/raw/telegram/<channel>_posts|_news_posts|_comments.parquet`, `data/raw/channel_verification.json`.
2. `venv\Scripts\python scripts\filter_and_annotate.py --output data/filtered/all_documents_v5.parquet`: `data/raw/telegram/*.parquet` + `data/keywords_economic_discourse.json` -> `all_documents_v5.parquet`, `..._v5_collection_window.parquet`, `..._v5_report.json`.
3. `venv\Scripts\python scripts\build_annotation_sample.py --input data/filtered/all_documents_v5.parquet --day-basis local --output data/annotation/<new file>.parquet` (a new sample).
   Reproduce the 2026 gold set (frozen v1 input, only into a temporary file): `venv\Scripts\python scripts\build_annotation_sample.py --input data/filtered/all_documents.parquet --day-basis utc --seed 42 --output $env:TEMP\gold_repro.parquet`
4. `venv\Scripts\python -m streamlit run scripts/annotation_ui.py -- --input data/annotation/<file>.parquet` (starts a local server).

## Training labels

- The label-version manifest: `data/annotation/training_labels_manifest.json` (per file SHA-256, rows, on-topic, history; v5 pinned with its rebuild commit 5503119).
- The committed wave-2 labels extract is rebuilt from the local training copy by `venv\Scripts\python scripts\training_labels.py extract` (refuses to overwrite).

## Relevance classifier v1 (the long run)

The commands, their order and the selection step are recorded in `docs/WAVE2_DECISIONS_2026-10-05.md`, «Training loader step 5: callers switched; the long run».

## Agreement check under v1.3

The rules are in `docs/WAVE2_DECISIONS_2026-10-05.md`, «Agreement check under v1.3: pre-registration». The commands, in order:
- `venv\Scripts\python scripts\agreement_v13.py calibration-labelling`, then the primary annotator labels `data/annotation/agreement_v13/calibration/calibration_v13_for_labeling.parquet` in the UI.
- Rule PDFs before the draw: `agreement_v13.py html --what codebook|sheet|instructions --out <file.html>`, printed to PDF, then `agreement_v13.py record-pdfs --codebook-pdf <PDF> --sheet-pdf <PDF> [--instructions-pdf <PDF>]` (SHA-256 into `agreement_v13_rules_pdfs.json`).
- `venv\Scripts\python scripts\agreement_v13.py bands` after the relevance v1 `finalize` (band edges and allocation; committed before the draw).
- `venv\Scripts\python scripts\agreement_v13.py draw` (needs `data/filtered/all_documents_v5_scored_v1.parquet` and the committed bands record; once, committed code only), then `labelling`.
- Calibration PDF after the primary annotator's labels: `agreement_v13.py calibration-html --out <file.html>`, printed to PDF.
- The author's form: `venv\Scripts\python -m streamlit run scripts/annotation_ui.py -- --input data/annotation/agreement_v13/labelling/agreement_v13_for_labeling.parquet`.
- The one package PDF «Разметка — коротко» (2026-10-23; replaces the four PDFs in the package): `agreement_v13.py brief-html --out <file.html>` (`docs/AGREEMENT_V13_BRIEF.md` + appendix A, the 10 calibration documents; B, the codebook v1.3; C, the clarification sheet), printed to PDF, then `agreement_v13.py record-pdfs --brief-pdf <PDF>`.
- `venv\Scripts\python scripts\agreement_v13.py package --brief-pdf <PDF>` (committed code only; `--supersede` replaces a recorded package, only before any labelling); then `freeze`, `import --export <file>`, `compute`.

## Sentiment: from the CV to the chain test

The rules are in `docs/WAVE2_DECISIONS_2026-10-05.md`: «Sentiment selection only on complete OOF», «Remaining code and the sentiment CV: when it is merged» and «Remaining code: chain test, final training and scoring, series build, `coordinated` flag». The commands, in order:
- Every stage below (`cv`, `select`, `final`, `score`, `sentiment_series.py alpha|build`, the chain test) first checks `data/integrity_manifest.json` and stops on any mismatch. The manifest holds the SHA-256 and size of the sealed agreement package, the frozen labels of the agreement check and of wave 2, v5, and v5 scored with relevance_v1. To check by hand: `venv\Scripts\python scripts\integrity_manifest.py`.
- Read-only, on every machine. Windows (PowerShell): `Get-ChildItem data\annotation\agreement_v13\sealed\package, data\annotation\agreement_v13\labelling\frozen, data\annotation\wave2\labelling\frozen -File | ForEach-Object { $_.IsReadOnly = $true }`. The Mac after the sync (zsh): `chmod a-w data/annotation/agreement_v13/sealed/package/* data/annotation/agreement_v13/labelling/frozen/* data/annotation/wave2/labelling/frozen/*`.
- The five CV runs, from one checkout pinned to one commit, with no commit in that checkout between the runs: `venv\Scripts\python scripts\sentiment_run.py cv --model <m> [--device auto]` for `tfidf_lr`, `e5_lr`, `bilstm`, `mbert_ft` and `xlmr_ft`; then `sentiment_run.py select`.
- Final training of the selected model only: `venv\Scripts\python scripts\sentiment_final.py final --model <selected>` -> `models/sentiment_v1/final/<model>/`.
- Scoring v5, resumable by parts (tens of hours for a transformer): `sentiment_final.py score --model <selected>` -> `data/filtered/all_documents_v5_sentiment_v1.parquet` and `..._summary.json`. **Correction 2026-11-05:** the final `xlmr_ft` scores were written in the pinned checkout and exist only there: `~/Projects/diss/cv_pinned/data/filtered/all_documents_v5_sentiment_v1.parquet`, SHA-256 `051cc1e0de1df057f8e19205f0f2195fb7297966566707777c5cc6e1ee6a42ac` (record `7aed2fc`); the main tree has no sentiment scores file.
- The `coordinated` flag (minutes; no sentiment input): `venv\Scripts\python scripts\coordination_flag.py` -> `data/filtered/coordinated_v5.parquet`.
- The α relevance file: `venv\Scripts\python scripts\sentiment_series.py alpha` -> `data/filtered/all_documents_v5_scored_v1_alpha.parquet`.
- The series:
  - `sentiment_series.py build --scores ~/Projects/diss/cv_pinned/data/filtered/all_documents_v5_sentiment_v1.parquet` -> `logs/series_v1/` (built 2026-11-05, record `335f6be`; without `--scores` the build looks for the file in the main tree and stops);
  - the α variant: `sentiment_series.py build --relevance data/filtered/all_documents_v5_scored_v1_alpha.parquet --out-dir logs/series_v1_alpha` (with the same `--scores`; not built as of 2026-11-05).
- The chain test. **Correction 2026-11-05:** the primary test runs without `--variants`: `venv/bin/python scripts/sentiment_chain.py --series-dir logs/series_v1 --out logs/chain_v1/chain_test.json` (run once, record `e10289c`); the variants are class (ii), after the primary test, and run with `--variants` to a separate output. Recorded originally as `venv\Scripts\python scripts\sentiment_chain.py --series-dir logs/series_v1 --out logs/chain_v1/chain_test.json --variants`. `--variants` adds the chain test on every `deconvolution:<variant>` and, descriptively, on `hard_threshold` («Robustness variants and the chain test», 2026-10-29). For the α variant: `--series-dir logs/series_v1_alpha --out logs/chain_v1/chain_test_alpha.json`, without `--variants`, as recorded.
- The chain grid on relevance v1 (2026-10-29): `venv\Scripts\python tests\_chain_v1_mc.py --set recorded` and `--set added` (from a clean worktree with the data hard-linked).
- The subset grids (2026-10-29): `venv\Scripts\python tests\_chain_subset_mc.py --subsets <a>,<b>` for `ru_only`, `gov_three_bodies`, `no_coordinated`, `no_charity`, `host:blogger`, `host:news` (`--smoke` first; three processes of two subsets each) -> `logs/estimation_mc/chain_subset_<subset>.json`.
- F1 on the Mac before the first CV run (zsh): `SP_FT_DEVICE=mps venv/bin/python tests/test_sentiment_final.py` (CPU models stay on the CPU). Tolerance, recorded 2026-10-29 before any F1 run on MPS: bitwise. If F1 on MPS is not bitwise, stop and report; any tolerance is recorded before a rerun.

## Data not in git: where it is and how to rebuild it

| registry name | where | rebuild |
|---|---|---|
| `v5` | data/filtered/all_documents_v5.parquet | venv\Scripts\python scripts\filter_and_annotate.py --output data/filtered/all_documents_v5.parquet |
| `v5_scored` | data/filtered/all_documents_v5_scored.parquet | venv\Scripts\python scripts\relevance_score.py train, затем score, finalize, verify (блок команд §C3 RELEVANCE_CLASSIFIER_V0) |
| `coordinated_v5` | data/filtered/coordinated_v5.parquet | venv\Scripts\python scripts\coordination_flag.py |
| `hf:labse-tokenizer` | HF cache sentence-transformers/LaBSE@836121a0 (config.json, tokenizer.json, tokenizer_config.json) | venv\Scripts\python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/LaBSE', revision='836121a0533e5664b21c7aacc5d22951f2b8b25b')" |
| `hf:e5-base-tokenizer` | HF cache intfloat/multilingual-e5-base@d1287505 (config.json, tokenizer.json, tokenizer_config.json) | venv\Scripts\python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-base', revision='d128750597153bb5987e10b1c3493a34e5a4502a')" |
| `hf:e5-small-tokenizer` | HF cache intfloat/multilingual-e5-small@614241f6 (config.json, tokenizer.json, tokenizer_config.json) | venv\Scripts\python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-small', revision='614241f622f53c4eeff9890bdc4f31cfecc418b3')" |
| `hf:e5-small` | HF cache intfloat/multilingual-e5-small@614241f6 (config.json, tokenizer.json, tokenizer_config.json, modules.json, sentence_bert_config.json, model.safetensors) | venv\Scripts\python -c "from sentence_transformers import SentenceTransformer as S; S('intfloat/multilingual-e5-small', revision='614241f622f53c4eeff9890bdc4f31cfecc418b3')" |
| `hf:xlmr-tokenizer` | HF cache FacebookAI/xlm-roberta-base@e73636d4 (config.json, tokenizer.json) | venv\Scripts\python -c "from transformers import AutoTokenizer as T; T.from_pretrained('FacebookAI/xlm-roberta-base', revision='e73636d4f797dec63c3081bb6ed5c7b0bb3f2089')" |
| `hf:xlmr-weights` | HF cache FacebookAI/xlm-roberta-base@e73636d4 (model.safetensors) | venv\Scripts\python -c "from huggingface_hub import hf_hub_download as d; d('FacebookAI/xlm-roberta-base', 'model.safetensors', revision='e73636d4f797dec63c3081bb6ed5c7b0bb3f2089')" |
| `wave2:sealed` | data/annotation/wave2/sealed | не пересобирается из git: собран coder2_package.py kappa 2026-10-18 (docs/WAVE2_DECISIONS_2026-10-05.md, шаг 4); восстановить из резервной копии проекта |
| `wave2:kappa_inputs` | data/annotation/wave2 (sealed/, labelling/frozen/, coder2_returns/) | не пересобирается из git: sealed/ и снимок — шаги 1 и 4 docs/WAVE2_DECISIONS_2026-10-05.md; экспорт второго разметчика — из его письма; восстановить из резервной копии проекта |
| `wave2:training_labels` | data/annotation/wave2 (labelling/backups/, sealed/) | не пересобирается из git: копия — запись «§3.6 named-benefit queues closed», sealed/ — шаг 3 docs/WAVE2_DECISIONS_2026-10-05.md; восстановить из резервной копии проекта |
| `integrity:inputs` | data/integrity_manifest.json (9 files) | не пересобирается из git: пакет и снимки — записи docs/WAVE2_DECISIONS_2026-10-05.md; v5 и v5 с оценками relevance_v1 — команды выше; восстановить из резервной копии проекта |

- The machine benchmark (`scripts/dev/benchmark_machine.py run --device auto`) needs the v5 corpus and the Hugging Face caches of LaBSE and XLM-R above.
