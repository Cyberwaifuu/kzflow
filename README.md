# kzflow

Code for a study of economic discourse in Kazakhstan's Telegram channels: posts of government bodies, news media and bloggers, and the comments under them, in Russian and Kazakh, from 2025-12-01 to 2026-08-31.

The repository holds the collection and filtering pipeline, the annotation tools, the relevance and tone classifiers, the daily series and the statistical tests, and the exploratory analyses behind the article. The collected texts are not included: the comments are written by private users.

## Layout

    scripts/    collection, filtering, annotation, classifiers, series and tests of the main study
    explore/    the exploratory analyses of the article (specification, deviations, results map, scripts)
    tests/      tests of scripts/
    docs/       codebook, decisions and dated records
    data/       the channel list, the keyword lists, pre-registration and sampling records

## Setup

Python 3.14.2. On macOS:

    python3.14 -m venv venv
    venv/bin/pip install -r requirements-macos.txt

`requirements.txt` is the pinned environment of the Windows runs. Install torch first from the PyTorch index, as its header says. Model checkpoints are fetched from the Hugging Face Hub at the revisions pinned in `scripts/relevance_v0.py` and `scripts/sentiment_finetune.py`.

Collection needs Telegram API credentials and a salt for author pseudonyms in `.env` (`TG_API_ID`, `TG_API_HASH`, `HASH_SALT`). Comment authors are stored only as a salted hash.

## What runs what

1. `scripts/parse_telegram.py` collects posts and comments of the channels in `data/sources.json`.
2. `scripts/filter_and_annotate.py --output data/filtered/all_documents_v5.parquet` builds the corpus and its report.
3. `scripts/build_annotation_sample.py` draws annotation samples. `scripts/annotation_ui.py` is the labelling interface (Streamlit).
4. The relevance and tone classifiers, the daily series and the pre-registered tests follow the order in `docs/REBUILD.md` and `docs/WAVE2_DECISIONS_2026-10-05.md`.
5. The exploratory analyses are in `explore/`. `explore/SPEC_R_2026-11-26.md` fixes each analysis before it was run. `explore/DEVIATIONS.md` lists every departure. `explore/RESULTS_MAP.md` lists every output with its SHA-256 and the commit it was run from. The tables and figures of the article are built by `explore/article_a_tables.py` and `explore/article_a_figures.py` from those outputs; the outputs themselves are not in the repository.

All commands run from the project root. Some dated records in `docs/` refer to files that are not part of this release. Commit hashes in the records refer to the original history of the project, which is not published.

## Tests

    venv/bin/python -m pytest tests explore -q

Tests that need the collected data, or commits of the original history, are skipped with a reason.

## License

Code: MIT (`LICENSE`). Documentation in `docs/`: CC BY 4.0 (`LICENSE-docs`).
