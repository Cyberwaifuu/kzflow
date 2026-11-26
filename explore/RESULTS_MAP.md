# Results map of the exploration branch (path + SHA-256 of every output; append-only)

All outputs lie under `~/Projects/diss/explore_outputs/`, outside the repository. «Code» = branch commit the run started from; «uncommitted» = run from files not yet committed on that commit.

| # | item | path | SHA-256 | code | label |
|---|---|---|---|---|---|
| 1 | 1.1 | `power_real/guard_reps1000.json` | `111e0c355114b93730e6a657aa8d2e9bf8edd9da1f53df4564468cabc355c4fc` | `767c9b2`, uncommitted | reproduction guard; simulation only |
| 2 | 1.2 | `news_scores/news_scores_smoke200.parquet` | `2849c936a5074fa8ae8f3077e339abd51072f7f426ed3402776b3d63ae2a0a73` | `767c9b2`, uncommitted | timing run, 200 in-window news posts; not a result |
| 3 | 1.2 | `news_scores/news_scores_smoke200.json` | `3d5d1ed0605636e1cee7bf8c88416a8f80b1d38f5649b00e7d3164adabc34c1b` | `767c9b2`, uncommitted | its summary |
| 4 | 1.2 | `news_check/check_news_pipeline_n200.json` | `2517170c39c7a435c50054452a473567cc57fa4df6f724dd3a98db6db7ed8a35` | `767c9b2`, uncommitted | check of the news scoring path on 2 x 200 v5 posts with the shuffled control; not a result |
