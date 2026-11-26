# Results map of the exploration branch (path + SHA-256 of every output; append-only)

All outputs lie under `~/Projects/diss/explore_outputs/`, outside the repository. «Code» = branch commit the run started from; «uncommitted» = run from files not yet committed on that commit.

| # | item | path | SHA-256 | code | label |
|---|---|---|---|---|---|
| 1 | 1.1 | `power_real/guard_reps1000.json` | `111e0c355114b93730e6a657aa8d2e9bf8edd9da1f53df4564468cabc355c4fc` | `767c9b2`, uncommitted | reproduction guard; simulation only |
| 2 | 1.2 | `news_scores/news_scores_smoke200.parquet` | `2849c936a5074fa8ae8f3077e339abd51072f7f426ed3402776b3d63ae2a0a73` | `767c9b2`, uncommitted | timing run, 200 in-window news posts; not a result |
| 3 | 1.2 | `news_scores/news_scores_smoke200.json` | `3d5d1ed0605636e1cee7bf8c88416a8f80b1d38f5649b00e7d3164adabc34c1b` | `767c9b2`, uncommitted | its summary |
| 4 | 1.2 | `news_check/check_news_pipeline_n200.json` | `2517170c39c7a435c50054452a473567cc57fa4df6f724dd3a98db6db7ed8a35` | `767c9b2`, uncommitted | check of the news scoring path on 2 x 200 v5 posts with the shuffled control; not a result |
| 5 | 1.3 | `rs_hurst/rs_hurst.json` | `130d7a10453382d4d0926ac7ed465ba4eb623a9b69131fe2b065cf2e9bfb54bc` | `31f1d91`, uncommitted `explore/run_rs_hurst.py` | R/S, DFA, Lo and surrogates of nine daily series, raw and weekday residuals; descriptive, post hoc |
| 6 | 1.3 | `rs_hurst/v_series.parquet` | `eaa2346fe8a5ce4926cc43fd731a47a678f926f2c3c212f7bfc76a9f1aa4223b` | `31f1d91`, uncommitted `explore/run_rs_hurst.py` | V_gov, V_blog, V_mass rebuilt with the E2 code of `08cb828`; panel counts and ADF/KPSS equal the stored E2 output (`20619fd8...`) |
| 7 | R0 | `r0/r0_inventory.json` | `572e5694fee262ffb871726587b4cc82a0b1835163b5219f4c397df263efa6d9` | `31f1d91`, uncommitted `explore/r0_inventory.py` and the NaN fix of `explore/news_score.py` | inventory of engagement fields, comments per post and channel, language, split counts, R7 story count; descriptive |
