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
| 8 | 1.2 / R1 | `news_scores/news_scores.parquet` | `6f4a87167d93333ceaca68862b9548f61f8327d99937d3002c1edff96bd20a4d` | `3607812` | relevance v1 p and xlmr_ft S of 28,595 in-window news posts (28,603 minus 8 under MIN_CHARS); inference only. Against the 200-post smoke output: relevance p bitwise equal, S and class probabilities within 6.0e-8 (accepted tolerance \|Δ\| <= 1e-6, primary annotator 2026-11-26) |
| 9 | 1.2 / R1 | `news_scores/news_scores.json` | `2a52f706e381d4447feb73e8b78c1c000292722cf723321f76b4aab38e9f9511` | `3607812` | its summary (rows, language, above threshold, seconds, per-file window counts) |
| 10 | 1.3 | `rs_hurst/rs_followup.json` | `a0d43dc725719fc1ef05647fb2a548377df5257c5f3452c5213ca98f2d04a2d8` | `3607812`, uncommitted `explore/rs_followup.py` | Lo size on AR(1) surrogates (4.4-5.6 %); Lo and DFA between the recorded Bai-Perron breaks; descriptive, post hoc |
| 11 | R0 | `r0/r0_reconcile.json` | `6589fa1680ad4de333d11c1b08ff8455d32a4a104718f3b567191b32d9f56574` | `3607812`, uncommitted `explore/r0_reconcile.py` | author's items 3-5: comment totals by parent post, counter vs collected by channel x month, collection cutoffs from the logs |
| 12 | R3 | `r3_pairs/r3_pairs.json` | `be6f40bc330a6dc3f949402c9699596f398d7624dbd1d6a5a194747349dd5680` | `3607812`, first version run from a separate script (not in the repo) | first sister-pair count, v5 newsrooms only; superseded by rows 13-16 (same counts for atameken, ulys, tv24) |
| 13 | R3 | `r3_pairs/r3_pairs_full.json` | `e727b317fcdca9a50d825f15ff9f02df2e3dfed2b1fbc22c695973458a3735ee` | `3607812`, uncommitted `explore/r3_pairs.py` (`07a23c73...`) | sister-pair summary per newsroom, encoding control 50/50; no comment read |
| 14 | R3 | `r3_pairs/r3_pairs_full.parquet` | `ef897cf1c0df536233f50f5f600b4c883ae824e2742b344b09f337560d73b690` | same | every matched pair: ids, times, cosine, digit flag, on-topic flags, runs, comment spans, part |
| 15 | R3 | `r3_pairs/zakon_e5.parquet` | `02be28a37ed4bd72401bb76cbc9aa513361b45a59265169932bd1a2202e1c099` | same | e5 embeddings of 11,712 in-window @zakonkz / @zakonkz_kaz posts (store encoder, variant b) |
| 16 | R3 | `r3_pairs/eye_check.txt` | `48b1f53ece8fa1c9728568574cf9469a40bb5a7ed2205d22c21fbacd95aa5ab8` | same | 60 numbered on-topic pairs for the primary annotator's marks; no comment data |
