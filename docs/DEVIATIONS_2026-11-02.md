# Consolidated deviation table, from the chain design to the primary test

Compiled 2026-11-02, before any series. **Base record:** `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`, «Chain simulation: design», `8677fe7`, 2026-10-19 (option (iii)). Earlier design choices (`2071f5c` and related) are in that file's own history and are not repeated. Details and quotes are in `docs/WAVE2_DECISIONS_2026-10-05.md` at each commit.

**The column «Known then».** No real series and no aggregate of real sentiment scores by layer, day or channel existed at any row. That is not the same as «simulation results only», so each row says what was known. Three kinds of real information existed at some rows and are named where they apply:
- labels and label agreement (labelled documents);
- p of the relevance model and CV metrics of the sentiment candidates on labelled documents;
- integrity checks of the v5 sentiment scores (row counts, hashes, minimum and maximum), and, from row 16, aggregates of S on the 168 labelled agreement documents.

| # | Date | Commit | What changed | Why | Known then |
|---|---|---|---|---|---|
| 1 | 10-19 | `00551f9` | Stress cells F = 0.60 added to the chain grid | Author's choice before the grid ran | Design only; no grid output |
| 2 | 10-29 | `6649ac8`, `f318e1f` | Main series uses raw p v1; per-layer logit-intercept adjustment becomes robustness; α fixed | Relevance share check failed in the mass layer (`6575223`); decided post hoc and recorded as such | Relevance p, labelled share check; simulation of v0 grid. No sentiment score |
| 3 | 10-29 | `3053893`, `d4581d4` | Chain grid rerun on relevance v1, consequences fixed first; amended before any of its output was read | p changed, so the size result had to be measured on it | Earlier grid on v0; rerun's output unread |
| 4 | 10-29 | `59ffeda`, `5ad224d` | Variants become the deconvolution series on each subset with their own null grids; `hard_threshold` descriptive only | The size result covered the full set only | Grid on v1; subset document counts and a - b |
| 5 | 10-29 | `1c8f519` | Periods with a - b <= `GAP_MIN` left empty | Undefined estimator on `gov_three_bodies`; chosen before its rate was seen | Grid on v1; document counts |
| 6 | 11-01 | `f3b9c66` | `xlmr_ft` selected by the pre-registered fallback, accepted by the author | Rule of `704f21d` and `6a9357e` applied | CV metrics on labelled documents |
| 7 | 11-01 | `a09bfe6`, `27a0c2e` | Pre-series amendment: 19 audit items classified, grid cells, interpretation rules of point 7, SESOI, placebo, TOST, window of the replication | Audit found gaps before any series | Grid results of `40dd993`; v5 score integrity (`7aed2fc`); first model check on labelled documents |
| 8 | 11-01 | `4824bca` | SESOI 0.20 on path 1 too; a - b floor 0.15 kept (3 of 822 layer-days); TOST on the sum of lags | Check of the amendment before the grid | As row 7 |
| 9 | 11-01 | `707ecac` | **Six day-of-week dummies enter the primary;** HC3 stays; replication window T = 396 with a step | Recorded rule 2 fired: size 0.146 without dummies, 0.057 with | Amendment grid `4824bca` (simulation) |
| 10 | 11-01 | `6ff3f21`, `27f9249` | Check with dummies; item 14 replaced by a per-form gate at 0.80; rank-preserving upper bound, labels-only, second mapping W, observed-scale cells | Rule 1 had to hold for the primary as it stands; earlier item 14 could not be applied per form | Grid `4824bca`; pools from labelled documents |
| 11 | 11-01 | `fa6b223` | Grid split in two stages | Recorded runtime rule | Smoke speed only |
| 12 | 11-01 | `a49d866`, `7b01b89`, `c6941b0` | Stage 3 added; `holm_chain` gates, `chain` alongside; paths gate only downward | Check of the chain decision against `8677fe7` | Before stage 1 was read |
| 13 | 11-01 | `6452c4a` | Rstar read only for scale-dependent quantities; government bottleneck rejected; a sentence withdrawn | t-statistics do not depend on scale | **Stage 1 outputs seen.** No rule, cell or threshold changed |
| 14 | 11-01 | `6b10410` | **Holm over {chain, D, P1, P2} in production.** Recorded as the code brought into line with `8677fe7`, not as a new rule; grid powers for `holm2` are upper bounds, gating only downward. Freeze guard changed in the same commit | Point 7 provides conditional single-path claims, so both paths are family members | **Stage 1 outputs seen.** Every gate below 0.80 under either family |
| 15 | 11-01 | `fc8c25e`, `6b10410` | Lead placebo calibration planned, report only | How often the placebo fires under a true chain was unmeasured | **Stages 1, 2 seen** |
| 16 | 11-02 | `88666fd` | Outcomes with D rejected approved; D gets the lead placebo; D rate rule 0.075 | Point 7 did not cover D rejected; no pattern with D rejected may read «Nothing» | **All stages and item 7 diagnostics seen,** including aggregates of S on the 168 labelled documents |
| 17 | 11-02 | `0ff6f7e`, `ea9d515` | Calibration option B; recorded subset null cells rerun with dummies | Rule names a property of the specification actually used | As row 16 |
| 18 | 11-02 | `bfd3947` | Variants' size status from the run with dummies: same five hold, `gov_three_bodies` does not. Seed variants fixed, class (ii). Critical value recorded | Mechanical from the rule; training instability | **Calibration and subset outputs seen** |
| 19 | 11-02 | this commit | Sign reporting and opposite-sign wording (for the approval); event list; replication window rule | Before any series | As row 18 |

**Changes made after grid outputs were seen:** rows 13-19. None changed a threshold or a recorded cell. Rows 14 and 16 changed what the primary report computes and states, and they were made after simulation outputs, not after any real series.
