# Coordination signals in comments mentioning «Әділет» (2026-09-29)

Read-only diagnostic. Nothing in the repository was changed except this file.

## Scope and limits

- **This report describes behavioural signals of coordination and nothing more.** It does not say that any account is a bot, paid, or run by a campaign. There is no account metadata (creation date, profile, device) and no ground truth to test such claims against.
- **The content of a comment is not evidence.** Praise for a party is an opinion like any other. Only three behaviours are measured:
  - near-duplicate texts posted by different accounts;
  - concentration of comments in a few accounts;
  - synchronised timing.
- **Every figure is an aggregate.** No account identifier (`user_hash`) appears in this report.
- **The election date is taken from official sources, not inferred from the data.** The Kurultai election was held on 23 August 2026 (presidential decree; day of silence 22 August).

## Data

| | |
|---|---|
| Comment pool | All comments in `data/raw/telegram/*_comments.parquet` inside the analysis window (274 local days, 2025-12-01 ... 2026-08-31) that pass the corpus min-length rule (10 characters): **211,742 comments from 27,241 accounts**, 63,624 of them in v4 |
| Account | `user_hash`, a salted hash of the commenter's Telegram id. One person with several accounts looks like several accounts; one account shared by several people looks like one |
| Target set | Comments naming the party: «Әділет», «ӘДІЛЕТ», «Адилет», «АДИЛЕТ», «Adilet» with a capital letter, alone or with a case ending (-тің, -ке, -пен, -тен, -те, -а, -у, -ом, -е, -овцы). Excluded: «Әділетті» (mostly the slogan «Әділетті Қазақстан»), «әділетсіз» (unjust), «Әділеттілік», and the personal names «Адилетхан» and «Адилетов» |
| Target size | **770 comments from 349 accounts in 11 channels**; 215 of them are in v4. By channel: @ulysmediatg 322, @bessimptomno 136, @zakonkz 135, @qumash_kz 64, @Zanamiviehali 48, other 65 |
| Baseline | The other 210,972 comments, matched to the target set as stated for each measure |

## Proposed flagging rule

**Rule.** A comment is flagged when it belongs to a **cluster of near-duplicate comments posted by at least 3 distinct accounts within 24 hours**. In detail:

1. **Normalise** the text: lower-case it; remove URLs, @mentions, digits, punctuation and emoji; collapse whitespace. Only comments of at least **30 normalised characters** take part, because short stock replies («Согласен полностью») repeat across accounts naturally.
2. **Link** two comments when their character-5-gram Jaccard similarity is at least **0.8**. A cluster is a connected component of such links.
3. **Flag** every comment inside any **24-hour** window of the cluster that holds comments from at least **3 distinct accounts**.

**Implementation.** MinHash (64 permutations, 16 bands x 4 rows, seed 20260929) proposes candidate pairs, and every pair is checked by exact Jaccard similarity. In a bucket of more than 200 texts, each text is compared with the first one only.

**Status: proposal.** The parameters are to be fixed in the pipeline specification before any regression is run. How flagged comments are then treated (excluded, down-weighted, or used for a with/without robustness run) is part of that decision.

## Results

### 1. Near-duplicate clusters (the rule above)

| rule parameters | party comments flagged | other comments flagged | clusters |
|---|---:|---:|---:|
| **Jaccard 0.8, 24 h, >= 3 accounts (proposed)** | **6 (0.8 %)** | 124 (0.06 %) | 30 (2 contain party comments) |
| Jaccard 0.7 / 0.8 / 0.9 at 1 h, 24 h and 7 days, >= 3 accounts | 6 (0.8 %) in every combination | 43-330 (0.02-0.16 %) | 12-64 |
| any Jaccard and window, >= 5 accounts | 0 | 12-89 | 2-11 |

- The six flagged party comments form two clusters of three accounts each. Five are in @ulysmediatg and one in @zakonkz; **none is in v4**.
- The rate is higher than for other comments (0.8 % against 0.06 %), but the absolute signal is six comments. The result does not change with the similarity threshold or the time window.
- **Copy-paste across accounts is not a material feature of the party comments.** The rule flags 130 comments in the whole pool, 51 of them in v4.

### 2. Concentration in a few accounts

Here the party comments are compared with 500 random samples of other comments drawn with the **same channel x month mix**. Matching on month matters: 616 of the 770 party comments fall in August 2026, and a channel-only baseline overstates two of the four differences.

| measure | party comments | matched baseline, median [95 % range] | outside the range? |
|---|---:|---|---|
| **share of comments written by the 10 most active accounts** | **31.7 %** (244 of 770) | 16.1 % [14.5, 17.9] | **yes, about twice the baseline** |
| distinct accounts per 100 comments | 45.3 | 51.0 [48.7, 53.8] | yes (more comments per account) |
| share of comments from accounts with >= 3 comments in the set | 54.7 % | 51.9 % [48.4, 55.3] | no |
| share of accounts active in >= 2 channels | 14.3 % | 13.1 % [11.2, 15.4] | no |

- **The ten most active accounts:**
  - they wrote between 12 and 62 party comments each;
  - 87 of those comments are in v4;
  - they commented in a median of 4.5 channels, against 2 for the top ten of the matched samples. This is not an independent signal: accounts that write more comments have more chances to appear in more channels;
  - party comments are 26 % of everything these accounts wrote (937 comments), so they are not single-topic accounts.
- 271 of the 349 accounts wrote exactly one party comment.

### 3. Timing

The party comments are compared here with the other comments under **the same 190 parent posts**, which controls for how popular a post is.

| measure | party comments | other comments on the same posts |
|---|---:|---:|
| median time after the parent post | 112 min | 62 min |
| within 10 minutes | 11.0 % | 19.3 % |
| within 60 minutes | 38.2 % | 49.4 % |

- **Party comments arrive later than other comments on the same posts, not faster.**
- Posts with a burst of at least 3 accounts posting party comments within 10 minutes: **25**. For comparison, 200 draws of the same number of other comments from the same posts give a median of 22 [18, 27].
- **There is no sign of synchronised posting.**

### 4. Distribution over time

| month | 2026-03 | 2026-04 | 2026-05 | 2026-06 | 2026-07 | 2026-08 |
|---|---:|---:|---:|---:|---:|---:|
| party comments | 10 | 2 | 9 | 39 | 94 | **616** |

There are no party comments before March 2026. The three busiest weeks hold 66 % of all party comments (maximum 278 in one week).

**Election date: 23 August 2026** (Kurultai election, called by presidential decree; day of silence 22 August). The date comes from official sources; the comment peak was not used to date the election. The other two common-shock events in the window are the constitutional referendum of 15 March 2026 and the entry into force of the new Constitution on 1 July 2026 (RECALL_CHECK §E).

## Summary

Two of the three behavioural signals are at the baseline level:
- Near-duplicate texts across accounts are rare (6 of 770, none in v4).
- Timing is not synchronised; party comments are, if anything, slower than other comments on the same posts.

The one signal clearly outside the baseline is **author concentration**: ten accounts write about a third of the party comments, twice the matched baseline. The data cannot tell organised activity from committed individual supporters, and this report makes no such attribution.

**Coverage caveat: only 215 of the 770 party comments are in v4.** The other 555 were rejected by the keyword gate. Once the relevance classifier selects documents from the whole corpus (v5), this diagnostic must be re-run on v5, because the set of party comments that enters S_mass will change.

For the pipeline, the proposed near-duplicate rule would remove almost nothing from v4. If the concentration itself is a concern for S_mass, it needs a different safeguard, such as a cap on comments per account per day. The author decides whether to use one when the specification is fixed.

## Method notes

- Read-only. The raw comment files, v4 and the annotation files were read and not written. Intermediate files went to a separate directory outside the repository.
- Randomness is seeded (20260929) throughout.
- The target regex is case-sensitive, so a lower-case «әділет» (the common noun "justice") is never matched. A capitalised «Әділет» at the start of a sentence can be the common noun; the surface forms were inspected and such cases are rare.
