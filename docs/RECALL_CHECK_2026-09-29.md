# Recall check: keyword gate, language detector, official gov series (2026-09-29)

Read-only analysis. Nothing in the repository was changed except this file. Scripts ran from a separate folder, not from the repo.

| input | identity |
|---|---|
| recall sample | `data/annotation/filter_rejected_sample_2026-09-10.parquet`, 120/120 labelled, sha256 `147cfee3...0d8e` (**labels are uncommitted**: `git status` shows the file modified) |
| gold set | `data/annotation/sample_for_labeling.parquet`, 500 rows, sha256 `a16efea8...0ddae` (unchanged since 2026-09-10) |
| corpus | `data/filtered/all_documents_v4.parquet`, 87,594 docs, build `2026-09-09_163220_a7f364` |
| raw input for the rejected pool | `data/raw/telegram/`, 72 files, fingerprint `bae0642d868c` (same as the v4 build) |

On-topic means `off_topic` is not in `label_topic`. No row carries more than one topic.

## A. Recall sample results

### A1. On-topic counts

**20 of 120 rejected documents are on-topic**: blogger 11/40, government 5/40, mass 4/40. Cells show on-topic count at confidence 2 + confidence 3, out of n.

| layer | ru | kz | mixed | layer total |
|---|---|---|---|---|
| government | 2 + 1 = **3** / 24 | 1 + 1 = **2** / 12 | 0 / 4 | **5 / 40** (3 at conf 2, 2 at conf 3) |
| blogger | 2 + 4 = **6** / 24 | 2 + 1 = **3** / 12 | 1 + 1 = **2** / 4 | **11 / 40** (5 at conf 2, 6 at conf 3) |
| mass | 3 + 0 = **3** / 24 | 0 + 1 = **1** / 12 | 0 / 4 | **4 / 40** (3 at conf 2, 1 at conf 3) |

11 of the 20 are confidence 2. The 2026-09-10 diagnostic set a screen in advance: **4 or more on-topic of 40 in a layer refutes the keyword-gate design for that layer.** All three layers reach it. If confidence-2 labels are dropped, only the blogger layer still does (6/40; government 2/40, mass 1/40).

### A2. All on-topic documents

| doc_id | lang | words | topic | sent. | conf | notes |
|---|---|---:|---|---:|---:|---|
| tgpost_@KZgovernment:22898 | ru | 127 | tariffs | +1 | 2 | ТЭЦ -> tariffs по правилу кодбука; директива-анонс -> +1 … |
| tgpost_@KZgovernment:24647 | ru | 198 | other | +1 | 3 | |
| tgpost_@samrukkazynaofficial:8415 | ru | 35 | other | +1 | 2 | |
| tgpost_@KZgovernment:25050 | kz | 188 | other | +1 | 2 | parallel kz+ru |
| tgpost_@samrukkazynaofficial:9086 | kz | 197 | other | +1 | 3 | parallel |
| tgpost_@atamekenbusiness:30060 | ru | 95 | other | 0 | 2 | |
| tgpost_@atamekenbusiness:32422 | ru | 84 | other | 0 | 3 | |
| tgpost_@atamekenbusiness:32497 | ru | 117 | other | 0 | 3 | |
| tgpost_@kapitalkz:14877 | ru | 112 | other | 0 | 2 | |
| tgpost_@kapitalkz:15212 | ru | 71 | other | 0 | 3 | |
| tgpost_@kursivm:42985 | ru | 75 | other | 0 | 3 | |
| tgpost_@halykfinance:4960 | kz | 10 | other | 0 | 2 | |
| tgpost_@ulysmedia:22010 | kz | 76 | other | 0 | 3 | |
| tgpost_@ulysmedia:25525 | kz | 25 | other | 0 | 2 | |
| tgpost_@ulysmediatg:20809 | mixed | 106 | other | 0 | 3 | |
| tgpost_@ulysmediatg:21456 | mixed | 163 | other | -1 | 2 | |
| tgcomment_@kapitalkz:17962 | ru | 10 | other | -1 | 2 | |
| tgcomment_@kursivm:15627 | ru | 12 | other | -1 | 2 | |
| tgcomment_@kursivm:27590 | ru | 19 | other | -1 | 2 | boundary: other или off_topic (активы элиты за рубежом) |
| tgcomment_@atamekenbusiness_qaz:295284 | kz | 11 | inflation | -1 | 3 | |

Rows 1-5 are government, 6-16 blogger, 17-20 mass.

Two patterns:

- **18 of the 20 are topic `other`.** Only one `tariffs` and one `inflation` doc were missed. In the gold set, `other`-only is 105 of 217 on-topic docs (48 %). So the gate loses mainly the economic discourse that has no dictionary topic: SOE restructuring, railways, metallurgy, business news. It rarely loses the named topics it was built for (see B4, scenario F).
- **Sentiment splits by layer.** All 5 government misses are +1 (directives and announcements). All 4 mass misses are -1. Blogger misses are 10 x 0 and 1 x -1. With n = 20 this is only a hint, but the direction matters: the gate drops positive government posts and negative mass comments.

### A3. Notes audit

10 of 120 rows have a note. Seven of them are about language, but **only two use the `lang_fix` prefix**, so a search for `lang_fix` finds 2 of the 7.

| doc_id | note | type |
|---|---|---|
| tgpost_@tv24kz_rus:21239 | `lang_fix: ru` | **lang_fix** |
| tgpost_@aqorda_resmi:29547 | `lang_fix: parallel` | **lang_fix** |
| tgpost_@KZgovernment:25050 | parallel kz+ru | language, no prefix |
| tgpost_@aqorda_resmi:30369 | параллельный kz+ru, разделитель ***** | language, no prefix |
| tgpost_@samrukkazynaofficial:9086 | parallel | language, no prefix |
| tgpost_@atamekenbusiness:30658 | off_topic или other … Язык фактически ru, mixed — ложное срабатывание на имена. | topic boundary + language |
| tgpost_@kursivm:39102 | off_topic (ЧП на железной дороге). Язык фактически ru, mixed — ложное срабатывание на топоним … | topic + language |
| tgpost_@KZgovernment:22898 | ТЭЦ -> tariffs по правилу кодбука; директива-анонс -> +1 … | codebook rule |
| tgpost_@kursivm:40549 | дайджест, в основном off_topic … | topic boundary |
| tgcomment_@kursivm:27590 | boundary: other или off_topic … | topic boundary |

Four test cases from the manual review in §C have no note: @ulysmediatg:21456, @ulysmediatg:20809, @tv24kz_rus:23506, @samrukkazynaofficial:8415.

### A4. Time per document

Method: take the median of the gaps between consecutive `labeled_at` timestamps, after dropping gaps longer than 10 minutes.

| set | gaps kept / dropped | **median s/doc** | IQR | labelling span |
|---|---|---:|---|---|
| recall sample (120) | 113 / 6 | **34** | 15-54 | 2026-09-28 18:23-23:09, 7 sessions, ~ 89 active min |
| gold set (500) | 486 / 13 | **32** | 18-50 | 2026-06-07/08, 14 sessions, ~ 368 active min |

The recall sample includes six rows saved within 3 s (20:59:31-34), which produces three 0-s gaps. One of those six rows, @KZgovernment:22898, carries a full-sentence note, so these timestamps record when rows were saved, not how long each took to label. Dropping the 0-s gaps moves the recall median to 36 s. Either way, labelling speed is the same as on the gold set: about 1.8 documents per minute.

## B. Keyword-gate recall, post-stratified

### B1. Pool sizes, recomputed from raw data

The filter was re-run read-only with the build's own functions (`load_keywords`, `build_matcher`, `build_parent_index`, `detect_language`). The raw fingerprint is `bae0642d868c`. The kept side reconciles: the rebuild keeps 87,601 documents, which is v4 plus the 7 posts the build removed as same-day text duplicates, and no v4 document is missing. The rejected pool reproduces the 2026-09-10 figures exactly: **195,990 documents** that are inside the window, pass min-length, and fail the keyword / parent gate.

| layer | ru | kz | mixed | other | **all lengths** | ru | kz | mixed | other | **10-280 words** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| government | 6,831 | 12,700 | 335 | 647 | **20,513** | 6,596 | 12,274 | 318 | 12 | **19,200** |
| blogger | 22,021 | 4,897 | 422 | 19 | **27,359** | 20,548 | 4,611 | 415 | 6 | **25,580** |
| mass | 127,113 | 18,745 | 1,496 | 764 | **148,118** | 62,398 | 4,279 | 854 | 62 | **67,593** |
| all | 155,965 | 36,342 | 2,253 | 1,430 | **195,990** | 89,542 | 21,164 | 1,587 | 80 | **112,373** |

- **Rejected documents outside 10-280 words:**
  - < 10 words: government 1,004, blogger 688, **mass 80,449 (54.3 % of rejected mass)**.
  - > 280 words: 309, 1,091 and 76.
- **Kept side (v4):** 6,953 / 17,017 / 63,624, of which 5,941 / 14,268 / 34,975 are 10-280 words. v4 also holds 28,585 mass comments under 10 words.
- **Weights vs. the sampling frame:** the sample was drawn from this 10-280 pool after collapsing normalised-text duplicates, which makes the frame at most 3.3 % smaller per cell. The weights below use the full pool, because duplicates are still documents the gate rejected. The 80 `other`-language documents have no sample and are left out of the weights; they are 0.07 % of the pool.

### B2. Per-cell rates

| cell | on-topic k/n | rate | Wilson 95 % | pool N (10-280) | k/n at confidence 3 only |
|---|---:|---:|---|---:|---:|
| government, ru | 3/24 | 12.5 % | 4.3-31.0 | 6,596 | 1/24 |
| government, kz | 2/12 | 16.7 % | 4.7-44.8 | 12,274 | 1/12 |
| government, mixed | 0/4 | 0 % | 0-49.0 | 318 | 0/4 |
| blogger, ru | 6/24 | 25.0 % | 12.0-44.9 | 20,548 | 4/24 |
| blogger, kz | 3/12 | 25.0 % | 8.9-53.2 | 4,611 | 1/12 |
| blogger, mixed | 2/4 | 50.0 % | 15.0-85.0 | 415 | 1/4 |
| mass, ru | 3/24 | 12.5 % | 4.3-31.0 | 62,398 | 0/24 |
| mass, kz | 1/12 | 8.3 % | 1.5-35.4 | 4,279 | 1/12 |
| mass, mixed | 0/4 | 0 % | 0-49.0 | 854 | 0/4 |

### B3. Post-stratified share of on-topic documents in the rejected 10-280-word pool

Share = Σ N_c*p_c / Σ N_c over the 9 cells. Bootstrap: 10,000 draws, stratified within cells, seed 20260929. A cell with 0 on-topic can never resample above 0, so the bootstrap interval is too narrow wherever zero cells carry weight. The Jeffreys column, which puts a Beta(k+½, n-k+½) prior on each cell, is the more honest interval in those cases.

| layer | **conf-2 counted on-topic** | bootstrap 95 % | Jeffreys 95 % | **conf-2 counted off-topic** | bootstrap 95 % | Jeffreys 95 % |
|---|---:|---|---|---:|---|---|
| government | **15.0 %** | 2.9-30.9 | 6.1-33.2 | **6.8 %** | 0.0-18.9 | 2.0-23.4 |
| blogger | **25.4 %** | 11.6-40.7 | 13.8-41.8 | **15.3 %** | 3.8-28.7 | 7.0-30.9 |
| mass | **12.1 %** | 0.5-24.7 | 4.2-28.2 | **0.5 %** | 0.0-1.6 | 0.3-9.5 |
| all | **15.6 %** | 7.8-24.7 | 10.0-26.7 | **5.0 %** | 1.8-8.6 | 3.5-12.6 |

For comparison, the unweighted sample rates are 12.5 %, 27.5 % and 10.0 %.

**The government estimate is inflated by imbalances that language cells cannot see.**

- All 5 government on-topic documents come from institutional channels: @KZgovernment 3 of 4 sampled, @samrukkazynaofficial 2 of 2, @aqorda_resmi 0 of 5.
- The three broadcasters are 0 of 29.
- Broadcasters are 81 % of the 10-280 government pool (15,573 of 19,188) but only 72.5 % of the sample.
- The sampled `kz` cell holds 4 parallel posts. The pool's parallel share (931 of 12,274, 7.6 %) predicts 0.9. P(>= 4 | n = 12) = 1.0 %.

Splitting the cells along either line roughly halves the government share:

| government stratification | share (bootstrap 95 %) | recall (B4 method) |
|---|---|---|
| language only, as specified | 15.0 % (2.9-30.9) | 58.7 % |
| `kz` split into parallel (2/4) and Kazakh-only (0/8) | 6.7 % (2.4-12.2) | 76.0 % (62.7-90.3) |
| broadcaster (0/29) vs. institutional (5/11) | 8.6 % (3.4-13.7) | 71.3 % (58.9-86.6) |

### B4. Gate recall per layer

Method:

- **captured** = gold-set precision x v4 kept documents in the layer. Gold precision is 47/75 = 62.7 % for government, 88/150 = 58.7 % for blogger, 82/275 = 29.8 % for mass.
- **missed** = the B3 share x the full rejected pool of the layer.
- **recall** = captured / (captured + missed).
- The 95 % interval comes from a joint bootstrap over the gold set and the recall sample.

What this rests on:

- **Gold precision comes from 2026-02-01 ... 05-25 and the original 19 channels.** It is applied to all 274 days and to the eight channels added on 2026-09-09, which make up 43 % of the v4 blogger layer.
- **Documents under 10 words were sampled on neither side and are extrapolated.** On the rejected side that is 82,141 documents, 80,449 of them mass; on the kept side, 28,585 mass comments.
- Scenario D below drops everything outside 10-280 words from both sides to show how much that extrapolation matters.

| layer | captured | rejected | missed | **recall (A)** |
|---|---:|---:|---:|---|
| government | 4,357 | 20,513 | 3,068 | **58.7 %** (40.2-88.9) |
| blogger | 9,983 | 27,359 | 6,951 | **59.0 %** (46.7-76.4) |
| mass | 18,972 | 148,118 | 17,890 | **51.5 %** (32.7-95.9) |
| all | 33,312 | 195,990 | 27,909 | **54.4 %** (40.4-75.0) |

Sensitivity (recall, 95 % interval):

| scenario | government | blogger | mass | all |
|---|---|---|---|---|
| **A** base, all lengths | 58.7 (40-89) | 59.0 (47-76) | 51.5 (33-96) | 54.4 (40-75) |
| **B** conf-2 -> off-topic, recall sample only (as requested) | 75.9 (52-100) | 70.5 (56-90) | 96.0 (88-100) | 84.0 (75-93) |
| **C** conf-2 -> off-topic, recall sample *and* gold set | 44.5 (19-100) | 50.1 (33-80) | 90.7 (74-100) | 67.1 (53-85) |
| **D** base, 10-280 words on both sides | 56.5 (38-88) | 56.3 (44-74) | 56.1 (37-97) | 56.2 (45-72) |
| **F** named topics only (on-topic and not `other`-only) | 88.3 (68-100) | 100 (0 of 40 in sample) | 93.3 (81-100) | 94.3 (86-100) |
| A with government sub-stratified (B3) | 71-76 | - | - | - |

How to read the sensitivity rows:

- **B overstates recall.** Most gold on-topic labels are also confidence 2: 35 of 47 government, 51 of 88 blogger, 49 of 82 mass. B demotes conf-2 on the rejected side only; C applies the same rule to both sides and is the consistent comparison.
- **D shows the < 10-word extrapolation does not drive the point estimate.** Dropping it moves recall by 2-5 points per layer, and every layer lands at about 56 %.
- **Gold precision reweighting has little effect.** The gold set under-samples Kazakh government posts (19 of 75, against 72 % of v4). Reweighting gold precision to v4's language mix raises government precision to 69.7 % and government recall in A to 61.2 %. Blogger and mass change by less than 0.5 points.
- **The mass figure is fragile.** Mass recall rests on three confidence-2 Russian comments of 10-19 words. Remove them and mass recall is 91-96 %.

## C. Language-detection diagnostics on v4

Two detectors were written for this check only and are not part of the pipeline. Both call the corpus's own `detect_language` / lingua RU+KK model.

- **Parallel.** The text is split into blocks at blank lines and at *delimiter lines*: non-empty lines with no letters or digits, such as ➖, `*****`, 🔘. A block with >= 20 letters is labelled `kz` or `ru` when lingua gives that language >= 0.70. A post is **parallel** when each language has >= 20 % of the classified letters and the blocks form exactly two contiguous runs (kz...kz then ru...ru, or the reverse). The *loose* count drops the two-run condition.
- **Proper-noun false `mixed`.** Take a `mixed` document, delete the Kazakh-lettered capitalised tokens, and re-run `detect_language`. If it now returns `ru`, the `mixed` label was driven by those names. The **upper bound** deletes every capitalised token containing ә ғ қ ң ө ұ ү і һ. The **lower bound** deletes only mid-sentence capitals and all-caps abbreviations, so sentence-initial Kazakh words such as «Күшті!», «Дұрыс,», «Масқара!» count as real code-switching. Spot checks put the true value between the two bounds. Lower-bound hits are almost all names, most often the party «Әділет», then «Нұротан», «Халық Кеңесі», «Қазақстан».

### C1. Parallel bilingual posts

| layer | docs | **parallel (strict)** | with a delimiter line between the halves | loose |
|---|---:|---:|---:|---:|
| government | 6,953 | **847 (12.2 %)** | 801 | 859 |
| blogger | 17,017 | 2 | 1 | 5 |
| mass | 63,624 | 9 | 2 | 9 |

| channel | parallel | % of the channel's v4 docs |
|---|---:|---:|
| @KZgovernment | **568** | 29.2 % |
| @samrukkazynaofficial | **210** | 79.5 % |
| @aqorda_resmi | 52 | 4.3 % |
| @nationalbankkz | 17 | 8.4 % |
| @qazaqstantv, @tv24kz_kaz, @tv24kz_rus | 0 | 0 |
| non-government (@commentariuskz 2 posts; 9 comments in @zakonkz, @qumash_kz, @atamekenbusiness(_qaz), @ulysmedia) | 11 | < 0.2 % |

The current detector labels **836 of the 858 parallel posts `kz`** and 22 `mixed`; in government it is 830 `kz` and 17 `mixed`. None are labelled `ru`. 854 of the 858 start with the Kazakh half.

How reliable the count is:

- Balance: the Kazakh letter share of parallel posts has median 0.50 and 5th-95th percentile 0.47-0.54, which is what a translation pair looks like. Four government posts fall outside 0.35-0.65. Two of those are false positives: @nationalbankkz:5689 and :5636 are Russian coin announcements with an all-caps Kazakh coin title.
- Misses: 13 government posts not flagged as parallel have a line-level Kazakh share between 0.2 and 0.8. Read by eye, these are Kazakh @samrukkazynaofficial posts containing Russian company names or result lists, not parallel posts.
- The government figure is therefore **~ 845, give or take a handful**.

### C2. Proper-noun false `mixed`

| layer | `mixed` in v4 | proper-noun-driven, lower-upper | share of `mixed` | also parallel |
|---|---:|---:|---:|---:|
| government | 58 | 30-35 | 52-60 % | 17 |
| blogger | 221 | 99-102 | 45-46 % | 1 |
| mass | 596 | 154-239 | 26-40 % | 4 |

In government, **`mixed` is almost never real code-switching.** Of 58, 17 are parallel posts and 28–32 of the rest are Russian text containing Kazakh names, which leaves 9–13 genuine cases. The mechanism is rule (2) of `detect_language`: a confident `ru` becomes `mixed` when Kazakh-specific letters exceed 0.5 % of characters in a text longer than 50 characters. Two or three occurrences of «Қазақстан темір жолы» or «Самрук-Қазына» in a 1,000-character post are enough.

### C3. Government language shares, recomputed

"Recoded" means: parallel posts get their own class, and proper-noun `mixed` becomes `ru` (upper bound; the lower bound moves 4 docs back to `mixed`).

| class | as stored | recoded |
|---|---:|---:|
| kz | 5,037 (**72.4 %**) | 4,207 (**60.5 %**) |
| ru | 1,855 (26.7 %) | 1,887 (27.1 %) |
| **parallel kz+ru** | - | **847 (12.2 %)** |
| mixed | 58 (0.8 %) | 9 (0.1 %) |
| other | 3 | 3 |

| channel | kz | ru | parallel | mixed / other | total |
|---|---:|---:|---:|---:|---:|
| @qazaqstantv | 1,522 | 0 | 0 | 0 | 1,522 |
| @tv24kz_kaz | 1,085 | 2 | 0 | 0 | 1,087 |
| @tv24kz_rus | 3 | 728 | 0 | 1 | 732 |
| @KZgovernment | 778 | 593 | 568 | 5 | 1,944 |
| @aqorda_resmi | 688 | 460 | 52 | 2 | 1,202 |
| @samrukkazynaofficial | 29 | 21 | 210 | 4 | 264 |
| @nationalbankkz | 102 | 83 | 17 | 0 | 202 |

**Does "government 72.4 % Kazakh" hold?** Only as "72.7 % of government documents *contain* Kazakh text" (kz + parallel). As a claim that the layer is *written in Kazakh*:

- Kazakh-only is **60.5 %**.
- A full Russian text is available in **39.3 %** of government documents (ru + parallel), not 26.7 %.
- 62 % of the Kazakh-only documents (2,607 of 4,207) come from the two Kazakh-language broadcaster editions, @qazaqstantv and @tv24kz_kaz.
- Across the four institutional channels the split is kz 1,597 / ru 1,157 / parallel 847.

The language asymmetry between layers is real (mass is 86.6 % ru) but smaller than reported. Parallel posts can also be scored on their Russian half, so a per-language model is not forced to use Kazakh for them.

The same issue reaches the recall sample:

- The 12 sampled government `kz` rows are 8 Kazakh-only rows from the broadcasters (@qazaqstantv 7, @tv24kz_kaz 1), none on-topic, and 4 parallel posts from @aqorda_resmi, @KZgovernment and @samrukkazynaofficial, of which 2 are on-topic.
- 9 of the 12 sampled `mixed` rows are proper-noun-driven even under the lower bound: 4 government, 4 blogger, 1 mass. The annotator's notes flag 3 of them.

### C4. Test cases from manual review

"Now" is the current `detect_language` output. All 11 documents are in the rejected pool; none is in v4.

| doc | expected | stored | **now** | diagnostic verdict |
|---|---|---|---|---|
| @ulysmediatg:21456 | ru | mixed | **mixed** no | proper-noun (both bounds) -> ru |
| @atamekenbusiness:30658 | ru | mixed | **mixed** no | proper-noun (both bounds) -> ru |
| @kursivm:39102 | ru | mixed | **mixed** no | proper-noun (both bounds) -> ru |
| @tv24kz_rus:21239 | ru | mixed | **mixed** no | proper-noun (both bounds) -> ru |
| @ulysmediatg:20809 | ru | mixed | **mixed** no | proper-noun (both bounds) -> ru |
| @tv24kz_rus:23506 | ru | ru | **ru** yes | - |
| @samrukkazynaofficial:8415 | ru | ru | **ru** yes | - |
| @KZgovernment:25050 | parallel | kz | **kz** no | parallel, ➖ delimiter, kz share 0.49 |
| @aqorda_resmi:30369 | parallel | kz | **kz** no | parallel, `*****`, 0.52 |
| @samrukkazynaofficial:9086 | parallel | kz | **kz** no | parallel, 🔘, 0.50 |
| @aqorda_resmi:29547 | parallel | kz | **kz** no | parallel, `****`, 0.48 |

The current detector gets 2 of 11 right. The two diagnostic rules classify all 11 as expected. These 11 were used to calibrate the rules, so this is a consistency check, not a validation.

### C5. Threshold sensitivity (added 2026-09-29)

These figures come from the corrected detector in `scripts/filter_and_annotate.py`, run read-only on v4. A **post** is `parallel` when its Kazakh paragraph blocks hold a set share of the letters in blocks with a detected language. That band was first 0.20-0.80 and was **set to 0.35-0.65 on 2026-09-29**.

Comments use the **same band** (one rule for all texts). A comment whose Kazakh and Russian paragraphs fall in the band is `mixed`, never `parallel`. Moving comments from an earlier 0.20 floor onto the band changed one v4 comment: gold @qumash_kz:2793304 is now `ru`. It is Russian text with a Kazakh place name («Өскемен», «өскеменцы»); lingua read one paragraph as Kazakh, giving a share of 0.25.

Real translations sit close to half and half: 856 of 863 parallel posts have a Kazakh share between 0.40 and 0.60, and the government 1st-99th percentile range is 0.448-0.571.

Tightening the bounds changes almost nothing:

| Kazakh-share bounds | government `parallel` | share of government layer | government Kazakh-only | blogger `parallel` |
|---|---:|---:|---:|---:|
| **0.35-0.65 (rule in force since 2026-09-29)** | **854** | **12.3 %** | **60.4 %** | **3** |
| 0.20-0.80 (first rule) | 859 | 12.4 % | 60.4 % | 4 |
| floor 0.30 or 0.35; ceiling 0.60 or 0.65 | 854 | 12.3 % | 60.4 % | 3 |
| floor 0.30 or 0.35; ceiling 0.70 | 855 | 12.3 % | 60.4 % | 3 |
| floor 0.40; ceiling 0.60 or 0.65 | 854 | 12.3 % | 60.4 % | 2 |
| floor 0.40; ceiling 0.70 | 855 | 12.3 % | 60.4 % | 2 |

- Across all nine floor x ceiling combinations, government `parallel` stays at 854-855 and the Kazakh-only share at 60.4 %.
- The 4-5 government posts that drop out when the bounds tighten are relabelled `ru` (2-3), `mixed` (1) or `kz` (1).
- **The language split does not depend on the exact bounds.**

**With the band in force (0.35-0.65), the government layer is `kz` 4,198 (60.4 %), `ru` 1,883 (27.1 %), `parallel` 854 (12.3 %), `mixed` 15, `other` 3. So 39.4 % of government documents carry a full Russian text.**

Narrowing the band from 0.20-0.80 moved six posts out of `parallel`:
- @aqorda_resmi:29202 (Kazakh share 0.20, a Russian speech quoting a Kazakh proverb) -> `mixed`.
- @nationalbankkz:5689 and :5636 (0.22-0.23, Russian coin announcements with an all-caps Kazakh coin title) -> `ru`.
- @samrukkazynaofficial:9077 (0.67, a Russian results list full of Kazakh names) -> `ru`.
- @kursivm:44072 (blogger, 0.21) -> `ru`.
- @KZgovernment:25152 (0.72) -> `kz`. **Accepted as a known single error of the ceiling (decision, 2026-09-29).** It is a real translation followed by a long Russian list, which pushes the Kazakh share to 0.72.

§C1-C3 used the diagnostic detector, which gave 847 parallel and 60.5 % Kazakh-only. The corrected detector differs in three ways: it ignores Kazakh proper nouns inside paragraph blocks, it drops the rule that the two languages must form two contiguous runs, and it applies the band above.

## D. Government official-only subset

Channels: @KZgovernment, @aqorda_resmi, @nationalbankkz. Window: 274 local days, 2025-12-01 ... 2026-08-31, made up of 196 weekdays and 78 weekend days.

| series | docs | days >= 1 | days >= 3 | weekdays >= 1 / >= 3 (of 196) | weekend >= 1 / >= 3 (of 78) | mean docs, weekday / weekend | longest empty run |
|---|---:|---:|---:|---:|---:|---:|---:|
| all government (7 ch.) | 6,953 | 274 | 271 | 196 / 196 | 78 / 75 | 31.3 / 10.6 | 0 |
| **official-only (3 ch.)** | **3,348** | **259** | **215** | **194 / 188** | **65 / 27** | 15.9 / 3.0 | 2 |
| @KZgovernment | 1,944 | 245 | 170 | 185 / 157 | 60 / 13 | 9.2 / 1.9 | 3 |
| @aqorda_resmi | 1,202 | 169 | 107 | 150 / 98 | 19 / 9 | 5.7 / 1.1 | 7 |
| @nationalbankkz | 202 | 85 | 24 | 81 / 24 | 4 / 0 | 1.0 / 0.1 | 13 |

- **Empty days (15):** 13 Saturdays, plus 2026-05-01 (Fri) and 2026-05-07 (Thu), both public holidays. No Sunday is empty. Every month has 24-31 covered days, the minimum being February.
- **Weekly:** all 39 full weeks have >= 33 docs (median 82).
- **Language (recoded):** kz 1,568, ru 1,136, parallel 637, mixed 7. So 53 % of the subset has Russian text.
- **On-topic volume:** at the gold-set government precision (62.7 %), a typical weekday has about 10 on-topic official docs and a weekend day about 2.

**Viable as a robustness series, but on a weekday or weekly basis, not daily.**

- The weekday series is dense: 188 of 196 days have >= 3 docs.
- Weekends are thin: 27 of 78 have >= 3 docs, and 13 have none. A daily series would be carried mostly by @KZgovernment on weekends.
- @nationalbankkz contributes too little (0.7 docs a day) to matter.
- @samrukkazynaofficial is excluded by definition, and it is 80 % parallel posts.

Recommended form: a weekday-only daily series, or a weekly series, with the lag regression re-run on it. A 7-day daily series needs weekend pooling, such as Sat+Sun+Mon, or explicit missing-day handling.

## E. Requirements for wave 2 (added 2026-09-29)

**The gold set contains no Kazakh-only government document.**

- All 19 gold government documents that the detector labelled `kz` are @samrukkazynaofficial parallel kz+ru posts. The corrected detector labels them `parallel`.
- The full gold government split under the corrected detector is `ru` 53, `parallel` 21, `mixed` 1, `kz` 0 (75 documents).
- The cause is the source of the gold set: it was drawn from v1 (2026-02-01 ... 05-25, the original 19 channels), before @qazaqstantv and @tv24kz_kaz were collected. In v4 those two channels hold 2,607 of the 4,207 Kazakh-only government documents.
- Consequence: the "Kazakh government" cell that the per-language model evaluation depends on cannot be evaluated with the current gold set.

**Requirement:** annotation wave 2 needs a quota of at least **50 Kazakh-only government posts**.

"Kazakh-only" must come from the corrected detector (label `kz` once the `parallel` label exists). Under the v4 labels, the government `kz` cell still contains 840 parallel posts.

**Open design question for the classifier step (recorded, not acted on).** A parallel post contains the same text twice, and the Kazakh half comes first in almost all of them (854 of 858 in the §C1 run). With an input limit of about 256 tokens, the model would see mostly the Kazakh half of a long parallel post. The sentiment of a parallel post would then be scored on Kazakh text even though a full Russian version exists. How to feed parallel posts to the classifier has to be decided before training.

**For the pipeline specification: common-shock events inside the analysis window.** Three political events fall inside the window and can move every layer at once. How the lag regression treats them is decided in the specification. Dates are from official sources; they are not inferred from the data.

| date | event |
|---|---|
| 15 March 2026 | Constitutional referendum |
| 1 July 2026 | New Constitution enters into force; Mazhilis and Senate dissolved |
| 23 August 2026 | Kurultai election, called by presidential decree; day of silence 22 August |

**Code-switching quota: seed (added 2026-10-01).** Read-only scan of v4. No label and no detector rule was changed.

Gold document `a97d8fe6…` (`tgcomment_@atamekenbusiness_qaz:299748`) is Kazakh with Russian words inside its sentences («именно», «качествасы»). The detector labels it `kz`, both in v4 and after the 2026-09-29 correction. Its stored label stays `kz`. To size a code-switching quota for wave 2, v4 was scanned for documents like it.

The rule (a separate script, not part of the pipeline):
- **Candidates:** the 15,269 v4 documents that the corrected detector labels `kz` or `ru` and that contain a Kazakh-specific letter.
- **Kazakh token:** has a Kazakh-specific letter, or is at least 20 times more frequent in Kazakh-only v4 documents than in pure-Russian ones.
- **Russian token:** the reverse frequency test, or a Russian stem with a Kazakh ending whose stem is rare in Kazakh text («качествасы»).
- **Not counted:** proper nouns and the lowercase words that follow them («Қазақстан темір жолы»), quoted spans, hashtags, abbreviations, Latin words, «теңге», and words that are both Russian and Kazakh (я, от, а, с).
- **Flag:** one sentence with at least 2 distinct Kazakh and 2 distinct Russian tokens, or at least 2 sentences with one of each.

| layer | candidates | flagged (`kz` / `ru`) | read | code-switching | estimate |
|---|---:|---:|---:|---:|---:|
| government | 4,531 | 7 (3 / 4) | all 7 | 0 | 0 |
| blogger | 3,548 | 13 (6 / 7) | all 13 | 2 | 2 |
| mass | 7,190 | 140 (134 / 6) | 20 at random | 19 | ~ 133 (107-139) |
| all | 15,269 | 160 | 40 | 21 | ~ 135 |

- The mass estimate is 140 x 19/20. The interval applies the Wilson 95 % interval of 19/20 (76-99 %) to the 140.
- In government and blogger posts the rule mostly finds names of sports and rituals («қазақ күресі», «құда түсу»), Russian glosses in brackets («(основной долг)») and loanwords with Kazakh endings. Real switching there is 0 of 7 and 2 of 13, so no quota comes from those layers.
- The detector labels 134 of the 140 flagged mass comments `kz`. A language cell cannot find them, so wave 2 needs a separate quota.
- The mass hits are concentrated. 82 of the 140 are @zakonkz comments from 23 accounts, and 3 of those accounts wrote 41 of them. Over the whole layer, 66 accounts wrote the 140, and the top 5 wrote 52. With a cap of 1, 2 or 3 documents per account, the pool is 66, 90 or 101 documents.
- The gold set contains 2 flagged documents: a97d8fe6 and @qumash_kz:2793330.

**Requirement (decision 2026-10-01):** annotation wave 2 needs a code-switching quota drawn from the mass comments this rule flags, with a cap of **2 documents per account**, so that the code-switching hypothesis is not tested on the speech of three people. In v4 the pool supports about 90 documents at that cap. Wave 2 is drawn from v5, whose mass layer also contains the comments the keyword gate rejected, so the rule must be re-run on v5 before the draw.

Examples (the switched words in bold):

| doc_id | layer | label | excerpt |
|---|---|---|---|
| tgpost_@financeview:1009 | blogger | ru | «…есть tertius gaudens, **бірі өліп бірі қалсын деп мәз болып отырған** бенефициар.» |

## Verdict

**The keyword gate fails the recall test that was set in advance.** Every layer has at least 4 of 40 rejected documents on-topic, and post-stratified, the gate keeps about 55 % of on-topic documents (54.4 % over all lengths, 56.2 % like-for-like at 10-280 words), far below the 80 % the current design needs. How firm this is depends on the layer. For bloggers it is firm: 11 of 40 are on-topic, 6 of them at confidence 3, and recall stays at 50-59 % under every consistent definition; it rises to 70 % only if confidence-2 labels are demoted on the rejected side alone. Government recall is probably below 80 %, but the language-cell figure overstates the loss: once the sample's excess of institutional channels and parallel posts is corrected, government recall is 71-76 %. Mass is undecided, because it rests on three short confidence-2 comments: recall is 51 % with them and 91-96 % without. **What the gate loses is almost entirely topic `other`** (18 of 20 misses), while recall for the named topics is about 90 % or higher. The dictionary therefore works as a gate for topic-specific series but not for a general economic-discourse index. That supports the design inversion described on 2026-09-10 (a classifier scores the whole in-window pool) for the blogger layer and for any series that includes `other`. The mass layer needs a draw of at least 200 before it can be decided. **The language picture also needs restating.** The government layer is 60.5 % Kazakh-only, not "72.4 % Kazakh": 12.2 % of it is parallel kz+ru posts that the detector labels `kz`, and 39 % of government documents carry a full Russian text. Government `mixed` is mostly Russian text with Kazakh names, as is about half of blogger `mixed`, and the detector gets only 2 of the 11 manual test cases right. **The official-only government series (3,348 docs) is viable as a robustness check on weekdays or weekly**: 188 of 196 weekdays have >= 3 docs and every full week has >= 33. It is not viable as a 7-day daily series, since only 27 of 78 weekend days reach 3 docs. Nothing was fixed; the recall-sample labels are still uncommitted.

## F. Final recall after the codebook v1.1 recheck (2026-10-01)

This is the keyword-gate recall for Chapter 2. It replaces the recall figures in §B3-B4 and in the Verdict. Read-only; computed from the committed labels.

| input | identity |
|---|---|
| recall sample | `data/annotation/filter_rejected_sample_2026-09-10.parquet`, commit 7bd83f9, sha256 `ae541557...de62` |
| gold set | `data/annotation/sample_for_labeling.parquet`, commit 8edec17, sha256 `c25bb1e5...ae86` |
| rejected pools, v4 kept counts | §B1 and §B4, unchanged |

**Result: the keyword gate keeps 60 % of on-topic documents** (59.8 %, 95 % interval 36-81 %) when confidence-2 labels count as on-topic, and **62 %** (62.3 %, 24-91 %) when they count as off-topic on both sides. **Range: 60-62 %.**

### F1. What changed in the labels

- **Recall sample: 19 of 120 on-topic** (was 20). @kapitalkz:17962 moved to `off_topic` under §3.7, so mass is 3/40 (was 4/40). Government 5/40 and blogger 11/40 are the same documents as in §A2.
- The recheck moved @KZgovernment:25050 and :22898 from +1 at confidence 2 to 0 at confidence 3. Of the 19 on-topic documents, 8 are confidence 2 and 11 are confidence 3; in government, 4 of 5 are now confidence 3 (was 2 of 5).
- **Gold set: 214 on-topic** (was 217). Three blogger posts moved to `off_topic`: @halykfinance:4516, @atamekenbusiness_qaz:25918, @vlastkz:22264. Gold precision is now government 47/75, blogger 85/150 (was 88/150), mass 82/275. Of the 214, 133 are confidence 2.
- No on-topic document in either set is confidence 1, so "confidence-2 out" demotes every uncertain label.

### F2. Recall by layer

The method is the one in §B3-B4:
- share = Σ N_c*p_c / Σ N_c over the 9 actor x language cells of the rejected 10-280-word pool (§B1);
- captured = gold precision x v4 kept documents; missed = share x full rejected pool of the layer;
- recall = captured / (captured + missed).

"Conf-2 out" demotes confidence-2 labels on both sides, as in §B4 scenario C.

| layer | on-topic of 40 (conf 3 only) | share, conf-2 in (Wilson 95 %) | **recall, conf-2 in** (95 %) | share, conf-2 out | **recall, conf-2 out** (95 %) | **range** |
|---|---:|---|---|---|---|---|
| government | 5 (4) | 15.0 % (5.9-33.2) | 58.7 % (31.7-82.9) | 13.5 % (5.0-31.5) | 33.4 % (10.3-71.1) | **33-59 %** |
| blogger | 11 (6) | 25.4 % (13.8-42.1) | 58.1 % (39.9-76.4) | 15.3 % (6.8-30.9) | 47.2 % (22.2-75.7) | **47-58 %** |
| mass | 3 (1) | 8.2 % (2.5-24.1) | 60.9 % (27.6-88.1) | 0.5 % (0.0-13.0) | 90.7 % (18.0-99.8) | **61-91 %** |
| **all** | **19 (11) of 120** | 11.3 % (5.0-23.5) | **59.8 % (36.2-81.0)** | 4.0 % (1.0-13.9) | **62.3 % (23.8-90.5)** | **60-62 %** |

Intervals:
- The per-cell rates are as in §B2, except mass, ru, now 2/24 (8.3 %, Wilson 2.3-25.8).
- The layer and overall share intervals are Wilson intervals at the Kish effective sample size, n_eff = 1 / Σ (W_c² / n_c): 26 for government, 34 for blogger, 28 for mass and 46 overall.
- The recall interval combines the 97.5 % Wilson intervals of gold precision and of the share at their unfavourable ends, so it covers at least 95 % (Bonferroni).
- The "all" row uses gold precision post-stratified by v4 kept documents per layer: 37.6 % with confidence-2 in, 14.6 % with it out.

### F3. How to read it

- **The overall figure hardly moves with the confidence-2 rule (60-62 %), but the layers move in opposite directions.** Dropping confidence-2 labels lowers government and blogger recall and raises mass recall. The overall figure is dominated by mass, whose rejected pool is 148,118 of 195,990.
- **Government falls to 33 % with confidence-2 out** because gold precision falls from 47/75 to 15/75: 32 of the 47 gold government on-topic labels are confidence 2, while 4 of the 5 rejected government on-topic labels are confidence 3. Split as in §B3 (parallel vs. Kazakh-only, or broadcaster vs. institutional), government recall with confidence-2 in stays 71-76 %, because the five documents are the same.
- **Blogger is firm:** 47-58 %, and 6 of its 11 rejected on-topic posts are confidence 3.
- **Mass is still undecided.** It rests on 3 of 40 documents, 2 of them confidence 2. The screen set in advance (>= 4 of 40 on-topic refutes the gate for a layer, §A1) is now met by government (5; 4 at confidence 3) and blogger (11; 6), but not by mass (3; 1). A second mass draw of at least 200 is still needed before the mass figure is quoted on its own.
- **Like-for-like at 10-280 words on both sides** (§B4 scenario D): 59.8 % (40.5-77.7) with confidence-2 in, 55.4 % (26.5-82.0) with it out. The extrapolation to documents under 10 words does not drive the result.
- **Pools as §B1, not as v5.** Corpus v5 (built 2026-10-01) also removes same-day duplicate posts from the rejected side: 491 in the window, 489 of them government (20,024 instead of 20,513). §B1 kept the duplicates on purpose, and this section follows it. With v5's pools, government recall is 59.3 % instead of 58.7 % (33.9 % instead of 33.4 % with confidence-2 out), and the overall figure moves by at most 0.2 points.
- **Demoting confidence 2 on the recall side only** (§B4 scenario B) gives 81.0 %. It is not a valid comparison, because the gold side keeps its confidence-2 labels.
- Against §B4 (54.4 %), the overall rise to 59.8 % comes from mass (51.5 -> 60.9 %) after @kapitalkz:17962 left the on-topic set. Government is unchanged at 58.7 %; blogger moves from 59.0 to 58.1 % with the three gold posts.

**For Chapter 2:** keyword-gate recall is **60 %** (59.8 %; 95 % interval 36-81 %), and **60-62 %** depending on how confidence-2 labels are counted. By layer it is government 33-59 %, blogger 47-58 % and mass 61-91 %; the mass figure rests on 3 documents. The gate misses the 80 % the current design needs overall and in the government and blogger layers under both counting rules; mass reaches it only with confidence-2 labels counted off-topic (91 %).

## Errata (2026-10-05)

Appended after the fact audit of 2026-10-04 (`docs/FACT_AUDIT_2026-10-04.md`). The text above stays as committed; each item names the lines it corrects.

**E1. "The original 19 channels" (lines 162 and 355).** v1 (`data/filtered/all_documents.parquet`) has **21** channels, among them @qazaqstantv (71 documents, from 2026-05-10) and @tv24kz_kaz (60, from 2026-05-14). 19 is the number of channels in the gold *sample* (`sampling_report.json` `channels.distinct_channels`). Both channels are in v1, but the gold sampler drew none of their documents. Line 162 should read "...and the 19 of v1's 21 channels that the gold sample reached".

**E2. Why gold has no government document from the broadcasters (line 355).** Line 355 says the two channels had not yet been collected. They had been collected; the gold sampler caused the gap. Checked on 2026-10-05 against v1 with the committed sampler (`build_annotation_sample.py`, day basis `utc`, seed 42), reproduced in memory, with nothing written:
- The `government_kz` target is round(0.25 x 75) = 19. `select_by_day_roundrobin` sorts the stratum's days and takes at most one document per day per pass, so the 19 picks end on day 19 of 48.
- Days 1-19 (2026-02-27 ... 04-21, UTC) hold eligible documents of @samrukkazynaofficial only, 23 of them. Every other channel's first eligible day is later: @KZgovernment 04-24, @qazaqstantv 05-10, @aqorda_resmi 05-14, @tv24kz_kaz 05-14.
- These start days follow from the wave-1 500-post limit. The oldest posts that wave 1 reached were 04-23, 05-09, 05-13 and 05-13, all marked TRUNCATED (`TRUNCATION_CHECK_2026-08-31.md:111-131`). The low-volume @samrukkazynaofficial reached back to 02-25.
- The outcome does not depend on the seed: all 200 seeds tried give 19 of 19 from @samrukkazynaofficial. The reproduction with seed 42 equals the gold set: 500 of 500 doc_ids, and `government_kz` 19 of 19, on days 1-19.
- The 261 eligible documents on days 20-48 have π = 0, as `CLASSIFIER_PRECHECK_2026-10-01.md` D6 records.

Result: the hypothesis is **confirmed, with one correction**. Besides @qazaqstantv and @tv24kz_kaz, @KZgovernment and @aqorda_resmi also have no eligible document in those 19 days, for the same reason.

<details><summary>Eligible v1 <code>government_kz</code> documents per channel x UTC day (old detector; 284 documents, 48 days)</summary>

| # | day (UTC) | @samrukkazynaofficial | @KZgovernment | @qazaqstantv | @aqorda_resmi | @tv24kz_kaz |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 2026-02-27 | 2 | - | - | - | - |
| 2 | 2026-03-02 | 1 | - | - | - | - |
| 3 | 2026-03-03 | 1 | - | - | - | - |
| 4 | 2026-03-06 | 1 | - | - | - | - |
| 5 | 2026-03-11 | 1 | - | - | - | - |
| 6 | 2026-03-12 | 2 | - | - | - | - |
| 7 | 2026-03-13 | 1 | - | - | - | - |
| 8 | 2026-03-30 | 1 | - | - | - | - |
| 9 | 2026-03-31 | 1 | - | - | - | - |
| 10 | 2026-04-06 | 1 | - | - | - | - |
| 11 | 2026-04-07 | 2 | - | - | - | - |
| 12 | 2026-04-08 | 1 | - | - | - | - |
| 13 | 2026-04-09 | 2 | - | - | - | - |
| 14 | 2026-04-10 | 1 | - | - | - | - |
| 15 | 2026-04-11 | 1 | - | - | - | - |
| 16 | 2026-04-14 | 1 | - | - | - | - |
| 17 | 2026-04-15 | 1 | - | - | - | - |
| 18 | 2026-04-16 | 1 | - | - | - | - |
| 19 | 2026-04-21 (last day reached) | 1 | - | - | - | - |
| 20 | 2026-04-22 | 1 | - | - | - | - |
| 21 | 2026-04-23 | 1 | - | - | - | - |
| 22 | 2026-04-24 | 2 | 3 | - | - | - |
| 23 | 2026-04-25 | - | 1 | - | - | - |
| 24 | 2026-04-27 | 1 | 1 | - | - | - |
| 25 | 2026-04-28 | - | 11 | - | - | - |
| 26 | 2026-04-29 | 2 | 2 | - | - | - |
| 27 | 2026-04-30 | 1 | - | - | - | - |
| 28 | 2026-05-03 | 1 | 1 | - | - | - |
| 29 | 2026-05-04 | 1 | 3 | - | - | - |
| 30 | 2026-05-05 | 3 | 14 | - | - | - |
| 31 | 2026-05-06 | 1 | 2 | - | - | - |
| 32 | 2026-05-09 | 1 | - | - | - | - |
| 33 | 2026-05-10 | - | 1 | 1 | - | - |
| 34 | 2026-05-11 | - | 2 | 2 | - | - |
| 35 | 2026-05-12 | 1 | 11 | 7 | - | - |
| 36 | 2026-05-13 | - | 3 | 6 | - | - |
| 37 | 2026-05-14 | 2 | 1 | 12 | 12 | 9 |
| 38 | 2026-05-15 | - | 2 | 4 | 7 | 7 |
| 39 | 2026-05-16 | - | 1 | - | - | 3 |
| 40 | 2026-05-17 | - | 1 | 3 | - | 2 |
| 41 | 2026-05-18 | 1 | 2 | 5 | 3 | 2 |
| 42 | 2026-05-19 | 1 | 6 | 5 | 10 | 6 |
| 43 | 2026-05-20 | - | 2 | 9 | 10 | 3 |
| 44 | 2026-05-21 | - | - | 4 | 2 | 2 |
| 45 | 2026-05-22 | - | 5 | 2 | 2 | 3 |
| 46 | 2026-05-23 | - | 2 | 4 | 1 | 1 |
| 47 | 2026-05-24 | - | - | 3 | - | - |
| 48 | 2026-05-25 | - | 1 | 4 | 2 | 5 |
| | **total** | 43 | 78 | 71 | 49 | 43 |

</details>

**E3. «ТЭЦ -> tariffs по правилу кодбука» (lines 32 and 73).** Neither codebook v1.0 (2026-05-30) nor v1.1 contains a rule that heat or ТЭЦ belongs to `tariffs`. Its §4 `tariffs` row reads «Тарифы ЖКХ, коммунальные услуги, мораторий, утилитарные платежи». The topic of @KZgovernment:22898 is the annotator's judgement, not an application of a written rule. The rule is to be written into the codebook before wave 2. The note stored in the recall parquet is left unchanged.

**E4. Keyword-gate precision (line 461).** The repository's overall figure is 37.6 %: gold precision per layer (47/75, 85/150, 82/275), post-stratified by v4 kept documents per layer.
- It is an approximate weighted estimate. Within a layer every gold document counts with the same weight N_h/n_h, while the exact gold inclusion probabilities are unequal: π_i = m_d/c_d ranges 165x in `mass_ru`, and `government_kz` has zeros (CLASSIFIER_PRECHECK D6).
- The unweighted 214/500 = 42.8 % is the on-topic share of the gold sample, not an estimate of the gate's precision. No document in the repository cites it as precision (grep, 2026-10-05).
- The repository's other weighted figure, 0.363 (Frame G, exact π; `RELEVANCE_CLASSIFIER_V0_2026-10-01.md` §C2.13), covers a different population: v1's eligible 10-280-word documents with π > 0.

**E5. Detector of the §E scan (lines 372-396).** `FACT_AUDIT_2026-10-04.md` 9b names `66885f9`; the scan in fact used the detector of `7ca9cf8`. The 2026-09-29 detector correction is two commits, ten minutes apart, both on that day:
- `66885f9` (2026-09-29 04:52 +05:00): the label `parallel` for posts, band 0.35-0.65, and the proper-noun rule. Comments kept a separate floor of 0.20 for `mixed`.
- `7ca9cf8` (2026-09-29 05:02 +05:00): one band 0.35-0.65 for posts and comments (post -> `parallel`, comment -> `mixed`); the 0.20 floor removed.

The scan ran from a separate script on 2026-10-01 at 04:07-04:11 (+05:00), with HEAD at `7bd83f9`. `scripts/filter_and_annotate.py` did not change between `7ca9cf8` and `7bd83f9`, and later commits (`5503119`, `2bccd3b`) did not change detection. v5 carries these labels: on all 15,269 scan candidates they equal the labels the scan used.

**E6. What the scan says about the detector (line 392).**
- The scan considers only documents labelled `kz` or `ru`, so every flag is `kz` or `ru` by construction. The 134 / 6 split describes the candidate set; it is not a finding about the detector.
- What the scan does show: of the 20 flagged mass comments read at random, 19 switch codes inside a sentence (line 387), and each of them carries a monolingual label. The detector labels intra-sentence code-switching as monolingual.
- What it does not show: the share of all code-switching that the detector misses. Documents the detector labels `mixed` were never scanned.
- The finding holds for mass comments only. Among government and blogger posts the flags are mostly not switching: 0 of 7 and 2 of 13.
- "A language cell cannot find them" stands, so the separate quota stands.
