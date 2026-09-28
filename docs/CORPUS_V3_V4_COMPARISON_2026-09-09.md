# Corpus v3 -> v4 comparison

**v3** `data/filtered/all_documents_v3.parquet`: 69,747 documents, build run `2026-09-08_223336_372643`, input fingerprint `e784db858686` (56 files, 276,604 rows).
**v4** `data/filtered/all_documents_v4.parquet`: 87,594 documents, build run `2026-09-09_163220_a7f364`, input fingerprint `bae0642d868c` (72 files, 335,336 rows).

Same window (2025-12-01 ... 2026-08-31, 274 local Astana days), same rules, same 17-column schema, same keyword dictionary (95 ru / 67 kz keys). **The only difference between the two corpora is eight Telegram channels added to `data/sources.json` on 2026-09-09 and collected the same day.** `COLLECTION_END` moved 2026-09-06 -> 2026-09-09; the analysis window did not move.

The eight: five carrying the new `subtype: independent_media` - `@Zanamiviehali`, `@bessimptomno`, `@ulysmediatg`, `@orda_kz`, `@ulysmedia` - and three `authored_analyst` - `@financeview`, `@baidildinovoil`, `@qarzhylyq_sauat`. All are in the `bloggers` block, so their **posts** join the blogger layer and their **comments** join the mass layer.

---

## 1. Funnel

| stage | v3 | **v4** | v3 retained | v4 retained |
|---|---:|---:|---:|---:|
| raw rows read | 276,604 | 335,336 | | |
| - news reference posts (`news_source`) | -29,249 | -29,249 | | |
| **content documents** | **247,355** | **306,087** | | |
| - min-length (`MIN_CHARS=10`) | -12,787 | -14,690 | 94.8 % | **95.2 %** |
| **after min-length** | **234,568** | **291,397** | | |
| - keyword / parent-topic filter | -163,272 | -201,413 | 30.4 % | **30.9 %** |
| **after keyword filter** | **71,296** | **89,984** | | |
| - dedup by `(source, source_id)` | -0 | -0 | | |
| - dedup by text hash (posts, within channel+day) | -3 | -7 | | |
| **after dedup** | **71,293** | **89,977** | | |
| - analysis-window filter | -1,546 | -2,383 | | |
| **final corpus** | **69,747** | **87,594** | | |

Retention is flat at both gates - 94.8 -> 95.2 % and 30.4 -> 30.9 %. The filter behaves the same on 24 % more input, so the growth is input, not rule drift. Nothing hit `MAX_CHARS=20000`, no unparseable dates, no orphan comments, and the `news_source` reference count is identical because none of the eight is a news-section channel.

The larger window-filter loss (1,546 -> 2,383) is arithmetic, not a change of rule: `COLLECTION_END` now overshoots the analysis window by three more days, so more collected documents fall outside it by design.

---

## 2. v4 is exactly v3 plus the eight channels

This was verified two independent ways, because "same rules, more channels" is a claim worth proving rather than asserting.

**Document-level.** Joining on `doc_id_v3` (`tgpost_`/`tgcomment_` + `source_id`): **0 of v3's 69,747 documents are absent from v4**, and all 17,847 v4-only documents belong to the eight new channels. No v3 document was displaced, re-deduplicated, or re-labelled.

**Whole-pipeline.** Running the filter on the eight new channels *in isolation* (16 files, fingerprint `9ae076ff1ce8`, run `2026-09-09_160828_548b1f`) yields 17,847 documents - blogger 7,310, mass 10,537, government 0. Every total reconciles to the unit:

| | v3 | + isolated new 8 | = | **v4 actual** |
|---|---:|---:|---|---:|
| total | 69,747 | 17,847 | 87,594 | **87,594** |
| government | 6,953 | 0 | 6,953 | **6,953** |
| blogger | 9,707 | 7,310 | 17,017 | **17,017** |
| mass | 53,087 | 10,537 | 63,624 | **63,624** |
| text-hash dedup removals | 3 | 4 | 7 | **7** |

The government layer is byte-for-byte the same size it was, which is the check that matters most: no government channel was touched, and S_gov(t) is unchanged between v3 and v4.

---

## 3. Documents after filter, per new channel

| channel | subtype | blogger (posts) | mass (comments) | **total** | % of v4 |
|---|---|---:|---:|---:|---:|
| `@Zanamiviehali` | independent_media | 480 | **6,098** | **6,578** | 7.5 % |
| `@bessimptomno` | independent_media | **2,223** | 1,564 | 3,787 | 4.3 % |
| `@ulysmediatg` | independent_media | 1,466 | 1,374 | 2,840 | 3.2 % |
| `@ulysmedia` | independent_media | 1,152 | 459 | 1,611 | 1.8 % |
| `@orda_kz` | independent_media | 1,519 | **0** | 1,519 | 1.7 % |
| `@qarzhylyq_sauat` | authored_analyst | 198 | 608 | 806 | 0.9 % |
| `@financeview` | authored_analyst | 58 | 434 | 492 | 0.6 % |
| `@baidildinovoil` | authored_analyst | 214 | **0** | 214 | 0.2 % |
| **total** | | **7,310** | **10,537** | **17,847** | **20.4 %** |

The two zero-comment channels are the two with no discussion group - `@orda_kz` (comments closed) and `@baidildinovoil` (comments closed, discovered at collection). They contribute to the blogger layer only.

`@Zanamiviehali` is lopsided the other way: 480 posts against 6,098 comments, ~13 comments per surviving post. It is a mass-layer source that happens to sit in the blogger block.

---

## 4. Blogger layer, before and after

**9,707 -> 17,017 documents, +75.3 %.** This is the layer the addition was aimed at, and it is now the second-largest layer rather than the smallest.

| channel | v3 | v4 | Δ | share of v4 blogger |
|---|---:|---:|---:|---:|
| `@bessimptomno` | 0 | **2,223** | +2,223 | **13.1 %** |
| @kursivm | 2,009 | 2,009 | 0 | 11.8 % |
| @atamekenbusiness | 1,843 | 1,843 | 0 | 10.8 % |
| @commentariuskz | 1,569 | 1,569 | 0 | 9.2 % |
| `@orda_kz` | 0 | **1,519** | +1,519 | **8.9 %** |
| `@ulysmediatg` | 0 | **1,466** | +1,466 | **8.6 %** |
| @atamekenbusiness_qaz | 1,338 | 1,338 | 0 | 7.9 % |
| `@ulysmedia` | 0 | **1,152** | +1,152 | **6.8 %** |
| @tengenomika | 975 | 975 | 0 | 5.7 % |
| @kapitalkz | 712 | 712 | 0 | 4.2 % |
| `@Zanamiviehali` | 0 | **480** | +480 | 2.8 % |
| @halykfinance | 411 | 411 | 0 | 2.4 % |
| @vlastkz | 348 | 348 | 0 | 2.0 % |
| @ForbesKaz | 288 | 288 | 0 | 1.7 % |
| @manualanomics | 214 | 214 | 0 | 1.3 % |
| `@baidildinovoil` | 0 | **214** | +214 | 1.3 % |
| `@qarzhylyq_sauat` | 0 | **198** | +198 | 1.2 % |
| `@financeview` | 0 | **58** | +58 | 0.3 % |

Every pre-existing channel is unchanged to the document. The new channels are **43.0 %** of the v4 blogger layer; the five `independent_media` outlets alone are **40.2 %**.

**`@orda_kz` is 1,519 of 17,017 = 8.93 % of the blogger layer** - the fifth-largest contributor, from a channel that stopped publishing on 2026-08-31. Its monthly counts are flat across the window (204 / 142 / 115 / 187 / 183 / 175 / 224 / 161 / 128), so it is not a late-window artefact; it is nine months of an outlet that no longer exists. Nothing further can ever be collected from it.

**Daily coverage improves.** Blogger documents per day: minimum 1 -> **7**, median 44 -> **74**, still 274/274 days covered. The thinnest blogger days in v3 were the ones most likely to make a daily series unstable; the floor has risen sevenfold.

---

## 5. Mass layer: what the comments-open additions contribute

**53,087 -> 63,624 documents, +19.8 %**, all of it from six channels:

| channel | mass documents | % of v4 mass layer |
|---|---:|---:|
| `@Zanamiviehali` | 6,098 | 9.6 % |
| `@bessimptomno` | 1,564 | 2.5 % |
| `@ulysmediatg` | 1,374 | 2.2 % |
| `@qarzhylyq_sauat` | 608 | 1.0 % |
| `@ulysmedia` | 459 | 0.7 % |
| `@financeview` | 434 | 0.7 % |
| **total** | **10,537** | **16.6 %** |

**The concentration problem eases but does not go away.** `@zakonkz` + `@qumash_kz` were 58.1 % of the v3 mass layer; in v4 they are **48.5 %** - below half for the first time. Their absolute count is unchanged at 30,839; the denominator grew. Mass documents per day: minimum 4 -> **21**, median 204 -> **248**.

That is a real improvement in the breadth of the mass layer, and it should be read with the caveat in §7 attached.

---

## 6. Keyword pass rate: new channels vs the existing blogger layer

**This measures the filter's retention, not its precision.** None of the 500 annotated documents comes from a new channel (they did not exist when the sample was drawn), so the 56.6 % `off_topic` rate measured on the gold set says nothing about these eight. What follows is the share of raw, min-length-passing documents that the keyword / parent-topic filter kept.

| group | posts kept | posts rate | comments kept | comments rate |
|---|---:|---:|---:|---:|
| **new 8 channels** | 7,310 / 21,661 | **33.7 %** | 10,537 / 35,168 | **30.0 %** |
| existing blogger channels | 9,707 / 23,974 | **40.5 %** | 18,668 / 40,676 | **45.9 %** |

Per channel, the new eight:

| channel | posts rate | comments rate |
|---|---:|---:|
| `@qarzhylyq_sauat` | 65.3 % | 68.3 % |
| `@financeview` | 55.2 % | 61.0 % |
| `@baidildinovoil` | 51.3 % | - |
| `@orda_kz` | 36.6 % | - |
| `@bessimptomno` | 35.9 % | 36.2 % |
| `@Zanamiviehali` | 30.4 % | 29.0 % |
| `@ulysmediatg` | 30.3 % | 21.1 % |
| `@ulysmedia` | 28.2 % | 27.6 % |

**The two groups split exactly along the line one would predict.** The three `authored_analyst` channels - narrow, economics-first, personally written - pass at 51-65 %, comparable to the best of the existing blogger layer (@tengenomika 87.5 %, @manualanomics 94.3 %, @KZgovernment 62.0 %). The five `independent_media` outlets pass at 28-37 %, close to general news channels (@zakonkz 31.6 %, @kursivm 27.3 %) - because that is what they are: general-interest editorial outlets whose economic coverage is a fraction of their output.

So the new material is, on this proxy, **somewhat less on-topic than the existing blogger layer** (33.7 % vs 40.5 % on posts, and a wider gap on comments). Since the keyword filter's measured precision on the gold set is only ~43 % to begin with, a lower pass rate here is not evidence that the surviving documents are worse - it may equally mean the filter is discarding more aggressively where there is more to discard. **Nothing in this table can settle that.** Annotating a sample drawn from the new channels is the only way to know, and none exists yet.

---

## 7. A structural caveat: `@ulysmediatg` enters the mass layer part-way

The v1->v3 comparison recorded five channels whose comments begin part-way through the window because their discussion group was attached late. **`@ulysmediatg` is a sixth, and the most abrupt of them.** Raw comments per month:

| | 25-12 | 26-01 | 26-02 | 26-03 | 26-04 | 26-05 | 26-06 | 26-07 | 26-08 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `@ulysmediatg` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 166 | **5,488** |

Its filtered mass contribution is 0 for eight months, 22 in July, **1,352 in August**. The other five comments-open additions carry comments across the whole window and introduce no such discontinuity.

**This single channel is most of the August anomaly in the monthly table below.** Updated list of channels that enter the mass layer part-way through the window:

| channel | comments first available |
|---|---|
| @atamekenbusiness | 2026-02 |
| @ForbesKaz | 2026-04 |
| @tv24kz_kaz, @tv24kz_rus | 2026-05 |
| **`@ulysmediatg`** | **2026-07** |
| @qazaqstantv | 2026-08 |

Any month-over-month statement about the mass layer must control for six entrants now, not five.

---

## 8. Per month

| month | v3 | **v4** | Δ | growth |
|---|---:|---:|---:|---:|
| 2025-12 | 8,582 | 9,808 | +1,226 | +14.3 % |
| 2026-01 | 7,645 | 9,556 | +1,911 | +25.0 % |
| 2026-02 | 8,835 | 10,751 | +1,916 | +21.7 % |
| 2026-03 | 7,251 | 8,814 | +1,563 | +21.6 % |
| 2026-04 | 8,480 | 10,511 | +2,031 | +24.0 % |
| 2026-05 | 6,663 | 8,501 | +1,838 | +27.6 % |
| 2026-06 | 8,226 | 10,452 | +2,226 | +27.1 % |
| 2026-07 | 7,579 | 9,462 | +1,883 | +24.8 % |
| 2026-08 | 6,486 | **9,739** | +3,253 | **+50.2 %** |
| **total** | **69,747** | **87,594** | **+17,847** | **+25.6 %** |

Growth is even at +21 to +28 % for eight of nine months. **August's +50.2 % is not a real jump in discourse volume** - 1,352 of the extra 3,253 documents are `@ulysmediatg` comments that exist only because its discussion group opened in July (§7). Net of that channel, August grows +29.3 %, in line with the rest.

All 274 local days remain covered in every layer; no day is empty in v4, as none was in v3.

---

## 9. Language

| | v3 | **v4** |
|---|---:|---:|
| ru | 55,904 (80.2 %) | 70,794 (**80.8 %**) |
| kz | 13,010 (18.7 %) | 15,683 (**17.9 %**) |
| mixed | 638 (0.9 %) | 875 (1.0 %) |
| other | 195 (0.3 %) | 242 (0.3 %) |

The new material is 83.4 % Russian and 15.0 % Kazakh, so the corpus-wide Kazakh share **falls** by 0.8 pp. Per layer:

| layer | ru | kz | mixed |
|---|---:|---:|---:|
| government (unchanged) | 1,855 (26.7 %) | 5,037 (72.4 %)† | 58 (0.8 %) |
| blogger | 14,079 (82.7 %) | 2,716 (16.0 %) | 221 (1.3 %) |
| mass | 54,860 (86.2 %) | 7,930 (12.5 %) | 596 (0.9 %) |

† The table shows the detector's labels. The government `kz` count includes 830 parallel kz+ru posts. For the measured split see [RECALL_CHECK_2026-09-29.md](RECALL_CHECK_2026-09-29.md) §C3.

The blogger layer's Kazakh share rises 14.1 % -> 16.0 %, mostly from `@ulysmedia` and `@qarzhylyq_sauat`. **The core asymmetry is untouched: government remains 60.5 % Kazakh-only (plus 12.2 % parallel kz+ru; about 39 % of government documents carry a full Russian text), while mass is 86.2 % Russian.** *(Corrected 2026-09-29. This sentence previously read "72.4 % Kazakh", which is the detector's `kz` count including parallel posts; see [RECALL_CHECK_2026-09-29.md](RECALL_CHECK_2026-09-29.md) §C3.)* So the per-language model evaluation argued for in the v1->v3 comparison §10 remains mandatory and unaffected by this build.

---

## 10. Annotated documents via `doc_id_v3`

**496 of 500 resolve against v4 - identical to v3**, layer for layer: government 75/75, blogger 148/150, mass 273/275.

The same four documents are absent, for the same reason as in v3 (`Halyk Finance` brand-key removal, finding 33), and nothing about this build changed them:

| doc_id_v3 | kind |
|---|---|
| `tgpost_@halykfinance:4639` | post, matched the removed brand key only |
| `tgpost_@halykfinance:4438` | post, same |
| `tgcomment_@halykfinance:1618` | comment, parent `4558` is itself gone |
| `tgcomment_@halykfinance:1906` | comment, parent `4639` is the first row here |

**The gold set covers a shrinking fraction of the corpus.** It was drawn over 2026-02-01 ... 05-25 from v1, and it now describes 496 documents out of 87,594 - **0.57 %**, down from 0.71 % of v3. Its 114 days are 41.6 % of the window, and it contains **no** document from any of the eight new channels, which are 20.4 % of v4. For annotation wave 2 this is now three corrections, not two: the sub-period, the deliberate stratification, and an entire fifth of the corpus that has never been sampled at all.

---

## 11. Everything that got smaller

**No document count fell.** v3 ⊂ v4 exactly (§2): every channel, layer, language and month is the same size or larger, and no v3 document is missing from v4.

What fell is **shares**, all of them mechanically, because the denominator grew:

| | v3 | v4 |
|---|---:|---:|
| government share of corpus | 10.0 % | **7.9 %** |
| mass share of corpus | 76.1 % | 72.6 % |
| blogger share of corpus | 13.9 % | **19.4 %** (rose) |
| kz share of corpus | 18.7 % | 17.9 % |
| `@zakonkz`+`@qumash_kz` share of mass layer | 58.1 % | **48.5 %** |
| gold set as share of corpus | 0.71 % | 0.57 % |

Two of these matter for interpretation:

- **Government fell from 10.0 % to 7.9 % of the corpus while holding exactly 6,953 documents.** S_gov(t) is unchanged; its weight in any corpus-level aggregate is not. Anything that pools layers without weighting them will now under-represent government relative to v3.
- **The blogger layer is a different object than it was.** It is 75 % larger, 43 % new material, and its composition shifted from business media towards general-interest independent outlets. A blogger-layer series computed on v4 is not comparable to the same series computed on v3, and the `subtype=independent_media` label exists precisely so the regression can be run with and without those five channels.

---

## 12. What v4 is, and what it is not

v4 is v3 with the independent-media and authored-analyst additions folded in: 87,594 documents, 274 days, every layer populated every day, blogger up 75 %, mass concentration down from 58.1 % to 48.5 %, government untouched.

Everything the v1->v3 comparison said about **relevance** still holds, and one part of it is now weaker. The keyword filter's precision on the gold set is ~43 %, with 56.6 % of annotated documents `off_topic` and a strong layer skew (70.2 % off-topic for mass against 37.3 % for government). v4 adds 17,847 documents whose on-topic rate has **never been measured**, drawn from channels whose keyword pass rate is *below* the existing blogger layer's. The corpus got bigger and broader; it did not get cleaner, and the fraction of it covered by annotation fell.

v4 is the right corpus to filter and sample *from*. It is not yet a corpus to model on - and the honest next step is an annotation wave drawn from v4 over all 274 days, including the fifth of it that no annotator has ever seen.

---

## Provenance

| | |
|---|---|
| v4 build run | `2026-09-09_163220_a7f364` |
| v4 input fingerprint | `bae0642d868c` (72 files, 335,336 rows) |
| v4 sha256 | `3a8f05bb0b61748172e9b7bb9e560e9913cf9c5f1e0b1a63e7f7aa8ee9c1b305` |
| v4 dry run (identical figures) | `2026-09-09_155358_ff0221` |
| isolated new-8 control run | `2026-09-09_160828_548b1f`, fingerprint `9ae076ff1ce8` |
| v3 sha256, before **and** after this build | `303ad3ba34443e08f8e0a6f466c6e16d5a89b63b5a86d5a36cd968217fbfdbca` (unchanged) |
| v2 sha256 | `58f0d3075ddb75581ecb638b7c8f51220a726a1ef887f805e9c77ecfd7e577d0` (unchanged) |
| v1 sha256 | `5b24b8ceccbf47e6ec9e51a6f330dced4e061c7d756b9d1b9e9db115ac9f048e` (unchanged) |
| raw layer | Telegram only, 103,060 posts / 232,276 comments after the 2026-09-09 collection of the eight channels |
| collection window | 2025-11-30 ... 2026-09-09 (`COLLECTION_END` raised from 2026-09-06 on 2026-09-09) |
| analysis window | 2025-12-01 ... 2026-08-31, 274 local Astana days - **unchanged** |
| related | `docs/CORPUS_V1_V3_COMPARISON_2026-09-08.md`, `data/filtered/README.md`, `data/sources.json` |

v1, v2 and v3 were verified by sha256 before and after the build and are byte-identical. No frozen corpus was read for writing, and `filter_and_annotate.py` refuses to overwrite existing outputs without `--force`, which was not used.
