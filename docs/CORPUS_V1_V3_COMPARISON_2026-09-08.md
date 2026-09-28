# Corpus v1 -> v3 comparison

**v1** `data/filtered/all_documents.parquet`: 8,869 documents, window 2026-02-01 ... 2026-05-25 (114 days), built 2026-05-29, frozen.
**v3** `data/filtered/all_documents_v3.parquet`: 69,747 documents, window 2025-12-01 ... 2026-08-31 (274 local days), build run `2026-09-08_223336_372643`, input fingerprint `e784db858686`.

v1 predates run identity (audit finding 30), so it carries no input fingerprint or file list. Its raw layer cannot be reconstructed from the report; v3's can.

---

## 1. Funnel, v1 vs v3

**The two are not directly comparable at the input stage.** Three things changed at once:

1. **Window.** v1's analysis window was 114 days; v3's is 274. v1's *collection* window ran 2025-12-01 ... 2026-05-25 (176 days); v3's runs 2025-11-30 ... 2026-09-06 (281 days).
2. **Raw layer completeness.** v1 was built on a raw layer truncated by the wave-1 500-post cap - 23 of 25 channels stopped 70-163 days short of the collection window's start. v3 is built on the repaired layer: all 26 channels reach it.
3. **Filter rules.** Text-hash dedup changed from global to posts-only-within-channel-and-day (finding 23); the `Halyk Finance` brand key was removed (finding 33); window membership moved from UTC instant to Astana local day (finding 19).

So the raw-stage ratio of 8.1x conflates a wider window with a repaired collection. **The like-for-like comparison is v3 restricted to v1's own 114 days**, which isolates the truncation repair:

| | v1 | v3 restricted to 2026-02-01 ... 05-25 | ratio |
|---|---:|---:|---:|
| documents | 8,869 | **29,898** | **3.37x** |
| government | 501 | 2,687 | 5.4x |
| blogger | 1,755 | 3,930 | 2.2x |
| mass | 6,613 | 23,281 | 3.5x |

On identical days and identical rules, v3 holds 3.37x the documents. That factor is the wave-1 damage.

### Full funnel

| stage | v1 | v3 | v1 retained | v3 retained |
|---|---:|---:|---:|---:|
| raw rows read | 33,953 | 276,604 | | |
| - news reference posts (`news_source`) | -3,716 | -29,249 | | |
| **content documents** | **30,237** | **247,355** | | |
| - min-length (`MIN_CHARS=10`) | -1,453 | -12,787 | 95.2 % | 94.8 % |
| **after min-length** | **28,784** | **234,568** | | |
| - keyword / parent-topic filter | -19,662 | -163,272 | 31.7 % | 30.4 % |
| **after keyword filter** | **9,122** | **71,296** | | |
| - dedup by `(source, source_id)` | -0 | -0 | | |
| - dedup by text hash | **-110** | **-3** | | |
| **after dedup** | **9,012** | **71,293** | | |
| - analysis-window filter | -143 | -1,546 | | |
| **final corpus** | **8,869** | **69,747** | | |

**Reason for each difference:**

- **Raw rows, news posts, min-length, keyword filter** - proportional to input size. The retention rates are near-identical (95.2 / 94.8 % and 31.7 / 30.4 %), which is the useful result: the filter behaves the same on 8x the data, so the size difference is input, not rule drift.
- **Text-hash dedup, 110 -> 3.** A rule change, not a data change. v1 deduplicated text globally; v3 deduplicates only *posts*, and only within one channel on one local day. v3's report records **813 comment text repeats deliberately kept** that the old rule would have deleted - a repeated reply is a separate sentiment observation, not a duplicate record.
- **Analysis-window filter, 143 -> 1,546.** v3's collection window deliberately overshoots the analysis window on both sides: 67 documents on 2025-11-30 (the one-day margin added so the first Astana day of the window is complete) and 1,479 across 2026-09-01...07 (September is not in the window). Both are discarded by design.

---

## 2. by_actor / by_language / by_channel / by_month

### by_actor

| layer | v1 | v3 | Δ | ratio | v1 share | v3 share |
|---|---:|---:|---:|---:|---:|---:|
| government | 501 | **6,953** | +6,452 | 13.9x | 5.6 % | 10.0 % |
| blogger | 1,755 | **9,707** | +7,952 | 5.5x | 19.8 % | 13.9 % |
| mass | 6,613 | **53,087** | +46,474 | 8.0x | 74.6 % | 76.1 % |
| **total** | **8,869** | **69,747** | +60,878 | 7.9x | | |

Government grew hardest (13.9x) because it was hit hardest by wave-1 truncation - the government channels are high-volume and were cut off earliest. Its share of the corpus nearly doubled, 5.6 % -> 10.0 %.

Split by source: government and blogger are 100 % posts; mass is 100 % comments. v1 2,256 posts / 6,613 comments; v3 16,660 posts / 53,087 comments.

### by_language

| language | v1 | v3 | v1 share | v3 share | v3 (114-day sub) share |
|---|---:|---:|---:|---:|---:|
| ru | 7,695 | 55,904 | 86.8 % | 80.2 % | 80.1 % |
| kz | 1,072 | **13,010** | 12.1 % | **18.7 %** | 18.9 % |
| mixed | 64 | 638 | 0.7 % | 0.9 % | 0.7 % |
| other | 38 | 195 | 0.4 % | 0.3 % | 0.3 % |

The Kazakh share rose by half, 12.1 % -> 18.7 %, and the sub-window figure (18.9 %) shows this is **not** a window effect - it is the truncation repair. See §10.

### by_channel

| channel | v1 | v3 | Δ | ratio |
|---|---:|---:|---:|---:|
| @zakonkz | 1,093 | 21,777 | +20,684 | 19.9x |
| @qumash_kz | 1,888 | 9,062 | +7,174 | 4.8x |
| @atamekenbusiness | 921 | 7,510 | +6,589 | 8.2x |
| @commentariuskz | 876 | 6,860 | +5,984 | 7.8x |
| @kursivm | 200 | 5,078 | +4,878 | 25.4x |
| @atamekenbusiness_qaz | 432 | 3,697 | +3,265 | 8.6x |
| @tengri_live | 680 | 2,719 | +2,039 | 4.0x |
| @tengenomika | 712 | 1,993 | +1,281 | 2.8x |
| @KZgovernment | 178 | 1,944 | +1,766 | 10.9x |
| @qazaqstantv | 71 | 1,522 | +1,451 | 21.4x |
| @aqorda_resmi | 95 | 1,202 | +1,107 | 12.7x |
| @tv24kz_kaz | 60 | 1,103 | +1,043 | 18.4x |
| @kapitalkz | 431 | 1,054 | +623 | 2.4x |
| @halykfinance | 502 | 1,052 | +550 | 2.1x |
| @LSnews | 135 | 785 | +650 | 5.8x |
| @tv24kz_rus | 45 | 747 | +702 | 16.6x |
| @ForbesKaz | 202 | 416 | +214 | 2.1x |
| @manualanomics | 175 | 367 | +192 | 2.1x |
| @vlastkz | 93 | 348 | +255 | 3.7x |
| @samrukkazynaofficial | 76 | 264 | +188 | 3.5x |
| @nationalbankkz | 0 | 202 | +202 | new |
| @zakonkz_kaz | 4 | 45 | +41 | 11.2x |

`@nationalbankkz` appears for the first time: in v1 the truncation removed every one of its documents from the window. The spread of ratios (2.1x to 25.4x) tracks how early each channel's wave-1 walk was cut off.

### by_month

| month | v1 | v3 | Δ |
|---|---:|---:|---:|
| 2025-12 | 0 | 8,582 | +8,582 |
| 2026-01 | 0 | 7,645 | +7,645 |
| 2026-02 | 256 | 8,835 | +8,579 (34.5x) |
| 2026-03 | 705 | 7,251 | +6,546 (10.3x) |
| 2026-04 | 3,262 | 8,480 | +5,218 (2.6x) |
| 2026-05 | 4,646 | 6,663 | +2,017 (1.4x) |
| 2026-06 | 0 | 8,226 | +8,226 |
| 2026-07 | 0 | 7,579 | +7,579 |
| 2026-08 | 0 | 6,486 | +6,486 |
| **total** | **8,869** | **69,747** | **+60,878** |

The monotone gradient inside v1's own window - 34.5x in February decaying to 1.4x in May - is the signature of the wave-1 cap. The backward walk exhausted its budget at a distance from the collection end, so damage rose with distance backward. v3 is flat at 6,486-8,835 per month.

---

## 3. Days covered and empty days per layer

This is the most consequential change for the regression design.

### v1: 114-day window

| layer | days >=1 | **empty** | min | median | max |
|---|---:|---:|---:|---:|---:|
| government | 58 | **56** | 0 | 1 | 64 |
| blogger | 98 | 16 | 0 | 11 | 68 |
| mass | 102 | 12 | 0 | 21 | 309 |
| any layer | 105 | 9 | 0 | 34 | 383 |

### v3: 274-day window

| layer | days >=1 | **empty** | min | median | max |
|---|---:|---:|---:|---:|---:|
| government | **274** | **0** | 2 | 23 | 120 |
| blogger | **274** | **0** | 1 | 44 | 72 |
| mass | **274** | **0** | 4 | 204 | 1,519 |
| any layer | **274** | **0** | 13 | 279 | 1,573 |

### v3 restricted to v1's own 114 days

| layer | v1 empty | v3 empty |
|---|---:|---:|
| government | 56 / 114 | **0 / 114** |
| blogger | 17 / 114 | **0 / 114** |
| mass | 10 / 114 | **0 / 114** |

*(v1's blogger figure is 16 on the UTC-day basis it was built with and 17 on the Astana local day; v3 uses local day throughout. The government figure, 56, is identical on both bases.)*

### Government empty days, weekday vs weekend

| corpus | empty | of weekends | of weekdays |
|---|---:|---:|---:|
| v1 | **56 / 114** | 23 / 33 | **33 / 81** |
| v3 | **0 / 274** | 0 / 78 | 0 / 196 |

**What happened to the 56.** All of them are gone, and the important half is the 33 weekdays. A weekend gap is at least arguable as an institutional publishing calendar; **33 missing weekdays out of 81 could not be** - government bodies published on those days, and v1 simply did not have the posts. S_gov(t) in v1 was undefined on 49 % of the window, and on 41 % of its weekdays.

This is what previously motivated the NBK RSS and web-archive densification work: the RSS attempt added 3 documents and closed zero empty days; the web-archive parser added 89 rows and moved government coverage from 58 to 65 of 114. Neither addressed the actual cause. The wave-3 re-collection closed all 56 by fixing the collection, and the NBK web rows are a further supplement on top (Task 4, not yet applied to v3).

v3's government series now shows a real weekly rhythm rather than holes - median documents per day by weekday:

| Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 37 | 24 | 31 | 25 | 11 | 8 |

Minimum on any day of the window: 2. The weekend dip is now visible *as a dip* rather than as missing data - which is the distinction a lag regression needs.

---

## 4. Keyword families (per document), with member_keys

Counted **per document**: a document adds 1 to a family regardless of how many of its keys matched. This corrects the v1 report, which double-counted RU/KZ-shared terms (finding 10).

| family | v3 docs | v1 docs | member_keys |
|---|---:|---:|---|
| тенге | 5,241 | 854 | тенге |
| экономика | 3,959 | 1,007 | экономика, экономикалық |
| доллар | 3,333 | 936 | доллар |
| бюджет | 2,798 | 762 | бюджет |
| теңге | 2,682 | 173 | теңге |
| курс | 2,506 | 362 | курс |
| цены | 2,398 | 415 | цены |
| налог | 2,314 | 401 | налог, налоги, налоговая реформа, налоговый кодекс, налоговый период, налогообложение |
| цена | 1,257 | 215 | цена, цена на бензин |
| тариф | 1,249 | 382 | тариф, тарифтер, тарифтерді көтеру, тарифы |
| инфляция | 1,163 | 325 | инфляция |
| инвестиции | 1,037 | 162 | инвестиции |
| газ | 948 | 216 | газ |
| су | 854 | 0 | су |
| бензин | 792 | 254 | бензин, бензин бағасы |
| укрепление | 680 | 103 | укрепление |
| нацбанк | 678 | 100 | нацбанк |
| валюта | 644 | 226 | валюта |
| кризис | 588 | 120 | кризис |
| салық | 521 | 0 | салық, салық кодексі, салық реформасы, салық салу, салықтар |

**RU/KZ spelling pairs are kept as separate families by design.** `тенге` (5,241) and `теңге` (2,682) are the same concept in two languages with different spellings, and they appear as two rows — likewise `курс`/`бағам`, `цены`/`бағалар`, `налог`/`салық`. The dictionary contains no cross-language concept mapping, so merging them would assert an equivalence the data does not carry. Keys with **identical spelling** in both dictionaries (доллар, бюджет, инфляция, бензин, тариф, экономика — 14 in total) *are* one family, since there is nothing to distinguish.

Two families are new to the top-20 and both are Kazakh: `су` (854) and `салық` (521). `су` — Kazakh for "water", intended for utility-tariff discourse — is the low-precision key flagged in the audit; it did not reach v1's top-20 because v1 held only 1,072 Kazakh documents in total. At 854 documents it is now the 14th-largest family, and it is the single key most likely to be inflating the Kazakh side of the relevance problem in §8.

---

## 5. Annotated documents resolving via `doc_id_v3`

**496 of 500 resolve - two fewer than the expected 498.**

| layer | resolves | of |
|---|---:|---:|
| government | 75 | 75 |
| blogger | 148 | 150 |
| mass | 273 | 275 |
| **total** | **496** | **500** |

All four are `@halykfinance` and all four trace to the brand-key removal (finding 33), but through **two different paths**:

| doc_id_v3 | kind | why it is absent |
|---|---|---|
| `tgpost_@halykfinance:4639` | post | retained in v1 **on the `Halyk Finance` key alone**; matches no keyword now |
| `tgpost_@halykfinance:4438` | post | same |
| `tgcomment_@halykfinance:1618` | comment | retained in v1 **by parent topic**; parent `4558` was a brand-key-only post and is itself gone. The comment matches no keyword of its own |
| `tgcomment_@halykfinance:1906` | comment | same; parent `4639` - which is the first row of this table |

**The expectation of 498 undercounted the cascade.** Removing a brand key removes the posts that matched it *and* every comment that was retained because of those posts. The two posts were anticipated; the two orphaned comments were not.

All four are present in the raw layer and were verified individually: each has no keyword of its own, and each comment's parent is confirmed absent from v3. Nothing was lost from the raw layer - these documents are excluded by the relevance filter, not missing.

Practical effect: the gold set is 496 usable against v3, and the two lost blogger rows and two lost mass rows come out of strata that were already the least constrained.

---

## 6. Mass-comment concentration by channel, per month

**The 89 % figure does not carry into the analysis corpus.** That number was measured on the **raw** layer (`@zakonkz` 55.0 % + `@qumash_kz` 34.0 % of Dec-Jan raw mass comments). After the keyword filter, the same two channels hold **67.0 % in December and 61.7 % in January**, and **58.1 % across the whole window**. The filter is not neutral across channels: `@qumash_kz` is a general news channel whose comment threads match economic keywords less often than the business channels do.

| month | @zakonkz | @qumash_kz | **top 2** | top 3 | total |
|---|---:|---:|---:|---:|---:|
| 2025-12 | 57.6 % | 9.4 % | **67.0 %** | 79.4 % | 6,422 |
| 2026-01 | 49.6 % | 12.1 % | **61.7 %** | 73.9 % | 5,902 |
| 2026-02 | 43.7 % | 10.3 % | **54.1 %** | 66.1 % | 7,142 |
| 2026-03 | 42.4 % | 17.0 % | **59.4 %** | 69.1 % | 5,590 |
| 2026-04 | 34.2 % | 22.7 % | **56.8 %** | 69.5 % | 6,528 |
| 2026-05 | 38.1 % | 16.3 % | **54.5 %** | 67.1 % | 4,978 |
| 2026-06 | 28.7 % | 25.0 % | **53.6 %** | 72.2 % | 6,130 |
| 2026-07 | 40.4 % | 19.2 % | **59.6 %** | 77.4 % | 5,617 |
| 2026-08 | 31.4 % | 24.0 % | **55.4 %** | 70.2 % | 4,778 |
| **window** | **41.0 %** | **17.1 %** | **58.1 %** | 68.8 % | 53,087 |

**It shifts rather than holds.** Two movements run in opposite directions:

- `@zakonkz` **falls steadily**, 57.6 % -> 31.4 %, roughly halving across the window.
- `@qumash_kz` **rises**, 9.4 % -> 24.0 %, roughly two and a half times.

Their sum drifts down from 67 % to ~55 % but never breaks the pair's dominance.

One detail the pair framing hides: **in December `@qumash_kz` is only third**, at 9.4 %, behind `@commentariuskz` at 12.4 %. The "zakonkz + qumash" pairing is a description of the window as a whole and of the recent months; in December the corpus is `@zakonkz` plus a spread of business channels. The third-place contributor changes identity across the window - `@commentariuskz` in December, `@atamekenbusiness` from February onward, reaching 18.5 % in June.

**A structural caveat that affects this table directly.** `@atamekenbusiness` contributes **zero** mass comments before February - not because of collection, but because its posts carry `replies_count = 0` until then. Its discussion group was attached in February 2026. It is not alone:

| channel | comments first available |
|---|---|
| @atamekenbusiness | 2026-02 |
| @ForbesKaz | 2026-04 |
| @tv24kz_kaz, @tv24kz_rus | 2026-05 |
| @qazaqstantv | 2026-08 |

Five channels enter the mass layer part-way through the window. `@atamekenbusiness` alone is 10.7 % of all mass comments and none of it exists before February. **Some of the declining top-2 concentration is therefore new entrants diluting the denominator, not the two leaders losing ground in absolute terms** - `@zakonkz`'s absolute December count (3,697) is its highest of any month. Any month-over-month statement about the composition of the mass layer has to control for this.

---

## 7. Everything that got smaller

Two things, one of them a rule change and one a real reduction. Nothing is unexplained.

**a) Text-hash dedup removals: 110 -> 3.** Fewer documents removed means v3 is *larger*, not smaller - but the rule is narrower, so it belongs here. v1 deduplicated text globally; v3 restricts it to posts within one channel on one local day. 813 comment text repeats are kept on purpose.

**b) 34 v1 documents are absent from v3 - all `Halyk Finance` brand-key fallout.**

| channel | posts | comments | total |
|---|---:|---:|---:|
| @halykfinance | 16 | 16 | 32 |
| @atamekenbusiness | 1 | 1 | 2 |
| **total** | **17** | **17** | **34** |

Each of the 34 was checked individually against the raw layer. The pattern is uniform and holds without exception:

- **All 17 posts** matched only the removed `Halyk Finance` key and match no other keyword now. They are corporate notices, trading ideas and holiday greetings — "Halyk Finance поздравляет вас с наступающим праздником Наурыз", "⚡️Торговая идея Halyk Finance: Microsoft", "О технических работах в выходные дни". The one `@atamekenbusiness` post is a market story that cited «По данным Halyk Finance». These are precisely the documents finding 33 identified as retained on a brand name rather than on economic content.
- **All 17 comments** were retained in v1 by parent topic, every one of their parents is among those 17 posts, and none matches a keyword of its own. Several are pure pleasantries — "Спасибо за поздравления! 🌸", "Ссылка не работает", "Отличный материал".

All 34 remain in the raw layer. Within the shared 114-day window `@halykfinance` nets 502 -> 499: 32 documents left and 29 new ones arrived from the repaired raw layer.

**Nothing else shrank.** Every other channel, layer, language and month is larger in v3, and no v1 document outside these 34 is missing.

---

## 8. What v3 is, and what it is not

v3 is the full 274-day analysis window on a repaired raw layer: every channel walked back to the window's start, every layer populated on all 274 days, government's 56 empty days closed, and the corpus 7.9x larger than v1 - 3.37x on identical days, which is the honest measure of the wave-1 damage. What v3 is **not** is a relevance-filtered corpus. It is the output of a keyword filter whose measured precision on the gold set is about 43 %: **283 of 500 annotated documents (56.6 %) are `off_topic`**, and the rate is strongly differential by layer - **70.2 % for mass** (193 of 275) against **41.3 % for blogger** and **37.3 % for government**. Any actor-level comparison drawn from v3 as it stands is comparing a mass layer that is roughly three-tenths on-topic with a government layer that is roughly two-thirds on-topic, and that asymmetry will propagate into every sentiment aggregate built on it. On top of that, the mass layer is not "public discourse" in any broad sense: it rests on two comment communities (`@zakonkz` and `@qumash_kz`, 58.1 % of all mass comments between them), it lacks nine of the 26 channels entirely because those channels have no discussion group, and five further channels enter it part-way through the window. v3 is the right corpus to filter *from*; it is not yet the corpus to model on.

---

## 9. The gold set describes a sub-period, not v3

The 500-document gold set was stratified over **2026-02-01 ... 2026-05-25** - v1's window, now 114 of v3's 274 days (41.6 %). Its actual span is 103 distinct days, and it is unevenly distributed inside even that: 69 documents from February, 86 from March, 164 from April, 181 from May, reflecting v1's own truncation gradient rather than any sampling decision.

Its proportions are therefore not v3's:

| | gold (n=500) | v1 | v3 sub-window | **v3 full** |
|---|---:|---:|---:|---:|
| government | 15.0 % | 5.6 % | 9.0 % | **10.0 %** |
| blogger | 30.0 % | 19.8 % | 13.1 % | **13.9 %** |
| mass | 55.0 % | 74.6 % | 77.9 % | **76.1 %** |
| ru | 65.6 % | 86.8 % | 80.1 % | **80.2 %** |
| kz | 25.2 % | 12.1 % | 18.9 % | **18.7 %** |
| mixed | 9.2 % | 0.7 % | 0.7 % | **0.9 %** |

The gold set deliberately over-samples government (15 % against 10 %) and Kazakh (25.2 % against 18.7 %), and heavily over-samples `mixed` (9.2 % against 0.9 %) - that was the point of stratifying. **For sizing annotation wave 2 this means two separate corrections are needed**, and they must not be conflated: the sample was drawn from a 114-day sub-period whose own composition differed from v3's (government 5.6 % then, 10.0 % now), *and* it was stratified away from that composition on purpose. Treating the existing 500 as a random sample of v3 would misstate both. Wave 2 should be drawn from v3 over the full 274 days, and the existing 500 should be treated as covering 2026-02-01 ... 05-25 only. December, January, the last six days of May, and June-August hold **no** annotated documents at all - **160 of the 274 days**, and a further 11 days inside the sampled span drew none, so 171 days are unannotated in total.

---

## 10. Language composition per layer

Overall v3 is 80.2 % Russian and 18.7 % Kazakh, but that aggregate hides an almost complete inversion between layers:

| layer | n | ru | kz | mixed | other |
|---|---:|---:|---:|---:|---:|
| government | 6,953 | 1,855 (26.7 %) | 5,037 (72.4 %)† | 58 (0.8 %) | 3 (0.0 %) |
| blogger | 9,707 | 8,196 (84.4 %) | 1,364 (14.1 %) | 146 (1.5 %) | 1 (0.0 %) |
| mass | 53,087 | 45,853 (86.4 %) | 6,609 (12.4 %) | 434 (0.8 %) | 191 (0.4 %) |
| **all** | **69,747** | **55,904 (80.2 %)** | **13,010 (18.7 %)** | **638 (0.9 %)** | **195 (0.3 %)** |

† The table shows the detector's labels. The government `kz` count includes 830 parallel kz+ru posts. For the measured split see [RECALL_CHECK_2026-09-29.md](RECALL_CHECK_2026-09-29.md) §C3.

**The government layer is 60.5 % Kazakh-only and 12.2 % parallel kz+ru, so about 39 % of government documents carry a full Russian text. The mass layer is 86.4 % Russian.** *(Corrected 2026-09-29. This sentence previously read "72.4 % Kazakh", which is the detector's `kz` count including parallel posts; see [RECALL_CHECK_2026-09-29.md](RECALL_CHECK_2026-09-29.md) §C3.)* The two layers whose relationship the lag regression is built to measure are written predominantly in *different languages*.

This makes a per-language breakdown mandatory in the sentiment-model comparison, for a specific reason rather than a general one: any model that performs unevenly across Russian and Kazakh will produce a systematic, layer-correlated bias. A model weaker on Kazakh degrades S_gov(t) and barely touches S_mass(t); the resulting difference between the series would be indistinguishable from a real difference in sentiment. Reporting one pooled accuracy figure would conceal exactly the error that matters most here.

The gold set is relevant to this too, and only partly adequate: it holds 126 Kazakh documents (25.2 %), of which 50.0 % are `off_topic` - against 56.1 % for Russian and 78.3 % for `mixed`. That is enough to measure a Kazakh/Russian gap in aggregate, but it is not stratified by *layer within language*, so it cannot yet answer the question that matters - whether a model is weaker on Kazakh **government** text specifically.

---

## Provenance

| | |
|---|---|
| v3 build run | `2026-09-08_223336_372643` |
| v3 input fingerprint | `e784db858686` (56 files, 276,604 rows) |
| v3 sha256 | `303ad3ba34443e08f8e0a6f466c6e16d5a89b63b5a86d5a36cd968217fbfdbca` |
| v1 sha256 | `5b24b8ceccbf47e6ec9e51a6f330dced4e061c7d756b9d1b9e9db115ac9f048e` (unchanged by this build) |
| raw layer | boundary re-collection `2026-09-08_031837_38aa8c`, 26/26 channels reached window start |
| related | `docs/WAVE3_VERIFICATION_2026-09-07.html`, `docs/CODE_AUDIT_2026-09-04.md`, `docs/TRUNCATION_CHECK_2026-08-31.md` |

---

## National Bank web archive: a negative result, and why v3 stays Telegram-only

**v3 is built from the Telegram raw layer alone. That is deliberate, not an omission.**

The National Bank web archive was introduced for one purpose: to close the government coverage gaps in v1 - 56 empty days of 114, 33 of them weekdays. Those gaps turned out to be a collection artifact of the wave-1 500-post cap, and the wave-3 re-collection closed **all** of them (§3). The reason the source existed no longer exists.

It was harvested anyway, over the full window, to settle the question with data rather than assumption. Run 2026-09-08, `--from 2025-12-01 --to 2026-08-31`, `crawl_complete: true` with no `incomplete_reasons`, 25 HTTP requests, robots.txt respected:

| | |
|---|---:|
| articles in window | 183 |
| after min-length and keyword filters | **125** |
| distinct release days | **84** of 274 |
| **empty government days closed in v3** | **0** |
| government documents in v3 | 6,953 -> 7,078 (**+1.8 %**) |
| government docs/day, median | 23 -> **24** |
| contribution to the four thinnest government days (<=3 docs) | **none** |

All 125 documents land on days that **already** carry Telegram government documents. Government coverage is 274/274 before and after, with a daily minimum of 2 either way. The archive adds density, thinly and unevenly, and closes nothing.

**This is the second attempt at this source, and the two agree:**

| attempt | added | empty days closed |
|---|---:|---:|
| RSS feed (`fetch_nationalbank_rss.py`, 2026-05-29) | 3 documents | **0** |
| Web archive (`parse_nationalbank_web.py`, 2026-08-23 -> 2026-09-08) | 89 -> 125 documents | **0** (v1: 62, but against gaps that no longer exist) |

The 62-empty-days-closed figure in `gov_web_report_v2.json` is measured against **v1**, which had 216 empty government days across these 274 days. It is correct in its own frame and irrelevant to v3, which has none.

**Decision.** Integrating these rows into v3 would require a new merge target and a schema adapter - `parse_nationalbank_web.py` merges into v2, which is built on v1's 14-column schema, while `filter_and_annotate.py` reads only `data/raw/telegram/*.parquet` and v3 has 17 columns. That is a second integration point to maintain permanently, for 125 documents that close no gaps and move the daily median by one. It was not built.

**What was kept, and what it is for.** The harvested raw layer (`data/raw/news/nationalbank_web.parquet`, 183 rows), the run report (`gov_web_report_v2.json`) and the merged `all_documents_v2.parquet` (8,994 rows: v1 + 125 web releases) are all retained. They are the evidence for the claim above and cost nothing to keep.

**`all_documents_v2.parquet` is a superseded branch, kept as documentation. `all_documents_v3.parquet` is the working corpus.** v2 remains anchored on v1's truncated Feb-May Telegram layer with government web rows extending to August - a hybrid that was useful when v1 was current and is not a corpus to analyse now. See `data/filtered/README.md`.

The `V1_PAPER_WINDOW` integrity check ran on every one of these passes and reproduced its baseline exactly - **58 covered / 56 empty on 2026-02-01 ... 2026-05-25** - and v1's sha256 is unchanged (`5b24b8ce...f048e`).
