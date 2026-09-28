# Pre-training diagnostic: 2026-09-10

**Purpose.** Before the relevance classifier is trained, verify (A) the training data, (B) the comment layer of the corpus it will score, (C) the keyword filter it sits behind, draw (D) the one annotation sample that measures what the filter throws away, and record (E) the training environment. Nothing under `data/` was changed except the single new file in §D. Nothing was trained.

**Corpus under test.** `data/filtered/all_documents_v4.parquet` - 87,594 documents, build run `2026-09-09_163220_a7f364`, input fingerprint `bae0642d868c` (72 raw files, 335,336 rows), window 2025-12-01 ... 2026-08-31 (274 Astana local days). The raw layer under `data/raw/telegram/` was re-fingerprinted for this diagnostic and is unchanged since the v4 build (§C).

**Gold set under test.** `data/annotation/sample_for_labeling.parquet` - 500 rows, 500 labelled, drawn from v1 over 2026-02-01 ... 2026-05-25.

All scripts used here live in a separate folder, not in the repository; every number below is reproducible from the two files above plus the raw backups named in §B.

---

## A. Gold set integrity for training

### A1. Join to v4 and text identity

| check | result |
|---|---:|
| gold rows joining v4 on `doc_id_v3` | **496 / 500** |
| of the 496: `text` byte-identical to v4 `text` (UTF-8 comparison) | **496 / 496** |
| of the 496: `language`, `actor_type`, `word_count`, `char_length` equal to v4 | 496 / 496 each |
| gold `text` identical to frozen v1 `text` (join on `doc_id`) | 500 / 500 |
| v1 `text` identical to v4 `text` for the 496 | 496 / 496 |

**There is no train/inference text mismatch.** The annotation file carries the v1 text verbatim, and the wave-3 re-collection reproduced the same bytes for every one of the 496 documents: no truncation, no whitespace or Unicode normalisation, no post edited between collections. Both parser generations write the same field - `"text": msg.message` in `scripts/parse_telegram.py:719` (posts) and `:744` (comments), and identically in the wave-1 parser `backups/parse_telegram_before_fix_2026-08-31.py:156,181` - so the text the annotators read is the text the classifier will see.

The four that do not resolve are the known brand-key casualties (finding 33), unchanged since the v1->v3 comparison: `tgpost_@halykfinance:4639`, `tgpost_@halykfinance:4438`, `tgcomment_@halykfinance:1618`, `tgcomment_@halykfinance:1906`. **Usable training set: 496.**

### A2. Labels

`label_topic` is a JSON list; `off_topic` is present in **283** rows and absent in **217**. The encoding is clean: all 500 rows have a sentiment, no row has an empty topic list, `off_topic` never co-occurs with another topic, and all 283 `off_topic` rows carry sentiment 0 exactly as the guideline prescribes. On-topic sentiment is 133 neutral / 65 negative / 19 positive. Topic counts among the 217: other 116, tariffs 26, taxes 24, currency 23, wages 14, inflation 13, pensions 13, policy_rate 12, fuel 9.

**By language**

| language | n | off_topic | rate |
|---|---:|---:|---:|
| ru | 328 | 184 | 56.1 % |
| kz | 126 | 63 | 50.0 % |
| mixed | 46 | 36 | **78.3 %** |

**By actor**

| actor | n | off_topic | rate |
|---|---:|---:|---:|
| government | 75 | 28 | 37.3 % |
| blogger | 150 | 62 | 41.3 % |
| mass | 275 | 193 | **70.2 %** |

**By month** (Astana local day of the v4 row; UTC date for the 4 unresolved)

| month | n | off_topic | rate |
|---|---:|---:|---:|
| 2026-02 | 69 | 37 | 53.6 % |
| 2026-03 | 86 | 43 | 50.0 % |
| 2026-04 | 164 | 97 | 59.1 % |
| 2026-05 | 181 | 106 | 58.6 % |

**By channel** (19 channels)

| channel | n | off_topic | rate |
|---|---:|---:|---:|
| @atamekenbusiness_qaz | 75 | 34 | 45.3 % |
| @halykfinance | 56 | 39 | 69.6 % |
| @qumash_kz | 54 | 47 | **87.0 %** |
| @tengenomika | 40 | 15 | 37.5 % |
| @tengri_live | 31 | 26 | **83.9 %** |
| @commentariuskz | 30 | 28 | **93.3 %** |
| @ForbesKaz | 27 | 10 | 37.0 % |
| @kapitalkz | 27 | 13 | 48.1 % |
| @manualanomics | 27 | 10 | 37.0 % |
| @samrukkazynaofficial | 24 | 7 | 29.2 % |
| @KZgovernment | 23 | 0 | **0.0 %** |
| @atamekenbusiness | 23 | 9 | 39.1 % |
| @zakonkz | 16 | 14 | 87.5 % |
| @tv24kz_rus | 15 | 10 | 66.7 % |
| @aqorda_resmi | 13 | 11 | 84.6 % |
| @vlastkz | 10 | 3 | 30.0 % |
| @kursivm | 7 | 6 | 85.7 % |
| @LSnews, @zakonkz_kaz | 1 each | 0, 1 | - |

Two confounds the classifier can learn as shortcuts, and that the evaluation must therefore report separately: **channel** (0 % off-topic at @KZgovernment against 93 % at @commentariuskz, in a set where 11 channels contribute >= 23 rows), and **language** (`mixed` is 78 % off-topic and was deliberately over-sampled to 9.2 % of the set against 1.0 % of v4). A per-channel and per-language error breakdown is not optional here.

**The 18 cells label x language x actor**

| actor | language | on_topic | off_topic |
|---|---|---:|---:|
| government | ru | 31 | 21 |
| government | kz | 14 | **5** |
| government | mixed | **2** | **2** |
| blogger | ru | 63 | 43 |
| blogger | kz | 23 | 15 |
| blogger | mixed | **2** | **4** |
| mass | ru | 50 | 120 |
| mass | kz | 26 | 43 |
| mass | mixed | **6** | 30 |

Four cells are below 5 (every `mixed` cell for government and blogger) and six are below 10. Five-fold stratification on the 18-cell key would put 0 or 1 document of those cells into some folds, and `StratifiedKFold` would warn on every one of them.

**Proposed merge rule for fold construction.** Collapse language to `{ru, non-ru}` where non-ru = kz ∪ mixed, keeping actor and label. The resulting 12 cells have minimum 7 (government x non-ru x off_topic) and every cell is >= 7, so each of five folds receives at least one document from every cell:

| actor | ru on / off | non-ru on / off |
|---|---:|---:|
| government | 31 / 21 | 16 / 7 |
| blogger | 63 / 43 | 25 / 19 |
| mass | 50 / 120 | 32 / 73 |

Use this 12-way key as the stratification label and, because of A3, use `StratifiedGroupKFold` with the near-duplicate clusters as groups (singletons are their own group). The coarser actor x label key (6 cells, minimum 28) is a fallback if the group constraint makes the 12-way split infeasible; it should not be the first choice, because it lets a fold drift to zero Kazakh government documents, which is the cell that matters most for the government/mass language asymmetry.

### A3. Near-duplicates inside the gold set

| test | result |
|---|---:|
| normalised-text hash collisions (`filter_and_annotate.normalize_for_hash`) | **0** |
| pairs with character-5-gram Jaccard >= 0.8 | **4** (2 clusters, 5 documents) |
| pairs with Jaccard >= 0.5 | 12 |
| pairs where one normalised text contains the other | 1 |

The two clusters at >= 0.8:

- **Cross-channel repost.** `tgpost_@aqorda_resmi:32621` and `tgpost_@tv24kz_rus:25635` (J = 0.983, containment): the same presidential press release carried by the state broadcaster on the same day, 2026-05-16, both government, both `off_topic`. One is a strict prefix of the other.
- **Anti-spam bot.** `tgcomment_@manualanomics:1717`, `:1862`, `:1972` (J 0.83-0.91) are the daily report of one anti-spam bot (single `user_hash`), differing only in the counts; `:1661` is the same message with one extra line (J 0.72-0.74 to the other three). All four are mass, `off_topic`.

At the looser 0.5 threshold three more groups appear: three @tengenomika posts with a recurring format (`9186`, `9262`, `9348`, J 0.61-0.66), a second aqorda/tv24 repost pair (`32890` / `25915`, J 0.59), and two @atamekenbusiness_qaz posts (`25966` / `25986`, J 0.59).

**Rule:** no pair at >= 0.8 may straddle a fold boundary, so the two clusters above are groups {aqorda 32621, tv24 25635} and {manualanomics 1661, 1717, 1862, 1972} - the fourth bot message is included because it is the same template. The conservative option is to also group the three 0.5-level clusters; that costs nothing at 496 documents.

Two further facts about duplication, measured on v4 because they bear on scoring and on any future annotation wave:

- **12 v4 documents outside the gold set are exact normalised-text twins of 6 gold documents** (an @aqorda_resmi press-release twin, further anti-spam-bot reports - 18 exist in v4, all @manualanomics, one user - and repeated comments at @Zanamiviehali and @kapitalkz). If wave-2 annotation is drawn from v4, these are leakage into training.
- Corpus-wide, 1,702 v4 documents in 605 groups share an exact normalised text with another document: 1,537 comments and 165 posts. 156 of the posts are cross-channel reposts in 78 groups, dominated by @qazaqstantv + @tv24kz_kaz (31 groups) and the Akorda / Government / National Bank / Samruk quartet (22 groups); **130 of the 6,953 government posts have an exact twin inside the government layer.** The build's dedup rule (posts, within one channel and one local day) does not see cross-channel reposts by design.

### A4. Length

The gold set was drawn at 10-280 words. v4 was not.

| layer | v4 n | v4 median words | v4 p95 | v4 < 10 words | v4 > 280 words | **v4 outside 10-280** | gold n | gold median | gold range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| government | 6,953 | 116 | 389 | 3 | 1,009 | **14.6 %** | 75 | 165 | 33-276 |
| blogger | 17,017 | 146 | 435 | 9 | 2,740 | **16.2 %** | 150 | 114 | 17-272 |
| mass | 63,624 | **11** | 49 | **28,585** | 64 | **45.0 %** | 275 | 21 | 10-249 |
| all | 87,594 | 16 | 266 | 28,597 | 3,813 | **37.0 %** | 500 | 46 | 10-276 |

**The classifier will score 32,410 documents (37.0 % of v4) at lengths it never saw, and the extrapolation runs in two different directions.**

- **Downward, in the mass layer.** 28,585 comments - 44.9 % of the mass layer - are shorter than 10 words; the gold set contains nothing under 10. This is the larger problem, because within the gold set length is label-correlated: off-topic documents have median 34 words against 81 for on-topic. A model that has partly learned "short ⇒ off-topic" will be applied to a mass of documents shorter than any it was trained on. Every mass-layer aggregate depends on how it behaves there.
- **Upward, in the post layers.** 3,749 posts (14.5 % of government, 16.1 % of blogger) exceed 280 words. These will be truncated at `max_len 256` regardless, so what the model sees is the head of the post, which is also what it saw for the longest gold documents; the distribution shift is bounded by the truncation.

Token lengths could not be measured: no tokenizer library is installed (§E). At the usual 1.5-2 XLM-R tokens per Cyrillic word, 256 tokens correspond to roughly 130-170 words. On that heuristic, truncation at 256 will touch about 41 % of government and 48 % of blogger posts in v4 (share above 150 words), and 64 % / 30 % of the gold government / blogger rows; the gold mass rows are 1 % above 150 words and v4 mass 0.4 %. Truncation therefore falls on the same layers in training and inference. This heuristic should be replaced by a real token count once `transformers` is installed.

### A5. Emoji, URLs, mentions - same pipeline or not

The bytes are the same pipeline end to end; no script strips or rewrites emoji, URLs or mentions in the stored text. The relevant lines:

`scripts/parse_telegram.py`
```
719:        "text": msg.message,
744:        "text": reply.message,
```
Telethon's `.message` is the plain text of the message: no markdown or HTML entities, hyperlink targets are not included, custom emoji fall back to their Unicode character.

`scripts/filter_and_annotate.py`
```
126: _URL_RE = re.compile(r"(?:https?://|www\.|t\.me/|@)\S+", re.IGNORECASE)
...
299:     # Убираем URL/handle: латиница внутри ссылок занижает долю кириллицы и
301:     clean = _URL_RE.sub(" ", text).strip()
...
653:             text = raw_text[:MAX_CHARS]
...
741:                     "text": text,
```
The URL/handle regex exists only inside `detect_language` (it feeds lingua, not the corpus); the stored `text` is the raw message truncated at `MAX_CHARS = 20000`, which no v4 document reached. `normalize_for_hash` (lines 528-533) is used for dedup only. The word `emoji` does not occur in any corpus script; the `emoji` package in `requirements.txt` is unused.

`scripts/build_annotation_sample.py`
```
112: URL_RE = re.compile(r"https?://|www\.|t\.me/", re.IGNORECASE)
126: def count_urls(text: str) -> int:
128:     return len(URL_RE.findall(text or ""))
...
150:     good_len = (df["word_count"] >= MIN_WORDS) & (df["word_count"] <= MAX_WORDS)
151:     good_url = n_urls <= MAX_URLS
...
153:     mask = in_window & non_empty & good_len & good_url
...
363:         "text": sample["text"].values,
```
The sampler counts URLs only to exclude documents with more than two (`MAX_URLS = 2`) and copies `text` verbatim.

`scripts/annotation_ui.py`
```
451:             st.markdown(str(row["text"]).replace("\n", "  \n"))
```
One asymmetry sits here, in presentation rather than data: **the annotator read the text through Streamlit's markdown renderer**, so `*`, `_`, `#`, `>` and `[...](...)` were interpreted and URLs were auto-linked, while the classifier will read the raw string. 11.2 % of gold documents contain at least one markdown-significant character. This cannot have changed any label about relevance, but it means the annotator's view and the model's input are not the same rendering.

**Where the gold set and v4 differ in these features** (share of documents):

| feature | gold gov | v4 gov | gold blogger | **v4 blogger** | gold mass | v4 mass |
|---|---:|---:|---:|---:|---:|---:|
| contains emoji | 92.0 % | 89.1 % | 66.0 % | 73.4 % | 12.4 % | 12.3 % |
| contains URL | 18.7 % | 19.4 % | 26.0 % | **54.1 %** | 0.4 % | 0.3 % |
| more than 2 URLs | 0 | 0.03 % | **0** | **11.7 %** | 0 | 0.01 % |
| contains @mention | 29.3 % | 24.7 % | 4.0 % | **25.3 %** | 0.4 % | 0.2 % |
| contains hashtag | 0 | 0.7 % | 22.7 % | 16.0 % | 0 | 0.1 % |

Government and mass match closely. **The blogger layer does not:** v4 blogger posts carry a URL twice as often as the gold blogger rows and an @mention six times as often, and 1,993 of them (11.7 %) have more than two URLs, a class the gold sampler excluded outright. The cause is the eight channels added on 2026-09-09, none of which is in the gold set (they are 43 % of the v4 blogger layer). Applying the gold sampler's own eligibility rule (10-280 words, <= 2 URLs) to v4 leaves 53,529 of 87,594 documents (61.1 %); the other 39 % is out-of-sample on length or URL density.

---

## B. Comment continuity for channels that closed discussions

**Premise check.** `comments_enabled` appears in `data/sources.json` only on the eight channels added on 2026-09-09. It is `false` for `@orda_kz` and `@baidildinovoil`, and both have **zero** comment rows in every raw layer and in v4. No channel with `comments_enabled: false` has comment rows. The channels named in the task, `@tv24kz_kaz` and `@tv24kz_rus`, carry no `comments_enabled` field at all; what they have is a discussion window that is closed empirically, so the check was run on the data rather than on the flag: every channel whose comments stop before the end of the window.

**Layers compared** (comments per month on the Astana local day, analysis window only): wave-1 backup `backups/raw_before_wave2_2026-08-23`, pre-wave-3 backups `raw_before_wave3_2026-09-04` and `_09-06`, wave-3 backup `raw_after_wave3_2026-09-07`, `raw_before_boundary_rerun_2026-09-08`, current `data/raw/telegram`, and the filtered v4 mass layer.

**Result: monotone everywhere.** Across all 23 channels that have comments, no channel-month decreases from pre-wave-3 to wave-3 to current, and no comment id present in an earlier layer is absent from a later one (0 lost on every adjacent pair). For the closed-discussion channels the comment sets are not merely non-decreasing but identical - the same ids in wave 1 as today:

**@tv24kz_kaz**: comments only 2026-05-13 ... 2026-05-26

| layer | 25-12 | 26-01 | 26-02 | 26-03 | 26-04 | **26-05** | 26-06 | 26-07 | 26-08 | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wave-1 08-23 | 0 | 0 | 0 | 0 | 0 | 112 | 0 | 0 | 0 | 112 |
| pre-wave-3 09-06 | 0 | 0 | 0 | 0 | 0 | 112 | 0 | 0 | 0 | 112 |
| wave-3 09-07 | 0 | 0 | 0 | 0 | 0 | 112 | 0 | 0 | 0 | 112 |
| current raw | 0 | 0 | 0 | 0 | 0 | 112 | 0 | 0 | 0 | 112 |
| v4 filtered | 0 | 0 | 0 | 0 | 0 | 16 | 0 | 0 | 0 | 16 |
| posts with replies > 0 | 0 | 0 | 0 | 0 | 0 | 75 | 0 | 0 | 0 | |

**@tv24kz_rus** - comments only 2026-05-10 ... 2026-05-26: 83 in every layer (wave-1 through current), 15 in v4; 75 May posts with replies, none in any other month.

**@manualanomics**: comments 2025-12-01 ... 2026-05-25, then none

| layer | 25-12 | 26-01 | 26-02 | 26-03 | 26-04 | 26-05 | 26-06 | 26-07 | 26-08 | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wave-1 08-23 | 35 | 22 | 40 | 20 | 30 | 17 | 0 | 0 | 0 | 164 |
| pre-wave-3 09-06 | 35 | 22 | 40 | 20 | 30 | 17 | 0 | 0 | 0 | 164 |
| wave-3 09-07 | 35 | 22 | 40 | 20 | 30 | 17 | 0 | 0 | 0 | 164 |
| current raw | 35 | 22 | 40 | 20 | 30 | 17 | 0 | 0 | 0 | 164 |
| v4 filtered | 35 | 16 | 38 | 20 | 27 | 17 | 0 | 0 | 0 | 153 |
| posts / with replies | 27 / 16 | 16 / 11 | 20 / 13 | 17 / 10 | 26 / 12 | 18 / 6 | 36 / 0 | 39 / 0 | 22 / 0 | |

**@qazaqstantv**: a single comment (2026-08-29) in every layer since 09-04, 0 in v4; 2 August posts with replies. Not a closed discussion, just an absent one.

**List of channels whose earlier comments are absent or reduced: none.**

Two mechanics explain why nothing could be lost, and one caveat explains what the numbers cannot say. The parser skips post ids already on disk (`scripts/parse_telegram.py:953`) and merges new rows into the existing file rather than replacing it; comment threads are walked for newly collected posts and additionally *repaired* for posts on disk whose stored comments fall short of `replies_count` (`parse_telegram.py:1229` ff.). So the 112 / 83 / 164 comments captured in wave 1, before 2026-05-29, were carried through every later run. The caveat: because already-collected posts are never re-fetched, `replies_count` on those May posts is the wave-1 value (0 of 302 / 358 / 119 common posts changed), so the data cannot tell whether the discussion groups were detached after 26 May or merely fell silent. For the corpus the distinction does not matter: both channels contribute 15-16 mass documents, all in May 2026, and @manualanomics contributes none after 25 May.

For completeness, the two channels whose comments were *extended* by wave 3 show the expected shape - @atamekenbusiness 7,464 -> 11,895 (February and March filled in), @ForbesKaz 191 -> 192 - and @ulysmediatg's 5,654 comments (July-August only) exist only in the current layer because the channel was added on 2026-09-09.

---

## C. Keyword filter - precision is known, recall is not

The filter's precision is measured: 43.4 % on the gold set (217 on-topic of 500). Its recall - how much economic discourse it throws away - has never been measured, because nothing it rejected has ever been annotated. This section sizes the rejected side and identifies where the filter's decisions rest on a single key; §D draws the sample that will measure it.

**Method.** The raw layer under `data/raw/telegram/` was re-inventoried: fingerprint `bae0642d868c`, identical to the one recorded in the v4 build report, so the pool below is the pool v4 was built from. The filter was re-run with the build's own functions (`load_keywords`, `build_matcher`, `matched_keywords`, `build_parent_index`, `detect_language` from `scripts/filter_and_annotate.py`), and every content document inside the analysis window that passed `MIN_CHARS = 10` but failed the keyword / parent-topic gate was kept aside. The kept side reconciles to the build: 87,601 kept before the 7 post-hash dedup removals = 87,594 in v4.

### C1. The rejected pool

| | count |
|---|---:|
| content rows read (posts + comments, news reference posts excluded) | 306,087 |
| after min-length | 291,397 |
| after min-length **and inside the analysis window** | 283,591 |
| kept by keyword / parent topic | 87,601 |
| **rejected by keyword / parent topic** | **195,990** (69.1 %) |

By layer and month (Astana local day):

| layer | 25-12 | 26-01 | 26-02 | 26-03 | 26-04 | 26-05 | 26-06 | 26-07 | 26-08 | **rejected** | kept (v4) | rejection rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| government | 2,582 | 2,250 | 2,449 | 2,601 | 2,267 | 2,346 | 2,088 | 1,852 | 2,078 | **20,513** | 6,953 | **74.7 %** |
| blogger | 2,699 | 2,716 | 2,736 | 3,109 | 3,135 | 2,926 | 2,924 | 3,308 | 3,806 | **27,359** | 17,017 | **61.7 %** |
| mass | 16,509 | 17,306 | 17,146 | 17,851 | 15,511 | 14,302 | 14,200 | 14,898 | 20,395 | **148,118** | 63,624 | **69.9 %** |
| all | 21,790 | 22,272 | 22,331 | 23,561 | 20,913 | 19,574 | 19,212 | 20,058 | 26,279 | **195,990** | 87,594 | 69.1 % |

The pool is flat across the window; the August rise in mass is the `@ulysmediatg` discussion opening (§B), the same effect seen on the kept side.

Language of the rejected pool, by the corpus's own detector:

| layer | ru | kz | mixed | other | length-eligible (10-280 words) |
|---|---:|---:|---:|---:|---:|
| government | 6,831 (33.3 %) | **12,700 (61.9 %)** | 335 | 647 | 19,200 (93.6 %) |
| blogger | 22,021 (80.5 %) | 4,897 (17.9 %) | 422 | 19 | 25,580 (93.5 %) |
| mass | 127,113 (85.8 %) | 18,745 (12.7 %) | 1,496 | 764 | 67,593 (45.6 %) |

Three facts about this pool shape what a recall sample can find:

- **Every one of the 148,118 rejected comments had its parent found and judged non-economic, and carries no keyword itself.** There are no orphans in v4's input. So an on-topic document in the rejected mass pool is, by construction, an economic opinion expressed without any dictionary term, under a post the dictionary also did not flag.
- **The rejected government pool is dominated by the state broadcasters.** `@tv24kz_rus` is 75.6 % of rejected Russian government posts; `@tv24kz_kaz` and `@qazaqstantv` together are 82 % of rejected Kazakh ones. These channels post general news 600-900 times a month; what the filter rejects there is mostly not economics, and the recall sample will reflect that.
- **Length.** 54 % of rejected mass comments are under 10 words, outside the gold sampler's range and outside anything the classifier is trained on (§A4).

### C2. Keys that retain documents on their own

Retention paths in v4: 23,970 posts, all kept by their own keywords; 63,624 comments, of which **50,606 (79.5 %) are kept by parent topic only**, 8,389 by both parent and own keyword, 4,629 by own keyword only, 0 as orphans. Of the 28,599 documents kept on their own text (posts + self-only comments), **15,751 (55.1 %) matched exactly one key** - removing that key would remove the document. The top 15 such keys hold 12,035 of them (76 %):

| # | key | sole-retained | matches anywhere | sole share | gov / blogger / mass | reading of 3 random examples (seed 20260910) |
|---:|---|---:|---:|---:|---|---|
| 1 | тенге | **2,683** | 8,001 | 34 % | 293 / 2,139 / 251 | business-grant amounts (economic); a fatal fire (sum in tenge); a dental-clinic dispute — **the currency unit appears in any story with a sum of money** |
| 2 | доллар | 1,373 | 4,764 | 29 % | 325 / 842 / 206 | National Fund payouts to 18-year-olds; oil at $62 (US–Venezuela); Trump on Iran, Brent at $120 — world news with a dollar figure |
| 3 | курс | 1,152 | 3,209 | 36 % | 166 / 518 / 468 | «а Китай то **в курсе**?»; «Если ты **не в курсе**…»; party candidates on Abai Day — the idiom, exactly as the audit found |
| 4 | теңге | 1,029 | 3,184 | 32 % | 523 / 474 / 32 | volunteer micro-grants; domestic trade turnover 36.2 trln (economic); Otbasy Bank flats |
| 5 | бюджет | 986 | 4,005 | 25 % | 124 / 401 / 461 | fake number plates; «бюджетные стройки под контроль»; social obligations in education and health |
| 6 | экономика | 909 | 4,522 | 20 % | 383 / 280 / 246 | presidential speech on ecology; Nukenova memorial plaque removed; TV debate «Дамыған экономика» — **generic policy word in Kazakh government prose** |
| 7 | су | **602** | 1,035 | **58 %** | **403** / 158 / 41 | UAE will not aid a strike on Iran; parliament news digest; a Nepal flood victim — **all three off-topic; 403 of 602 are Kazakh government posts** |
| 8 | цены | 582 | 3,023 | 19 % | 19 / 275 / 288 | oil-price outlook; Citi on copper; food prices vs. ecology rules — commodity and price news, mostly economic |
| 9 | газ | 519 | 1,226 | 42 % | 157 / 199 / 163 | gasification shortfall; TETs-3 delays; a physics lecture on deflagration |
| 10 | налог | 507 | 2,581 | 20 % | 49 / 262 / 196 | weekly government digest; a tax-deduction argument; GM's $6 bn EV write-down |
| 11 | укрепление | 396 | 873 | 45 % | **194** / 141 / 61 | party debate; Tokayev meets Mitsui; a world-news digest — **«укрепление сотрудничества», never the tenge** |
| 13 | инвестиции | 359 | 1,260 | 28 % | 29 / 167 / 163 | EU round table; Japanese technology and investment x2 — mostly economic |
| 14 | кризис | 328 | 892 | 37 % | 19 / 236 / 73 | Morgan Stanley on oil; the tulip crisis; tankers through Hormuz |
| 15 | нацбанк | 248 | 1,055 | 24 % | 42 / 199 / 7 | Mutalip's new companies; mortgage demand down 21 %; primary dealers on the bond market — the cleanest of the 15 |

This extends the audit's `курс` / `су` spot-check to the whole list and confirms both: `курс` retains 468 mass comments on the «в курсе» idiom, and `су` has the highest sole-retention share of any key (58 %) with every sampled hit off-topic. Three patterns the audit did not name are now visible at scale: **`укрепление`** (396, half of them government — diplomatic boilerplate), **`экономика`** in Kazakh government prose (909, 383 government), and **`тенге` / `теңге` / `доллар` as the unit of any reported sum** (5,085 sole-retained documents between them, 32 % of all sole-key retention).

**The cascade.** A single-key post also drags its thread in. Of the 50,606 comments kept by parent topic alone, **11,104 sit under a parent that was itself retained by one key**: тенге 3,007, доллар 1,030, **курс 997**, бюджет 669, теңге 614, налог 389, цены 363, укрепление 331, экономика 321, тариф 282, нацбанк 272, кризис 228, инвестиции 190, цена 176, электричество 149.

**Precision by retention path, measured on the gold set** (496 resolved rows joined to v4's `kept_reason`):

| layer | path | gold n | off_topic | rate |
|---|---|---:|---:|---:|
| government | post, own keywords | 75 | 28 | 37.3 % |
| blogger | post, own keywords | 148 | 60 | 40.5 % |
| mass | comment, parent **and** own keyword | 40 | 8 | **20.0 %** |
| mass | comment, own keyword only | 42 | 25 | 59.5 % |
| mass | comment, **parent topic only** | 191 | 158 | **82.7 %** |

and by the number of dictionary keys the document itself matched, all layers pooled: 0 keys -> 82.7 % off-topic (n = 191), 1 key -> 45.4 % (174), 2 keys -> 37.3 % (83), 3 keys -> 27.6 % (29), 4 or more -> 15.8 % (19). **The parent-only path - 58 % of v4 and 80 % of its comments - is where the mass layer's 70 % off-topic rate comes from**, and the number of matched keys is the single strongest relevance signal in the data. Both facts bear directly on §F.

### C3. Shared keys and documented false-positive patterns (report only, dictionary unchanged)

**The 14 keys spelled identically in both dictionaries** (a document adds 1 to a key regardless of which dictionary matched it - finding 10):

| key | docs matching | sole-retained | key | docs matching | sole-retained |
|---|---:|---:|---|---:|---:|
| доллар | 4,764 | 1,373 | инфляция | 1,416 | 137 |
| экономика | 4,522 | 909 | дизель | 343 | 37 |
| бюджет | 4,005 | 986 | рубль | 245 | 27 |
| тариф | 1,616 | 231 | мораторий | 167 | 45 |
| газ | 1,226 | 519 | аи-92 | 110 | 4 |
| бензин | 1,088 | 165 | аи-95 | 66 | 0 |
| валюта | 783 | 37 | девальвация | 59 | 4 |

Three of the five largest sole-retainers in C2 are shared keys (доллар, бюджет, экономика). The per-dictionary counts differ slightly for тариф (ru 1,278 / kz 1,544) and экономика (4,522 / 3,378) because the Kazakh list carries separate inflected keys (`тарифтер`, `экономикалық`) that win the longest-match alternation; the document-level count is unaffected.

**Documented patterns, with current numbers**

| key(s) | documented where | mechanism | now: sole-retained / matching | note from the examples |
|---|---|---|---:|---|
| `су` | audit finding 9; module docstring | Kazakh «water»; short key, full word boundary since v1 | 602 / 1,035 | still the worst key: 58 % sole share, 403 government, 3 of 3 examples off-topic |
| `курс` | audit finding 9 | «в курсе», «курсы», «курсанты» — prefix match | 1,152 / 3,209 | 468 mass comments; 997 further comments cascaded from a `курс`-only parent |
| `цены`, `бюджет`, `газ` | audit finding 9 fix list | generic nouns | 582 / 3,023; 986 / 4,005; 519 / 1,226 | `газ` is a 3-character key with a full word boundary, so «газета» does not match; its hits are gas policy and, occasionally, physics |
| `евро`, `еуро` | `FORCE_WORD_BOUNDARY_KEYS`, ~135 FP before fix | «Европа / Еуропа» | 128 / 487; 23 / 61 | a residual pattern the boundary does not stop: **«Евро-5» / «Евро-4» emission classes** (Almaty air-quality rules) — the hyphen is a word boundary |
| `Halyk Finance` | finding 33, removed 2026-09-04 | brand, not a term | 0 (removed) | the 4 unresolved gold rows |

**Patterns seen in this pass and not previously documented** (from the sole-key examples; counts are sole-retained / matching):

- `укрепление` 396 / 873 and `ослабление` 27 / 273 — «укрепление сотрудничества», «ослабление напряжённости / ветра»; the currency sense is a minority.
- `кризис` 328 / 892 — any crisis (Hormuz, tulips, Middle East).
- `цена` 362 / 1,688 — the idiom «цена, которую приходится платить» and prices of anything.
- `счета` 135 / 631 — frozen accounts, closed hotlines, court blocks; rarely utility bills.
- `пени` 22 / 55 — 4-character prefix key; matches «пенитенциарн…», «пеницилл…» as readily as late-payment penalties (one example is an HPV vaccination notice).
- `жылу` 94 / 271 (61 government) — Kazakh «warmth» as often as «heating»: New-Year charity, «жылулық».
- `отын` 65 / 266 — Kazakh «fuel», but also nuclear fuel (uranium contracts) and is a prefix of other words.
- `вакансии` 28 / 72 — comment spam («ищем водил… оплата от 4000 в день») and job ads, not labour-market discourse.
- `электричество` 92 / 216, `топливо` 96 / 602, `мораторий` 45 / 167 — foreign outages, world-news digests, a moratorium on funding private schools.

**Gaps that bear on recall.** The dictionary has **no** entry for ипотека, кредит, нефть, безработица, жильё, аренда, доход or деньги; «банк» appears only inside Нацбанк / Всемирный банк / Ұлттық банк, and «ставка» only inside базовая / ключевая ставка. A comment that says «ипотеку не потянуть при такой ставке» under a non-economic post is rejected. Whether that happens often enough to matter is exactly what §D measures; it is reported here, not fixed.

---

## D. Annotation sample for filter recall - the one write

**Written:** `data/annotation/filter_rejected_sample_2026-09-10.parquet` - **120 rows**, sha256 `12cb5f02e7b76dfea76c6086f14fa2993d7d26695371093980e05cad10c00a3b`. `data/annotation/sample_for_labeling.parquet` was not opened for writing; its sha256 is `a16efea8b4be95d7476c4ddd6736b1a52d9bd02230f9f1f8f494c864aba0ddae` and `git status` shows it unchanged. The new file is the only change under `data/`.

**Drawn from** the rejected pool of §C1, restricted to 10-280 words, with exact normalised-text duplicates collapsed and any text identical to a gold-set document excluded (none was). Seed 20260910. Within each actor stratum the rare languages were drawn first (mixed -> kz -> ru), each by round-robin over the nine months so that no month dominates, and a candidate was refused if its character-5-gram Jaccard to any already-selected document was >= 0.8. No stratum had a deficit, so no fallback language was used.

| stratum | target | drawn | pool available (10-280 words) | months covered |
|---|---:|---:|---:|---|
| government, ru / kz / mixed | 24 / 12 / 4 | **24 / 12 / 4** | 6,596 / 12,274 / 318 | Dec 6, Jan 6, Feb 6, Mar 5, Apr 4, May 4, Jun 3, Jul 3, Aug 3 |
| blogger, ru / kz / mixed | 24 / 12 / 4 | **24 / 12 / 4** | 20,548 / 4,611 / 415 | same |
| mass, ru / kz / mixed | 24 / 12 / 4 | **24 / 12 / 4** | 62,398 / 4,279 / 854 | same (one row is 2025-11-30 UTC = 2025-12-01 local) |

What was drawn:

- **80 posts / 40 comments.** All 40 mass rows are comments under a non-economic parent with no keyword of their own - the only rejection path that exists for comments.
- **Word count** min 10, median 45, max 206. Two documents carry more than two URLs; the gold sampler's URL cap was not part of the specification and was not applied.
- **Max pairwise Jaccard inside the sample 0.47**; no normalised-hash duplicates; 0 `doc_id` overlap with the gold set.
- **Channel mix mirrors the pool, which is concentrated.** Government: `@tv24kz_rus` 21, `@qazaqstantv` 7, `@aqorda_resmi` 5, `@KZgovernment` 4, `@samrukkazynaofficial` 2, `@tv24kz_kaz` 1 - `@tv24kz_rus` is 75.6 % of the rejected Russian government pool and 17 of the 24 Russian rows here. Blogger: `@ulysmedia` 8 (all Kazakh), `@kursivm` 7, `@atamekenbusiness` 7, `@ulysmediatg` 6, `@atamekenbusiness_qaz` 3, `@bessimptomno`, `@orda_kz`, `@vlastkz`, `@kapitalkz` 2 each, `@halykfinance` 1. Mass: `@qumash_kz` 10, `@zakonkz` 6, `@kursivm` 5, `@Zanamiviehali` 4, `@tengri_live` 4, `@atamekenbusiness_qaz` 4, `@atamekenbusiness` 3, `@ulysmedia` 2, `@ulysmediatg` 1, `@kapitalkz` 1. No channel cap was applied because the purpose is a population estimate of the rejected pool, not a balanced training set; the government estimate will largely be a `24KZ` estimate, and that is the pool.

**Schema** - the gold set's 18 columns with Arrow types pinned to the gold file (`large_string`, `int64` for the two integer labels, `bool`), plus `sampled_reason: large_string = "filter_recall_check"`. All seven label columns are null. Two things to know before labelling:

- `doc_id` and `doc_id_v3` are both the deterministic id (`tgpost_@channel:id` / `tgcomment_@channel:id`). These documents never had a v1 uuid; there is nothing else to put there.
- `scripts/annotation_ui.py` opens only `SAMPLE_PARQUET` (`annotation_helpers.py:550`, called at `annotation_ui.py:67`) and has no path argument. Labelling this file needs either a path parameter on the UI or a temporary swap - a code change that was not made here. Merge-on-write in the UI will refuse to write a foreign sample over the gold file (`ForeignSampleError`), so the swap cannot silently damage the 500.

For the recall question only `label_topic` matters: `off_topic` versus any economic topic. Sentiment can follow the gold convention (0 for off-topic).

## E. Training environment

### E1. Versions, GPU, and a CPU time estimate

| | |
|---|---|
| interpreter | `venv/Scripts/python.exe`: Python **3.14.2** (MSC v.1944, 64-bit), Windows 10 Pro 19045 |
| pandas / pyarrow / numpy | 3.0.3 / 24.0.0 / 2.4.6 |
| lingua | present (used by the corpus build) |
| **torch** | **not installed** |
| **transformers** | **not installed** |
| **sentence-transformers** | **not installed** |
| scikit-learn, tokenizers, sentencepiece, huggingface_hub, datasets, accelerate | not installed |
| `torch.cuda.is_available()` | cannot be called - torch is absent |
| installable for this interpreter (`pip index versions`) | torch 2.14.0, transformers 5.17.0, sentence-transformers 6.0.1 |
| CPU | Intel Core i5-8250U, 4 cores / 8 threads, 1.6 GHz base; numpy fp32 GEMM measured at 157 GFLOPS |
| RAM | 8.47 GB total |
| GPU | NVIDIA GeForce MX150, **2 GB** VRAM (Pascal, sm_61), driver 581.80 / CUDA 13.0; plus Intel UHD 620 |
| `requirements.txt` | pins pandas 2.2.2 / pyarrow 17 / numpy 1.26 / scikit-learn 1.5.1 - the venv has moved past it on every line; sklearn is listed but not installed |

**The GPU is present but unusable for this job.** Fine-tuning XLM-R-base holds 278 M parameters: fp32 weights 1.1 GB, gradients 1.1 GB, Adam moments 2.2 GB - 4.4 GB before a single activation, on a 2 GB card. Recent PyTorch CUDA wheels have also been dropping Pascal. **Plan as CPU-only.**

**CPU estimate, 500 documents x 5 folds x 3 epochs, max_len 256.** Per 256-token sequence, forward + backward on the 85 M non-embedding parameters is ~ 140 GFLOP. At the 50-80 GFLOPS a PyTorch training loop realistically sustains on this CPU (measured GEMM peak 157), that is 1.8-2.8 s per sequence. Training passes: 5 folds x ~397 train docs x 3 epochs ~ 6,000 sequences -> **2.9-4.6 h**, plus ~ 10 min for 750 optimizer steps over 278 M parameters at batch 8 and ~ 6 min for fold evaluation. **Call it 3-5 h padded to 256.** With dynamic padding, gold documents (median 46 words, roughly 80-100 tokens) average well under 256, and the same run is **about 1.5-2.5 h**. Two constraints matter more than the hours:

- **Memory.** Full fine-tuning needs ~ 4.4 GB of parameter state plus 1-1.5 GB of activations at batch 8 x 256 - about 6 GB on an 8.5 GB machine. It will fit or swap depending on what else is open. Freezing the 192 M-parameter embedding matrix cuts the state to ~ 2.2 GB and costs nothing measurable at 500 documents; that is the configuration to start with.
- **Throughput per experiment.** At 2-5 h per 5-fold run, hyper-parameter search is out of reach on this machine; one or two configurations is the realistic budget, which is an argument for a frozen-encoder or smaller-model baseline (embeddings + logistic regression) as the first experiment rather than the fallback.

### E2. Reaching huggingface.co

Reachable, and the tokenizer was downloaded without a proxy or token (plain HTTPS via `requests`, files written to a separate folder only - not into the project and not into a Hugging Face cache; `~/.cache/huggingface` does not exist):

| file | status | bytes | time | sha256 (first 12) |
|---|---:|---:|---:|---|
| `config.json` | 200 | 615 | 0.9 s | d66ed8cd4f2a |
| `tokenizer_config.json` | 200 | 25 | 0.8 s | 994f46754c5b |
| `sentencepiece.bpe.model` | 200 | 5,069,051 | 1.8 s | cfc8146abe2a |
| `tokenizer.json` | 200 | 9,096,718 | 1.7 s | a898ea754338 |
| `model.safetensors` | HEAD only: 200, **1,115,567,652 bytes** via `us.aws.cdn.hf.co` | | | not downloaded |

`config.json` confirms `xlm-roberta`, 12 layers, hidden 768, vocab 250,002, max positions 514; `tokenizer_config.json` sets `model_max_length: 512`. The tokenizer files could not be *exercised* because neither `sentencepiece` nor `tokenizers` is installed, which is why §A4 reports word counts and a heuristic rather than token counts.

### E3. Disk

Not part of this release.

---

## F. Verdict

### Is the gold set fit to train on as-is?

**Yes, as a training set for a first relevance classifier - on 496 rows, with the fold rule from §A2-A3, and with its coverage limits stated rather than assumed.**

What holds it up: the text is byte-identical to what the model will score (A1); the labels are clean and unambiguous (A2); there are no exact duplicates and only two near-duplicate clusters, both trivially grouped (A3); the annotator's text and the pipeline's text are the same bytes (A5).

What must be done at training time, none of it a data change: stratify folds on actor x {ru, non-ru} x label (12 cells, minimum 7) with `StratifiedGroupKFold` and the two clusters as groups; report error per language and per channel, because both predict the label strongly enough to be learned as shortcuts (A2); and treat the `mixed` stratum, over-sampled nine-fold and 78 % off-topic, as an evaluation cell rather than a representative one.

What it cannot do, and no fold design fixes: it describes 41 % of the window (Feb-May), none of the eight channels added on 2026-09-09 (20 % of v4, 43 % of the blogger layer), and none of the 32,410 v4 documents outside 10-280 words - including 28,585 mass comments under 10 words, where the set's own length-label correlation points the wrong way (A4). Cross-validated accuracy on these 496 is an estimate for documents *like these 496*. Certifying the classifier on v4 needs an evaluation sample drawn from v4 itself; that is annotation wave 2, and this diagnostic changes nothing about its necessity.

### What the recall sample must show for the current design to hold

The current design scores only keyword-passed documents; everything the filter rejected is treated as irrelevant. That is sound only if the rejected pool holds few on-topic documents relative to the on-topic documents kept. Using the gold-set precision per layer (government 62.7 %, blogger 58.7 %, mass 29.8 %) as the on-topic rate of the kept side, and writing *r* for the on-topic rate in the rejected pool:

| layer | on-topic kept (est.) | rejected | **r at which recall = 80 %** | r at which recall = 90 % |
|---|---:|---:|---:|---:|
| government | ~ 4,360 | 20,513 | **5.3 %** | 2.4 % |
| blogger | ~ 9,990 | 27,359 | **9.1 %** | 4.1 % |
| mass | ~ 18,960 | 148,118 | **3.2 %** | 1.4 % |

So the sample must show, per layer, roughly **no more than 2 of 40 government, 3-4 of 40 blogger and 1 of 40 mass rows on-topic** for 80 % recall to be plausible. Read it as a screen, not a certificate:

- **>= 4 of 40 on-topic in any layer (>= 10 %)** refutes the design at that layer: recall there would be below ~60 % for mass and ~75 % for government, and the discarded discourse would be comparable in size to the kept discourse.
- **0-1 of 40** is consistent with the design but cannot certify the mass threshold: 0 of 40 leaves a 95 % upper bound near 7 %, twice the 3.2 % the mass layer needs. If the first 40 mass rows come back at 0-1, the honest next step is a second mass draw of >= 200 before calling recall adequate.
- Watch the Kazakh government rows specifically. The rejected government pool is 62 % Kazakh and the kept government layer is 72 % Kazakh *(corrected 2026-09-29: both figures are the detector's `kz` labels, which include parallel kz+ru posts; measured, the kept layer is 60.5 % Kazakh-only and 12.2 % parallel, and about 39 % of government documents carry a full Russian text; see [RECALL_CHECK_2026-09-29.md](RECALL_CHECK_2026-09-29.md) §C3)*; if the 12 Kazakh government rows show on-topic content the Russian ones do not, recall is language-dependent in the layer where language already confounds everything else (v1->v3 comparison §10).

### What changes if recall turns out poor

The design inverts: **the classifier scores all 283,591 in-window documents that pass min-length** (v4 ∪ the rejected pool), and the keyword filter becomes a feature, not a gate. Three consequences follow, and the third is the one that decides whether it is feasible.

1. **The features are already there and are strong.** Off-topic rate falls monotonically with the number of matched keys (0 -> 83 %, 1 -> 45 %, 2 -> 37 %, 3 -> 28 %, 4+ -> 16 %) and with the retention path (parent-only 83 %, own keyword 60 %, both 20 %). The count of matched keys, the matched-family set, and the parent's keyword status are cheap inputs that a text-only model would otherwise have to rediscover from 496 examples.
2. **The training set must change, not just the scoring set.** Every gold document passed the filter, so a model trained on the 496 alone has never seen a keyword-free document and would be extrapolating on the entire rejected pool. The §D sample is the first keyword-free training data; 120 rows is enough to test the hypothesis, not to train on. A wave-2 sample for this design must be drawn from all 283,591, stratified on keyword count as well as actor and language.
3. **Compute.** Scoring 283,591 documents on this CPU is roughly 40-50 h at max_len 256, or 10-15 h with dynamic padding, given that the mass median is 11 words - against ~87,600 documents under the current design (~ 15 h padded, ~ 4-5 h with dynamic padding). On a machine that cannot use its GPU (E1), that is the difference between an overnight job and a multi-day one, and it argues for a frozen-encoder or embeddings + linear model as the scorer if the pool triples.

One thing does not change either way. Because 80 % of v4's comments are in the corpus on the strength of their parent post's keywords, and 83 % of those are off-topic in the gold set, **the mass layer needs the relevance classifier regardless of what the recall sample shows**. The recall result decides the size of the pool the classifier scores; it does not decide whether the classifier is needed.

**Not done, by design:** no model trained, no library installed, no weights downloaded, no dictionary key changed, no corpus rebuilt.

---

## Provenance

| | |
|---|---|
| corpus | `data/filtered/all_documents_v4.parquet`, run `2026-09-09_163220_a7f364`, input fingerprint `bae0642d868c` (72 files, 335,336 rows) |
| raw layer at diagnostic time | `data/raw/telegram/`, re-fingerprinted `bae0642d868c` - unchanged since the v4 build |
| gold set | `data/annotation/sample_for_labeling.parquet`, 500 rows, sha256 `a16efea8b4be95d7476c4ddd6736b1a52d9bd02230f9f1f8f494c864aba0ddae`, **not modified** |
| new file | `data/annotation/filter_rejected_sample_2026-09-10.parquet`, 120 rows, sha256 `12cb5f02e7b76dfea76c6086f14fa2993d7d26695371093980e05cad10c00a3b` |
| raw backups read | `backups/raw_before_wave2_2026-08-23`, `raw_before_wave3_2026-09-04`, `raw_before_wave3_2026-09-06`, `raw_after_wave3_2026-09-07`, `raw_before_boundary_rerun_2026-09-08` |
| keyword dictionary | `data/keywords_economic_discourse.json` v2.0 (95 ru / 67 kz keys after lower-casing and dedup), unchanged |
| filter functions reused | `scripts/filter_and_annotate.py`: `load_keywords`, `build_matcher`, `matched_keywords`, `build_parent_index`, `detect_language`, `normalize_for_hash`, `make_doc_id`, `input_inventory` |
| sampler functions reused | `scripts/build_annotation_sample.py`: `URL_RE`, `count_urls`, `LABEL_FIELDS` |
| near-duplicate metric | character 5-gram Jaccard on `normalize_for_hash` output, thresholds 0.8 (rule) and 0.5 (reported) |
| seeds | example draws 20260910; recall sample 20260910 |
| tokenizer files | downloaded to a separate folder only; nothing written to `~/.cache/huggingface` or the project |
| related | `docs/CORPUS_V3_V4_COMPARISON_2026-09-09.md`, `docs/CORPUS_V1_V3_COMPARISON_2026-09-08.md`, `docs/CODE_AUDIT_2026-09-04.md` (findings 9, 10, 23, 33, 36), `docs/annotation_guidelines.md` §3.5 |
