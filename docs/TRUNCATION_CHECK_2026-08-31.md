# Truncation check: was the first Telegram collection wave capped per channel?

**Date:** 2026-08-31
**Scope:** read-only diagnostic. No data file was created, modified or deleted; no collection script was run.
**Inputs:** `data/raw/telegram/*_posts.parquet`, `*_news_posts.parquet`, `*_comments.parquet`; `logs/telegram_2026-05-29.log`; `scripts/parse_telegram.py`; `scripts/config.py`.

---

## Verdict: **CONFIRMED**

The first collection wave was capped at **500 messages walked per channel**, not the 5000 assumed. The cap is not an inference - it is written in the log of the run that produced the data.

**Single strongest number:** the two runs that actually wrote data both logged `лимит/канал: 500`. The only two runs configured with `лимит/канал: 5000` were **dry runs** — they logged `DRY-RUN: подключения к Telegram нет, файлы не пишутся` and wrote nothing.

Supporting it from the data: **23 of the 25 channels that returned data stop 70-163 days short of the configured `COLLECTION_START` (2025-12-01)**. The only two that reach it - `@ForbesKaz` (2.5 posts/day) and `@manualanomics` (0.7 posts/day) - are the two lowest-volume channels in the set, i.e. the only two whose entire 176-day history fit inside a 500-message budget.

---

## 1. Log evidence (decisive)

`logs/telegram_2026-05-29.log` contains seven invocations. Sorted by time:

| line | time | window | channels | limit/channel | wrote data? |
|---|---|---|---|---|---|
| 2 | 01:29:08 | 2026-02-01 ... 2026-05-25 | 12 | 5000 | no - **DRY-RUN** (line 16) |
| 19 | 01:41:34 | 2026-02-01 ... 2026-05-25 | 1 | 100 | yes (68 posts, `@KZgovernment`) |
| 44 | 02:02:24 | 2026-02-01 ... 2026-05-25 | 7 | 200 | yes (374 posts, 2 channels resolved) |
| 104 | 02:59:55 | 2025-12-01 ... 2026-05-25 | 20 | **5000** | no - **DRY-RUN** (line 126) |
| 128 | 03:00:03 | 2025-12-01 ... 2026-05-25 | 15 | **5000** | no - **DRY-RUN** (line 145) |
| **147** | **03:02:26** | **2025-12-01 ... 2026-05-25** | **20** | **500** | **yes - 18 channels collected** |
| **529** | **04:16:16** | **2025-12-01 ... 2026-05-25** | **26** | **500** | **yes - 8 new channels collected** |

Quoted verbatim:

```
2026-05-29 03:02:26 | INFO | __main__:main:600 | К сбору запланировано каналов /
  жоспарланған арналар: 20 (категории: both, новостные/жаңалықтар: True, лимит/канал: 500)

2026-05-29 04:16:16 | INFO | __main__:main:600 | К сбору запланировано каналов /
  жоспарланған арналар: 26 (категории: both, новостные/жаңалықтар: True, лимит/канал: 500)
```

and the two 5000-limit runs:

```
2026-05-29 02:59:55 | INFO | __main__:main:600 | ... 20 (... лимит/канал: 5000)
2026-05-29 02:59:55 | INFO | __main__:main:618 | DRY-RUN: подключения к Telegram нет,
  файлы не пишутся / қосылым жоқ.
```

**No run that wrote data ever used a limit above 500.**

There were no errors, no `FloodWaitError`, and no tracebacks in the whole log - so the shortfall is the configured cap, not a crash or a rate-limit abort.

### Per-channel counts the runs themselves reported

Run 03:02 (`limit 500`), `собрано N постов в окне`:

```
@LSnews 499   @kapitalkz 488   @vlastkz 469   @atamekenbusiness 461   @tengri_live 460
@halykfinance 458   @commentariuskz 442   @tengri_kz 429   @ForbesKaz 432
@atamekenbusiness_qaz 428   @qumash_kz 407   @kursivm 380   @tengenomika 363
@tengrinews 356   @KZgovernment 289   @manualanomics 119
```

Run 04:16 (`limit 500`), new channels only:

```
@newsnurkz 435   @ztb_qaz 390   @zakonkz_kaz 383   @qazaqstantv 369   @tv24kz_rus 358
@zakonkz 357   @aqorda_resmi 350   @tv24kz_kaz 302   @samrukkazynaofficial 173
```

Every channel except `@manualanomics` (119) landed in the 289-499 band against a 500-message budget. The gap between "500 walked" and "N kept" is media posts with no text, which the parser discards but still counts against the budget.

### Why re-running did not help

In run 04:16, every channel already collected at 03:02 reported **`собрано 0 постов`** — zero new posts, for all 17 of them. That is the cap's signature, and it is visible in the code ([parse_telegram.py:209-235](scripts/parse_telegram.py#L209-L235)):

```python
remaining = limit
...
async for msg in client.iter_messages(handle, limit=remaining,
                                      offset_date=cfg.COLLECTION_END, offset_id=offset_id):
    offset_id = msg.id
    remaining -= 1          # decremented for EVERY message walked
    ...
    if msg.date < cfg.COLLECTION_START:
        reached_start = True; break
    if msg.id in skip_ids:
        continue            # duplicate: skipped, but budget already spent
```

Three consequences:

1. The walk starts at `offset_date=COLLECTION_END` and moves **backward**, so a budget exhaustion silently drops the **oldest** part of the window - exactly the hypothesis.
2. `remaining` is decremented before every filter, so **duplicates and media-only posts consume budget**. On the second run the 500-message budget was spent entirely re-walking messages already in `skip_ids`, yielding 0 new posts.
3. The only clean termination is `reached_start`. When the budget runs out instead, **nothing is logged** — the run reports `собрано N постов` either way, so the truncation was invisible.

### `DEFAULT_POST_LIMIT` history

The project **is not a git repository** (`fatal: not a git repository`), so `git log -p -- scripts/config.py` cannot be run and no history of past `DEFAULT_POST_LIMIT` values exists. The current value is `DEFAULT_POST_LIMIT: int = 5000` ([config.py:58](scripts/config.py#L58)), but since the CLI default is only a fallback for `--limit-per-channel` ([parse_telegram.py:512-515](scripts/parse_telegram.py#L512-L515)) and the log records the value actually used, the log is the authoritative evidence - and it says 500.

---

## 2. Per-channel results

Restricted to `date < 2026-05-20` (wave-1 rows). "Days short" = `min_date - 2025-12-01`; the configured window is 176 days (2025-12-01 ... 2026-05-25).

| # | channel | posts | min_date | max_date | days short of 2025-12-01 | window covered | posts/day in covered span | verdict |
|---|---|---|---|---|---|---|---|---|
| 1 | `@aqorda_resmi` | 249 | 2026-05-13 | 2026-05-19 | **163** | 3% | 41.5 | **TRUNCATED** |
| 2 | `@tv24kz_kaz` | 165 | 2026-05-13 | 2026-05-19 | **163** | 4% | 23.6 | **TRUNCATED** |
| 3 | `@kursivm` | 220 | 2026-05-12 | 2026-05-19 | **162** | 5% | 27.5 | **TRUNCATED** |
| 4 | `@tv24kz_rus` | 213 | 2026-05-10 | 2026-05-19 | **160** | 6% | 21.3 | **TRUNCATED** |
| 5 | `@qazaqstantv` | 243 | 2026-05-09 | 2026-05-19 | **159** | 6% | 22.1 | **TRUNCATED** |
| 6 | `@zakonkz` | 247 | 2026-05-08 | 2026-05-19 | **158** | 7% | 20.6 | **TRUNCATED** |
| 7 | `@zakonkz_kaz` | 274 | 2026-05-05 | 2026-05-19 | **155** | 9% | 18.3 | **TRUNCATED** |
| 8 | `@ztb_qaz` | 311 | 2026-04-29 | 2026-05-19 | **149** | 12% | 14.8 | **TRUNCATED** |
| 9 | `@KZgovernment` | 245 | 2026-04-23 | 2026-05-19 | **143** | 15% | 9.1 | **TRUNCATED** |
| 10 | `@commentariuskz` | 390 | 2026-04-22 | 2026-05-19 | **142** | 16% | 13.9 | **TRUNCATED** |
| 11 | `@atamekenbusiness` | 372 | 2026-04-22 | 2026-05-19 | **142** | 16% | 13.3 | **TRUNCATED** |
| 12 | `@newsnurkz` | 373 | 2026-04-18 | 2026-05-19 | **138** | 18% | 11.7 | **TRUNCATED** |
| 13 | `@atamekenbusiness_qaz` | 371 | 2026-04-13 | 2026-05-19 | **133** | 21% | 10.0 | **TRUNCATED** |
| 14 | `@tengrinews` | 314 | 2026-04-10 | 2026-05-19 | **130** | 23% | 7.9 | **TRUNCATED** |
| 15 | `@qumash_kz` | 372 | 2026-04-07 | 2026-05-19 | **127** | 24% | 8.7 | **TRUNCATED** |
| 16 | `@LSnews` | 447 | 2026-03-26 | 2026-05-19 | **115** | 31% | 8.1 | **TRUNCATED** |
| 17 | `@tengri_live` | 422 | 2026-03-25 | 2026-05-19 | **114** | 31% | 7.7 | **TRUNCATED** |
| 18 | `@kapitalkz` | 450 | 2026-03-05 | 2026-05-19 | **94** | 43% | 5.9 | **TRUNCATED** |
| 19 | `@tengri_kz` | 395 | 2026-03-02 | 2026-05-19 | **91** | 45% | 5.0 | **TRUNCATED** |
| 20 | `@vlastkz` | 428 | 2026-02-26 | 2026-05-19 | **87** | 47% | 5.2 | **TRUNCATED** |
| 21 | `@samrukkazynaofficial` | 165 | 2026-02-25 | 2026-05-19 | **86** | 48% | 2.0 | **TRUNCATED** |
| 22 | `@tengenomika` | 343 | 2026-02-14 | 2026-05-19 | **75** | 54% | 3.6 | **TRUNCATED** |
| 23 | `@halykfinance` | 425 | 2026-02-09 | 2026-05-19 | **70** | 57% | 4.3 | **TRUNCATED** |
| 24 | `@ForbesKaz` | 420 | **2025-12-01** | 2026-05-19 | **0** | 97% | 2.5 | **NOT TRUNCATED** |
| 25 | `@manualanomics` | 113 | **2025-12-01** | 2026-05-15 | **0** | 94% | 0.7 | **NOT TRUNCATED** |
| 26 | `@economy_kz` | 0 | - | - | - | 0% | - | **N/A - no data** |
| 27 | `@nationalbank_kz` | 0 | - | - | - | 0% | - | **N/A - no data** |
| 28 | `@nationalbankkz` | 0 | - | - | - | 0% | - | **N/A - no data** |

The ranking is a near-perfect inverse of channel activity: the busier the channel, the less of the window survived. `@aqorda_resmi` at 41.5 posts/day retained **6 days**; `@manualanomics` at 0.7 posts/day retained the full 166.

`@ForbesKaz` is a near miss worth noting: it needed ~432 of its 500-message budget to reach 2025-12-01. Slightly more activity and it would have been truncated too.

The three `N/A` channels are a separate, unrelated problem — the handles resolved to nothing (`@nationalbank_kz`: `собрано 0 постов` in both runs). `@nationalbankkz` has 94 rows, all from wave 2. This is the gap the RSS and web-archive densification work already addressed; it is not a truncation artifact.

### Expected vs. actual

Using each channel's own posting rate measured in wave 2 (collected under a genuine 5000 limit, 2026-05-20 ... 2026-08-29) as the reference, projected over the 176-day wave-1 window:

| channel | wave-1 actual | expected at own rate | retained |
|---|---|---|---|
| `@tv24kz_kaz` | 165 | ~3,441 | **5%** |
| `@kursivm` | 220 | ~4,859 | **5%** |
| `@qazaqstantv` | 243 | ~3,875 | **6%** |
| `@zakonkz` | 247 | ~4,152 | **6%** |
| `@tv24kz_rus` | 213 | ~3,272 | **7%** |
| `@zakonkz_kaz` | 274 | ~3,665 | **7%** |
| `@aqorda_resmi` | 249 | ~2,538 | **10%** |
| `@KZgovernment` | 245 | ~2,423 | **10%** |
| `@atamekenbusiness` | 372 | ~2,548 | 15% |
| `@ztb_qaz` | 311 | ~1,908 | 16% |
| `@newsnurkz` | 373 | ~2,373 | 16% |
| `@commentariuskz` | 390 | ~1,784 | 22% |
| `@tengrinews` | 314 | ~1,256 | 25% |
| `@LSnews` | 447 | ~1,534 | 29% |
| `@tengri_live` | 422 | ~1,394 | 30% |
| `@qumash_kz` | 372 | ~1,106 | 34% |
| `@samrukkazynaofficial` | 165 | ~475 | 35% |
| `@kapitalkz` | 450 | ~1,262 | 36% |
| `@tengri_kz` | 395 | ~1,049 | 38% |
| `@vlastkz` | 428 | ~1,077 | 40% |
| `@tengenomika` | 343 | ~805 | 43% |
| `@halykfinance` | 425 | ~908 | 47% |
| `@manualanomics` | 113 | ~190 | 59% |
| `@ForbesKaz` | 420 | ~352 | **119%** |

`@ForbesKaz` exceeds 100% because it slowed slightly over the summer - the mark of a channel whose wave-1 record is complete. Every other channel sits at 5-47%.

Note the **posts/day inside the covered span is normal** (column 8 of the main table; wave-2 rates are comparable or lower). Density is fine where data exists. What is missing is entire months, not scattered posts.

---

## 3. Monthly post counts (wave-1 rows)

| channel | 2025-12 | 2026-01 | 2026-02 | 2026-03 | 2026-04 | 2026-05\* | total |
|---|---|---|---|---|---|---|---|
| `@aqorda_resmi` | 0 | 0 | 0 | 0 | 0 | 249 | 249 |
| `@tv24kz_kaz` | 0 | 0 | 0 | 0 | 0 | 165 | 165 |
| `@kursivm` | 0 | 0 | 0 | 0 | 0 | 220 | 220 |
| `@tv24kz_rus` | 0 | 0 | 0 | 0 | 0 | 213 | 213 |
| `@qazaqstantv` | 0 | 0 | 0 | 0 | 0 | 243 | 243 |
| `@zakonkz` | 0 | 0 | 0 | 0 | 0 | 247 | 247 |
| `@zakonkz_kaz` | 0 | 0 | 0 | 0 | 0 | 274 | 274 |
| `@ztb_qaz` | 0 | 0 | 0 | 0 | 36 | 275 | 311 |
| `@KZgovernment` | 0 | 0 | 0 | 0 | 72 | 173 | 245 |
| `@commentariuskz` | 0 | 0 | 0 | 0 | 155 | 235 | 390 |
| `@atamekenbusiness` | 0 | 0 | 0 | 0 | 130 | 242 | 372 |
| `@newsnurkz` | 0 | 0 | 0 | 0 | 162 | 211 | 373 |
| `@atamekenbusiness_qaz` | 0 | 0 | 0 | 0 | 218 | 153 | 371 |
| `@tengrinews` | 0 | 0 | 0 | 0 | 178 | 136 | 314 |
| `@qumash_kz` | 0 | 0 | 0 | 0 | 212 | 160 | 372 |
| `@LSnews` | 0 | 0 | 0 | 46 | 262 | 139 | 447 |
| `@tengri_live` | 0 | 0 | 0 | 53 | 258 | 111 | 422 |
| `@kapitalkz` | 0 | 0 | 0 | 130 | 223 | 97 | 450 |
| `@tengri_kz` | 0 | 0 | 0 | 136 | 167 | 92 | 395 |
| `@vlastkz` | 0 | 0 | 23 | 165 | 155 | 85 | 428 |
| `@samrukkazynaofficial` | 0 | 0 | 8 | 50 | 67 | 40 | 165 |
| `@tengenomika` | 0 | 0 | 50 | 101 | 130 | 62 | 343 |
| `@halykfinance` | 0 | 0 | 91 | 119 | 140 | 75 | 425 |
| `@ForbesKaz` | **45** | **81** | **88** | **79** | **89** | 38 | 420 |
| `@manualanomics` | **27** | **16** | **20** | **17** | **26** | 7 | 113 |

\* May counts are truncated at 2026-05-19 by the wave-1/wave-2 split (see Caveats).

`@ForbesKaz` and `@manualanomics` are the only two channels with a **flat** monthly profile - the shape a genuine 6-month collection produces. Every other row is a ramp that starts at zero and rises toward May, and the ramp's onset date tracks channel volume. `@ForbesKaz` posts 45-89/month all six months; `@zakonkz`, a far busier channel, has 0 for five of them.

---

## 4. Comments (wave-1 rows)

| channel | 2025-12 | 2026-01 | 2026-02 | 2026-03 | 2026-04 | 2026-05\* | total | min_date |
|---|---|---|---|---|---|---|---|---|
| `@qumash_kz` | 0 | 0 | 0 | 0 | 5874 | 4102 | 9976 | 2026-04-07 |
| `@tengri_live` | 0 | 0 | 0 | 411 | 1821 | 757 | 2989 | 2026-03-25 |
| `@zakonkz` | 0 | 0 | 0 | 0 | 0 | 2431 | 2431 | 2026-05-08 |
| `@commentariuskz` | 0 | 0 | 0 | 0 | 519 | 863 | 1382 | 2026-04-22 |
| `@atamekenbusiness` | 0 | 0 | 0 | 0 | 419 | 825 | 1244 | 2026-04-22 |
| `@halykfinance` | 0 | 0 | 129 | 237 | 185 | 72 | 623 | 2026-02-09 |
| `@atamekenbusiness_qaz` | 0 | 0 | 0 | 0 | 332 | 206 | 538 | 2026-04-13 |
| `@tengenomika` | 0 | 0 | 26 | 112 | 246 | 95 | 479 | 2026-02-16 |
| `@kapitalkz` | 0 | 0 | 0 | 115 | 184 | 72 | 371 | 2026-03-05 |
| `@LSnews` | 0 | 0 | 0 | 29 | 147 | 78 | 254 | 2026-03-26 |
| `@kursivm` | 0 | 0 | 0 | 0 | 0 | 237 | 237 | 2026-05-12 |
| `@manualanomics` | **35** | **22** | **40** | 20 | 30 | 12 | 159 | **2025-12-01** |
| `@ForbesKaz` | 0 | 0 | 0 | 0 | 5 | 85 | 90 | 2026-04-28 |
| `@tv24kz_rus` | 0 | 0 | 0 | 0 | 0 | 52 | 52 | 2026-05-10 |
| `@tv24kz_kaz` | 0 | 0 | 0 | 0 | 0 | 41 | 41 | 2026-05-13 |
| `@zakonkz_kaz` | 0 | 0 | 0 | 0 | 0 | 10 | 10 | 2026-05-05 |

Zero wave-1 comments: `@KZgovernment`, `@aqorda_resmi`, `@qazaqstantv`, `@samrukkazynaofficial`, `@newsnurkz`, `@tengri_kz`, `@tengrinews`, `@vlastkz`, `@ztb_qaz`, `@economy_kz`, `@nationalbank_kz`, `@nationalbankkz`.

Comments inherit the truncation exactly as predicted: each channel's comment `min_date` matches its post `min_date` to within a couple of days (`@halykfinance` 2026-02-09/2026-02-09, `@kapitalkz` 2026-03-05/2026-03-05, `@LSnews` 2026-03-26/2026-03-26, `@zakonkz` 2026-05-08/2026-05-08). Comments are only fetched for posts that were collected, so **every dropped post silently dropped its whole comment thread**.

`@manualanomics` is again the exception - the only channel with December and January comments, and the only channel whose posts reached December.

This is the material point for the mass layer: the comment corpus is the sentiment substrate, and its December-March coverage is missing because the *posts* were never collected, not because the threads were empty.

---

## 5. Government layer

Government channels: `@KZgovernment`, `@nationalbankkz`, `@nationalbank_kz`, `@aqorda_resmi`, `@samrukkazynaofficial`, `@tv24kz_kaz`, `@tv24kz_rus`, `@qazaqstantv`.

### Monthly totals (wave-1 rows)

| 2025-12 | 2026-01 | 2026-02 | 2026-03 | 2026-04 | 2026-05\* |
|---|---|---|---|---|---|
| **0** | **0** | **8** | 50 | 139 | **1083** |

Zero government posts in December and January; 8 in February; 1,083 in May - a **135x ratio** between February and May across a window in which these channels' own activity is essentially flat (wave-2 rates: `@qazaqstantv` 22.0/day, `@tv24kz_kaz` 19.6, `@tv24kz_rus` 18.6, `@aqorda_resmi` 14.4, `@KZgovernment` 13.8).

### Per-channel

| channel | wave-1 posts | min_date | Dec | Jan | Feb | Mar | Apr | May\* |
|---|---|---|---|---|---|---|---|---|
| `@aqorda_resmi` | 249 | 2026-05-13 | 0 | 0 | 0 | 0 | 0 | 249 |
| `@KZgovernment` | 245 | 2026-04-23 | 0 | 0 | 0 | 0 | 72 | 173 |
| `@qazaqstantv` | 243 | 2026-05-09 | 0 | 0 | 0 | 0 | 0 | 243 |
| `@tv24kz_rus` | 213 | 2026-05-10 | 0 | 0 | 0 | 0 | 0 | 213 |
| `@samrukkazynaofficial` | 165 | 2026-02-25 | 0 | 0 | 8 | 50 | 67 | 40 |
| `@tv24kz_kaz` | 165 | 2026-05-13 | 0 | 0 | 0 | 0 | 0 | 165 |
| `@nationalbankkz` | 0 | - | 0 | 0 | 0 | 0 | 0 | 0 |
| `@nationalbank_kz` | 0 | - | 0 | 0 | 0 | 0 | 0 | 0 |

The single government channel with any February/March coverage is `@samrukkazynaofficial` - **the lowest-volume government channel in the set** (2.7 posts/day). The four busiest government channels have literally zero posts before May. Genuine institutional silence does not select for posting volume; a fixed message budget walked backward does exactly that.

### Empty government days in the analysis window

Using only wave-1 rows (`date < 2026-05-20`), over 2026-02-01 ... 2026-05-25: **39 of 114 days have zero government posts.** Six of those (2026-05-20 ... 05-25) are an artifact of the wave-1/wave-2 cutoff, so the honest figure is the trimmed one:

**2026-02-01 ... 2026-05-19 - 33 empty days of 108:**

| month | empty days | days in window | % empty |
|---|---|---|---|
| 2026-02 | **24** | 28 | **86%** |
| 2026-03 | 5 | 31 | 16% |
| 2026-04 | 3 | 30 | 10% |
| 2026-05 (to 19th) | 1 | 19 | **5%** |

**The empty days cluster sharply in February and decay monotonically toward May - 86% -> 16% -> 10% -> 5%.** This is the truncation signature, not genuine silence. Under genuine institutional silence the empty days would be spread roughly evenly across the window (with, if anything, more gaps around holidays than in February). Instead the emptiness is a strict function of distance backward from `COLLECTION_END`, which is precisely the axis along which the 500-message budget was spent.

**Conclusion for the government layer: the sparsity is a collection artifact.** The `S_gov` series is not measuring institutional communication volume before ~May 2026; it is measuring where each channel's message budget ran out.

### Bearing on the recorded methodology

[config.py:42-47](scripts/config.py#L42-L47) documents the narrowing of the final corpus to the analysis window and attributes the December-January sparsity to Telegram itself:

> `плотность массовых комментариев до февраля недостаточна: Telegram API плохо отдаёт старые ветки обсуждений, и за дек–янв набирается ~142 документа против ~8000 за март–май`

That diagnosis is not supported by this check. `@manualanomics` returned December and January comments normally (35 and 22), and `@ForbesKaz` returned December and January posts normally (45 and 81) - through the same API, in the same run. The ~142 documents for Dec-Jan is what a 500-message budget leaves behind, not what the API is willing to serve. The analysis-window restriction may still be the right call on other grounds, but this particular justification for it should be corrected.

---

## 6. Caveats

- **The wave-1/wave-2 split is approximate at the recent end.** Wave 1's window ran to 2026-05-25 and wave 2's starts at 2026-05-20, so the 1,632 post rows dated 2026-05-20 ... 2026-05-25 (of 36,923 total) cannot be assigned by date and are counted as wave 2 here. This understates wave-1 May volume and is why max_date is 2026-05-19 for nearly every channel. It does **not** affect `min_date`, the day-gap, or any monthly count before May - the decisive measurements.
- **`@halykfinance` and `@kapitalkz` had two budgets**, not one: 200 messages at 02:02 plus 500 at 03:02 (the earlier run resolved only these two of its seven handles; the other five were invalid usernames). `@KZgovernment` likewise had 100 + 500. Their deeper reach reflects the larger combined budget, not an absence of truncation - all three still stop well short of 2025-12-01.
- **Post counts here are text posts.** Media messages without text are discarded by the parser but consume budget, so "500" is a ceiling on messages walked, and the posts retained are always fewer.
- Per-channel figures come from `data/raw/telegram/*_posts.parquet`; the nine news channels store posts in `*_news_posts.parquet`, which the `*_posts.parquet` glob already matches - they are counted once.

---

## 7. What this implies (not acted on)

Stated for the record only; no files were changed and no collection was run.

1. Wave-1 data for 23 channels is unusable as a volume or daily-frequency series before each channel's `min_date`. Any daily aggregation over 2026-02-01 ... 2026-05-25 that treats absent days as zero-activity days is measuring the cap.
2. A re-collection would need `--limit-per-channel` set well above the window's true message count (the busiest channels need >=5,000 for 176 days) - and, because `skip_ids` still consumes budget, a re-run over already-collected channels needs headroom for the duplicates it will re-walk, or an `offset_date` set to the oldest post already held rather than `COLLECTION_END`.
3. Worth fixing regardless: the parser should log a warning when a walk terminates on budget exhaustion rather than on `reached_start`. That single line would have made this visible in May.
