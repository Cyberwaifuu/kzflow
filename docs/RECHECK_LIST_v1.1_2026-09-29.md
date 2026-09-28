# Recheck list for codebook v1.1 (2026-09-29)

These are the documents in the gold set and the recall sample that the v1.1 rules in `docs/annotation_guidelines.md` may affect. **No label has been changed.** Each row is to be re-checked by hand in the annotation UI.

## Scope and rules

| rule | guideline § | selected | gold | recall |
|---|---|---|---:|---:|
| **R1** Directives: sentiment = evaluation, not intention | §3.6 | every government document | 75 | 40 |
| **R2** Complaint about a media outlet's error | §3.7 | documents whose `notes` mention one | **0** | **0** |
| **R3** `policy_rate` = base rate only; `fuel` = domestic fuel prices only | §4 | every document tagged `policy_rate` (12) or `fuel` (9) | 21 | 0 |
| **R4** Government layer composition | §9 | none: this changes no labels | - | - |
| **R5** Parallel kz+ru posts labelled once | §5.1 | posts the RECALL_CHECK §C parallel detector flags | 22 | 4 |
| **total distinct documents** | | | **97** | **40** |

- All R5 posts are also R1, except gold #114, which is an off-topic comment.
- No R3 document is in the government layer.
- For R2, neither set has a note about a media error: the gold set has one note in total, the recall sample ten. A text search found one likely case; it is listed under *Outside the defined scope* below.

**Priority** (`pri` column):
- **A**: government document currently at **+1**. R1 is most likely to move these to 0. Gold 13, recall 5.
- **B**: on-topic government document at 0 or -1 (an explicit outcome or problem may change the label), every R3 document, and on-topic parallel posts. Gold 55, recall 0.
- **C**: off-topic government document. R1 cannot change a label that is excluded by topic, so these need a topic check only. Gold 29 (including #114), recall 35.

## How to find a row in the UI

- **Gold set:** `streamlit run scripts/annotation_ui.py -- --input data/annotation/sample_for_labeling.parquet`
- **Recall sample:** `streamlit run scripts/annotation_ui.py -- --input data/annotation/filter_rejected_sample_2026-09-10.parquet`

Two ways to reach a row:
- `#` is the position under «Все документы».
- `stratum, pos` is the position after choosing the stratum under «По стратуму» -> «Показать стратум». The UI shows it as «позиция N из M».

In the gold set the UI shows `doc_id` as a uuid; the `UI doc_id` column gives its first 8 characters. In the recall sample, `doc_id` is the document name itself.

The v1.0 labels are in git: the gold set at HEAD, the recall sample at `5472f6c`. Changes can be diffed after the recheck. Pressing «Сохранить» rewrites `labeled_at` even when the labels stay the same.

## Gold set (97)

| pri | # | stratum, pos | UI doc_id | document | sent | topic | conf | rules |
|---|---:|---|---|---|---:|---|---:|---|
| A | 4 | government_kz, 1 | `b5d2fb77` | post @samrukkazynaofficial:8712 | +1 | tariffs | 2 | R1, R5 parallel |
| A | 81 | government_kz, 2 | `cac54a09` | post @samrukkazynaofficial:8707 | +1 | tariffs | 2 | R1, R5 parallel |
| A | 124 | government_kz, 3 | `63e40b69` | post @samrukkazynaofficial:8699 | +1 | other | 2 | R1, R5 parallel |
| A | 21 | government_ru, 3 | `927b082a` | post @KZgovernment:23635 | +1 | other | 3 | R1 |
| A | 43 | government_ru, 8 | `c47c63c7` | post @KZgovernment:23476 | +1 | tariffs | 2 | R1 |
| A | 61 | government_ru, 9 | `f0de216c` | post @aqorda_resmi:32812 | +1 | other | 3 | R1 |
| A | 64 | government_ru, 10 | `1b665590` | post @KZgovernment:23789 | +1 | taxes | 3 | R1 |
| A | 79 | government_ru, 12 | `f4574017` | post @KZgovernment:23545 | +1 | taxes, tariffs | 3 | R1 |
| A | 92 | government_ru, 15 | `05c5909e` | post @KZgovernment:23519 | +1 | taxes, wages | 2 | R1 |
| A | 115 | government_ru, 16 | `74eb4d83` | post @KZgovernment:23698 | +1 | other | 2 | R1 |
| A | 133 | government_ru, 17 | `3b50bb49` | post @KZgovernment:23326 | +1 | other | 3 | R1 |
| A | 300 | government_ru, 31 | `1c854dfa` | post @aqorda_resmi:32876 | +1 | other, tariffs | 2 | R1 |
| A | 469 | government_ru, 49 | `e97e6ea7` | post @tv24kz_rus:25546 | +1 | other | 2 | R1 |
| B | 179 | blogger_kz, 11 | `89810122` | post @atamekenbusiness_qaz:26376 | 0 | pensions, fuel, other | 2 | R3 fuel |
| B | 491 | blogger_kz, 38 | `39d7f5bd` | post @atamekenbusiness_qaz:25956 | 0 | fuel | 3 | R3 fuel |
| B | 1 | blogger_ru, 1 | `4f0d1cc3` | post @halykfinance:4516 | 0 | fuel, currency | 3 | R3 fuel |
| B | 6 | blogger_ru, 3 | `40c3edfb` | post @vlastkz:22483 | 0 | fuel, taxes, tariffs | 3 | R3 fuel |
| B | 70 | blogger_ru, 15 | `0a0acfc9` | post @kapitalkz:14942 | +1 | currency, policy_rate, inflation | 3 | R3 policy_rate |
| B | 181 | blogger_ru, 33 | `73275007` | post @kapitalkz:14934 | 0 | policy_rate | 2 | R3 policy_rate |
| B | 200 | blogger_ru, 38 | `750345c1` | post @vlastkz:22281 | 0 | taxes, policy_rate, other | 2 | R3 policy_rate |
| B | 241 | blogger_ru, 49 | `6e4aa963` | post @kapitalkz:14966 | 0 | currency, policy_rate | 3 | R3 policy_rate |
| B | 283 | blogger_ru, 60 | `35f15328` | post @tengenomika:9557 | 0 | inflation, policy_rate | 3 | R3 policy_rate |
| B | 313 | blogger_ru, 69 | `2042074a` | post @atamekenbusiness:32309 | 0 | fuel | 3 | R3 fuel |
| B | 372 | blogger_ru, 81 | `11fb6f25` | post @kapitalkz:15157 | 0 | inflation, wages, policy_rate | 2 | R3 policy_rate |
| B | 172 | government_kz, 4 | `b415e579` | post @samrukkazynaofficial:8739 | 0 | tariffs | 2 | R1, R5 parallel |
| B | 190 | government_kz, 5 | `8216eac4` | post @samrukkazynaofficial:8902 | 0 | tariffs | 2 | R1, R5 parallel |
| B | 204 | government_kz, 6 | `db471499` | post @samrukkazynaofficial:8875 | 0 | tariffs | 2 | R1, R5 parallel |
| B | 205 | government_kz, 7 | `be273b38` | post @samrukkazynaofficial:8854 | 0 | other | 2 | R1, R5 parallel |
| B | 238 | government_kz, 8 | `7beb43e4` | post @samrukkazynaofficial:8742 | 0 | tariffs | 2 | R1, R5 parallel |
| B | 304 | government_kz, 10 | `2cdda3d5` | post @samrukkazynaofficial:8863 | 0 | tariffs | 2 | R1, R5 parallel |
| B | 331 | government_kz, 11 | `1431b7eb` | post @samrukkazynaofficial:8747 | 0 | other | 2 | R1, R5 parallel |
| B | 335 | government_kz, 12 | `b98e8ccb` | post @samrukkazynaofficial:8925 | 0 | tariffs | 2 | R1, R5 parallel |
| B | 360 | government_kz, 13 | `1df13b85` | post @samrukkazynaofficial:8969 | 0 | other | 2 | R1, R5 parallel |
| B | 444 | government_kz, 17 | `9a54908a` | post @samrukkazynaofficial:8886 | 0 | other | 2 | R1, R5 parallel |
| B | 470 | government_kz, 19 | `435558f3` | post @samrukkazynaofficial:8807 | 0 | other | 2 | R1, R5 parallel |
| B | 120 | government_mixed, 1 | `c14ee136` | post @samrukkazynaofficial:9139 | 0 | other | 2 | R1, R5 parallel |
| B | 323 | government_mixed, 3 | `6facb49c` | post @KZgovernment:23728 | 0 | other | 3 | R1, R5 parallel |
| B | 10 | government_ru, 1 | `dbd8ea90` | post @KZgovernment:23334 | 0 | other | 3 | R1 |
| B | 27 | government_ru, 6 | `12f8f6f0` | post @KZgovernment:23788 | -1 | taxes, wages | 3 | R1 |
| B | 80 | government_ru, 13 | `80c3fceb` | post @tv24kz_rus:25742 | 0 | other | 2 | R1 |
| B | 155 | government_ru, 19 | `05bd6ed8` | post @KZgovernment:23655 | 0 | other, tariffs | 2 | R1 |
| B | 166 | government_ru, 20 | `55035764` | post @KZgovernment:23485 | 0 | tariffs | 2 | R1 |
| B | 169 | government_ru, 21 | `e21e6db0` | post @KZgovernment:23478 | 0 | tariffs | 2 | R1 |
| B | 173 | government_ru, 22 | `7a83cc61` | post @tv24kz_rus:25534 | 0 | other | 2 | R1 |
| B | 185 | government_ru, 23 | `eb12713e` | post @KZgovernment:23514 | 0 | tariffs | 2 | R1 |
| B | 243 | government_ru, 27 | `d9e3956e` | post @samrukkazynaofficial:8826 | 0 | other | 2 | R1 |
| B | 299 | government_ru, 30 | `4130947f` | post @KZgovernment:23574 | 0 | other | 2 | R1 |
| B | 322 | government_ru, 32 | `676ae804` | post @KZgovernment:23462 | 0 | tariffs | 3 | R1 |
| B | 347 | government_ru, 35 | `a190c8c2` | post @KZgovernment:23794 | 0 | other | 2 | R1 |
| B | 355 | government_ru, 36 | `f904c8d8` | post @samrukkazynaofficial:8690 | 0 | other, tariffs | 2 | R1 |
| B | 392 | government_ru, 39 | `81e39fa5` | post @tv24kz_rus:25884 | 0 | taxes | 2 | R1 |
| B | 403 | government_ru, 40 | `d6835092` | post @KZgovernment:23557 | 0 | other | 2 | R1 |
| B | 405 | government_ru, 41 | `bbb4d644` | post @KZgovernment:23620 | 0 | other | 3 | R1 |
| B | 406 | government_ru, 42 | `77660818` | post @KZgovernment:23518 | 0 | taxes | 3 | R1 |
| B | 455 | government_ru, 47 | `47048950` | post @tv24kz_rus:25429 | 0 | wages | 2 | R1 |
| B | 459 | government_ru, 48 | `3bc6e642` | post @KZgovernment:23760 | 0 | other | 2 | R1 |
| B | 487 | government_ru, 50 | `5e421a89` | post @KZgovernment:23615 | 0 | other | 2 | R1 |
| B | 492 | government_ru, 52 | `8c287117` | post @KZgovernment:23489 | 0 | tariffs | 3 | R1 |
| B | 2 | mass_kz, 1 | `a97d8fe6` | comment @atamekenbusiness_qaz:299748 | -1 | fuel | 3 | R3 fuel |
| B | 28 | mass_ru, 4 | `937efef4` | comment @halykfinance:1952 | 0 | fuel, currency | 2 | R3 fuel |
| B | 176 | mass_ru, 56 | `350bca1a` | comment @manualanomics:1659 | -1 | policy_rate | 2 | R3 policy_rate |
| B | 255 | mass_ru, 82 | `99e44813` | comment @tengenomika:26220 | -1 | fuel | 3 | R3 fuel |
| B | 261 | mass_ru, 83 | `a53f46b8` | comment @halykfinance:1621 | 0 | policy_rate, inflation | 3 | R3 policy_rate |
| B | 271 | mass_ru, 85 | `4e3f4a14` | comment @tengenomika:24274 | 0 | policy_rate | 2 | R3 policy_rate |
| B | 275 | mass_ru, 89 | `35c3b9a6` | comment @tengenomika:26226 | -1 | fuel, tariffs, inflation | 3 | R3 fuel |
| B | 279 | mass_ru, 90 | `76070b80` | comment @halykfinance:1551 | 0 | taxes, other, policy_rate | 2 | R3 policy_rate |
| B | 284 | mass_ru, 93 | `589d0aa9` | comment @tengenomika:26653 | -1 | policy_rate | 2 | R3 policy_rate |
| B | 398 | mass_ru, 132 | `bb40370b` | comment @atamekenbusiness:583182 | -1 | policy_rate | 3 | R3 policy_rate |
| C | 250 | government_kz, 9 | `6f1b8684` | post @samrukkazynaofficial:8892 | 0 | off_topic | 3 | R1, R5 parallel |
| C | 376 | government_kz, 14 | `1c34891b` | post @samrukkazynaofficial:8851 | 0 | off_topic | 3 | R1, R5 parallel |
| C | 389 | government_kz, 15 | `661db87c` | post @samrukkazynaofficial:8727 | 0 | off_topic | 3 | R1, R5 parallel |
| C | 411 | government_kz, 16 | `5fd884bd` | post @samrukkazynaofficial:8813 | 0 | off_topic | 3 | R1, R5 parallel |
| C | 461 | government_kz, 18 | `579eb966` | post @samrukkazynaofficial:8906 | 0 | off_topic | 3 | R1, R5 parallel |
| C | 153 | government_mixed, 2 | `3e2466f2` | post @tv24kz_rus:25803 | 0 | off_topic | 2 | R1 |
| C | 412 | government_mixed, 4 | `31292104` | post @aqorda_resmi:32568 | 0 | off_topic | 3 | R1 |
| C | 17 | government_ru, 2 | `42a8a99f` | post @aqorda_resmi:32839 | 0 | off_topic | 3 | R1 |
| C | 22 | government_ru, 4 | `bfcbcaaf` | post @aqorda_resmi:32621 | 0 | off_topic | 3 | R1 |
| C | 26 | government_ru, 5 | `aa7d9fb7` | post @tv24kz_rus:25635 | 0 | off_topic | 3 | R1 |
| C | 31 | government_ru, 7 | `5b2b4de8` | post @aqorda_resmi:32474 | 0 | off_topic | 3 | R1 |
| C | 67 | government_ru, 11 | `51ce33a3` | post @samrukkazynaofficial:9058 | 0 | off_topic | 3 | R1 |
| C | 83 | government_ru, 14 | `79e551a6` | post @tv24kz_rus:25628 | 0 | off_topic | 3 | R1 |
| C | 143 | government_ru, 18 | `26d36204` | post @aqorda_resmi:32681 | 0 | off_topic | 3 | R1 |
| C | 191 | government_ru, 24 | `9821ef74` | post @aqorda_resmi:32705 | 0 | off_topic | 3 | R1 |
| C | 201 | government_ru, 25 | `267d02dd` | post @samrukkazynaofficial:9183 | 0 | off_topic | 2 | R1 |
| C | 209 | government_ru, 26 | `319b5408` | post @tv24kz_rus:25679 | 0 | off_topic | 2 | R1 |
| C | 251 | government_ru, 28 | `49b09c61` | post @aqorda_resmi:32890 | 0 | off_topic | 3 | R1 |
| C | 253 | government_ru, 29 | `c37bde52` | post @tv24kz_rus:25481 | 0 | off_topic | 3 | R1 |
| C | 324 | government_ru, 33 | `15ba22cd` | post @aqorda_resmi:32554 | 0 | off_topic | 3 | R1 |
| C | 343 | government_ru, 34 | `5e054f1a` | post @tv24kz_rus:25915 | 0 | off_topic | 3 | R1 |
| C | 382 | government_ru, 37 | `c0a26a82` | post @aqorda_resmi:32542 | 0 | off_topic | 2 | R1 |
| C | 385 | government_ru, 38 | `03e2dbbf` | post @tv24kz_rus:25700 | 0 | off_topic | 3 | R1 |
| C | 423 | government_ru, 43 | `d2fcb750` | post @aqorda_resmi:32886 | 0 | off_topic | 3 | R1 |
| C | 434 | government_ru, 44 | `af0f1597` | post @tv24kz_rus:25452 | 0 | off_topic | 3 | R1 |
| C | 446 | government_ru, 45 | `a84f6238` | post @aqorda_resmi:32661 | 0 | off_topic | 3 | R1 |
| C | 449 | government_ru, 46 | `4f66f0aa` | post @tv24kz_rus:25751 | 0 | off_topic | 3 | R1 |
| C | 490 | government_ru, 51 | `05939d26` | post @tv24kz_rus:25828 | 0 | off_topic | 3 | R1 |
| C | 114 | mass_mixed, 11 | `bee5fb80` | comment @qumash_kz:2793304 | 0 | off_topic | 2 | R5 parallel |

## Recall sample (40)

| pri | # | stratum, pos | document | sent | topic | conf | rules |
|---|---:|---|---|---:|---|---:|---|
| A | 3 | government_kz, 1 | post @KZgovernment:25050 | +1 | other | 2 | R1, R5 parallel |
| A | 65 | government_kz, 6 | post @samrukkazynaofficial:9086 | +1 | other | 3 | R1, R5 parallel |
| A | 15 | government_ru, 3 | post @KZgovernment:22898 | +1 | tariffs | 2 | R1 |
| A | 74 | government_ru, 12 | post @samrukkazynaofficial:8415 | +1 | other | 2 | R1 |
| A | 79 | government_ru, 14 | post @KZgovernment:24647 | +1 | other | 3 | R1 |
| C | 14 | government_kz, 2 | post @qazaqstantv:50211 | 0 | off_topic | 3 | R1 |
| C | 19 | government_kz, 3 | post @qazaqstantv:51476 | 0 | off_topic | 3 | R1 |
| C | 30 | government_kz, 4 | post @aqorda_resmi:30369 | 0 | off_topic | 3 | R1, R5 parallel |
| C | 63 | government_kz, 5 | post @qazaqstantv:55170 | 0 | off_topic | 3 | R1 |
| C | 71 | government_kz, 7 | post @qazaqstantv:53075 | 0 | off_topic | 3 | R1 |
| C | 75 | government_kz, 8 | post @qazaqstantv:52707 | 0 | off_topic | 3 | R1 |
| C | 93 | government_kz, 9 | post @qazaqstantv:58500 | 0 | off_topic | 3 | R1 |
| C | 107 | government_kz, 10 | post @tv24kz_kaz:54856 | 0 | off_topic | 3 | R1 |
| C | 114 | government_kz, 11 | post @qazaqstantv:57299 | 0 | off_topic | 3 | R1 |
| C | 118 | government_kz, 12 | post @aqorda_resmi:29547 | 0 | off_topic | 3 | R1, R5 parallel |
| C | 10 | government_mixed, 1 | post @tv24kz_rus:23255 | 0 | off_topic | 3 | R1 |
| C | 52 | government_mixed, 2 | post @tv24kz_rus:22097 | 0 | off_topic | 3 | R1 |
| C | 77 | government_mixed, 3 | post @tv24kz_rus:21239 | 0 | off_topic | 2 | R1 |
| C | 117 | government_mixed, 4 | post @tv24kz_rus:20778 | 0 | off_topic | 3 | R1 |
| C | 4 | government_ru, 1 | post @tv24kz_rus:27387 | 0 | off_topic | 3 | R1 |
| C | 6 | government_ru, 2 | post @tv24kz_rus:24578 | 0 | off_topic | 3 | R1 |
| C | 21 | government_ru, 4 | post @aqorda_resmi:32693 | 0 | off_topic | 3 | R1 |
| C | 36 | government_ru, 5 | post @tv24kz_rus:20872 | 0 | off_topic | 3 | R1 |
| C | 40 | government_ru, 6 | post @tv24kz_rus:26544 | 0 | off_topic | 3 | R1 |
| C | 46 | government_ru, 7 | post @tv24kz_rus:27045 | 0 | off_topic | 3 | R1 |
| C | 56 | government_ru, 8 | post @tv24kz_rus:23506 | 0 | off_topic | 3 | R1 |
| C | 62 | government_ru, 9 | post @tv24kz_rus:25246 | 0 | off_topic | 3 | R1 |
| C | 69 | government_ru, 10 | post @aqorda_resmi:30853 | 0 | off_topic | 2 | R1 |
| C | 72 | government_ru, 11 | post @tv24kz_rus:22526 | 0 | off_topic | 3 | R1 |
| C | 76 | government_ru, 13 | post @tv24kz_rus:23741 | 0 | off_topic | 3 | R1 |
| C | 82 | government_ru, 15 | post @tv24kz_rus:21078 | 0 | off_topic | 3 | R1 |
| C | 86 | government_ru, 16 | post @tv24kz_rus:20862 | 0 | off_topic | 3 | R1 |
| C | 88 | government_ru, 17 | post @KZgovernment:23708 | 0 | off_topic | 2 | R1 |
| C | 103 | government_ru, 18 | post @tv24kz_rus:21435 | 0 | off_topic | 3 | R1 |
| C | 108 | government_ru, 19 | post @tv24kz_rus:28094 | 0 | off_topic | 2 | R1 |
| C | 110 | government_ru, 20 | post @aqorda_resmi:31223 | 0 | off_topic | 3 | R1 |
| C | 111 | government_ru, 21 | post @tv24kz_rus:24472 | 0 | off_topic | 3 | R1 |
| C | 115 | government_ru, 22 | post @tv24kz_rus:27859 | 0 | off_topic | 3 | R1 |
| C | 116 | government_ru, 23 | post @tv24kz_rus:22354 | 0 | off_topic | 3 | R1 |
| C | 119 | government_ru, 24 | post @tv24kz_rus:20945 | 0 | off_topic | 3 | R1 |

## Outside the defined scope (optional)

The criteria above do not select these documents, but the new rules may still apply to them.

| # | stratum, pos | UI doc_id | document | sent | topic | conf | why |
|---:|---|---|---|---:|---|---:|---|
| 59 | mass_ru, 13 | `9dbee302` | comment @tengenomika:25997 | +1 | currency | 2 | R1 if it relays a directive |
| 70 | blogger_ru, 15 | `0a0acfc9` | post @kapitalkz:14942 | +1 | currency, policy_rate, inflation | 3 | R1 if it relays a directive (also R3, listed above) |
| 109 | mass_ru, 34 | `32eff6dc` | comment @halykfinance:2427 | +1 | other | 2 | R1 if it relays a directive |
| 258 | blogger_ru, 52 | `49ef13df` | post @manualanomics:3741 | +1 | other | 2 | R1 if it relays a directive |
| 277 | blogger_ru, 58 | `fb3b43d4` | post @tengenomika:9340 | +1 | other | 3 | R1 if it relays a directive |
| 478 | mass_ru, 165 | `5d20f13e` | comment @kapitalkz:17370 | +1 | other | 2 | R1 if it relays a directive |

The last six rows are every non-government document at +1 in the gold set. The recall sample has none. The text search also found four comments criticising outlets rather than their errors (gold #126, #231, #244; recall #47). All four are already `off_topic`, which is the v1.1 outcome, so they need no change.
