# Annotation wave 2: decisions and limitations (2026-10-05)

Working record for annotation wave 2. The sampler is `scripts/build_wave2_sample.py` (commit `2d6e0b0`). Sampling figures are in `data/annotation/wave2/wave2_sampling_report.json`; the design summary is `logs/wave2/design.json` (not in git).

## Sample (checkpoint B, accepted 2026-10-05)

- Drawn by `build_wave2_sample.py draw` at commit `2d6e0b0` with clean code: 1,482 documents in 89 strata. All 13 built-in checks passed, and an independent read-only check passed too.
- **cs_detector**: the top account gave **3 of 40** documents. The expected count was 1.78, and the chance of 3 or more was 0.26 (hypergeometric). The cap was not applied, by the rule stated before the draw (cap only if n_h x top-account share >= 2; here 1.78).
- **Blind membership.** The kappa list is sealed: it sits in `data/annotation/wave2/sealed/` (git-ignored) with a random nonce. Git holds only its SHA-256, in `wave2_preregistration.json`, as a pre-registration that the list was fixed before labelling. The drift list and its insertion positions will be sealed the same way at checkpoint C. The sealed files are committed only after labelling ends.
  - **The salt is stored with each list.** The nonce sits in the sealed file next to its list (`wave2_kappa.json`, later `wave2_drift.json`) and is committed together with the list after labelling ends; without it the pre-registration could not be verified. Checked 2026-10-05: the hash recomputed from `wave2_kappa.json` equals the registered one.
  - The committed sample key holds only doc_id, stratum, N_h, n_h, π, weight and the labelling order of the 1,482 sampled documents.
- **Limitation:** blindness is procedural. Kappa membership, and later drift membership, can be recomputed from the committed code and seeds, by design, so that the draw can be audited. The annotator does not run these steps.

## Drift check (accepted at checkpoint C, 2026-10-05)

Purpose: about 20 gold documents, labelled blind a second time inside the wave-2 sequence, measure the annotator's self-agreement and drift.

**Rule "touched".** A gold document is excluded if any criterion holds. The criteria are applied mechanically; ambiguous cases follow the rule, not a judgement.

| criterion | definition | gold documents |
|---|---|---:|
| T1 | on any list in `data/annotation/recheck/*.csv` (the v1.1 recheck list holds 81; all 45 documents whose labels changed since June are on it) | 81 |
| T2 | on the wave-2 re-review list | 2 |
| (a) heat / ТЭЦ -> `tariffs` | text matches heat terms (ТЭЦ, ТЭС, теплоснаб-, теплосет-, отоплен-, котельн-, жылу, жылыт-), or topic `tariffs` | 21 |
| (b) no Kazakhstan -> `off_topic` | on-topic, and the text has no Kazakhstan anchor (Казахстан, Қазақстан, РК, ҚР, KZ, тенге, теңге, Астана, Алматы, Шымкент, Караганда, Нацбанк, Ұлттық банк, акимат, әкімдік, аким, әкім, Мажилис, Мәжіліс, Сенат, Токаев, ЕАЭС, Самрук, ЕНПФ, БЖЗҚ, МРП, АЕК) | 77 |
| (c) grids and generation -> `other` | text matches КЕГОК, KEGOC, ГЭС, АЭС, ВИЭ, возобновля-, генерац-, электросет-, электростанц-, энергосистем-, энергоблок-, электр желі, электр станс-, энергия өндір- | 19 |
| (d) fuel production -> `other` | text matches добыч-, нефтедобыч-, НПЗ, нефтеперераб-, мұнай өндір-, газ өндір-, месторожд-, кен орн-, экспорт нефти, мұнай экспорт-, or topic `fuel` | 22 |
| (e) official's direct speech in a government channel | government layer, on-topic, with quotation marks or a speech verb (сказал, заявил, отметил, подчеркнул, сообщил, по словам, деді, атап өтті, мәлімдеді, айтты, сөзінше) | 41 |
| (f) advertising | no label change; excludes nothing | 0 |

170 gold documents are touched; the pool is 330. **Selection:** simple random samples of 10 on-topic and 10 off-topic documents from the pool, seed 20261009, documents ordered by gold uuid. The selection code is `scripts/wave2_labelling.py` (`drift_touched`, `select_drift`); patterns are matched with Python `re`, case-insensitive.

**Implementation correction (2026-10-05, before any labelling; the rule text is unchanged).** The summary first shown to the author was computed by a scratch script that matched the patterns with pandas `.str.contains`. Under pandas 3 with pyarrow strings that call runs RE2, where `\b` is a word boundary for ASCII only. So every alternative with `\b` around a Cyrillic word never matched: ТЭС, ГЭС, АЭС, ВИЭ, НПЗ, РК, ҚР, аким, әкім, МРП, АЕК. The selection code now matches with Python `re` and executes the rule as written; a test with independent expectations caught the difference.
- Counts before the correction: (b) 82, (c) 17, (d) 21; touched 171, pool 329.
- Selection before the correction: mass 11, blogger 9; off_topic 10, other 5, currency 2, wages 1, pensions 1, inflation 1; sentiment 0: 17, -1: 3; ru 11, kz 6, mixed 3.
- The table above and the selected set below are after the correction. **The author confirmed the execution fix at checkpoint C (2026-10-05); both sets of numbers are kept here.**

**Refinement record.** The rule was refined once, on 2026-10-05, before any labelling, after the author had seen only a count summary of the selected set:
- Criterion (e) was restricted to government documents. Codebook rule (e) changes labels only there.
- "Others' speech -> 0" for blogger and mass documents is pre-existing §3.3, «Цитирование чужого мнения». The section is identical in codebook v1.0 (dated 2026-05-30, used for the June gold labelling) and v1.1, with no restriction by layer: «Если цитирующий не добавляет эмоциональной окраски — **нейтрал (0)**. Это пересказ факта. Если добавляет … — **по интонации автора**».

The rule will not be changed again, whatever the composition of the selection.

**Selected set** (counts only; texts and identifiers are not shown to the annotator):

| breakdown | counts |
|---|---|
| layer | mass 10, blogger 10 |
| topic | off_topic 10, other 5, pensions 2, inflation 1, currency 1, wages 1 |
| sentiment | 0: 18, -1: 2 |
| language | ru 11, kz 7, mixed 2 |

**Safeguards.**
- Labels go to a separate file; `data/annotation/sample_for_labeling.parquet` is never overwritten.
- Only untouched documents are drawn, by the rule above.
- Every disagreement is attributed to one of three causes:
  - drift;
  - a rule change;
  - an interface change: gold was labelled with the channel and the actor field visible, while wave 2 is blind.
- The documents are excluded from all wave-2 estimates.
- In the interface they are indistinguishable from other wave-2 documents: loaded from the wave-2 labelling file with empty label fields, with no gold marker, no different file indicator and no ordering cue, and with the same identifier format.

**Limitations, consequences of the exclusion rule:**
- No government document is in the selection. The pool holds no on-topic government document, and none of its 28 off-topic government documents was drawn.
- The pool holds no document with sentiment +1, so drift towards or away from +1 cannot be observed.
- The on-topic pool is mostly blogger: 45 of 58.
- With 20 documents this is a rough check, not a precise estimate: the interval for the share of agreement is about ±0.2.

**Cost:** about 10 minutes of labelling.

## Blind labelling interface (checkpoint C, accepted 2026-10-05)

The labelling file (`scripts/wave2_labelling.py build`) holds, per document: a neutral position id (`W2-0001`), the text, the date, the word count, whether it is a comment, and empty label fields. The interface (`annotation_ui.py`, blind mode) therefore cannot show the channel, layer, actor type, language, stratum, v0 score, keyword fields or the corpus doc_id.

- **(a) Parent post: not shown.** Gold was labelled without parent text. The earliest interface in git (`9d89452`, 2026-09-04) shows the comment's own text only. The gold file at that commit has no parent column, so the June interface could not have shown one either. Wave 2 matches gold.
- **(d) Actor-type field: dropped in wave 2.** The layer comes from metadata, so no pre-filled actor value is shown; `label_actor_confirmed` stays empty.
- **(e) Channel signatures in post text** (for example «📱 @KZgovernment», «t.me/…», «Подписывайтесь на …») are **not stripped**: gold was labelled with them, and the classifier sees them. **Limitation:** channel blindness is partial for posts.
- **(b) Kappa second pass:** `wave2_labelling.py kappa-pass2 --coder <name>` writes a separate file with only the 100 kappa documents. They keep the same relative order and the same display, have empty fields, and get new ids `K2-001...`, so first-pass labels cannot be looked up by id. The file is usable by a second coder, or by the author after at least 2 weeks. **Decided:** new K2 ids; the K2 -> W2 mapping is stored only in the sealed directory.
- **(c) Date display - decided: full date, Astana calendar** (`--date-mode full`). **Limitations:**
  - a date may prime event-related expectations (referendum, devaluation news), so the label can follow the date rather than the text;
  - gold showed the UTC date, wave 2 shows the Astana date, so a document posted late in the evening (19:00-24:00 UTC) shows a date one day later than gold would have.

## Code-switching field (accepted at checkpoint C, 2026-10-05)

**Decided: variant B, with the running glossary; codebook §5.2 takes effect on 2026-10-05.** A Russian word inside a Kazakh sentence, or the reverse, counts if a common Kazakh (or Russian) equivalent exists in everyday use; established loanwords that a Kazakh newspaper would write in that sentence do not count. Proper nouns, organisation and brand names, quoted spans, glosses in brackets and names of realia do not count.

**Running glossary.**
- Every borderline word decided during labelling is appended to `data/annotation/wave2/cs_glossary.csv`, with four columns: word, decision (counts / does not count), short reason, and the first wave-2 item where it was decided.
- Later documents follow the glossary, so decisions stay consistent and reproducible.

**Time cost:** measured on the first 50 labelled comments from the interface's event timestamps, instead of the assumed 2-3 s.

**Limitation:** the list of the 20 scan flags checked by hand in `RECALL_CHECK_2026-09-29.md` §E (19 true) was not saved, so that check cannot be repeated. The §E examples table is the only record of individual checked flags.

## Notes for future texts

- **Gold-labelling hotkeys never worked.** The interface passed `{key: button label}` to `streamlit_shortcuts.add_keyboard_shortcuts`, while the installed version (0.3.0, installed 2026-06-07 00:00, just before the gold labelling, and unchanged since) expects `{button key: shortcut}`. No button carried a key such as `1` or `Enter`, so no shortcut could fire. Evidence: the mapping in the earliest interface in git (`9d89452`), the installed library code, and the install timestamp; the June interface itself is not in git. Any statement, for example in the earlier report, that hotkeys sped up the gold labelling is therefore inaccurate. Wave 2 uses its own handler, tested live.
