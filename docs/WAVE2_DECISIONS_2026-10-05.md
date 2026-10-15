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

## Second coder for kappa (2026-10-11)

**Package.** `scripts/coder2_package.py kappa` builds one self-contained offline HTML file (tool `coder2-tool 1.1` since 2026-10-11, first built as 1.0: no install, no network, no server).
- It holds only the 100 sealed kappa documents, as K2-001...K2-100, in their relative wave-2 labelling order (`wave2_labelling.kappa_pass2`, decision (b) above). The sealed list is checked against its registered SHA-256 before the build.
- Per document it holds only the id, the text, the Astana date, the word count and the comment flag, exactly as the blind interface shows them. Channel, stratum, p, first-pass labels, W2 ids and user_hash are not in the file. The build checks this with a whitelist of keys and searches the page for W2 ids and corpus doc_ids.
- The K2 -> W2 -> document mapping is stored only in `sealed/wave2_kappa_pass2_coder2_map.parquet`. The build manifest is `sealed/coder2_package_manifest.json`.
- The folder `data/annotation/wave2/sealed/coder2_package/` (git-ignored) holds the HTML and the codebook PDF, `annotation_guidelines_v<codebook version>.pdf`. The author forwards it without opening it, because the file shows which wave-2 documents are kappa documents.
- **Rebuild.** The package is rebuilt when the author says the second coder is ready to start: that build takes the glossary snapshot (below) and the PDF of the current codebook version (v1.2.2 as of 2026-10-12). Until then the folder holds the first build (tool 1.0, no glossary, PDF v1.2) and must not be forwarded.
  - A written package is replaced only with `--replace`. With `--replace` a codebook PDF of an older version in the folder is deleted; any other file in the folder stops the build.
  - The manifest records the replaced HTML's SHA-256 and the deleted files.
  - The HTML is deterministic: the same inputs give the same bytes.

**Tool.** Fields, validation messages, button labels, the topic list and the hotkeys are the same as in the blind interface (`annotation_ui.py`); `tests/test_coder2_package.py` compares them with the interface source.
- **Differences from the blind interface:**
  - The hotkeys also work by physical key position, so they fire under Russian and Kazakh keyboard layouts. The Streamlit handler reacts only to Latin characters; under the Kazakh layout the digit keys type letters.
  - There is no «Пропустить» button; «Далее ->» moves on without saving, and the export is accepted only when every document is saved.
  - A grid of all documents shows which ones are saved.
- Progress is kept in the browser's localStorage. If the browser blocks storage, the page shows a warning.
- The export button writes a JSON file with:
  - the labels;
  - per-document timestamps (shown, each field, saved);
  - the coder's name, the tool version and the package hash (SHA-256 of the embedded document block);
  - a checksum over the exported content.
- A previous export can be restored into the page, so work can move to another browser.
- **Code-switching glossary: decided by the author on 2026-10-11.** The second coder gets a frozen snapshot of `cs_glossary.csv`, taken when the package is built for the start of the work, as part of the coding rules.
  - The snapshot keeps the columns word, decision and reason, in file order. It drops `first_item`, whose W2 ids would point into the wave-2 sequence.
  - It is shown in the codebook panel of the HTML.
  - The manifest records the snapshot time, the row count, the SHA-256 of the canonical snapshot (CSV, UTF-8, LF) and the SHA-256 of the source file.
  - Words added to the glossary later do not reach the second coder.
  - The calibration file has no snapshot, because calibration comes before the start; its codebook panel says the snapshot comes with the package.
  - The first build (tool 1.0) still said that the glossary is not given; that build is replaced before anything is sent.

**Calibration set (decided by the author on 2026-10-11, before the draw).** `scripts/coder2_package.py calibration` builds a separate HTML file, `data/annotation/wave2/coder2_calibration/T_calibration_tool.html`, from the same tool, for a joint training call.
- **Exclusions:**
  - the 20 drift documents, read from the sealed list after its hash is checked and never printed;
  - every list in `data/annotation/recheck/` (T1) and the re-review list (T2);
  - the five «СМИ» texts of the RE2 audit: non-government gold texts where, of the R2 pattern, only `сми\b` matches under Python `re`; there are 29 R2 hits and 5 such texts, as recorded;
  - every gold document touched by rules (a)-(e) of the drift rule, because its gold label predates codebook v1.2.
- **Pool:** 306 documents, 46 on-topic and 260 off-topic.
- **Selection:** 5 on-topic and 5 off-topic documents by simple random sampling, seed 20261011, documents ordered by gold uuid. The display order is a permutation drawn by the same generator. The ids are T-01...T-10.
- **Checks after the draw:** each exclusion list is checked again directly, not through the selection flags, and the set is checked to be disjoint from the kappa list.
- **Codebook examples.** The pool holds no +1 document and no on-topic government document. So three worked examples come first, with their text taken verbatim from the codebook:
  - EX-1: an official's direct speech in a government channel, +1 (§3.3);
  - EX-2: a bare order in a government channel, 0 (§2.1, §3.6);
  - EX-3: Kazakh, +1 (§2.1).
  - They are marked as codebook examples, not corpus documents, and are excluded from the agreement summary on the page.
- The gold label, or the codebook answer, is revealed only after the coder saves the item. For a comment the panel says that gold has no code-switching label, because that field started in wave 2. The selected uuids are in `coder2_calibration_manifest.json`.
- **Rebuilt on 2026-10-11 with `--replace`:** tool 1.1, the glossary note above and PDF v1.2.1 replace the first build. The documents, their order and the package hash are unchanged; the manifest records the replaced HTML and the deleted v1.2 PDF.

**Codebook v1.2.1 (2026-10-11), editorial note only.** The author asked for two notes in `docs/annotation_guidelines.md`; no labelling rule changed.
- §8, the June gold sampling plan of 200 overlapping documents, is marked as historical.
- Items 4-5 of Appendix A (language, actor_type) are marked as not used in blind wave-2 labelling.

The change log in §10 has the row. The build names the PDF by the version line of the codebook and refuses a PDF of another version.

**Codebook v1.2.2 (2026-10-12): a clarification aligned with gold practice.** Gold labels and the way gold was labelled do not change.
- **Before:**
  - §3.2 said that a sarcastic text gets confidence 1 (low);
  - §6 listed sarcasm among the reasons for confidence 1.
- **Gold practice never did this.** Gold has no on-topic document with confidence 1 (on-topic: confidence 2 - 133, 3 - 81; `docs/CLASSIFIER_PRECHECK_2026-10-01.md` B6, recounted on 2026-10-12), although ironic texts occur in it. Following the old §3.2 would make wave-2 confidence inconsistent with gold.
- **Now:**
  - confidence is the annotator's certainty in the labels (§6);
  - irony and sarcasm are labelled by the author's real position, as before, and do not lower confidence by themselves;
  - an ironic or sarcastic text gets the tag `#ирония` in the notes;
  - §6 no longer lists sarcasm among the reasons for confidence 1, for consistency with §3.2.
- **Wave 2:** when the clarification was made, 73 items were labelled, 5 of them with confidence 1. The author re-checks those 5 against v1.2.2; their ids were given to the author and are not recorded here.
- **Builds:**
  - the PDF is `annotation_guidelines_v1.2.2.pdf`;
  - the codebook summary in the tool says the same (tag `#ирония`; irony does not lower confidence);
  - the calibration tool is rebuilt with `--replace` (same documents, order and package hash);
  - the kappa package will be built with this version.

**Import.** `scripts/coder2_import.py --export <file>` reads the coder's JSON and checks:
- the file format and checksum, so a file edited after export is refused;
- the tool version (equal to the version in the forwarded HTML), the package kind and the package hash against the forwarded HTML;
- the ids: no foreign ids, no duplicates, none missing;
- completeness and the label vocabulary, with the off_topic rules;
- the timestamps: ISO with UTC offset, ordered, shown before every field, no field after the last save, all between start and export.

It writes `data/annotation/wave2/kappa_coder2.parquet`, with K2 ids, labels and timestamps and no texts, plus `kappa_coder2_import.json`. It never reads or writes the primary annotator's labels: it refuses the gold file, `labelling/` and `sealed/` as targets and never overwrites an existing file.

### Consent template for the second coder (Russian)

> **Согласие второго разметчика**
>
> Я, ______________________________ (ФИО), участвую в разметке документов для диссертационного исследования С. Д. Абеновой «Модели и методы анализа данных в социологических исследованиях» в качестве второго разметчика и подтверждаю, что:
>
> 1. Размечаю документы самостоятельно, по выданному кодбуку, и не обсуждаю разметку документов пакета ни с основным разметчиком, ни с другими людьми до сдачи результатов. Калибровочный созвон по учебным документам этим не ограничен.
> 2. Не передаю, не пересылаю, не публикую и никому не показываю тексты документов и файлы пакета.
> 3. Согласен(на) с тем, что моё имя будет указано в благодарностях диссертации и связанных с ней публикаций.
>
> Дата: ____________  Подпись: ______________________

## Off-topic preset in the blind interface (2026-10-15)

**What changed.** Two buttons in the blind mode of `annotation_ui.py`, with hotkeys. `0` fills sentiment 0, topic `["off_topic"]` and confidence 3. `9` fills the same with confidence 2. The keys are listed in the sidebar help.

**Convenience only; the labelling rules are unchanged.**
- The off_topic rules (§3.5: off_topic is the only topic, sentiment 0) and their validation are unchanged.
- The preset only fills the form. Saving is still a separate Enter.
- The preset never sets code-switching: for comments that field stays required and is answered by hand. Notes are untouched too.
- Storage format, schema and save logic are unchanged.

**Change point.** At the time of the code change (2026-10-15, 23:16 local), 211 of 1,502 items were labelled with no gaps. The next unlabelled item was **W2-0212**. Items W2-0001...W2-0211 were labelled without the preset.
- The event log marks every preset fill: it is logged as an ordinary `set` event with an extra key `preset` (`A` = confidence 3, `B` = confidence 2).
- The first such event is the exact first use. It also covers a session that was already open during the change.

**Labelling order is random (checkpoint B record).**
- The sampling report `data/annotation/wave2/wave2_sampling_report.json` (draw at clean commit `2d6e0b0`) records the order seed `seeds.order = 20261008` (`ORDER_SEED`). It also records two passed checks: `order_is_permutation` and `kappa_spread_one_per_block`.
- The order is one random sequence of the 1,482 documents. Kappa documents sit one per block, at a random place in each block; all other places are filled in random order.
- The 20 drift documents are inserted one per block. Their positions come from seed `20261010` (`wave2_preregistration.json`, `drift.seeds.positions`).

**The interface follows that order.** The interface walks the labelling file row by row and resumes at the first unlabelled row. Verified read-only on 2026-10-16:
- The 1,470 wave-2 rows with a unique text appear in strictly increasing sample order.
- The 12 rows with duplicated texts fill exactly the 12 remaining orders.
- The 20 remaining rows are drift, by design.
- The event log shows the 211 saved items are positions 1-211. They were saved in ascending order, except one skipped item that was saved later.

**To check after labelling.** Compare the off_topic share and the off_topic confidence mix before and after W2-0212. A one-key off_topic path could pull borderline items towards off_topic. The order is random, so the two parts are random parts of the same sample. A difference beyond chance points to the preset or to a change over time; the drift check measures the second.

**Known limitation: keyboard layout.** Streamlit hotkeys match the typed character, not the physical key.
- In the Kazakh layout the digit keys 2-0 type Kazakh letters, so those hotkeys do not fire. This includes the presets `9` and `0`.
- In the Russian layout Y and N type «н» and «т», so `y`/`n` do not fire.
- **Workaround:** label with the English layout.
- A physical-key fix for the Streamlit interface is a separate task, not done now. The kappa HTML tool already falls back to the physical key for 1-6, y, n and Enter.

**Second coder.** The kappa tool (`coder2-tool 1.1`, built separately by `scripts/coder2_package.py` from `scripts/coder2_tool.html`) does not have the preset yet. It is not changed here.
- **Decided (2026-10-16):** the same preset goes into the kappa tool when the kappa package is rebuilt, not before.
- The rebuild will produce `coder2-tool 1.2`, take its hotkeys from one source (`BLIND_HOTKEYS` plus `BLIND_PRESET_HOTKEYS`), add a physical-key fallback for 9 and 0, and rebuild the calibration and kappa packages together, so that both coders use the same keys and behaviour.
