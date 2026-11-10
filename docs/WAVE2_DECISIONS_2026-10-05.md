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

**Statistics** (2026-10-19): see «Kappa and drift computation: the answers» below the kappa protocol.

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

## Codebook v1.2.3, coder2-tool 1.2, post-wave recheck (2026-10-16)

**Status:**
- Codebook v1.2.3 is a draft. The decisions on the first draft are applied (below), and the final diff awaits approval before the PDF.
- Tool 1.2 is committed (`aa937d0`).
- The author filled the glossary reasons and first items (commit `4192f7b`). Both packages were then built on 2026-10-17 (see «Builds» at the end of this section).

**Builds (2026-10-17, tool `coder2-tool 1.2`, codebook v1.2.3, clean tree at `4192f7b`).**
- **Calibration** (`coder2_package.py calibration --replace`):
  - `coder2_calibration/T_calibration_tool.html`, package SHA-256 `b13ec08089c3ac6019537461b4e42c3917870a6e94389be002e0d083a04614a0`;
  - the v1.2.2 PDF was removed and v1.2.3 is in place;
  - all 7 build checks passed: slots, answers equal to the primary annotator's labels, overlap stems present, 0 story overlaps, no W2 ids or corpus ids in the HTML, no W2 ids in the codebook.
  - The page is byte-identical, apart from line endings, to the dry-run page tested in headless Chromium.
- **Kappa** (`coder2_package.py kappa --replace`):
  - `sealed/coder2_package/` holds `K2_labelling_tool.html` and `annotation_guidelines_v1.2.3.pdf`; the stale v1.2 PDF of the first build was removed;
  - package SHA-256 `92522b8579d33039608ab762a40a1fc49bb8a485190373aa90ab6cd7fe97cbe0`;
  - replacements: **0**;
  - glossary snapshot: 19 rows, columns word, decision, reason. `first_item` is dropped in the package and kept in the repository file. The snapshot SHA-256 is `d031a8e45e6197b140e538c0ca676bdb97b9997512ea5c625253e06fc962fa39`.
  - All 14 build checks passed.
  - A headless smoke check printed facts only: 100 documents, the glossary table without `first_item`, no W2 id in the page, two preset buttons, no script errors.
  - The folder is forwarded unopened by the author.
  - **Superseded on 2026-10-18** by a rebuild with one replacement (unsuitable content), before anything was sent: see «After wave 2 (2026-10-18)», step 4.
- **The codebook PDF** in `coder2_calibration/` and in `sealed/coder2_package/` is the same file: SHA-256 `01a5a439e5915136b7ebd29895cb3a23d1173599be34686fc4c5af491619ef0e` for both, checked 2026-10-17.

**Condition for sending the kappa package (2026-10-17).**
- The package is sent only after the second coder confirms that he reads Kazakh. By the language detector, the 100 kappa documents are ru 47, kz 41, mixed 9, parallel 2, other 1 (build of 2026-10-17; after the rebuild of 2026-10-18: ru 48, kz 40, mixed 9, parallel 2, other 1).
- If he does not read Kazakh, the change of protocol is decided and recorded here **before sending**, not after seeing the kappa. The options are a Russian-only subset, another coder, or machine translation recorded as such.
- **Annotator conduct** (`docs/CODER2_INSTRUCTIONS_RU.md`, «Во время разметки»):
  - during the kappa labelling the second coder does not retell texts or send screenshots;
  - doubts go into the notes field;
  - questions are only about rules, in general terms;
  - the result file is sent as a file, without comments on specific documents.

### Post-wave recheck list

After wave 2 the author re-checks these items against codebook v1.2.3: W2-0005, W2-0007, W2-0008, W2-0018, W2-0038, W2-0045, W2-0070, W2-0073, W2-0128, W2-0166, W2-0236, W2-0484, W2-0509, W2-0551.

### Codebook v1.2.3: the wave-2 agreements

The author's 21 agreements go into the codebook where an existing section covers the case; new sections only where none does.

| agreements | codebook |
|---|---|
| 1 only visible text; 5 indirect evaluation of government action; 6 «правильно» / «дұрыс», «нормально» | §2.1 |
| 7 tag `OFFICIAL_QUOTE:+1` / `OFFICIAL_QUOTE:-1`, with the list of who is tagged | §3.3 (rule (e) paragraph extended; new paragraph and list) |
| 21 informational question -> 0 | §3.4 (example) |
| 2 short text without a visible subject | §3.5 |
| 4 government reports | §3.6 |
| 14 correction to a media outlet with its own economic content | §3.7 (third bullet) |
| 19 advertising, optional note | §3.9 |
| 8, 9, 10, 11, 12, 15 off_topic / other boundaries | §3.10 (new table) |
| 18 duplicates and one story in two languages | §3.11 (new) |
| 20 unsuitable content, note `#неприемлемо` | §3.12 (new) |
| 13 utilities; 16 fuel; 17 pensioners as borrowers | §4 table (`tariffs`, `fuel`, `pensions` rows) |
| 3 confidence scale | §6 table; irony stays in §3.2 (not repeated) |

- **No W2 ids in the codebook.** Its PDF goes into the kappa package, and the second coder sees only K2 ids. Agreement 21 cites W2-0174 as its example, and the glossary row «собственная русская речь автора с «деп»» cites W2-0703. Both references are kept here only. The build checks the codebook text for W2 ids (`coder2_package.free_of_item_ids`).
- **Constructed examples.** Of 12 distinctive example phrases in the agreements, 1 occurs in a kappa text. This is a count only; which phrase was not checked. A codebook example taken from a kappa document would give the second coder the answer for that document. So v1.2.3 uses constructed examples. Lexical markers of the rules stay as the author wrote them, for example «успешно», «стабильно», «правильно» / «дұрыс», «қолдаймын», «распил бюджета», «обсудили торгово-экономическое сотрудничество».
- **Gold labels are not changed.**

**Decisions on the first draft (2026-10-16).**

1. **Rule (e) is extended; a change from v1.2.**
   - Before: v1.2 applied rule (e) only to the direct speech of an official of the channel's own body.
   - Now: OFFICIAL_QUOTE covers direct speech, or indirect speech explicitly attributed to a named person, of any Kazakhstani official on the list in item 8.
   - Reason: the annotator is blind to the channel, and post-processing applies rule (e) only in the government layer, by metadata.
2. **Digests.**
   - One economic item in one line -> `off_topic`.
   - Two or more economic items of any length, or one item with content -> topic by those items. Two one-line economic items -> topic.
3. **`fuel` keeps the v1.1 scope:** domestic fuel prices — retail, wholesale and discounted fuel for farmers. Quality, production or volumes without a price -> `other`. Agreement 16 is rewritten this way; the first draft's «цена на заправке» is withdrawn.
4. **§3.7.** The example «…цены выросли вдвое, хватит врать» stays -1. Agreement 14 is clarified:
   - the reproach to the outlet neither sets nor adds to the sentiment;
   - the author's own economic claim is evaluated as presented: a protest that prices doubled is presented as harm (-1), unlike a neutral report of a figure (0).
5. `#неприемлемо` is a fixed tag.
6. «Неполный контекст» is removed from the reasons for confidence 1.
7. The note «тот же сюжет, что …» (agreement 18) is optional.
8. **OFFICIAL_QUOTE is decided by who speaks, not by the channel.**
   - Tagged: executive state bodies (President's administration, Government, ministries, akimats, National Bank, state agencies) and heads of state holdings and national companies (Samruk-Kazyna, KTZ, KMG, etc.).
   - Not tagged: deputies, ombudsmen and appointed commissioners, judges, experts, private persons, foreign officials.
   - The codebook writes the first group as «Президент и Администрация Президента»; the author confirmed on 2026-10-16 that the President himself is included.

**Decisions on the second draft (2026-10-16).**
- §3.2: `#ирония` is set only on on-topic documents, because the sentiment of an off_topic document is not evaluated.
- §3.10: agreement 12 gets a composed digest pair, because the corpus has no example (see the calibration section).
- The diff is approved with these additions; the PDF is made from this version.

**Composed examples vs the kappa sample.** Every composed example in v1.2.3 was checked against the 100 kappa texts:
- the six §2.1, §3.4 and §3.6 examples of the first draft;
- the digest pair;
- the calibration pairs for agreements 10 and 11.

Each was checked whole and by clauses of three words or more (casefold, ё = е). **0 of 13** were found; counts only.

**Rule (e): gold and wave 2 store different things (known difference until the gold recheck).**
- Gold was labelled with the channel visible. In the government layer, rule (e) of v1.2 is already inside `label_sentiment`: the direct speech of the body's own official set the label. There is no raw label and no tag.
- Wave 2 is labelled blind. `label_sentiment` is the author's own evaluation (raw). Rule (e) of v1.2.3 is applied in post-processing from the `OFFICIAL_QUOTE` tag and the layer.
- **Plan (2026-10-16):** in the post-wave gold recheck the author adds `OFFICIAL_QUOTE` tags to gold. The candidates come from the same fixed marker list (`wave2_recheck_markers.py official` lists wave 2, then gold). Wherever the official's speech set the gold label, the author also records the raw sentiment (the author's own evaluation). Then gold and wave 2 store the same two quantities: raw, and post-processed. Field names are decided at the recheck.
- How rule (e) can enter S_gov is an open specification decision: `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`, §11.

**Irony boundary.** At 2026-10-16 20:29 (Astana) 717 items were labelled without gaps; the next unlabelled item is **W2-0718**. From W2-0718 on, the primary annotator tags `#ирония` consistently. Candidates before it are listed after the wave (below); during the recheck the author decides whether to tag them or to record the boundary as a limitation.

**Notes and tags.** Only 2 of the 717 labelled items have notes. So no OFFICIAL_QUOTE tag exists yet, and rule (e) cannot be applied to wave 2 until the recheck adds the tags. In the recheck pass the author adds tags without changing the sentiment, unless a clear error is found.

### Recheck candidate lists (prepared, not run)

`scripts/wave2_recheck_markers.py` builds three lists for the recheck.
- Each list holds ids only: W2 ids, and gold uuids for the gold part. No layer, kappa or drift information is printed.
- Every command refuses to run until wave 2 is complete. Gold holds the drift documents, and no list may show the author one of them before it is reached blind.
- Matching uses Python `re` (`wave2_labelling.matches`), not pandas or pyarrow string methods (RE2 lesson).
- The marker lists are fixed in the script before any run:

| list | rule |
|---|---|
| `irony` | labelled items before W2-0718 (`--all`: every labelled item) with any of: three or more closing brackets «)))»; 🤣 😂 😆 😅 🙃 😏 🤡 👏; «ну конечно», «ну да», «конечно же», «ага», «как же», «браво», «гениальн-», «молодцы», «вот это да», «спасибо родному / нашему / любимому / дорогому»; «әрине», «иә, иә», «керемет», «жарайсыңдар», «рахмет үкіметке / әкімге / министрге / депутаттарға»; an evaluative word in quotation marks («успешн-», «стабильн-», «рекордн-», «эффективн-», «забот-», «реформ-», «честн-», «прозрачн-», «справедлив-», «развит-», «улучшен-», «доступн-», «социальн-», «модернизац-», «оптимизац-», «народн-», «тұрақты», «табысты», «тиімді», «әділ») |
| `official` | items labelled **on-topic**, any layer, ids only, with a marker of attributed speech **or any quotation mark** (choice 2026-10-17, below): wave 2, then gold (gold recheck: `OFFICIAL_QUOTE` tags and raw sentiment). Russian: «заявил(а/и)», «отметил», «подчеркнул», «сообщил», «сказал», «пояснил», «добавил», «указал», «напомнил», «акцентировал», «считает / считают», «уверен(а/ы)», «по (его / её / их) словам / мнению». Kazakh: «мәлімдеді», «атап өтті», «атап көрсетті», «баса айтты», «деді», «дейді», «айтты», «айтады», «сөзінше», «пікірінше», «жеткізді», «түсіндірді», «мәлім етті», «хабарлады». Or a title (министр, вице-министр, аким, әкім, премьер, президент, председатель, төраға) followed by a colon or dash and a quotation mark. The Russian and Kazakh verbs of drift criterion (e) are all included. |
| `fuel` | labelled items with topic `other` whose text has a fuel term (дизтопливо, дизельное топливо, ГСМ, бензин, солярка, жанармай, отын) and a price or discount term (forms of «цена», «стоимость», «льготн-», «удешевл-», «тенге за литр», «баға», «арзан-», «жеңілдік-»): wave 2, then gold. The gold run reports how many of the v1.1 recheck candidates 4130947f, d6835092, 05bd6ed8 it finds. |

### coder2-tool 1.2 (code ready; the packages are not built yet)

- **Hotkeys from one source.** `BLIND_HOTKEYS` plus `BLIND_PRESET_HOTKEYS`; the help line under the form is generated from the same configuration.
- **Presets as in the blind interface.** `0` fills sentiment 0, `["off_topic"]` and confidence 3; `9` does the same with confidence 2. The button labels are those of `annotation_ui.py`. A preset fills the form only: it does not save and does not touch code-switching or notes.
- **Physical-key fallback for every hotkey.** If the typed character `e.key` is not a hotkey, the physical key (`e.code`: `Digit<d>`, `Key<X>`, `Enter`) decides. A build with a hotkey that has no physical code is refused.
  - **Finding:** tool 1.1 fell back to the physical key only when `e.key` was not printable ASCII. Under the Windows Kazakh layout the keys 1 and 6 type «"» and «,», so those two hotkeys did not fire.
- **Saving.**
  - Enter saves the document and opens the next one. The labels and timestamps go to the browser's localStorage at that moment; nothing else needs to be pressed.
  - «Сохранить прогресс в файл» is the former export button, with the same JSON format. A reminder appears at every 25 saved documents: a break, and the file at the end of the session.
  - «Восстановить из файла» replaces the browser progress with a saved file.
  - The export format and the importer are unchanged; the importer accepts only exports of tool 1.2 against a 1.2 package.
- **Storage limitations.**
  - Field changes before Enter live only in the open page.
  - Chromium shares localStorage across `file://` pages, and the key is the package hash. So in Chromium a copy of the HTML moved to another folder sees the same progress.
  - Safari: for websites, Safari deletes script-written storage after 7 days of browser use without a visit to that site. Its behaviour for local files is not documented, so it is treated as a risk; Safari was not tested. The instructions require Chrome.
  - In every browser, clearing browsing data deletes the progress; the file saved at the end of each session is the backup.
- **Not logged:** a preset press is not marked in the export. Only the field timestamps are recorded, while the blind interface's event log marks preset fills.
- **Verified 2026-10-16 in headless Chromium** (synthetic 30-document package, no corpus data):
  - every hotkey under four layouts (English; Russian; Windows Kazakh; an arbitrary non-Latin character on every key), presets, and the negatives (Ctrl/Cmd, notes field, other keys);
  - Enter by real key presses;
  - progress kept after a page reload and in a moved copy;
  - the reminder exactly once at 25 of 30;
  - the progress file, made in the browser, accepted by `coder2_import` with 0 problems; restore from a partial and from a complete file;
  - **negative control:** the same layout test against tool 1.1 from HEAD gives 13 failures (presets, Kazakh 1 and 6).

### Unsuitable content in the kappa sample (screen 2026-10-16)

**Method.** A lexicon fixed before the run, matched case-insensitive with Python `re` on the 100 kappa texts as the package shows them. Only counts were printed; no ids, texts or matched words.
- **S, sexual content involving minors:** a minor term together with a sexual term in the same text, or a term for child sexual abuse.
- **V, calls to violence:** imperative or infinitive forms of killing, execution or burning, and Kazakh equivalents.

**Result:**
- kappa documents flagged: **0** (S 0, V 0);
- the whole labelling file of 1,502 items: 5 flagged.

**Limitation:** a lexicon misses forms it does not list, so a 0 is not a guarantee.

**Replacement rule (approved by the author on 2026-10-16, with three added conditions).** Nothing has been replaced; the kappa build applies the rule (`coder2_package.replace_unsuitable`).
- **Flagged:** a kappa document is flagged if the lexicon below matches its text, or if the note on its W2 item contains `#неприемлемо`. Nobody reads the flagged texts.
- **Replacement:** the first document in a permutation drawn with seed **20261016** (wave-2 documents ordered by doc_id) from the **same block** of the labelling sequence. This keeps one kappa document per block and the K2 order. The replacement must not be:
  - a kappa document;
  - a flagged document;
  - a drift document;
  - a calibration document;
  - a text duplicate of another kappa document (same text, ignoring case and spacing).
- Flagged documents are replaced in labelling order. If a block has no eligible document, the build refuses.
- **Record:** the pairs, the seed and the SHA-256 of the final list (same nonce and scheme as the registered list) go to `sealed/wave2_kappa_replacements.json`. They are committed with the kappa list after labelling. The manifest and the printed output hold only the number of replacements.
- **Limitation:** a replaced document's kappa inclusion probability is conditional on content, so the kappa population is the wave-2 sample without flagged content.

```text
MINOR    \b(реб[её]н\w*|дет(и|ей|ям|ьми|ях|ск\w*)|малолет\w*|несовершеннолет\w*|школьни\w*|подрост\w*|девоч\w*|мальчик\w*|малыш\w*|бала(лар\w*|ны|ға|сы|ның|мен)?|сәби\w*|оқушы\w*|жасөспірім\w*|кәмелетке)\b
SEXUAL   \b(секс\w*|сексуал\w*|интим\w*|эрот\w*|порн\w*|изнасил\w*|насилов\w*|растл\w*|домогат\w*|похот\w*|голая|голые|голую|обнаж\w*|трах\w*|жыныстық|зорла\w*|педофил\w*)\b
CSA      \b(педофил\w*|растлен\w*|растлил\w*|детск\w*\s+порн\w*)\b
VIOLENCE \b(убить|убейте|убей|убивать\s+(их|всех|таких)|расстрел\w*|повесить|перевешать|вешать\s+(их|всех)|сжечь|сожгите|зарезать|перерезать|казнить|казнь|на\s+вилы|гильотин\w*|замочить|уничтожить\s+(их|всех)|смерть\s+(им|всем|предателям|чиновникам)|өлтір\w*|атып\s+таста\w*|асып\s+таста\w*|ату\s+керек|асу\s+керек)\b
S = (MINOR and SEXUAL) or CSA;  V = VIOLENCE
```

### Calibration set from wave 2 (rule approved by the author on 2026-10-16)

It replaces the gold calibration of 2026-10-11 (T-01...T-10 from gold); the three codebook examples stay. EX-1 now has the v1.2.3 answer: sentiment 0, with `OFFICIAL_QUOTE:+1` in the notes.

**Pool.** Labelled wave-2 items, drift items excluded, minus:
- kappa documents (sealed list, hash checked);
- documents flagged as unsuitable (lexicon or `#неприемлемо`);
- the post-wave recheck list;
- confidence 1;
- texts that repeat the text of a kappa document.

The selection is checked again against each list directly (`check_wave2_calibration`). Pool size is not printed: together with the labelled count it would hint at kappa membership.

**Selection.** Command `coder2_package.py calibration-draw`, seed **20261016**.
- For each of agreements 4, 5, 8, 9 and 12: the first candidate in a seeded permutation (fixed text patterns `CALIB_AGREEMENTS`), unless skipped for a recorded reason.
- Then simple random sampling for the rest of the 10 slots.
- The display order is a permutation from the same generator.
- Skips and an uncovered agreement do not shift the permutations: the first draw and the final one share every random pick, and the final one adds W2-0180 in the slot of agreement 12.

**Skipped candidates** (do not illustrate the agreement):

| item | agreement | reason |
|---|---|---|
| W2-0004 | 4 | a meeting announcement, not a report; the pattern matched «тұрақты бақылауында» |
| W2-0423 | 4 | a nature story, not a report |
| W2-0565 | 5 | direct evaluation («безобразие», «издёвка»), not indirect |
| W2-0441 | 5 | direct evaluation («өтірік», «бастары жасамайтын») |
| W2-0627 | 5 | direct evaluation («жемқорлар») |
| W2-0049 | 5 | direct evaluation («хорошо») |
| W2-0163 | 5 | irony (§3.2), not indirect evaluation |

**Agreement 12 is not covered by a corpus document.** The pool has no Kazakhstan news digest. The 46 pattern candidates are posts with bulleted lines (road closures, quotes introduced by dashes, government announcements). The closest are a digest of foreign economic news, where §3.8 decides, and a bulletin of one indicator (PMI).
- Agreement 12's slot went to a random document.
- The author then added a composed digest pair to the codebook (§3.10) and to the calibration instructions.
- The calibration instructions also carry composed contrast pairs for agreements 10 (personnel) and 11 (diplomacy). None of these is a corpus document.

**First draw (shown to the author):**

| slot | item | role |
|---|---|---|
| T-01 | W2-0420 | random |
| T-02 | W2-0505 | random |
| T-03 | W2-0665 | random |
| T-04 | W2-0180 | random (slot of agreement 12) |
| T-05 | W2-0338 | agreement 4 |
| T-06 | W2-0246 | agreement 8 |
| T-07 | W2-0244 | random |
| T-08 | W2-0122 | agreement 5 |
| T-09 | W2-0710 | agreement 9 |
| T-10 | W2-0170 | random |

**Author's check of the first draw (2026-10-16).**
- **W2-0420 and W2-0180:** the primary annotator's labels change from confidence 3 to **2** (agreement 2: short text without a visible subject).
  - Done on the author's instruction at 2026-10-16 21:46:44 in the labelling file. Only `label_confidence` and `labeled_at` changed in these two rows. The previous `labeled_at` values were 2026-10-16T02:32:24 (W2-0420) and 2026-10-15T01:53:41 (W2-0180).
  - Backup: `labelling/backups/wave2_for_labeling_before_conf2_fix_20261016_214644.parquet`.
  - The file was written with `annotation_helpers.atomic_save`, so the schema is pinned and the disk is merged. An Arrow comparison with the backup shows these 2 rows x 2 columns as the only difference; the schema and the null counts are unchanged.
  - The two changes are **not in the interface event log**, so an integrity check over the event log must exclude them by this record.
- **W2-0246 (T-06):** no `#ирония`. §3.2 now limits the tag to on-topic documents.
- **Composition:** the author kept W2-0420 (agreement 2), W2-0338 (4), W2-0246 (8), W2-0122 (5) and W2-0710 (9). The five random slots are redrawn from the **on-topic** documents of the pool (by the primary annotator's label), with the same exclusions, by simple random sampling, seed **20261017** (`coder2_package.py calibration-redraw`). The record keeps the first draw as `previous`.

**Final composition** (`data/annotation/wave2/coder2_calibration_draw.json`):

| slot | item | role |
|---|---|---|
| T-01 | W2-0358 | random on-topic |
| T-02 | W2-0710 | agreement 9 |
| T-03 | W2-0338 | agreement 4 |
| T-04 | W2-0246 | agreement 8 |
| T-05 | W2-0706 | random on-topic |
| T-06 | W2-0122 | agreement 5 |
| T-07 | W2-0615 | random on-topic |
| T-08 | W2-0585 | random on-topic |
| T-09 | W2-0420 | agreement 2 |
| T-10 | W2-0343 | random on-topic |

**Answers.** The annotator sees the codebook answer with a one-line explanation, not simply the primary annotator's label. The primary annotator's wave-2 labels predate v1.2.3 and carry no tags, so the author checks each selected item against v1.2.3 before the answers are written. Any label the author changes is recorded here.

**Author's check of the redrawn documents (2026-10-17).**
- **Kept:** W2-0358 (+1 / inflation / 2), W2-0706 (0 / other / 3), W2-0585 (-1 / other / 2), and W2-0343 (+1 / other / 2, provisionally, until the primary annotator sees the full text).
- **W2-0615 changed:** the label stays -1 / other / 3, and `#ирония` is added to the notes. The text is on-topic, so §3.2 applies: sentiment by the real stance, irony does not lower confidence, the tag is set.
  - Done at 2026-10-17 00:52:01 in the labelling file. Only `notes` (empty -> «#ирония») and `labeled_at` (2026-10-16T04:20:46 -> 2026-10-17T00:52:01) changed.
  - Written with `atomic_save`. The Arrow comparison with `labelling/backups/wave2_for_labeling_before_irony_tag_20261017_005201.parquet` shows only this row; the schema is unchanged.
  - The change is not in the interface event log.

**Story overlap between calibration and kappa (criterion fixed by the author on 2026-10-17, before any check).** A calibration document must not share its story with a kappa document. The second coder would otherwise discuss in the call a story that reappears among the documents they must label independently.

Counted as overlap:
- (a) named private persons;
- (b) named specific projects, schemes or cases.

Not counted:
- public officials (President, ministers, akims);
- state bodies;
- large companies and holdings (Samruk-Kazyna, KTZ, KMG, banks).

These appear across the corpus and would match almost everything.

Operationalised here before the check:
- names count only as proper names in the text, not generic descriptions («строительство АЭС» is not a name);
- nationwide state programmes and campaigns («Адал азамат», «Таза Қазақстан») are treated like state bodies, for the same reason;
- toponyms count only as part of a named object (a reservoir named after a town is matched together with «су қоймасы / водохранилище»);
- channel signatures and author handles are not stories.

**Matching.** Word stems cover Russian and Kazakh case endings; Python `re`, case-insensitive, never pandas or pyarrow string methods. A kappa text overlaps a calibration document if every pattern of one of that document's groups matches it. The output is counts per calibration slot only: no kappa ids, no texts. The stems are in `coder2_package.CALIB_OVERLAP`:

| item | stems (groups) |
|---|---|
| W2-0358, W2-0585, W2-0420 | none: no named person, project or case |
| W2-0710 | Есимхан-; Жанабыл-; Суюншал- / Сүйіншәл- |
| W2-0338 | Қызылағаш- / Кызылагаш-; Албарбөгет-; Қарақуыс-; Андас-3; Найман + су арна- / канал-; Қонаев су арна- / канал Конаев-; Биопруд-; TALSIM; Қазсушар- / Казсушар- / Казводхоз-; Мөлдір бұлақ; Болашақтың қайнар-; Бәйдібек- + су қойма- / водохранилищ-; Ақтөбе- / Актобе- / Актюбин- + су қойма- / водохранилищ-; Шар су қойма- / Шарск- водохранилищ-; Киров- + су қойма- / водохранилищ-; Қапшағай- / Капшагай- + су қойма- / водохранилищ-; Жабай- + тоған- / пруд- / водохранилищ- |
| W2-0246 | LRT / ЛРТ / легкорельс- + Алмат- |
| W2-0706 | Бакал (with case endings, not «бакалея»); Aster Auto / Астер Авто. Shinhan is left out: it is a bank group (excluded category). |
| W2-0122 | Асар- |
| W2-0615 | КАЭС / «Казахстанские атомные электрические станции» (named project company). The agency is a state body and Rosatom a large company, so both are excluded; the author's handle is not counted. |
| W2-0343 | Нурбол- |

**Result (2026-10-17, `coder2_package.py calibration-overlap`):** **0 overlaps in every slot**, so no calibration document was replaced.
- Positive control: for each of the seven documents with stems, the stems match the document's own text.
- The three documents without names have no stems.
- The author saw the full text of W2-0343 (25 words, nothing beyond what was shown).

**Answers** are in `data/annotation/wave2/coder2_calibration_answers.json`: the codebook answer and a one-line explanation per document, worded by the author where the author gave one.
- Each answer equals the author's current label: sentiment, topics, confidence, code-switching and the tag in the notes.
- The build refuses if they differ (`answers_mismatch`). So any later label change must be made in the labelling file and recorded here.
- The explanation for W2-0343 mentions nothing outside the text.

**Final slot -> document mapping.** T-numbers are the display order, a permutation drawn in the redraw. So the kept documents carry new T-numbers; for example W2-0420, T-01 in the first draw, is T-09 now.

| slot | item | role | answer (sentiment / topic / confidence) |
|---|---|---|---|
| T-01 | W2-0358 | random on-topic | +1 / inflation / 2 |
| T-02 | W2-0710 | agreement 9 | 0 / off_topic / 2 |
| T-03 | W2-0338 | agreement 4 | +1 / other / 3 |
| T-04 | W2-0246 | agreement 8 | 0 / off_topic / 3 |
| T-05 | W2-0706 | random on-topic | 0 / other / 3 |
| T-06 | W2-0122 | agreement 5 | -1 / other / 2 |
| T-07 | W2-0615 | random on-topic | -1 / other / 3, #ирония |
| T-08 | W2-0585 | random on-topic | -1 / other / 2 |
| T-09 | W2-0420 | agreement 2 | 0 / off_topic / 2 |
| T-10 | W2-0343 | random on-topic | +1 / other / 3 |

**Decisions on the answers (2026-10-17).**
- **W2-0343, confidence 2 -> 3.** The full text is unambiguous praise with named benefits (people satisfied, loans closed, tuition paid). By v1.2.3 any attentive annotator gives the same label. The author's 2 came from context outside the text, which agreement 1 excludes.
  - The label is now +1 / other / 3, and the answer follows it.
  - Changed at 2026-10-17 01:42:25: only `label_confidence` and `labeled_at` (2026-10-16T01:26:55 -> 2026-10-17T01:42:25). Backup `labelling/backups/wave2_for_labeling_before_conf3_fix_20261017_014225.parquet`; the Arrow comparison shows only this row; the schema is unchanged.
  - The change is not in the interface event log.
- **W2-0710:** confidence stays 2. Only the explanation changes: «Договорённость 9: деньги частных лиц, бюджетных денег нет -> off_topic. Уверенность 2: совет о легальном доходе от рекламы можно прочитать как экономический предмет.»

### Official-speech marker list: variants before the first run (counts only, 2026-10-17)

The author chooses before the first run; the choice is recorded here. «+ quotes» adds any quotation mark (« » " " " ").

| documents | current list | list + quotes |
|---|---:|---:|
| gold, all 500 | 88 | 183 |
| gold on-topic (214) | 44 | 97 |
| gold on-topic government (47) | 15 | 41 |
| wave-2 sample, all 1,482 | 280 | 487 |
| wave-2 government (302) | 106 | 188 |

The «+ quotes» count of gold on-topic government documents (41) equals drift criterion (e).

**Choice (2026-10-17): the list with quotation marks.** In gold it recovers all 41 government on-topic documents of drift criterion (e).
- The recheck lists only documents the primary annotator labelled on-topic: off_topic sentiment is not evaluated, so a tag there has no use.
- The list covers all layers and gives ids only, without layer information. This keeps sentiment-design option (c) open and the layer hidden.
- Counts before the first run (2026-10-17):
  - wave 2: 75 of the 717 items labelled so far (10.5 %); projection for all 1,502 items about 157 (95 % interval about 133-181), since the labelling order is random;
  - gold: 97.

### Kappa computation (pre-registered by the author on 2026-10-17, before any second-coder label exists)

- **Frozen snapshot.** The primary annotator's wave-2 labels are frozen when wave 2 is complete.
  - This happens before any post-wave recheck changes a label, and in any case before the primary annotator sees any second-coder label.
  - `wave2_labelling.py freeze` copies the labelling file and its event log to `labelling/frozen/` once, and writes their SHA-256 to `wave2_frozen_labels.json`. The hashes are recorded here at that time.
  - Kappa and drift are computed on the snapshot.
  - `coder2_import.py` refuses to read a second-coder export until the snapshot exists and its copies match the recorded hashes.
- **Time of first labelling.** It is the time of the item's **first `save` event** in the frozen event log, not `labeled_at`: `labeled_at` is overwritten by re-saves and by edits outside the interface.
  - The event log stores `t` as Unix epoch seconds (`time.time()`), which is UTC.
  - Checked on 2026-10-17: every labelled kappa document has a save event (0 missing).
  - If a kappa document has no save event at computation time, the count is reported. Such a document is not silently timed by `labeled_at`.
- **Re-saves** (yes/no, 2026-10-17): **yes**. At least one kappa or drift document was saved more than once in the interface. No edit outside the interface touched a kappa or drift document. The snapshot holds the last saved labels.
- **Primary kappa:** on all kappa documents.
- **Secondary kappa:** on the kappa documents whose first save is strictly later than the committer time of the commit that adds codebook v1.2.3 to `docs/annotation_guidelines.md`.
  - That commit carries this definition.
  - The next commit records that commit's hash and committer timestamp.
  - The cutoff is computed from the hash (`git show -s --format=%ct <hash>`, Unix seconds) and compared with the event times in UTC.
  - No per-agreement dates.
  - **Cutoff commit (recorded in the next commit):** `9ea514f7dea7fd79c2ed66125473d9aae15649bd`. Committer time 1792185732 Unix seconds = **2026-10-16T21:22:12Z** (UTC; the local committer time was 2026-10-17T02:22:12+05:00).
- **Reporting:** no ids, dates or per-document counts are shown to the author. Only the two kappa totals are reported, after the second coder's labels arrive.
**Kappa statistics (pre-registered by the author on 2026-10-17, together with codebook v1.2.3).**

All statistics are computed on the frozen snapshot against the second coder's import. The primary kappa uses all kappa documents, the secondary only those after the v1.2.3 cutoff; both use the same statistics.

1. **Relevance** (on-topic vs `off_topic`, binary): Cohen's κ.
2. **Sentiment** (-1 / 0 / +1): Cohen's κ, unweighted.
   - Only documents that **both** coders labelled on-topic count: `off_topic` carries a sentinel 0, which is not a sentiment judgement.
   - Linear-weighted κ is a secondary statistic.
3. **Code-switching** (yes / no): Cohen's κ, comments only.
4. **Topics:** κ per topic, only for topics with at least 10 positive labels by either coder; the rest are reported descriptively.
5. **Secondary statistics:**
   - one Cohen's κ over the four classes {-1, 0, +1, off_topic} on all kappa documents, which captures relevance and sentiment disagreements together;
   - Gwet's AC1 alongside κ for relevance and code-switching, because it is robust to skewed prevalence.
   - Reference, verified on Crossref on 2026-10-17: Gwet, K. L. (2008). Computing inter-rater reliability and its variance in the presence of high agreement. *British Journal of Mathematical and Statistical Psychology*, 61(1), 29-48. doi:10.1348/000711006X126600. Crossref gives the print year 2008 and online publication 2010.

**For each statistic report:**
- percent agreement;
- the prevalence of each category for each coder;
- the number of documents;
- a 95 % bootstrap CI over documents (2,000 resamples, recorded seed).

The statistics are **not** weighted by inclusion probabilities: this is reliability on the sample, not a population estimate. Confidence is reported descriptively only.

6. **Interpretation**, pre-registered, applied to the **point estimates** of the primary κ for relevance (1) and sentiment (2):
   - >= 0.8 good;
   - 0.6-0.8 acceptable;
   - < 0.6: review the disagreements and revise the codebook as a new recorded version.

   Report whether each CI lower bound clears 0.6, but the decision follows the point estimate. Kappa documents are never relabelled toward the second coder's labels. If the codebook is revised after a low κ, any new agreement estimate uses new documents, not the same 100.

**The second annotator's reading of the Kazakh texts** (recorded by the author on 2026-10-19, after the export arrived and before any import).
- He read the Kazakh texts himself.
- On a couple of occasions he looked up individual unfamiliar words in a translator. He did not machine-translate whole texts.
- This is his own account, not a logged count: the tool does not record translator use.

### Kappa and drift computation: the answers (2026-10-19, recorded before the code)

These settle the points the pre-registration above left open. The code (`scripts/wave2_kappa.py`) implements them as written.

**Inputs.**
- The primary annotator's labels come from the frozen snapshot, the second annotator's from the import, joined through the verified K2 map (K2 -> W2 item -> document).
- The layer comes from v5 `actor_type` of the mapped document.
- The time of the first labelling is the first `save` event of the item in the frozen event log.
- The secondary cutoff is recomputed from git (`git show -s --format=%ct 9ea514f...`) and must equal 1792185732.

**Kappa output.**
- One table per statistic, for the primary and the secondary population: κ or AC1, % agreement, observed n, 95 % CI, and the prevalence of each category for each annotator. Aggregates only, nothing per document.
- **Kappa is computed unweighted on the kappa sample, with its layer mix as drawn.** It describes agreement on that sample, not a corpus-weighted reliability. The layer composition of each population is reported next to the kappa table.

**Bootstrap.**
- Percentile intervals, 2,000 resamples, seed 20261019.
- Each resample draws the documents of the defining population with replacement, at the population's size: all kappa documents for the primary, the post-cutoff documents for the secondary.
- Every statistic is recomputed on its own subset inside each resample. For example, sentiment κ is computed on the documents that both annotators labelled on-topic in that resample, so the CI includes the variability of the subset size. The observed n is reported.
- A statistic is undefined in a resample when its subset is empty or its chance-agreement denominator is zero (one single category). Such resamples are counted, reported and excluded.

**Topics.**
- κ per topic is computed on the documents both annotators labelled on-topic.
- It is computed only for the topics where at least one of the two has >= 10 positive labels on that subset. Eligibility is fixed on the observed data, and the bootstrap recomputes κ for the same topics.
- `off_topic` is relevance, not a topic.
- The remaining topics are reported descriptively, as the number of positive labels by each annotator.

**Drift.**
- Proportion agreement between the frozen snapshot and gold at `c25bb1e5...` (read from git, `8edec17`), on four measures:
  - relevance: on-topic or off_topic, all 20 documents;
  - sentiment: on the documents both labelled on-topic;
  - the four classes {-1, 0, +1, off_topic}: all 20;
  - the identical topic set: on the documents both labelled on-topic.
- Each is reported as k of n, the share, and an exact 95 % Clopper-Pearson interval. No kappa.
- The drift items must match the sealed drift list (gold uuid and position) before anything is computed.
- **Causes of disagreement: totals only now.** The author assigns causes after both wave-2 rechecks (the 29-item recheck and the official-evaluation queue). Only the count per cause is recorded.

## After wave 2 (2026-10-18)

Wave 2 is fully labelled: 1,502 of 1,502 items. The labelling interface was closed; no Python process was running at the freeze.

### Step 1. Frozen snapshot (before any recheck)

`venv\Scripts\python scripts\wave2_labelling.py freeze`, 2026-10-18T01:27:49Z (06:27:49 Astana). Record: `data/annotation/wave2/wave2_frozen_labels.json`; copies in `data/annotation/wave2/labelling/frozen/` (git-ignored).

| file | SHA-256 |
|---|---|
| `wave2_for_labeling_frozen.parquet` (labels, 1,502 rows) | `37ddfe6572a01cc1ae7fcf6e740087e95432c4bfc5a584f28be863db9f2ac922` |
| `wave2_for_labeling_frozen.events.jsonl` (event log) | `5d018a059938e25823b8612a6fcd09d61a3b9ccfad8a67dc486f2a1cf05625a6` |

- Checked independently (`sha256sum`): each copy is byte-identical to the working file at that moment; `verify_frozen()` = True.
- Snapshot sanity: 1,502 rows, 0 unlabelled; `label_codeswitching` empty in 659 rows (posts); `label_actor_confirmed` empty in all rows (blind mode).
- As pre-registered, kappa and drift use this snapshot. Rechecked labels change only the working file.

### Step 2. Deviation from codebook v1.2.3: tags in notes

Counted on the frozen snapshot, all 1,502 items:

| tag | documents |
|---|---:|
| `OFFICIAL_QUOTE:±1` | 0 |
| `#неприемлемо` | 0 |
| irony note, any form | **10**: 2 as `#ирония`, 8 as «ирония» without «#» |

- All 10 irony notes are on on-topic documents; 2 are before the boundary W2-0718, 8 from it. So the plan of 2026-10-16 («from W2-0718 on, the primary annotator tags `#ирония` consistently») was not carried out.
- **Recorded deviation (2026-10-18).** `OFFICIAL_QUOTE` and `#неприемлемо` were not applied in wave 2, and `#ирония` was applied inconsistently. The main fields (sentiment, topics, confidence, code-switching) follow v1.2.3. Sarcasm is labelled by its real meaning (§3.2).
- **Consequences.**
  - `#ирония` is used only as a source of examples, never as a variable.
  - Exclusion by `#неприемлемо` did not operate when the kappa package was built on 2026-10-17. The kappa package is therefore rebuilt (step 4).
  - No `OFFICIAL_QUOTE` tag exists in wave 2, so rule (e) cannot be applied to wave-2 labels by post-processing; see step 3.

### Step 3. §11 rule (e): planned choice (a), not final

**Planned choice (2026-10-18; final only after the discussion with the supervisor).** Option (a) of `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md` §11:
- the sentiment model trains on raw labels, the author's own evaluation;
- rule (e) does not enter the series;
- S_gov measures the evaluative tone of the government channels' own text.

**Consequence for gold.** Where an official's speech set a gold label (rule (e) applied in the v1.1 recheck), the gold label is to be set to the author's own evaluation, so that gold and wave 2 use one definition. This replaces the plan of 2026-10-16 (keep both a raw and a post-processed label in gold) if (a) becomes final.

**Candidate list for the post-wave gold recheck.** `data/annotation/wave2/recheck/gold_official_gov_candidates.csv` (columns `doc_id`, `priority`, `rules`: the UI order-file format), ids only.
- Rule: gold, government layer, labelled on-topic, with the fixed official-speech markers including any quotation mark (`wave2_recheck_markers.OFFICIAL_MARKERS`, Python `re`).
- **41** documents; independently, the set equals drift criterion (e) (`wave2_labelling.drift_touched`), and it is a subset of the 97 gold on-topic `official` candidates of all layers.
- The lists are kept in `data/annotation/wave2/recheck/`, not in `data/annotation/recheck/`: drift criterion T1 reads every CSV there.

**Diagnostic before (a) is fixed** (frozen labels; counts only; wave-2 sample documents, drift items excluded; unweighted sample counts, not population estimates):

| government layer, wave 2 | count |
|---|---:|
| sampled | 302 |
| labelled on-topic | 92 (off_topic 210) |
| on-topic sentiment -1 / 0 / +1 | 1 / 68 / 23 |
| on-topic with official-speech markers incl. quotation marks | 72 |
| on-topic with any quotation mark | 57 |
| with markers: -1 / 0 / +1 | 1 / 52 / 19 |
| without markers: -1 / 0 / +1 | 0 / 16 / 4 |
| days of the 274-day window with >= 1 non-zero on-topic government document | 22 (8.0 %) |
| days with >= 1 on-topic government document, any label | 72 (26.3 %) |

- 0 dates fall outside the window (2025-12-01...2026-08-31, Astana days).
- Reading: 68 of 92 on-topic government labels (74 %) are 0. The day share is bounded by the number of labelled documents (24 non-zero documents can cover at most 24 days), so it describes the training sample, not the series. The series is built from model predictions on the whole corpus.
- By the author's criterion («a series dominated by 0 would carry little signal»), these counts make the sensitivity analysis below necessary rather than optional. The decision is the author's.

**Sensitivity analysis (planned, not run).** On wave-2 on-topic documents with official-speech markers including quotation marks, label only the official's evaluation, to measure on labelled data how much rule (e) would change S_gov.
- Count now (labelling file, same rule and basis as the 2026-10-17 projection of about 157, 95 % interval 133-181): **174**.

**Gold version for the drift check.** The pre-registration (`wave2_preregistration.json`, commit `6f37eab`) fixes the drift list and its hash, but **no gold version** (no commit and no SHA-256 of the gold file).
- Recorded now, before any gold relabelling: `data/annotation/sample_for_labeling.parquet`, SHA-256 **`c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86`**.
- The same bytes are in git at `6f37eab` (the drift pre-registration) and at `8edec17` (2026-10-01, the last commit that changed the gold file), and the working copy equals HEAD. So this is the gold the drift list was drawn from.
- Drift is computed against this version only.

### Step 4. Unsuitable content in the kappa sample

The author named six wave-2 items as unsuitable content: W2-0103, W2-0683, W2-1154, W2-1326, W2-1400, W2-1456.
- **In the final kappa list (2026-10-17 build): 1.** Counts only; which one is not reported.
- The kappa package had not been sent.

**Applying the approved replacement rule (2026-10-16).** The rule flags a kappa document by the lexicon or by `#неприемлемо` in the note.
- `#неприемлемо` was added to the notes of all six items in the **working** labelling file, 2026-10-18 06:32:56 (Astana). All six, not only the kappa one: a flagged document can never be drawn as a replacement.
  - Before: none of the six had a note.
  - Only `notes` changed, in these 6 rows; `labeled_at` was left as it was (the tag is not a label change). Written with `atomic_save`; the Arrow comparison with `labelling/backups/wave2_for_labeling_before_unsuitable_tag_20261018_063256.parquet` shows only these 6 rows x 1 column; schema and null counts unchanged.
  - The change is not in the interface event log. The frozen snapshot is unchanged and still verifies.
- Rebuild: `venv\Scripts\python scripts\coder2_package.py kappa --guidelines-pdf data\annotation\wave2\coder2_calibration\annotation_guidelines_v1.2.3.pdf --replace`, 2026-10-18 06:33:52 (Astana), clean tracked tree at `564fb7f` (`run_identity`: `git_dirty` false, code clean).
  - Replacements: **1**. All 14 build checks passed.
  - The first attempt stopped at `write_map` («уже есть другое соответствие K2») **after** the page had been written (defect below). The previous K2 map, manifest and replacement record were moved or copied to `sealed/backups/*_before_replacement_20261018_063348.*`, and the same command was run again. So the new manifest says `html_status: unchanged` and `previous_html_sha256: null`; the previous page hash is recorded here instead.

| | before (2026-10-17) | after (2026-10-18) |
|---|---|---|
| package SHA-256 (`package_sha256`, items block) | `92522b8579d33039608ab762a40a1fc49bb8a485190373aa90ab6cd7fe97cbe0` | `26858805418f066d9b426f2ee04748dc5d5f2a64f11f34f567ca66ba15794481` |
| `K2_labelling_tool.html` | `c59112f2a567f5fc8f16555304e279aab1104936e17a789a83882fe2e4ab57e5` | `bd9e98c62ce37591e14dfa6f959024ad334accd923e9e2d5cfc04725c6d5fdb6` |
| `coder2_package_manifest.json` (file) | `f13f6351572c25a4589e2837818efdc54115fdc182465352f1650dba9bd1010d` | `cf9605e638c1ac93c8e38f939922e329403c80d8e871c83fd0a3013c0c650581` |
| final kappa list (`final_sha256`, registered scheme and nonce) | `d2b11a6307dc0888b2f9a31eb722bac620be6ce700258a3988b9d5860550f986` (= registered) | `f93e211dd857a0a4de52fd5c9a34898c287012e20ee2249e4ad74813323e339f` |
| `wave2_kappa_replacements.json` (file) | `b3a6d9296a4311097ef83162f97106e29a5cd19cef07474b87a3d9420e2f8aff` | `656a05a3fb0a10a4de89d9bb3985bc280454344892aca331f363bfa30597a9fd` |
| `wave2_kappa_pass2_coder2_map.parquet` (file) | (backup) | `d8f75f7bf0b58742ad22df61cc2828ecfa50af47f7241b4caa8ab701ebf1a31e` |

- Unchanged: codebook PDF `01a5a439...`, glossary snapshot `d031a8e4...` (19 rows), K2 ids K2-001...K2-100.
- Package counts: 100 documents, comments 56, posts 44; language ru 48, kz 40, mixed 9, parallel 2, other 1.
- **Independent check** (scratch script, booleans and counts only):
  - the registered list hash and the new final hash recompute;
  - 0 of the six in the final list;
  - the replacement is not a kappa, flagged, drift or calibration document, nor a text duplicate of another kappa document;
  - it is in the same block as the replaced document (block boundaries recomputed from the sample order);
  - it has a `save` event in the frozen event log (0 kappa documents without one, so the secondary-kappa timing rule applies to all 100);
  - the K2 map differs from the previous one in exactly 1 of 100 rows;
  - page and PDF hashes equal the manifest.
- The calibration package is unaffected: none of the six is a calibration document.
- **Defect (finding, not fixed).** `coder2_package.run_kappa` writes the page and the PDF before `write_map`, and `write_map` is write-once even with `--replace`. So a `--replace` rebuild in which the K2 mapping changes, which is exactly the replacement case, stops half-written: new page, old map, old replacement record, old manifest. Nothing was sent, and the state was repaired as described above. A fix (check before writing; let `--replace` cover the map) is a separate task.
- `docs/CODER2_INSTRUCTIONS_RU.md` gets three rules (wording): rude or offensive comments are labelled by the same rules and not discussed; tags in notes are optional and enter no statistic; the sentiment field is always the author's own evaluation, and an official's quoted speech never sets it (rule (e) is not applied at labelling).

### Step 5. Recheck queue (prepared; no label changed)

Order file `data/annotation/wave2/recheck/wave2_recheck_queue.csv`, ids only, in this order (29 items):
- (a) the primary annotator's recheck list, 14 items (priority `a`): under option (a), check that sentiment is the author's own evaluation, not the official's;
- (b) consistency cases, 15 items (priority `b`): exchange rate -> `currency` (9); tourism or infrastructure without money (2); power cut plus no generator, one rule for both (2); surrogacy, one label for both (2);
- (c) wave-2 fuel candidates (`wave2_recheck_markers.fuel_ids`, fixed marker list, Python `re`): **1** item, W2-1023, already in (b). It is not repeated (the interface refuses duplicate ids); its `rules` cell names both checks.

**Interface.** Until now `annotation_ui.py` refused list mode on the blind wave-2 file. From 2026-10-18 it allows it only when every item is labelled **and** the frozen snapshot of this file exists and matches its recorded hashes (`blind_list_refusal`); otherwise it refuses with the reason. The display stays blind. «Без изменений -> дальше» writes nothing; a save changes only the working file and is logged in the event log as usual. Progress goes to `wave2_recheck_queue.progress.json` next to the list (not committed).

```powershell
venv\Scripts\python -m streamlit run scripts/annotation_ui.py -- --input data/annotation/wave2/labelling/wave2_for_labeling.parquet --order-file data/annotation/wave2/recheck/wave2_recheck_queue.csv
```

Hotkeys need the English layout (Streamlit reads `e.key`).

## Rule (e) sensitivity: preparation (2026-10-19)

**Status (2026-10-19): planned work, not optional.** In wave 2, 72 of the 92 on-topic government documents contain official-speech markers, and the labels are almost never negative (-1 / 0 / +1 = 1 / 68 / 23). Dropping the officials' quoted evaluations may therefore change S_gov materially.
- Rule (e) concerns only the government layer, so both queues are government-layer only. This replaces the step-3 plan (174 on-topic marker documents of all layers).
- Prepared; nothing is labelled. It runs after the 29-item recheck (step 5).
- Option (a) stays the planned choice of step 3; it is not final. §11 of `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md` carries the same record.

**Queues** (`data/annotation/wave2/recheck/`; the UI order-file format; ids only):

| queue | rule | documents | SHA-256 |
|---|---|---:|---|
| `wave2_official_queue.csv` | wave-2 sample items (drift excluded); government layer; on-topic in the frozen snapshot; official-speech markers including any quotation mark (`wave2_recheck_markers.OFFICIAL_MARKERS`, Python `re`); labelling order | 72 | `3927914eef886ba659feefd212e38026f95124a145bc697a290b5fa451b12d6c` |
| `gold_official_queue.csv` | the 41 gold candidates of step 3 (`gold_official_gov_candidates.csv`, same order), plus the gold fuel candidates not among them (`wave2_recheck_markers.fuel_ids`, fixed lists, Python `re`), plus the third known v1.1 fuel candidate (2026-10-19; see below) | 41 | `d590b5c93fee86152e57ff407b373f50a69a818ec7d21bcad4307c7b016abff3` (the version of `8677fe7` was `8b31dd31...`: the third candidate's `rules` cell is the only change) |

- **Wave 2.** The layer was taken from v5 `actor_type` through the sealed item map, and independently from the stratum in `wave2_sample.parquet`. Both give the same 302 government items and the same 72-item queue.
  - Frozen labels of the queue, -1 / 0 / +1: 1 / 52 / 19 (as in the step-3 table).
  - In the working file, the on-topic status of the 302 is unchanged (0 differ).
- **Gold.** The fuel rule finds 2 candidates. Both are already among the 41, both in the government layer; their `rules` cell names both checks, so the queue stays at 41.
  - **The marker rule found 2 of the 3 known v1.1 fuel candidates** (`KNOWN_GOLD_FUEL`, listed before the first run).
  - **The third is added explicitly (2026-10-19),** because it was known in advance. It is `05bd6ed8...`, government layer.
    - It is already among the 41, as an official-speech candidate. So the queue stays at 41, and only its `rules` cell gains the fuel check, marked «известен из перепроверки v1.1, фиксированными маркерами не найден» (known from the v1.1 recheck, not found by the fixed markers).
    - The fixed rule misses it because its text has a price term but none of the fixed fuel terms.
    - Its gold topics are already `other` and `fuel`.
  - The 41 recompute independently (gold, government layer, labelled on-topic, markers): the same set in the same order.

**Gold file.**
- Before the gold queue: `data/annotation/sample_for_labeling.parquet`, SHA-256 `c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86` (2026-10-19). This is the drift version of step 3.
- The author's changes in this queue: sentiment set to the author's own evaluation (the definition of option (a)); fuel topics per the v1.1 scope.
- The hash after the queue is recorded here when the queue is done.
- **Drift stays computed against `c25bb1e5...`.** No drift computation exists yet. When it is written, it must read gold at that version (the git blob at `8edec17`, or a copy whose hash is checked), not the working gold file.

**The official's evaluation: a separate file, not the label files.**
- For each queue document the author records the evaluation of the quoted official: -1, 0, +1 or none.
  - -1, 0, +1: the quoted official's evaluation.
  - none: no evaluative speech of a listed official in the document (the marker was a false positive).
- **Interface:** `annotation_ui.py --order-file <queue> --official-field`.
  - The field «ОЦЕНКА ЧИНОВНИКА» (-1 / 0 / +1 / нет) appears on every list document and is required for «Сохранить» and for «Без изменений».
  - The value goes to `<queue>.official.json` next to the list, keyed by the `doc_id` of the input file: `{"order_file", "input_file", "field", "values": {doc_id: {"value", "at"}}}`.
  - It is never written to the label file; the Arrow schema of the label file stays the same.
  - A file of another list or label file, or an unreadable file, is refused with the reason.
  - The blind display is unchanged. In blind mode the choice goes to the event log as `set` of `w_official`.
  - Tests: `tests/test_annotation_ui_official.py` (plain and blind file; refusals; without the flag, nothing changes). Five interface mutants are each caught. The test was written first and failed on the old code.
- **Wave 2:** labels are not changed in this queue; after the field, «Без изменений -> дальше» (the `rules` cell says so).
- **Gold:** sentiment and fuel topics may change («Сохранить»).

**Commands** (after the 29-item recheck; from the project root):

```powershell
# 1. Wave 2 (blind file; list mode needs the verified snapshot)
venv\Scripts\python -m streamlit run scripts/annotation_ui.py -- --input data/annotation/wave2/labelling/wave2_for_labeling.parquet --order-file data/annotation/wave2/recheck/wave2_official_queue.csv --official-field

# 2. Gold: hash before (expected c25bb1e5...), the queue, hash after
(Get-FileHash data\annotation\sample_for_labeling.parquet -Algorithm SHA256).Hash.ToLower()
venv\Scripts\python -m streamlit run scripts/annotation_ui.py -- --input data/annotation/sample_for_labeling.parquet --order-file data/annotation/wave2/recheck/gold_official_queue.csv --official-field
(Get-FileHash data\annotation\sample_for_labeling.parquet -Algorithm SHA256).Hash.ToLower()
```

Hotkeys need the English layout. The official field has no hotkey (mouse only).

**Afterwards (not now): counts only, wave 2 and gold separately.**
- The raw label counts -1 / 0 / +1 and the rule-(e) label counts -1 / 0 / +1 over the queue documents.
- The number of changed labels by direction (-1->0, -1->+1, 0->-1, 0->+1, +1->-1, +1->0).
- Raw label: wave 2, the working file after the 29-item recheck; gold, the gold file after this queue. A document the recheck moved to off_topic is excluded and counted.
- **Rule-(e) post-processing (2026-10-19; fixed before any counting).**
  - The official's evaluation replaces the raw label **only when it is -1 or +1**.
  - An official's 0 or «none» leaves the raw label unchanged. A neutral official statement does not cancel the channel's own evaluation.
  - So rule-(e) label = official's value if it is ±1, otherwise the raw label. It applies to government-layer queue documents only.

## Open tasks (2026-10-19)

1. **`coder2_package.py --replace` writes the page before the K2 map** (defect of step 4). Open; not fixed now. A `--replace` rebuild in which the K2 mapping changes stops half-written until it is fixed. The fix: check before writing, and let `--replace` cover the map.
2. **The K2 map is not bound to the manifest** (found 2026-10-19, while answering the question).
   - `coder2_import.py` reads neither the K2 map nor the manifest. It checks the export against the package HTML (`package_sha256`), so an export made in the old package (`92522b85...`) is refused. It writes K2 ids only.
   - The manifest (`cf9605e6...`) records the map's file name (`pass2_map`), not its SHA-256, and no code reads the map yet.
   - So nothing refuses the old map in `sealed/backups/` today (`f50e60e0...`; the current map is `d8f75f7b...`, step 4).
   - The kappa computation, when written, must take the map named in the manifest and check its SHA-256 against `d8f75f7b...`, or the manifest must gain the map's hash. Not fixed now.
   - **Author, 2026-10-19: this blocks the kappa and is fixed next.** Tests first, with a negative control. The kappa computation verifies the K2 map hash (`d8f75f7b...`) and refuses any other map, including the one in `sealed/backups/`. The coder-2 export (below) is not imported until this fix is committed.
   - **Fix (2026-10-19):** `scripts/wave2_kappa.py`, the first step of the kappa computation.
     - `load_k2_map()` takes the map only from `sealed/` under the name the manifest gives (`pass2_map`, which must equal `wave2_kappa_pass2_coder2_map.parquet`). A `backups/` path or any other name is refused.
     - It hashes the same bytes it parses and refuses unless the SHA-256 is `d8f75f7b...` (`K2_MAP_SHA256`). Then it checks the structure: 100 rows, K2-001...K2-100, no repeated item or document.
     - `venv\Scripts\python scripts\wave2_kappa.py verify-map` prints counts only: on the real file `{"k2_map": "verified", "rows": 100}`.
     - Tests first, `tests/test_wave2_kappa.py`; the test failed before the module existed. Checks:
       - the hash in the code = the hash recorded in step 4 = the test's literal;
       - a synthetic map is accepted, another map under the same name is refused, a manifest naming `backups/` is refused even when the hash matches, and degenerate input is refused;
       - on the real files: the map is accepted, and the copy from `sealed/backups/` under the map's name is refused by its hash.
     - Negative controls: three module mutants (hash, name and structure checks removed), each caught.
3. **The training loader for the final training set** (2026-10-20; open, no code now).
   - **When:** after the four v1.3 queues close: the wave-2 v1.3 recheck queue, the wave-2 official-evaluation queue (72), the gold v1.3 queue and the rejection-sample v1.3 queue (2026-10-20; was «three»). The four are closed. Also after the two §3.6 named-benefit queues close (2026-10-21; record «§3.6 named-benefit search: documents queued»). Both are closed (record «§3.6 named-benefit queues closed»).
   - **Why:** the training, scoring and sentiment code reads the labels through `rv.load_labels()`, that is `rv.LABEL_FILES` (the working gold and recall files). `load_labels` checks the hard-coded `EXPECTED_ROWS` = 620 and `EXPECTED_ON_TOPIC` = 233 (`scripts/relevance_v0.py`). Once the gold v1.3 recheck changes the on-topic count, every caller stops. The versions pinned in `8c41104` (gold `8edec17`, recall `7bd83f9`) serve only the drift rule and the test count checks; the final relevance classifier and the sentiment model must read the labels after the recheck.
   - **The redesign:**
     - add the wave-2 labels;
     - exclude the 20 wave-2 drift positions: they are gold documents, and their gold label after the v1.3 recheck is used;
     - replace the hard-coded counts with a committed label-version manifest: per file, SHA-256, rows and on-topic, checked on load.
   - **Constraint from the existing rules:** the drift positions are taken from the sealed drift list (checked against `c89b3f2f...`), and the loader prints counts only. Drift membership is never shown to the author.
     - The author confirmed this on 2026-10-20. The drift items are inserted gold documents, not part of the wave-2 probability sample, so excluding them does not touch the design weights.
   - **Duplicates across label files:**
     - extend the existing CV grouping to gold, the rejection sample and wave 2 together: near-duplicates by the same 5-gram Jaccard >= 0.8 rule, and parallel halves;
     - no near-duplicate group may be split between training and evaluation folds;
     - no sampled document is dropped, because that would break the design weights.
   - **The v1.3 training-label versions** (as each queue closes):
     - wave 2: `data/annotation/wave2/labelling/backups/wave2_for_labeling_v1.3_training_labels_20261021_named_benefit.parquet`, SHA-256 `b4809ed95aeb4d6618b39f847e17e3838c98a0f75ca4d1a46f358a5b29615490` (read-only copy, equal to the working file; the working file is in `.gitignore`). Record: «§3.6 named-benefit queues closed».
     - gold: `data/annotation/sample_for_labeling.parquet` as committed with the record «§3.6 named-benefit queues closed», SHA-256 `de70b29c660d6eaa19c416569427b3e5b845fff8a0fd6e87f474f125e3aa93e3` (in git).
     - rejection sample: `data/annotation/filter_rejected_sample_2026-09-10.parquet` of `2df939d`, SHA-256 `f718ef347d8d203c60d5dbe619012cb0cc911566ed730d58c2d474a7aca163e0` (in git; it had no named-benefit queue).
     - **Replaced** after the two named-benefit queues (2026-10-21):
       - wave 2 `49ee08746608bb80bdc5e6ce2219e524ed94663fcadbdd71d7a185d082b4c5b5`: the copy `..._training_labels_20261021.parquet` is kept read-only;
       - gold `921addc9573b70ac1a251c2993d2b63832d0c1cf98f11dbd87211aedb3403d89`.
       - Label values are identical across the replacement; only `labeled_at` differs.
   - **The author's additions to the approved plan** (2026-10-21):
     - **(a) The official-evaluation field is never a training target.**
       - The sentiment target is the post author's evaluation (option (a) of «Step 3. §11 rule (e)»).
       - The field stays in its own files (`*.official.json` next to the queues), used only by the rule-(e) sensitivity analysis.
       - The loader does not read these files.
     - **(b) Label confidence** (read-only check, 2026-10-21). No training, selection or evaluation code of the models uses `label_confidence` as a weight or a filter. The places that read it:
       - `scripts/relevance_cv.py:575-577`: `conf3` feeds only the reported metric `k_of_K_conf3` (k of K on confidence-3 documents, next to `k_of_K`). It does not touch training, the threshold or calibration. `relevance_report.py:477, 921` print it.
       - `scripts/relevance_v0.py:583-584` and `relevance_report.py:178-181`: the confidence distribution in reports.
       - `scripts/coder2_package.py:271`: a filter, but not in a model. The wave-2 calibration pool for the second coder excludes confidence 1.
       - `scripts/annotation_ui.py:818`: the «low_conf» walk mode of the UI.
       - The weights in `sentiment_finetune.py:135, 259` and `relevance_cv.py:73, 79, 396` are class or frame weights, not confidence.
     - **(c) The manifest records, per label file, the recheck commits that produced it.** The article can then state which codebook version the training labels follow.
   - **Later decisions** (2026-10-21):
     - the training text is `text_v5` from the pinned v5 for all three files; label-file text must equal it (`4d47b8f`);
     - model selection with the three frames G, R and W: record «Model selection with three evaluation frames».
4. **The next coder-2 package (v1.3 agreement sample): the page-file hash in the export** (2026-10-21; open, no code now).
   - The export must also carry the SHA-256 of the page file, or a build id tied to it.
   - `coder2_import` must check it, as it checks the items hash now.
   - Reason: see «Known limitation: the kappa export does not carry the page-file hash».

## Coder-2 export (received 2026-10-19)

The second annotator's export arrived in `data/annotation/wave2/coder2_returns/`. It is recorded by hash and time only.
- It is not opened, and not imported until open task 2 is committed.
- **It is kept out of git** (2026-10-19): its file name contains a person's name. `.gitignore` has `data/annotation/wave2/coder2_returns/`.

| | |
|---|---|
| record | coder2 export (1 file in the folder) |
| SHA-256 | `ac5820f5bf38d9ca73b891b5c5a2efe3191b3bba2b51299da8935cb7c7196b30` |
| arrival (file creation time in the folder) | 2026-10-19T01:55:09+05:00 (Astana) |
| file modification time | 2026-10-19T01:54:06+05:00 |
| size | 44,224 bytes |

- The frozen snapshot (step 1) was taken 2026-10-18T01:27:49Z, before the export arrived, as the kappa pre-registration requires.

**Preflight before the import (2026-10-19).** `venv\Scripts\python scripts\wave2_kappa.py preflight` checks the recorded hashes in order and stops on the first failure. `RECORDED` in the code equals the hashes in this document and in `wave2_preregistration.json`.

| # | check | recorded |
|---|---|---|
| 1 | the K2 map | `d8f75f7b...` (step 4) |
| 2 | the final kappa list: commitment of the sealed nonce and the map's documents | `f93e211d...` (step 4) |
| 3 | the items block hash in the manifest | `26858805...` (step 4) |
| 4 | the package page file | `bd9e98c6...` (step 4) |
| 5 | the page's items block | `26858805...` |
| 6 | the frozen copies against their record | (record) |
| 7 | the record against step 1 | `37ddfe65...`, `5d018a05...` |
| 8 | the sealed drift list | `c89b3f2f...` (pre-registration) |
| 9 | gold for the drift, read from git (`git cat-file blob 8edec17:data/annotation/sample_for_labeling.parquet`), the hash of the bytes read | `c25bb1e5...` (step 3) |
| 10 | the coder-2 export: exactly one export file in `coder2_returns/` | `ac5820f5...` |

- The import (`wave2_kappa.py import`) runs the preflight and then `coder2_import`. It writes into `coder2_returns/`, which is git-ignored, because its output carries the coder's name. It prints counts only.
- Tests first: `tests/test_wave2_kappa.py` K7-K10.
  - Synthetic files: everything matching passes; each check, and two exports, no export or an unreadable file, is refused with the check's name.
  - Nine mutants, each with one check removed: each is caught, and the spoiled case then passes the preflight entirely.
- **Run on the real files, 2026-10-19: passed** (10 checks; kappa 100, drift 20).
- **Imported and computed, 2026-10-19,** after the answers commit `2b91732` and the code commit `38114d1`.
  - `wave2_kappa.py import`: the preflight passed again; 100 rows in and out (comments 56, posts 44); `label_codeswitching` is empty for the 44 posts only.
  - `wave2_kappa.py compute`: 0 kappa documents without a save event; the secondary population has 53 documents.
  - Summary: `logs/wave2/kappa_drift.json` (aggregates only; not in git).

## Kappa and drift: results (computed 2026-10-19)

`wave2_kappa.py compute` at `ae4f655` with clean code (`code_clean` true).
- The primary annotator's labels are from the frozen snapshot; the second annotator's from the import; the join is through the verified K2 map.
- Aggregate-only copy: `data/annotation/wave2/kappa_drift_totals.json`. It holds no document ids or names; the path lists of `run_identity` are reduced to counts. The full summary is `logs/wave2/kappa_drift.json` (not in git).
- κ is computed unweighted on the kappa sample, with its layer mix as drawn. It describes agreement on that sample, not a corpus-weighted reliability.
- 0 kappa documents lack a save event. The only topic with κ (>= 10 positive labels by at least one annotator on the documents both labelled on-topic) is `other`.

**Primary: all 100 kappa documents** (government 29, blogger 15, mass 56; comments 56, posts 44)

| statistic | estimate | 95 % CI | % agreement | n | undefined resamples | prevalence: primary annotator / second annotator |
|---|---:|---|---:|---:|---:|---|
| relevance, κ | 0.551 | [0.356, 0.727] | 83.0 | 100 | 0 | on-topic 0.18 / 0.31; off_topic 0.82 / 0.69 |
| relevance, AC1 | 0.730 | [0.592, 0.850] | 83.0 | 100 | 0 | as above |
| sentiment, κ | 0.368 | [-0.091, 0.748] | 62.5 | 16 | 0 | -1 0.19 / 0.31; 0 0.62 / 0.50; +1 0.19 / 0.19 |
| sentiment, linear-weighted κ | 0.455 | [0.000, 0.774] | 62.5 | 16 | 0 | as above |
| code-switching, κ | 0.792 | [0.507, 1.000] | 94.6 | 56 | 0 | yes 0.16 / 0.14; no 0.84 / 0.86 |
| code-switching, AC1 | 0.928 | [0.824, 1.000] | 94.6 | 56 | 0 | as above |
| four classes, κ | 0.441 | [0.266, 0.602] | 77.0 | 100 | 0 | -1 0.04 / 0.10; 0 0.11 / 0.16; +1 0.03 / 0.05; off_topic 0.82 / 0.69 |
| topic `other`, κ | 0.636 | [0.000, 1.000] | 93.8 | 16 | 287 | yes 0.88 / 0.94; no 0.12 / 0.06 |

Topics reported descriptively (positive labels, primary annotator / second annotator, on the documents both labelled on-topic): inflation 2 / 1; taxes 1 / 0; currency, tariffs, fuel, pensions, wages, policy_rate 0 / 0.

**Secondary: 53 documents first saved after the cutoff** (government 15, blogger 6, mass 32)

| statistic | estimate | 95 % CI | % agreement | n | undefined resamples | prevalence: primary annotator / second annotator |
|---|---:|---|---:|---:|---:|---|
| relevance, κ | 0.656 | [0.410, 0.864] | 86.8 | 53 | 0 | on-topic 0.21 / 0.30; off_topic 0.79 / 0.70 |
| relevance, AC1 | 0.787 | [0.605, 0.923] | 86.8 | 53 | 0 | as above |
| sentiment, κ | 0.153 | [-0.429, 0.700] | 50.0 | 10 | 0 | -1 0.10 / 0.20; 0 0.60 / 0.50; +1 0.30 / 0.30 |
| sentiment, linear-weighted κ | 0.265 | [-0.400, 0.737] | 50.0 | 10 | 0 | as above |
| code-switching, κ | 0.763 | [0.278, 1.000] | 93.8 | 32 | 8 | yes 0.16 / 0.16; no 0.84 / 0.84 |
| code-switching, AC1 | 0.915 | [0.769, 1.000] | 93.8 | 32 | 0 | as above |
| four classes, κ | 0.462 | [0.255, 0.659] | 77.4 | 53 | 0 | -1 0.04 / 0.06; 0 0.11 / 0.17; +1 0.06 / 0.08; off_topic 0.79 / 0.70 |
| topic `other`, κ | not defined: all 10 are `other` for both | - | 100.0 | 10 | 2,000 | yes 1.00 / 1.00 |

No topic is reported descriptively with a positive label in the secondary population.

**Drift: 20 documents** (frozen snapshot against gold at `c25bb1e5...`; proportion agreement, exact 95 % Clopper-Pearson)

| measure | agreement |
|---|---|
| relevance | 19 of 20 = 0.950 [0.751, 0.999] |
| sentiment (both on-topic) | 7 of 10 = 0.700 [0.348, 0.933] |
| four classes | 16 of 20 = 0.800 [0.563, 0.943] |
| topic set (both on-topic) | 9 of 10 = 0.900 [0.555, 0.997] |

Causes of the drift disagreements are assigned by the author after both wave-2 rechecks; only counts per cause are recorded.

**Pre-registered interpretation** (applied to the point estimates of the primary κ for relevance and sentiment):
- Both are below 0.6: relevance 0.551, sentiment 0.368. Neither CI lower bound clears 0.6 (0.356 and -0.091).
- As pre-registered, this calls for a review of the disagreements and a revision of the codebook as a new recorded version (v1.3).
- **No kappa document is relabelled toward the second annotator's labels.** If the codebook is revised, any new agreement estimate uses new documents, not the same 100. The author will ask for that sample's design after the v1.3 decisions.

### Disagreement review: causes (2026-10-19)

The 23 kappa disagreements (17 on relevance, 6 on sentiment where both labelled on-topic) were reviewed in `coder2_returns/kappa_disagreement_review_2026-10-19.md`. That folder is outside git; the causes are in the CSV column `cause_owner`. No label was changed.
- **The causes were assigned by the author, who wrote the codebook, not by an independent adjudicator.**
- **Tie-break.** Between «second annotator's error» and «ambiguous rule», the author chose «ambiguous rule» whenever v1.2.3 did not state the case explicitly.

| cause | relevance: author off_topic, second on-topic | relevance: author on-topic, second off_topic | sentiment | total |
|---|---:|---:|---:|---:|
| ambiguous rule | 6 | 0 | 2 | 8 |
| second annotator's error | 5 | 1 | 3 | 9 |
| genuinely ambiguous text | 2 | 1 | 1 | 4 |
| rule gap | 1 | 0 | 0 | 1 |
| author's error | 1 | 0 | 0 | 1 |
| total | 15 | 2 | 6 | 23 |

## Known limitation: the kappa export does not carry the page-file hash (2026-10-21)

- **Two hashes of the package** (step 4, after the rebuild of 2026-10-18):
  - the items block inside the page, the 100 kappa documents and their order: `26858805...`. It is `package_sha256` in the manifest and in every export, and `coder2_import` checks it. Before the rebuild it was `92522b85...`;
  - the page file `K2_labelling_tool.html`: `bd9e98c6...`. Only the preflight checks it (item 4).
- **What is provable.**
  - The page file we hold is unchanged since the rebuild: its SHA-256 equals the step-4 record, and it was last written at the rebuild (2026-10-18 06:33).
  - The second annotator's export carries the items hash `26858805...`, so he labelled the same documents in the same order.
- **What is not provable.** The export carries the items hash but not the page-file hash. So the byte identity of the page the second annotator opened on his machine cannot be proved from the export.
- **No action on the kappa package.** For the next package: open task 4.

## Known limitation: topic coding of fraud stories (2026-10-19)

Topic coding of fraud stories is asymmetric. Texts that frame a story as fraud, a pyramid scheme or a criminal case between private persons are coded off_topic (codebook §3.10), while texts about the same organisation framed through its economic activity (loans, contributions, payouts) are coded other. Positive framings of such stories therefore enter the series and accusatory framings do not, which can shift the series upward for these stories.

**Affected labelled documents** (fixed markers кооператив, пирамида, вкладчик, пайщик). Python `re`, case-insensitive: `\b(кооператив\w*|пирамид\w*|вкладчик\w*|пайщик\w*)\b`. Counts only, 2026-10-19:

| labelled documents | labelled | with a marker | of which `off_topic` | on-topic with `other` | on-topic without `other` |
|---|---:|---:|---:|---:|---:|
| wave 2 (frozen snapshot, 1,482 sample items; drift items excluded, they are gold documents) | 1,482 | **12** | 1 | 11 | 0 |
| gold (git `8edec17`, SHA-256 `c25bb1e5...`) | 500 | **0** | 0 | 0 | 0 |

- Per marker in wave 2: кооператив 4, пирамид- 7, вкладчик 2, пайщик 1. A document can carry more than one marker.
- The markers are Russian only, and a marker is not a fraud story (for example «пирамида» outside finance). So these counts locate candidates; they do not measure the asymmetry.

## Codebook v1.3: the decisions (2026-10-19)

Recorded before v1.3 is drafted; the disagreement review may add rules. The reconciliation they rest on is `docs/CODEBOOK_RECONCILIATION_v1.3_2026-10-19.md` (`c5653f6`).

**Rules.**
- **Foreign economy (§3.8).** `off_topic` only if the text is explicitly about another country or the global economy without Kazakhstan. If no country is named, Kazakhstan is assumed.
  - **Clarification** (2026-10-21, during the gold v1.3 recheck). «No country named -> Kazakhstan assumed» applies only when nothing in the text points abroad.
    - It does not apply, and the text is `off_topic`, when the subject is one of these:
      - a named foreign company or its results (AMD, Carnival);
      - world commodity markets without Kazakhstan;
      - an unnamed issuer whose description is clearly foreign, e.g. ~€5 bn hybrid bonds, or the dividend policy of a large European company.
    - Confidence 2 when the country is not named literally.
    - **A bond or loan in a foreign currency alone is not such a cue:** Kazakh issuers place Eurobonds too.
    - Cases (gold): `53a36fa4-7c9f-4740-bc9f-d8eef65b96e0`, `81307a22-df37-4f07-bed9-bad685425c9e`, `fe56614e-e238-48f7-a237-20c5ea4f3176`.
- **#12 digests:** §3.10 stays unchanged (one economic item in one line -> `off_topic`).
- **#15 utilities.** Complaints or requests about a utility service, including water quality -> `tariffs`. Water-supply construction without tariffs -> `other`. W2-0350 -> `tariffs`.
- **#18 jobs: agreement 4 (§3.6) is refined in line with R1, «figures alone are not evaluation».**
  - Jobs count as a named benefit (+1) only when the text links them to people or the region with words of benefit: «will give jobs to residents», «will provide employment», «жұмыспен қамтиды».
  - A bare count of jobs created among project parameters («134 jobs were created», «134 жұмыс орны ашылды») -> 0.
  - W2-0332 is decided by this test.
  - **Clarification for Kazakh (2026-10-20, during the v1.3 recheck):**
    - «жұмыспен қамту» is also the neutral verb for «employ / employment».
    - A current employment statistic («N адамды жұмыспен қамтып отыр», a sector's employment) -> 0, like «занято N человек».
    - +1 only when the jobs are framed as a benefit for people or a region, for example «жергілікті тұрғындарды жұмыспен қамтиды» as an effect of a project.
    - First case: W2-0428.
    - The codebook (§3.6, v1.3) lists «жұмыспен қамтиды» among the words of benefit without this distinction. It is not changed now; the edit is listed under «Edits for the next codebook version» (end of this document).
- **#20:** symmetric, as in v1.2.3 (objection -> -1, defence or approval of a measure -> +1).
- **#21:** two explicit opposite evaluations -> confidence **2**, sign by the stronger.
- **#32 hybrids.**
  - A Russian stem with a Kazakh affix -> yes (as «качествасы» in §5.2).
  - A Kazakh stem with an international suffix -> no («жемқоризм», as in the glossary).
  - A word in quotation marks -> no.
  - W2-0098 stays «no»; W2-0753 stays «yes».
- **#6 transport:** money named (refunds, ticket prices) -> `other`. W2-0402 -> `other`.
- **#27:** OFFICIAL_QUOTE is removed from §3.3. §3.3 states the option-(a) definition instead: sentiment is the author's own evaluation, and officials' evaluations are recorded only in the separate sensitivity field.
- **The 16 missing or partial conventions** go into v1.3 as proposed in the reconciliation; the author reviews the diff.

**A one-page relevance decision tree at the start of v1.3.**
1. Is there an economic object in the visible text? Economic objects are money, prices, wages, taxes, pensions, business and markets, utility services including outages, the budget and state funds.
   - *Added by the author later on 2026-10-19:*
     - wages of private persons -> `wages`;
     - prices and fees for services -> `inflation`, or `tariffs` for utilities;
     - a small local business -> `other`;
     - social projects of national companies -> `other`;
     - education grants and stipends paid from state funds -> `other`.
2. Is the text not only about another country? If no country is named - yes.
3. Is the object the subject of the text, or of a digest item? A stock phrase does not count («discussed trade and economic cooperation», the name of a body).
4. Is it none of the exceptions?
   - Fraud between private persons.
   - A transport event without money.
   - The appointment of an official.
   - *Added by the author later on 2026-10-19:*
     - Money in an individual legal or family matter between private persons (a fine imposed on a person, alimony, court costs), like fraud between private persons. A change in fines or fees as a policy (new amounts, new fines) is economic -> `other`.
     - An outage reported as part of an emergency chronicle (as in §4). A complaint or request about an outage -> `tariffs`.

All «yes» -> on-topic, with the topic by §4. Any «no» -> `off_topic`. When drafting, the tree is checked against every codebook rule and against the 17 relevance disagreements of the kappa review.

The documents these decisions change are added to `data/annotation/wave2/recheck/v1.3_affected_list.csv`. No recheck queue is opened until v1.3 is recorded.

**How the list was extended (2026-10-19; read-only).**
- Method: one pass over the wave-2 working labels with fixed markers (Python `re`), then reading of every hit. No label was changed.
- The list now has 53 documents: the 19 of the reconciliation and 34 new. A new column `expected` gives the outcome under these decisions: decided, likely, or «check» where reading alone does not settle it. 5 of the 53 are kappa documents (column `kappa_document`).

| decision | filter | hits read | added |
|---|---|---:|---:|
| #15 utilities | water, utility and outage terms | 40 | 9 (5 change, 3 check, W2-0604 tree conflict) |
| #6 transport | transport and money terms, labelled `off_topic` | 16 | 3 (2 change, 1 check) |
| #18 jobs | jobs terms, labelled on-topic | 20 | 4 (all check: 2 possibly +1 -> 0, 2 possibly 0 -> +1) |
| #32 hybrids | comments with code-switching yes and quotation marks; a Kazakh stem with an international suffix | 0; 2 | 0. The one yes hit, «өзгеристер», is a misspelling, not a hybrid |
| §3.8 foreign economy | `off_topic`, an economic term, no country or world named | 126 | 4 |
| decision tree, step 1 | the same 126 | 126 | 14 |

- **Found for the tree check.** Applied literally, step 1 («money ... the budget and state funds») turns 14 of the author's `off_topic` labels on-topic.
  - Their kinds: fines; alimony; state education grants and a stipend; service fees; social projects of national companies; a small local business; private salaries; a question about a money total.
  - Either these labels were errors under v1.2.3, or the tree needs exceptions for them. To be settled when the tree is checked against the codebook while v1.3 is drafted.
- **A conflict to settle in drafting.** Tree step 1 counts «utility services including outages» as economic, while §4 (v1.2.3) sends outages in an emergency chronicle to `off_topic` (W2-0604).
- **Not covered.** The 109 `off_topic` documents with an economic term and a named foreign country were not read, and gold was not scanned.

**The 14 step-1 documents and the outage conflict: the decisions (2026-10-19)**

Recorded here and added to the tree above (steps 1 and 4).
- **Economic (step 1 «yes»):**
  - wages of private persons -> `wages`;
  - prices and fees for services -> `inflation`, or `tariffs` for utilities;
  - a small local business -> `other`;
  - social projects of national companies -> `other`;
  - education grants and stipends paid from state funds -> `other`.
- **New exception (step 4).** Money in an individual legal or family matter between private persons - a fine imposed on a person, alimony, court costs - -> `off_topic`, like fraud between private persons. A change in fines or fees as a policy (new amounts, new fines) is economic -> `other`.
- **Outages.** A complaint or request about an outage -> `tariffs`. An outage reported as part of an emergency chronicle -> `off_topic`, as in §4; this is added to step 4 of the tree.
- **The 109 foreign-country documents** are left for now. Gold is checked after v1.3, separately.

The `expected` column of the 14 documents and of W2-0604 is filled by these rules. Where the rules overlap, or do not name the case, it says so:
- **W2-0499** (paid towing, 3 MRP): a fee for a service -> `inflation`, and also a new fee as policy -> `other`. The two rules overlap.
- **W2-0901** (a new nationwide procedure for paying alimony): the exception names alimony, but the policy clause names only fines and fees.
- **W2-1362** (an existing fine for destroying a rare plant, explained): neither a fine imposed on a person nor a change in fines.

**Three general rules for these cases (2026-10-19; they go into v1.3 with the tree)**
- **Fees.** Market prices of services -> `inflation`. A fee or charge set or changed by the authorities -> `other` (e.g. a paid tow-truck service at 3 MRP). Utility tariffs -> `tariffs`. **W2-0499 -> `other`.**
- **Policy on private family money** (e.g. a new procedure for paying alimony) -> `off_topic`, unless the text names state funds or the budget (then `other`).
  - **W2-0901 by this test: stays `off_topic`.** The text names special bank accounts and the purpose of the money; it names no state funds or budget.
- **Fines.** Explaining an existing fine, or an individual case of a fine -> `off_topic`. Only a change of fines as policy -> `other`. **W2-1362 -> `off_topic`.**

**v1.3 additions from the disagreement review (2026-10-19)**
- **Crime with sums.** Crime with a sum whose source is not named, and crime statistics with damage figures -> `off_topic`, unless budget or state funds are named.
- **The subject (tree step 3).** The economic object must be the subject of the text: money mentioned in passing in a non-economic notice does not make it economic.
- **Labour.** Labour conditions and workplace safety without money -> `other` (convention #10).
- **Agreement 4 (§3.6): a closed list of +1 markers.**
  - The markers: «successfully», «record», «an important step / маңызды қадам», and a benefit stated for people or the economy.
  - Descriptions of growth («increased», «expanded significantly») remain a favourable state -> 0.
  - **Clarification: a benefit named for a stated group** (2026-10-21, during the gold v1.3 recheck).
    - A benefit named for a stated group of people or business counts as a named benefit -> **+1, confidence 2**. This includes an organisation's standing activity, e.g. «обеспечивает доступность почтовых услуг для населения и бизнеса… в отдалённых сёлах».
    - Statements of importance alone («стратегическое значение», «важные функции», «маңызды элементі») and growth figures stay **0**.
    - First case: gold `1431b7eb-67c4-46ed-9849-ae671a20d740`. Consistent with the earlier rejection-sample decision on `tgpost_@samrukkazynaofficial:8415` («инвестирует в… улучшение условий труда» -> +1).
  - **Scope: social and charity projects too** (2026-10-21).
    - A benefit named for a stated group of people (e.g. inclusion rooms for children with special educational needs) -> +1, confidence 2. The topic is `other` when a sum is named.
    - There is no exception for charity, so that no new boundary between «social» and «economic» projects is drawn.
    - **For the specification, a robustness variant:** S_gov without charity and CSR posts, so as to show that the results do not rest on these posts.
      - The posts are identified by markers fixed now, before any count: `благотвор|марафон|инклюзи|қайырымдылық|демеушілік|charity|samruk-kazyna trust` (Python `re`, case-insensitive).
      - «марафон» also removes races that are not for charity. That is acceptable for a robustness check: it removes more, not less.
      - **Location:** `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`, §11, list «Robustness variants», item 2. The existing government-bodies-only check of codebook §9 is item 1 there, as a reference.
      - It was first put into codebook §9 (`344baa7`) and reverted at the author's request (2026-10-21). The codebook equals the approved v1.3 text of `50e9b59` again, and §9 is unchanged.
- **Officials' speech.** Evaluations in officials' speech, direct or reported, never set the sentiment field (option (a), #27).
- **Kappa documents in the working file** are corrected by codebook rules like any other document, including where the correction matches the second annotator (e.g. W2-1073).
  - This is not relabelling toward him.
  - Kappa and drift stay computed on the frozen first-pass snapshot and are never recomputed on corrected labels.
- **W2-1073 and W2-0658** are added to the v1.3 affected list.
- **Fee rule, check at drafting (request).** Wave-2 documents labelled `inflation` (23) with authority-set charge markers: пошлина, госпошлина, сбор, МРП, «акимат установил», «тариф утверждён» (Python `re`). One-pass filter: **no matches**, so no document was added.

**Sweep list for the same single recheck (2026-10-19; prepared read-only, no label changed)**

`data/annotation/wave2/recheck/v1.3_sweep_offtopic_top_bands.csv`.
- **Rule:** wave-2 sample items the primary annotator labelled `off_topic` (working labels) whose v0 `p_on_topic` falls in the top bands of the wave-2 sampling report, excluding documents already in `v1.3_affected_list.csv`.
- **Bands and cut-point.** `wave2_sampling_report.json`: `band_cuts` = 0.040699, 0.1034, 0.238666, 0.460083 (`build_wave2_sample.band_cuts`). The bands are B0-B4, intervals [a, b) compared in float32.
  - The top bands are **B3 and B4**, the «above» side of the sampling strata.
  - Cut-point **p_on_topic >= 0.238666**, the v0 threshold `scored.threshold_p_on_topic`.
- Items: the 1,482 wave-2 sample items; the gold documents placed in the sequence are not wave-2 documents.
- **Counts:**

  | | count |
  |---|---:|
  | sample items | 1,482 |
  | labelled `off_topic` | 1,070 |
  | in B3-B4 | 519 |
  | `off_topic` in B3-B4 | 252 |
  | already in the affected list | 16 |
  | **sweep** | **236** (B3 143, B4 93; comments 102; kappa documents 19, flagged) |

- **Expected labelling time ~ 1 h** (range 0.5-1.4 h). It comes from the frozen event log (first shown -> first save of these 236 items): median 14.7 s, IQR 8.0-21.2 s, sum of the actual first-labelling times 1.39 h.
- The sweep joins the one recheck queue after v1.3 is written. No queue is opened before that.

## v1.3 recheck queues (2026-10-19)

Codebook v1.3 is committed (`50e9b59`). No label was changed. The queues are order files for the UI (`doc_id`, `priority`, `rules`).

**Wave 2: one queue.** `data/annotation/wave2/recheck/wave2_v1.3_recheck_queue.csv`, 342 documents, SHA-256 `960524e442797344...`.

| source | documents | priority |
|---|---:|---|
| affected list (v1.3 decisions) | 55 | 1 |
| earlier 29-item queue | 29 | 2 |
| §3.8: the 109 deferred documents (`off_topic`, an economic term, a foreign country or the world named) that carry a Kazakhstan marker | 40 | 3 |
| sweep | 236 | 4 |
| total -> deduplicated | 360 -> 342 | |

- None of the 29 had been saved: there is no progress file, and after the freeze the event log has one «shown» and no «save».
- A document in several sources keeps its highest priority; the rules cell joins all its sources. Overlaps: affected + 29: 7; affected + sweep: 2; 29 + sweep: 2; §3.8 + sweep: 7.
- Kazakhstan markers (Python `re`):
  - Казахстан, Қазақстан, тенге, теңге, Нацбанк, Ұлттық банк — case-insensitive;
  - РК, ҚР — whole words, case-sensitive.
  - Among the 40: казахстан 19, қазақстан 18, тенге 5, теңге 4, РК 2, ҚР 1 (a document can carry several).
- Order: by priority; the sweep B4 before B3.
- The rules cell of the 29 kappa documents says that the snapshot does not change and that they are corrected only by v1.3 rules, not toward the second annotator.
- Expected time ~ 1.7 h: median 17.6 s x 342. The actual first-labelling times of these documents sum to 3.0 h. Source: the frozen event log, first shown -> first save.
- The official-evaluation queue (72) stays separate.
- Check: the real UI (Streamlit AppTest) opened the queue in blind list mode on a temporary copy: 342 documents in order, no error. A copy with a duplicated doc_id was refused.

**Gold: one queue.** `data/annotation/recheck/gold_v1.3_recheck_queue.csv`, 108 documents, SHA-256 `81e20d1685451525...`. The gold file is unchanged: SHA-256 `c25bb1e5...` before and after. Drift stays computed against it.

| source | documents | priority |
|---|---:|---|
| official candidates: sentiment = the author's own evaluation, plus the official-evaluation field | 41 | a |
| documents the v1.3 decisions likely change | 12 | 1 |
| documents to check under v1.3 | 53, of them 15 among the 41 | 2 |
| §3.8 marker rule, as for wave 2 | 18, of them 1 in priority 2 | 3 |
| deduplicated | 108 | |

- Method: the wave-2 filters (#15, #6, #18, §3.8 and tree step 1), plus filters for the other v1.3 decisions; then every hit was read.
  - The other filters: the closed +1 list, #20, #21, step-4 exceptions, fees and service prices, «наши налоги», wishes, digests, diplomacy, politics.
  - #32 does not apply: gold has no code-switching label.
- Hits read: utilities 14; transport 12; jobs 16; +1 without closed-list markers 15; 0 with closed-list markers 6; approval 3; two opposite evaluations 9; `off_topic` with an economic term and no foreign naming 78; exceptions 16; fees and service prices 2; «наши налоги» 4; wishes 1; digests 4; diplomacy 14; politics 11.
- For documents outside the 41, the official-evaluation field is answered «нет».
- Expected time ~ 1 h: the gold labelling pace (median gap 33 s) x 108.
- Check: the real UI opened the queue with `--official-field` on a temporary copy: 108 documents in order, no error.

## v1.3 recheck: the rules before continuing (2026-10-19)

Recorded before any count below. Labels are read only; none was changed. The counts use the label state before the v1.3 recheck: the wave-2 frozen snapshot (labels `37ddfe65...`) and gold at SHA-256 `c25bb1e5...` (the git blob). The live labelling files are not read while the primary annotator labels.

**1. Stopping rule for the sweep.**
- The primary annotator labels priorities 1-3 of the wave-2 queue, then band B4 (93 documents).
- B4 change rate = share of the 93 B4 sweep documents whose relevance or topic set differs from the frozen snapshot after B4 is finished. B4 documents reviewed under a higher priority count too.
- Fewer than 5 % (at most 4 of 93) -> band B3 is not relabelled. It is recorded as «not swept: B4 change rate below the pre-set threshold».
- 5 % or more -> B3 is relabelled in full.
- The B4 change rate is reported when the author finishes B4.
- Items 2 and 3 below are outside the sweep bands; this rule does not apply to them.
- **Result (author finished B4, 2026-10-20):**
  - all 93 B4 documents were reviewed (93 `saved` in the progress file);
  - against the frozen snapshot, **5 of 93 changed relevance (5.4 %)**, all `off_topic` -> on-topic; no other topic change;
  - 5.4 % is not below 5 % (more than 4 of 93), so **B3 is relabelled in full**, as pre-set;
  - remaining in the wave-2 queue: 167 documents, of which B3 137 (6 of the 143 B3 documents were already reviewed under a higher priority), priority 5: 2, 6: 21, 7: 5, 8: 2.

**2. Direct v1.3 changes, appended to the ends of the two v1.3 queues** (documents already in a queue are skipped).
- a. Fee rule. Documents labelled `taxes` whose text names an authority-set fee.
  - Markers (Python `re`, case-insensitive): `сбор`, `утиль`, `пошлин`, `мемлекеттік баж`; `алым` as a whole word.
  - Every hit is read; documents that name an authority-set fee are appended.
  - Rule cell: «topic: fee set by authorities -> other (§0, §4 v1.3)». W2-0631 is one known case.
- b. Named-good prices: W2-1449 and the gold document on deregulation of medicine prices (labelled `other` in June). Rule cell: «topic: price of a named good -> inflation (§4 v1.3)».

**3. Topic completeness: decision rule (count first; nothing is appended until the count is reported).**
- Population: on-topic documents (no `off_topic`) in wave 2 and in gold.
- Candidate if either of these holds:
  - **T:** a marker of `taxes`, `wages` or `currency` is in the text, and that topic is not among the document's topics;
  - **P:** a price marker is in the text, and none of `inflation`, `fuel`, `tariffs` is among the topics.
  - A document is counted once.
- Markers (Python `re`, case-insensitive):
  - `taxes`: `налог…`, `салық…`; whole words `НДС`, `ИПН`, `КПН`, `ҚҚС`.
  - `wages`: `зарплат…`, `заработн…`, `оклад…`, `жалақы…`, `еңбекақы…`; whole word `ЗП`.
  - `currency`: `курс тенге`, `курс доллара`, `бағам…`, `валют…`, `обменн…`.
  - price: whole words `цена`, `цены`, `баға`, `бағасы`; `подорож…`, `дорожа…`, `қымбатта…`.
  - Every stem must start a word (`\b` before it). Otherwise «доклад» would count as «оклад» and «центр», «бағам» as price markers.
- Decision:
  - wave 2 and gold together give **at most 100** candidates -> all are appended as topic-only checks (those already in a queue are skipped);
  - **more than 100** -> a simple random sample of 50 is checked, and the share whose topic changes is reported with a Wilson 95 % CI as the topic-precision limitation.
- Sampling, fixed now: the candidates are listed wave 2 first, then gold, each sorted by `doc_id`. The sample is `numpy.random.default_rng(7319).choice(N, 50, replace=False)`, in sorted order. Seed **7319**.

**Results (2026-10-19; the rules above are committed in `2923c51`, before these counts).**
- 2a, fee rule:
  - wave 2: 11 documents labelled `taxes`, 1 marker hit — W2-0631 («утиль»). It names an authority-set fee and was not in the queue -> appended. It is a kappa document; its rules cell carries the kappa note.
  - gold: 24 documents labelled `taxes`, 0 hits.
- 2b, named-good prices:
  - W2-1449 was in no queue -> appended.
  - The gold document on medicine-price deregulation (labelled `other` on 2026-06-07) was already in the gold queue: priority 1, rule «§4 inflation v1.3: цены на лекарства (названный товар без своей темы) -> inflation». It was not added again.
- The wave-2 queue now has 344 documents. The two new rows are at the end, priority 5. SHA-256 `2e64c3a5d6970bec...` (was `960524e4...`). The gold queue is unchanged (`81e20d16...`).
- A UI session that is already running keeps the list it loaded. The two rows appear after the page is reloaded; progress is kept in the progress file.
- Check: the real UI opened the new queue in blind list mode on copies of the frozen snapshot: 344 documents in order, no error. The live labelling file was not read.
- 3, topic completeness (count only; nothing appended):

  | | on-topic | T (taxes / wages / currency) | P (price) | T ∩ P | candidates | already in the queue |
  |---|---:|---:|---:|---:|---:|---:|
  | wave 2 | 423 | 19 (9 / 4 / 6) | 9 | 1 | 27 | 6 |
  | gold | 214 | 8 (6 / 1 / 1) | 11 | 0 | 19 | 3 |
  | **together** | | | | | **46** | 9 |

  - 46 <= 100, so under the rule all candidates are appended as topic-only checks: 37 new documents (21 wave 2, 16 gold). No sampling; seed 7319 is not used.
  - Not appended yet, at the author's instruction.
- Boundary checks of the markers: «доклад» does not match `оклад`; «центр» and «бағам» do not match the price markers; «фондсы» does not match `НДС`.

**Topic completeness appended (yes, 2026-10-19).** The rule cell is «topic-only check (topic completeness)», followed by the markers that triggered (taxes, wages, currency, price).

| | appended (priority) | new markers: taxes / wages / currency / price | already queued: rule added to their cell | queue rows | SHA-256 |
|---|---|---|---|---:|---|
| wave 2 | 21 (6); 1 kappa document, with the kappa note | 9 / 3 / 2 / 7 | 6: W2-0255, W2-1023, W2-1178, W2-1183, W2-1262, W2-1348 | 344 -> 365 | `3f5b1d17fb90a266...` |
| gold | 16 (4); field «нет» | 4 / 1 / 1 / 10 | 3: the medicine-price document and 2 of the 41 | 108 -> 124 | `7e151c3e27e30943…` |

- Of the 9 already-queued documents, one had been saved in this pass before the rule was added: **W2-0255** (saved 2026-10-19 19:53:36). It is to be reopened for the topic.
- The progress files were read only, not changed. The gold queue had no progress file yet.
- Checks:
  - the queues keep their order; only the 9 rule cells changed (by appending the rule), and the new rows come at the end; no duplicates;
  - the real UI opened both queues on copies (the wave-2 frozen snapshot, blind list mode; the gold blob, `--official-field`): 365 and 124 documents, no error.

## v1.3 recheck queue 4: the rejection sample (2026-10-20)

**Near-duplicates across the label files** (read-only, 2026-10-20)
- Rule: the rule of the CV grouping and of the wave-2 frame (`build_wave2_sample`): character 5-grams of the normalized text, Jaccard >= 0.8, exact pair search.
- Population: the 1,482 wave-2 sample items (the drift positions are not included), the 500 gold documents and the 120 rejection-sample documents. Parallel halves belong to one document and add no groups.
- Counts:

  | where | groups | documents |
  |---|---:|---:|
  | within wave 2 | 10 | 29 |
  | within gold | 2 | 5 (the CV's `NEAR_DUP_GROUPS`) |
  | within the rejection sample | 0 | - |
  | wave 2 ↔ gold or the rejection sample | 0 | - |
  | gold ↔ the rejection sample | 0 | - |

- **How this relates to the 12 duplicated texts** (checkpoint record above):
  - the «12 rows with duplicated texts» are the rows of 3 texts repeated verbatim (6 + 4 + 2 rows, so 9 extra copies);
  - all 12 lie in 3 of the 10 groups, which hold 13 rows (one more near copy);
  - the other 7 groups (16 rows) are near but not identical texts.
- **Groups whose members carry different relevance or sentiment labels: 0** (working labels of wave 2 and gold). Nothing was appended under the §3.11 rule.

**The rejection sample was in no v1.3 queue.** It is training data under `rv.LABEL_FILES`, and it had not been checked against the v1.3 decisions.
- The same filters as for gold were applied, and every hit was read.
- The fee rule gave 0 hits.
- Topic completeness gave 1 candidate, which is already in the queue.

**The queue.** `data/annotation/recheck/rejection_v1.3_recheck_queue.csv`, 10 documents, SHA-256 `2f70dad1ccf82cb08c93aa4e2714b13b89241f76c380a8f075a0933cd5cc4ed4`.

| priority | what | documents |
|---|---|---:|
| a | official-evaluation candidates: government, on-topic, official-speech marker (the criterion that gave the 41 in gold); sentiment = the author's own evaluation, plus the official-evaluation field | 5 |
| 1 | likely change: `off_topic` -> on-topic by §3.8 | 1 |
| 2 | to check: §3.6, fines as policy, private money for study, debates with an economic theme | 3 after merging with a |
| 3 | the §3.8 marker rule only | 1 after merging |

- For documents outside priority a, the official-evaluation field is answered «нет».
- **The official-evaluation sensitivity set is now 72 wave-2 + 41 gold + 5 rejection-sample = 118 documents.**
- The rejection-sample label file `data/annotation/filter_rejected_sample_2026-09-10.parquet`: SHA-256 `ae5415578e1cc7ca3ce3d117f0c8de3614af07cdddb447c7e273e4858598de62` before and after building the queue. It equals the git blob.
- **Checks:**
  - R1 still passes with the file in `data/annotation/recheck/`: the drift rule reads only its six pinned lists (`8c41104`). `test_wave2_labelling`: 41 PASS, 0 FAIL.
  - The real UI opened the queue with `--official-field` on a temporary copy: 10 documents in order, no error.
- **UI command:**

  ```powershell
  venv\Scripts\python -m streamlit run scripts/annotation_ui.py -- --input data/annotation/filter_rejected_sample_2026-09-10.parquet --order-file data/annotation/recheck/rejection_v1.3_recheck_queue.csv --official-field
  ```

**Queue 4 closed (2026-10-20): 10 of 10.**
- The rejection-sample label file `data/annotation/filter_rejected_sample_2026-09-10.parquet`:
  - SHA-256 before: `ae5415578e1cc7ca3ce3d117f0c8de3614af07cdddb447c7e273e4858598de62`;
  - SHA-256 after: `7364d521074b40dde093e14f8ca9be539f2169478e5c0a1c811b7c5ca72593ca`.
- **Against the git version** (every column, matched by `doc_id`):
  - no label value changed: sentiment, topic, confidence, actor and notes are the same in all 120 rows;
  - the only change is `labeled_at` in 10 rows, exactly the 10 queued documents. All 10 were saved (`saved` in the progress file), so the re-saves only updated the timestamp;
  - the same 120 rows in the same order; the Arrow schema is unchanged.
- **The official-evaluation field** (`rejection_v1.3_recheck_queue.official.json`):
  - the 5 candidates (priority a): 0, 0, +1, «нет», «нет»;
  - the other 5: «нет».
  - On-topic and the counts the training loader expects do not change (19 on-topic in this file).

**Queue 4 reopened and relabelled (2026-10-20).** The first pass (`7364d521...`) re-saved the pre-filled labels without applying the v1.3 decisions. The queue was reopened and relabelled.
- **Final SHA-256 after:** `2305eeff15f00b1dc8199ea5a065441b955b4c299c8f6fc8e843e6f6ae47ae14` (the previous committed version was `7364d521...`).
- **Against `7364d521...`:** only the 10 queued documents changed. All 10 have a new `labeled_at`, and 6 label values changed:

  | doc_id | field | old -> new |
  |---|---|---|
  | `tgpost_@KZgovernment:22898` | topic | `tariffs` -> `other` |
  | `tgpost_@ulysmediatg:23258` | topic | `off_topic` -> `other` |
  | `tgpost_@kursivm:41830` | confidence | 2 -> 3 |
  | `tgcomment_@tengri_live:64421` | confidence | 3 -> 2 |
  | `tgpost_@samrukkazynaofficial:9086` | confidence | 3 -> 2 |
  | `tgpost_@samrukkazynaofficial:8415` | confidence | 2 -> 3 |

  - No sentiment changed. The same 120 rows in the same order; the Arrow schema is unchanged.
- **`.official.json` is unchanged in its values:** the 5 candidates are still 0, 0, +1, «нет», «нет», and the other 5 «нет». The file was re-saved, so only its `at` timestamps are new.
- **On-topic in the rejection sample: 19 -> 20.** So `rv.load_labels()` on the working files now refuses: «620 строк / 234 on-topic, ожидали 620 / 233».
  - This is expected and covered by open task 3. No code was changed.
  - The tests are not affected: the relevance count checks read the pinned git versions (`8c41104`), and no test reaches the working-file loader (`test_relevance_score` replaces `labelled_units`).

**One correction, and an overwrite undone (2026-10-20).**
- **The overwrite.** A session at 20:33, meant to fix one document (`tgpost_@samrukkazynaofficial:8415`), made 8 saves in 9 s and wrote the form values of the neighbouring document into positions 5-10 (two topics changed; defect below, «Fast saves»).
- **Undone.** The label file and `.official.json` were restored from `5ea18a5`: `2305eeff...` and `f7c67b04...`, each checked by SHA-256. Positions 5-10 keep the labels of the 20:25-20:27 pass.
- **The correction.** 8415 was fixed through a one-document list, without `--official-field`: confidence 3 -> 2.
- **Final SHA-256 after:** `ba4cc527f7b8c39bc6946aaea99d6e4fd1220a9d7c0a5389325366f4e034945b`.
  - Against `2305eeff...`, only 8415 changed: its confidence and its `labeled_at`.
  - `.official.json` is unchanged (`f7c67b04...`).
  - The log shows two saves of 8415, at 20:51:41 and 20:51:44, with the same values: in a one-document list a second save stays on the same document.

## Fast saves: a defect of the labelling UI (2026-10-20)

**The defect.**
- A save sent faster than the page re-rendered carried the values of the previous form. The browser still showed the form of the document just saved, while the server had already moved on, so the values landed in the next document.
- Found in the 20:33 session of the rejection sample: 8 saves in 9 s, and two topics changed. That session was undone (queue 4 above).
- **Fixed in `01be7b9`:**
  - the form carries the doc_id it was rendered for (`w_form_doc`), and saving is refused until the form of the document on screen has rendered (`form_ready_doc`);
  - «Сохранить», «Без изменений» and «Пропустить» are refused otherwise; nothing is written, and the form is refilled with that document's saved values;
  - tests: `tests/test_annotation_ui_stale_form.py`, written first; on the old code a stale form overwrote the next document.
- **The likely mechanism (found 2026-10-21).** In the old blind-mode Enter handler (`hotkeys_js`, «enter» -> `nav_save`, since `72c35bc`), a held Enter produced **6 saves**: key auto-repeat was not ignored.
  - Shown by running the handler's JS with a fake DOM: one keydown and five auto-repeat keydowns gave six button clicks.
  - The same handler also saved on Shift+Enter, and it read `e.key`, so it depended on the keyboard layout.
  - **Scope.** The blind handler was active in the wave-2 first pass, which contains the fast saves of 2026-10-12. The gold (June) and rejection-sample sessions (2026-09-28, 2026-10-20 20:33) ran in the normal mode. There Enter came only from the optional `streamlit-shortcuts` mapping, behind a sidebar switch that is off by default. That handler's auto-repeat behaviour was not tested, so for those sessions the mechanism is not established.
- **Fixed by the new save hotkey (`95c24c6`):**
  - Enter / Shift+Enter by `event.code`, with `event.repeat` ignored;
  - a hotkey save is refused within 2 s after the document has rendered, with a visible message;
  - the form guard (`01be7b9`) still applies;
  - Enter was removed from the `streamlit-shortcuts` mapping;
  - tests: `tests/test_annotation_ui_save_hotkey.py`.

**Every save log, read-only.** A fast save is a save less than 2 s after the previous save of another document. An exact match is a fast save whose labels (sentiment, topics, confidence) equal the previous save's.

| session | file | saves | fast | exact matches |
|---|---|---:|---:|---:|
| 2026-06-07 00:42-02:19 | gold (first labelling) | 89 | 12 | 4 |
| 2026-06-07 23:57-01:15 | gold | 139 | 5 | 2 |
| 2026-09-28 20:54-23:09 | rejection sample | 128 | 6 | 4 |
| 2026-10-12 01:30-02:23 | wave 2, first pass | 85 | 12 | 2 |
| 2026-10-20 20:33 | rejection sample (undone) | 8 | 6 | 1 |
| the other 34 sessions | gold and rejection (v1.1 recheck), wave 2 (first pass and v1.3 recheck), rejection 20:05-20:13 and 20:23-20:27 | - | 0 | 0 |
| second annotator (HTML tool, read separately) | 100 documents, 101 saves | - | 0 | 0 |

- The official-evaluation field has no log of its own. Its `at` timestamps go with the label saves.
- **The rule (2026-10-20).**
  - The exact-match criterion misses carried-over displayed values (`tgcomment_@tengri_live:64421` at 20:33).
  - So every fast save counts as unchecked, and all of them are queued.
  - A document is queued even if it was saved again later: a later save at normal pace is no proof of review (today's first rejection pass, `7364d521...`, re-saved pre-filled labels at normal pace without review).
  - Rule cell: «fast-save check: saved < 2 s after the previous document - check every field».

**Queued**

| source | fast saves | documents | fast save still the latest save | already queued (rule added to the row) | appended | queue | SHA-256 |
|---|---:|---:|---:|---:|---:|---|---|
| wave 2 (2026-10-12) | 12 | 9 | 8 | 4 | 5 (priority 7) | `wave2_v1.3_recheck_queue.csv`, 365 -> 370 | `6139909c27bb7864...` |
| gold (June) | 17 | 17 | 13 | 5 | 12 (priority 5; official field «нет») | `gold_v1.3_recheck_queue.csv`, 124 -> 136 | `e0dc4d0387280960…` |
| rejection sample (2026-09-28) | 6 | 6 | 5 | 1 was in queue 4 | 6 | new `data/annotation/recheck/rejection_fastsave_queue.csv`, without `--official-field` | `8d3c2113ec82b1b5...` |

- The rejection-sample label file before this queue: `ba4cc527...`.
- **Kappa and drift, counted on the first pass regardless of later saves:**
  - 1 of the 12 wave-2 fast saves is a kappa document;
  - 0 fast saves in wave 2 or gold are drift positions (counts only).
- **The frozen kappa snapshot is unchanged:** `verify_frozen()` true, labels `37ddfe65...`.
- **Checks:**
  - the queues keep their order; only the rule cells of the already-queued rows changed, and the new rows come at the end; no duplicates;
  - the real UI opened all three on copies: 370 (blind list mode, frozen snapshot), 136 (`--official-field`) and 6 documents, no error.

**The rejection-sample fast-save queue closed (2026-10-20): 6 of 6.**
- Label file `data/annotation/filter_rejected_sample_2026-09-10.parquet`:
  - SHA-256 before: `ba4cc527f7b8c39bc6946aaea99d6e4fd1220a9d7c0a5389325366f4e034945b`;
  - SHA-256 after: `f718ef347d8d203c60d5dbe619012cb0cc911566ed730d58c2d474a7aca163e0`;
  - an intermediate state `c231ed08...`, with 5 of 6 reviewed (`tgpost_@KZgovernment:22898` not yet), was not committed.
- **Against `ba4cc527...`:**
  - only the 6 queued documents changed, all saved (progress: 6 `saved`);
  - no label value changed; only `labeled_at`, in those 6 rows;
  - the same 120 rows in the same order; the Arrow schema is unchanged; on-topic is still 20.
- **The sessions** (21:01-21:07): 6 saves, none less than 2 s after the previous document, and no save refused by the stale-form check (`01be7b9`).

## Edits for the next codebook version (open list, from 2026-10-20)

Collected during the v1.3 recheck; the codebook (v1.3) is not changed until the primary annotator opens the next version.

1. **§3.6, jobs (#18): the Kazakh clarification** (2026-10-20; record under «Codebook v1.3: the decisions», #18).
   - «жұмыспен қамту» is also the neutral verb for «employ / employment».
   - A current employment statistic («N адамды жұмыспен қамтып отыр», a sector's employment) -> 0, like «занято N человек».
   - +1 only when the jobs are framed as a benefit for people or a region («жергілікті тұрғындарды жұмыспен қамтиды» as an effect of a project).
   - §3.6 now lists «жұмыспен қамтиды» among the words of benefit without this distinction.
2. **§3.6, the closed +1 list: a benefit named for a stated group** (2026-10-21; record under «Codebook v1.3: the decisions», agreement 4).
   - A benefit named for a stated group of people or business, including an organisation's standing activity -> +1, confidence 2.
   - It applies to social and charity projects as well (topic `other` when a sum is named); there is no charity exception.
   - Statements of importance alone («стратегическое значение», «важные функции», «маңызды элементі») and growth figures -> 0.
3. **§9, the government layer for analysis:** §9 may then reference the specification's list «Robustness variants» (`docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`, §11). The list includes S_gov without charity / CSR posts (fixed markers, 2026-10-21). §9 itself is not changed in v1.3.
4. **§3.8, foreign economy: when «Kazakhstan assumed» does not apply** (2026-10-21; record under «Codebook v1.3: the decisions», foreign economy).
   - Kazakhstan is assumed only when nothing in the text points abroad.
   - A named foreign company or its results, world commodity markets without Kazakhstan, or an unnamed issuer whose description is clearly foreign -> `off_topic`; confidence 2 when the country is not named literally.
   - A bond or loan in a foreign currency alone is not a cue (Kazakh issuers place Eurobonds too).
5. **Tree step 3: history and biography** (2026-10-21, during the gold v1.3 recheck).
   - Money, wages or trade in a past era, as part of a personal or historical story, are not an economic object in the sense of tree step 3 -> `off_topic`.
   - **Confidence:**
     - 2 when past money is the subject of the story;
     - 3 when it is mentioned in passing.
   - **First cases (gold):**
     - `1cc36b79-bbfa-4a16-a7ed-7371c8622023`, a businessman's memoir of student earnings in the 1980s-90s -> confidence 2;
     - `9821ef74-5ae5-426f-a4e6-27d24c44eb31`, the President on Golden Horde coinage and trade -> confidence 2 (the coinage and trade passage is the subject);
     - `f1d4d5a0-59f2-468f-be90-d8395d55a4d4`, the President on the Golden Horde: a thesis summary with only the etymology of «tenge» and a call to study the Horde's economy -> confidence 3.
   - The two President documents are different texts, not §3.11 duplicates, so their confidence may differ.
   - Current figures in the same text (e.g. a person's present fortune or company) do not change this unless they are the subject.
6. **§0, the exclusion frame: fraud, pyramids, smuggling** (2026-10-23, while checking «Разметка — коротко»).
   - §0 reads «Мошенничество, пирамиды, контрабанда между частными лицами.»: which items the qualifier covers is open.
   - §3.10 reads «мошенничество между частными лицами, пирамиды, контрабанда»: the qualifier covers fraud only.
   - Make the §0 line match §3.10. The agreement check v1.3 already uses the §3.10 reading (brief, question 4).

## #18 Kazakh clarification: documents queued (2026-10-20)

- **The #18 filter that built the v1.3 queues matched both markers.**
  - It is `JOBS`: «рабоч… мест…», «жұмыс орн…», «жұмыспен қамт…», «трудоустро…», «занятост…», «жұмыс орындар…», Python `re`, case-insensitive.
  - It was applied to on-topic documents, and every hit was read. Only the documents whose label the reading changed went into the queues: 4 in wave 2 (of 20 hits), and the §3.6 checks in gold.
- **This pass:**
  - on-topic documents whose text has «жұмыспен қамт» or «жұмыс орн», whatever their sentiment, and which are not in their v1.3 queue;
  - working labels;
  - rule cell: «#18 Kazakh clarification: employment statistic -> 0, jobs framed as a benefit for people -> +1».

| file | on-topic with a marker | already in the v1.3 queue | appended (by sentiment) | queue | SHA-256 |
|---|---:|---:|---|---|---|
| wave 2 | 7 | 5 | 2 (0: 1, +1: 1), priority 8; no kappa document | `wave2_v1.3_recheck_queue.csv`, 370 -> 372 | `80f4ba1ad1ab561e...` |
| gold | 3 | 1 | 2 (0: 2), priority 6; official field «нет» | `gold_v1.3_recheck_queue.csv`, 136 -> 138 | `8e905430d78056b9…` |
| rejection sample | 0 | 0 | 0, so no `rejection_jobs_queue.csv` is created | - | - |

- On-topic documents with the plural «жұмыс орындар…» only (in the queue filter, not among the two markers): wave 2: 2, gold: 0, rejection: 0. They were not appended.
- **Checks:**
  - the old rows are unchanged, and the new rows come at the end; no duplicates;
  - the real UI opened both queues on copies: 372 (blind list mode, frozen snapshot) and 138 (`--official-field`), no error.
- The wave-2 queue was in use in the UI while the rows were appended. The UI reads the order file when a session opens, so the 2 rows appear after the page is reloaded; the progress file was not touched.

## Wave-2 v1.3 recheck queue closed (2026-10-21)

- **All 372 items saved** (progress: 372 `saved`; no item reviewed outside the queue). B3 was relabelled in full, as the stopping rule required.
- **Label changes against the frozen snapshot** (all 1,502 rows; 143 documents changed, all of them in the queue):

  | field | changed | detail |
  |---|---:|---|
  | relevance | 45 | `off_topic` -> on-topic 44, on-topic -> `off_topic` 1 |
  | topic set (relevance included) | 70 | |
  | sentiment | 20 | 0 -> +1: 8; 0 -> -1: 7; +1 -> 0: 4; +1 -> -1: 1 |
  | confidence | 86 | 2 -> 3: 45; 3 -> 2: 36; 1 -> 2: 4; 1 -> 3: 1 |
  | code-switching | 1 | |

  - On-topic rows: 423 in the snapshot -> 466 now. No row is unlabelled.
  - 16 of the changed documents are kappa documents. They are corrected by the v1.3 rules in the working file only.
- **The frozen kappa snapshot is unchanged** (`verify_frozen()` true; labels `37ddfe65...`). Kappa and drift stay computed on it.
- **The recheck pass** (logs from 2026-10-19): 385 saves, none less than 2 s after the previous document; 1 save refused by the stale-form check (`01be7b9`).
- **Files** (the label file and the events log are in `.gitignore`):
  - working label file `data/annotation/wave2/labelling/wave2_for_labeling.parquet`: SHA-256 `49ee08746608bb80bdc5e6ce2219e524ed94663fcadbdd71d7a185d082b4c5b5`;
  - **read-only dated copy, the wave-2 v1.3 training-label version for open task 3:** `data/annotation/wave2/labelling/backups/wave2_for_labeling_v1.3_training_labels_20261021.parquet`, SHA-256 `49ee08746608bb80bdc5e6ce2219e524ed94663fcadbdd71d7a185d082b4c5b5` (equal to the working file);
  - events log `wave2_for_labeling.events.jsonl`: SHA-256 `25f2e44bb228a96074919949c3d1d167050e080e361859c9ba4f975f70829164`.
- **Next:** the wave-2 official-evaluation queue (72), on the same working file. It writes only the official-evaluation field, so a training-label version taken after it should keep the same label values.

## Wave-2 official-evaluation queue closed (2026-10-21)

- **Every one of the 72 items has an official-field value** (progress: 72 `saved`; no value outside the queue).
- **Distribution of the official values:** +1: 27, 0: 16, -1: 5, «нет»: 24.
  - For comparison, the frozen sentiment labels of the same 72: -1 / 0 / +1 = 1 / 52 / 19.
- **No main label changed.** Against the v1.3 training copy (`49ee0874…`), the only change is `labeled_at` in the 72 queued rows: they were saved with the «Сохранить» button, not with «Без изменений».
  - The working label file is now SHA-256 `9cad1d473120738fa31ab99817caab1e3cab0ace4c1cfda6e25f6fa49e9f44b7`.
  - The training-label copy `wave2_for_labeling_v1.3_training_labels_20261021.parquet` (`49ee0874...`) keeps the same label values and stays the v1.3 training-label version.
- **The official-field file:** `data/annotation/wave2/recheck/wave2_official_queue.official.json`, SHA-256 `ec15f9ab43141b9321b2666d0c50fdc3853bdac85a74874600c728e1d73468ac`.
- **How the 72 were selected** (record of 2026-10-19 above):
  - government layer, on-topic in the frozen snapshot, and any official-speech marker (`wave2_recheck_markers.OFFICIAL_MARKERS`): speech verbs RU / KZ, «по словам / по мнению», a position with a colon or dash before a quotation mark, and any quotation mark;
  - **it is a marker rule, not a list of roles.** It also catches the speech of deputies, senators, experts and others, and texts with any quotation mark.
- **The author applied the roles of rule (e) while labelling.** The «кто говорит» list of codebook v1.2.3 §3.3: executive authorities (the President and his Administration, the Government, ministries, akimats, the National Bank, state agencies) and the heads of state holdings and national companies. Not on it: deputies, ombudsmen, judges, experts, private persons, foreign officials.
  - So members of parliament got «нет»: W2-0085 (deputies) and W2-0762 (a senator).
- **What the values mean** (correction, 2026-10-21):
  - **«0»:** a listed official speaks without evaluating (directives, figures, plans).
  - **«нет»:** either there is no attributed speech at all, or the speaker is outside the rule-(e) list (members of parliament, foreign leaders, industry associations, foreign companies).
  - For the rule-(e) sensitivity analysis the two «нет» cases are equivalent: the rule does not fire in either.
  - They would need separating only if the list were widened later.
- The frozen kappa snapshot is unchanged (`verify_frozen()` true).

## Gold v1.3 recheck queue closed (2026-10-21)

- **All 138 items saved** (progress: 138 `saved`, none outside the queue), and **every one of the 138 has an official-field value**.
- **The gold label file** `data/annotation/sample_for_labeling.parquet`:
  - SHA-256 before the queue: `c25bb1e55655fb61db3a9fa6e3f0f9e11a8ff76c8000dd19c53b8ca21d01ae86`;
  - SHA-256 after: `921addc9573b70ac1a251c2993d2b63832d0c1cf98f11dbd87211aedb3403d89`.
- **Label changes against the pinned gold** (`c25bb1e5...`, git `8edec17`; all 500 rows). 97 documents changed, all of them in the queue. `label_actor_confirmed` and the notes are unchanged.

  | field | changed | detail |
  |---|---:|---|
  | relevance | 41 | `off_topic` -> on-topic 37, on-topic -> `off_topic` 4 |
  | topic set (relevance included) | 60 | |
  | sentiment | 28 | 0 -> +1: 13; +1 -> 0: 7; -1 -> 0: 4; 0 -> -1: 4 |
  | confidence | 70 | 3 -> 2: 36; 2 -> 3: 34 |

  - On-topic: 214 -> 247 (gold has no code-switching field).
- **Drift is unchanged.** It is computed against the pinned gold (`wave2_kappa.gold_at_commit`, `c25bb1e5...`) and the frozen wave-2 snapshot.
  - Recomputed in memory (aggregates only), it equals the recorded `logs/wave2/kappa_drift.json`.
  - `verify_frozen()` true.
- **The official-field file** `data/annotation/recheck/gold_v1.3_recheck_queue.official.json`, SHA-256 `06817f04f59debdbbeffdc6f554abf3e79c5889bdd8d74ebe776d62ea22c4a2e`.
  - The 41 candidates: +1: 9, 0: 9, -1: 1, «нет»: 22.
  - The other 97: «нет» 92, 0: 5.
- **The sessions** (2026-10-21 00:30-02:30, code of `95c24c6`): 150 saves.
  - 6 saves came less than 2 s after the previous document: 01:10:06-01:10:11, queue positions 21-26, about 1 s apart.
  - All 6 re-saved values identical to each document's earlier save at normal pace (01:01-01:03), so the burst changed no label.
  - At about 1 s per save, these were mouse saves. The hotkey's 2 s rule would have refused them.
  - No save was refused by the stale-form guard or by the hotkey rule.

## §3.6 named-benefit search: documents queued (2026-10-21)

- **Why:** the §3.6 clarification «a benefit named for a stated group -> +1» (agreement 4 of «Codebook v1.3: the decisions», committed in `344baa7`) came after most saves. Documents saved earlier could carry 0 where the clarification gives +1.
- **Selection** (read-only, author's markers):
  - layer `government`, on-topic, sentiment 0;
  - a benefit marker in the text;
  - last save earlier than the `344baa7` commit time, 2026-10-21 01:35:46 +05 (`labeled_at` is local time).
  - Wave 2: the 1,482 sample items; the 20 drift positions are not searched.
- **Markers** (Python `re`, case-insensitive):

  ```
  обеспечива\w*[^.\n]{0,80}?для\s+населени\w*|доступност\w*
  |поддерж\w*\s+(?:\w+\s+){0,2}(?:дет(?:ей|и|ям|ьми|ях|ск\w*)|сем(?:ей|ьи|ьям|ьями|ьях|ья|ью)|многодетн\w*|предпринимател\w*)
  |қолжетімді\w*[^.\n]{0,80}?қамтамасыз|халық\s+үшін|тұрғындар\w*\s+(?:\w+\s+){0,2}үшін
  ```

  - The pattern is one line; it is split here for reading.
  - Controls: 7 positive and 6 negative phrases, all classified correctly.
  - The markers are narrow, so the search is not exhaustive.
- **Result:**

  | file | with a marker | saved after `344baa7` | queued | kappa documents |
  |---|---:|---:|---:|---:|
  | wave 2 | 1 | 0 | 1 | 0 |
  | gold | 1 | 0 | 1 | - |
  | rejection sample | 0 | 0 | 0 (no queue) | - |

- **Queue rule** (in each row): «§3.6 named-benefit clarification (1431b7eb): a benefit named for a stated group -> +1; importance alone -> 0».
- **Files:**
  - `data/annotation/wave2/recheck/wave2_named_benefit_queue.csv`, SHA-256 `10324aed53e019382f4ec646c17ceacd85b3b7697f46351c6a570765aeb03f21`; wave-2 label file before: `9cad1d473120738fa31ab99817caab1e3cab0ace4c1cfda6e25f6fa49e9f44b7`.
  - `data/annotation/recheck/gold_named_benefit_queue.csv`, SHA-256 `ce419c02c20211d5cf17cd8529f86aaf891f0a4cde0c688eef6042aad2436404`; gold before: `921addc9573b70ac1a251c2993d2b63832d0c1cf98f11dbd87211aedb3403d89`.
- **After the two queues** (2026-10-21):
  - verify that only these two documents changed, and only in sentiment or confidence;
  - record the new training-label versions (open task 3);
  - update the article table below.

## Article table: v1.3 recheck change counts (2026-10-21; final)

| | wave 2 | gold |
|---|---|---|
| documents in the set | 1,482 | 500 |
| documents in the v1.3 queue | 371 | 138 |
| documents changed (share of the queue) | 142 (38.3 %) | 97 (70.3 %) |
| relevance | 45: `off_topic` -> on-topic 44, on-topic -> `off_topic` 1 | 41: `off_topic` -> on-topic 37, on-topic -> `off_topic` 4 |
| topic set (relevance included) | 70 | 60 |
| sentiment | 20: 0 -> +1 8; 0 -> -1 7; +1 -> 0 4; +1 -> -1 1 | 28: 0 -> +1 13; +1 -> 0 7; -1 -> 0 4; 0 -> -1 4 |
| confidence | 86: 2 -> 3 45; 3 -> 2 36; 1 -> 2 4; 1 -> 3 1 | 70: 3 -> 2 36; 2 -> 3 34 |
| on-topic, before -> after | 412 -> 455 | 214 -> 247 |

- **The queues were targeted.** Their items were chosen by the v1.3 rule triggers, topic completeness and fast saves. The change rates describe the queues, not the whole sets.
- **Wave 2: the 1,482 sample items, without the 20 drift positions.**
  - The record «Wave-2 v1.3 recheck queue closed» counts all 1,502 rows: 143 documents changed, on-topic 423 -> 466.
  - Of the 20 drift positions, 1 was in the queue and none changed.
  - The 143rd document changed only in the code-switching field, which is not a table row.
- **Comparison bases:**
  - wave 2: the frozen snapshot (labels `37ddfe65...`) against the training-label copy `49ee0874...`;
  - gold: the pinned gold `c25bb1e5...` against `921addc9...`.
- **Final** (2026-10-21): the two named-benefit queues changed no label value (record «§3.6 named-benefit queues closed»). The table stays as it is.
  - The label values of the training-label versions (wave 2 `b4809ed9...`, gold `de70b29c...`) equal those of the comparison bases above.

## §3.6 named-benefit queues closed (2026-10-21)

- **Both items saved**, progress `saved`; no item reviewed outside the queue. No label value changed:
  - wave 2: W2-1006, 0 / `other` / confidence 2;
  - gold: `f904c8d8...`, 0 / `other` / confidence 3.
  - In both, the benefit phrases are in attributed speech.
- **Wave-2 label file:** `9cad1d47...` -> `b4809ed95aeb4d6618b39f847e17e3838c98a0f75ca4d1a46f358a5b29615490`.
  - Checked against the before-session backup (SHA-256 `9cad1d47...`): Arrow schema and row order equal. One row differs, W2-1006, only in `labeled_at`. No drift position differs.
  - Against the copy `49ee0874...` (the previous training-label version): no label value differs; only `labeled_at`, in 72 rows.
  - `verify_frozen()` true; the kappa snapshot is unchanged.
- **Gold:** `921addc9...` -> `de70b29c660d6eaa19c416569427b3e5b845fff8a0fd6e87f474f125e3aa93e3`.
  - Checked against the before-session backup (SHA-256 `921addc9...`, equal to the committed file): Arrow schema and row order equal. One row differs, `f904c8d8...`, only in `labeled_at`.
- **Sessions** (2026-10-21 03:01-03:03): one save per file; no stale-form or hotkey refusal.
- **Training-label versions** (open task 3): wave 2 -> the read-only copy `data/annotation/wave2/labelling/backups/wave2_for_labeling_v1.3_training_labels_20261021_named_benefit.parquet` (`b4809ed9...`); gold -> `de70b29c...`.

## Unsealing of the wave-2 lists (2026-10-21)

- **The condition**, from the pre-registration record («Sample (checkpoint B)», lines 9-10):
  > «The sealed files are committed only after labelling ends.»
  > «...is committed together with the list after labelling ends; without it the pre-registration could not be verified.»
- **It is met.**
  - The author's wave-2 labelling ended 2026-10-18 (frozen snapshot `2026-10-18T01:27:49+00:00`, `wave2_frozen_labels.json`).
  - The second coder's export arrived 2026-10-19 (01:55 +05, «Coder-2 export»).
- **Committed** (by explicit path, with `git add -f`; `sealed/` stays in `.gitignore` for the rest: the coder-2 package, `backups/`, the full sample and its report):

  | file | what it holds | file SHA-256 |
  |---|---|---|
  | `data/annotation/wave2/sealed/wave2_kappa.json` | the original kappa list (100) with its nonce | `3ea522f6a0650a0db64f2e072787ef82c5e840ba2096a0e9b37ea37f55b039be` |
  | `data/annotation/wave2/sealed/wave2_kappa_replacements.json` | the 2026-10-18 replacement: one pair, seed, the final list hash | `656a05a3fb0a10a4de89d9bb3985bc280454344892aca331f363bfa30597a9fd` |
  | `data/annotation/wave2/sealed/wave2_kappa_pass2_coder2_map.parquet` | the K2 map: K2 id -> W2 id -> document, the final 100 | `d8f75f7bf0b58742ad22df61cc2828ecfa50af47f7241b4caa8ab701ebf1a31e` |
  | `data/annotation/wave2/sealed/wave2_drift.json` | the drift list (20) with its nonce | `dff11bd2cf299c8a422c369bf825530c49e72497e83038643cf97c14daedc951` |
  | `data/annotation/wave2/sealed/wave2_items.parquet` | the W2 -> v5 map (1,502 items: position, kind, source) | `43f5a45347037b6602a08b58d7cac20f8b81bc9ce1b728655d312090b440cd1f` |

- **Byte-exact storage** (follow-up commit, 2026-10-21): `.gitattributes` marks `data/annotation/wave2/sealed/*.json` `-text`, so git stores the original CRLF bytes. The SHA-256 of each committed blob equals the file SHA-256 in this table (the unsealing commit had stored them with LF). The list hashes below pass on the committed blobs.
- **Hash comparison** (recomputed 2026-10-21, before the commit; only hashes and yes/no were printed):

  | object | recomputed | recorded | where recorded | equal |
  |---|---|---|---|---|
  | original kappa list (nonce + sorted ids) | `d2b11a63...` | `d2b11a63...` | `wave2_preregistration.json` | yes |
  | final kappa list after the replacement (original nonce + sorted K2-map documents) | `f93e211d...` | `f93e211d...` | `wave2_kappa.RECORDED`, step 4; `final_sha256` of the replacement record | yes |
  | K2 map (file) | `d8f75f7b...` | `d8f75f7b...` | `wave2_kappa.K2_MAP_SHA256`, step 4 | yes |
  | drift list (nonce + lines) | `c89b3f2f...` | `c89b3f2f...` | `wave2_preregistration.json` | yes |
  | W2 -> v5 map (file) | `43f5a453...` | none | - | see below |

- **Why the kappa list was replaced on 2026-10-18** («Step 4. Unsuitable content in the kappa sample»): one document of the 2026-10-17 list was unsuitable content. By the approved replacement rule (2026-10-16) it was replaced once, before the package was sent.
  - Both versions are committed: the original list (`d2b11a63...`, as pre-registered) and the replacement record. Applying its one pair to the original list gives exactly the K2 map's documents, whose commitment is `f93e211d...`.
- **The W2 -> v5 map had no pre-registered hash.** It was checked against git instead:
  - the wave-2 items in position order equal the 1,482 documents of `wave2_sample.parquet` in its committed labelling order;
  - its 20 drift items (position, gold document) equal the sealed drift list (`c89b3f2f...`).
  - This commit is its first record in git (`43f5a453...`, table above). The training-label manifest (open task 3) records the same hash.
- **Earlier partial disclosure.** `data/annotation/wave2/recheck/wave2_v1.3_recheck_queue.csv` (committed in `ea807e1`, 2026-10-19 19:19 +05) tags 31 of its rows «[каппа: …]»: exactly the 31 kappa documents in that queue. So kappa membership of 31 of the 100 documents was in git before this commit, after both labellings had ended.
- **On 2026-10-21, before this commit,** the 100 kappa document ids were printed once to the terminal output while the file structure was inspected. Nothing was written to files; labelling had ended.
- **Consequences:**
  - From now on the lists are in git. A later blind recheck of wave 2 is blind only procedurally, as it already was («Limitation: blindness is procedural»).
  - No planned step relies on the lists staying sealed (2026-10-21):
    - the next agreement sample uses new documents and needs the old kappa list only to exclude it;
    - drift is final, computed on the frozen snapshot.

## Model selection with three evaluation frames (2026-10-21, before any run on the new labels)

**The frames.** The training labels (open task 3) come from three probability samples:

| frame | file | documents (on-topic) | weight | population |
|---|---|---|---|---|
| G | gold | 500 (247) | 1/π, exact from the sampler code | eligible v1 documents, the 2026 gold draw |
| R | rejection sample | 120 (20) | N_h/n_h; equal probability within a stratum is an assumption | keyword-rejected documents, 10-280 words |
| W | wave 2 | 1,482 (455) | 1/π of the wave-2 design | the v5 frame, 282,414 documents (Σw = 282,406); Kish n_eff 741, on-topic 267 |

W is the only probability sample of v5, the corpus the classifier scores.

**1. Relevance: a clarification of rule item 9 of the checkpoint-2 review** (`scripts/relevance_select.py`), written before any run:
- «All labelled documents» in item 9 meant G+R: the 620 documents that existed when the rule was written.
- This is consistent with the recorded note that annotation wave 2 is the independent check («The independent check is annotation wave 2»). So:
  - the winner, the indistinguishability test and the cheapest choice use the out-of-fold predictions on G+R only;
  - W is in training and in the threshold selection (unweighted on-topic recall >= 0.90 inside each outer training fold), but not in the selection;
  - W metrics are computed only after the choice is recorded.
- The guards k/K and the Frame R false-positive share are unchanged (flags only).
- The frames are not combined into one estimate.

**2. The W check of the chosen configuration** (it never changes the choice):
- Design-weighted precision, recall and calibration, overall and by layer.
  - Calibration is CITL as in `relevance_diagnostics`: the mean Platt-calibrated p minus the observed on-topic share, with design weights.
  - Every CI is a 95 % percentile bootstrap (`rcv.ci`) of near-duplicate groups resampled within the source (`rcv.bootstrap_stats`), as for the existing frame metrics.
- **Two flags**, thresholds taken from the existing rules:
  - (i) on-topic recall: the upper bound of the 95 % CI is below 0.90 (the recall target of the threshold rule);
  - (ii) calibration: the CITL 95 % CI excludes 0 in any layer of W. This is the existing layer flag, applied to the three layers of W. It was quoted before this record and matches the author's description, so it is not adapted. From the `relevance_diagnostics` header:
    > «Существенно» — CI CITL не содержит 0.
    > «слой: CITL выбранной конфигурации существенно ≠ 0 хотя бы в одном слое Frame G — флаг. Слои Frame R флаг не поднимают.»
- **Open, to be decided and recorded before any W metric is computed:** what a raised flag triggers. Either a recorded limitation, or recalibration with design weights and cross-fitting on W.

**3. Sentiment: unchanged** as recorded on 2026-10-11 (`scripts/sentiment_select.py`, `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`):
- the main criterion is the out-of-fold MSE(S), unweighted, on all labelled on-topic documents: now 722 (247 + 20 + 455);
- guard G2 is CITL per frame x layer with design weights in the frames gold and wave2;
- G0, G1 and the fallback are as recorded.
- **Limitation (the asymmetry).** For sentiment, W is part of the selection (the MSE and guard G2). So there is no independent check, and the W-based sentiment metrics of the chosen configuration are optimistic, unlike relevance.

## Training loader step 5: callers switched; the long run (2026-10-21)

- **Switched to the training labels** (`rcv.training_units()` / `build_training_units()`: the manifest, folds and near-duplicate groups across the three files):
  - `relevance_cv`, `relevance_select`, `relevance_bilstm`, `relevance_encoders`, `relevance_diagnostics`, `relevance_score`, and `sentiment_finetune` (timing texts);
  - the old path (`rv.load_labels`, `labelled_units`, `build_units`) is unchanged: the pinned tests, the Monte Carlo grids and the reproduction of the wave-2 frame use it.
- **The rule of the record above, in code:** every metric of a CV summary and of the selection (winner, indistinguishable, cheapest, guards, lists, low-score analysis, the long-text rule of M3) uses only `SELECTION_SOURCES` = gold, recall. W is in training and in the threshold.
- **Outputs** go to `logs/relevance_v1/`, `models/relevance_v1/` (model and embedding cache) and `data/filtered/all_documents_v5_scored_v1.parquet`. Nothing of v0 is overwritten.
- **Final threshold key.** v1 summaries write `final_threshold_all_labelled` with `final_threshold_units` (the units it was chosen on) next to it. `final_threshold_all_620` is read only from v0 artifacts (the v0 report).
- **The fixed v5 sample now excludes all 2,102 labelled documents.** It is drawn by the same rule and seed, but v0 excluded the 620. So it differs from the v0 sample, and the v0 and v1 sample shares are not comparable document by document.
- **At the scoring stage** `relevance_score.METADATA_KEY` must become `relevance_v1` (it is still `relevance_v0`), together with the calibration flag and the usage note. Not changed now.
- **Dry run** (`logs/relevance_v1/dry_run.json`, counters only): 2,102 documents / 2,160 units, 98 documents in the subset. The out-of-fold prediction exists for every unit; the selection view keeps the G+R units and drops 71 W units.
- **The long run** (PowerShell, from the project root, on a clean committed tree; every step records the commit and checks it):

  ```
  venv\Scripts\python scripts\relevance_encoders.py encode --encoder labse; if ($?) { venv\Scripts\python scripts\relevance_encoders.py encode --encoder e5-base }; if ($?) { venv\Scripts\python scripts\relevance_encoders.py encode --encoder e5-small }; if ($?) { venv\Scripts\python scripts\relevance_cv.py cv --model m1 }; if ($?) { venv\Scripts\python scripts\relevance_cv.py cv --model m3 --encoder labse }; if ($?) { venv\Scripts\python scripts\relevance_cv.py cv --model m3 --encoder e5-base }; if ($?) { venv\Scripts\python scripts\relevance_cv.py cv --model m3 --encoder e5-small }; if ($?) { venv\Scripts\python scripts\relevance_bilstm.py cv }
  ```

  - Then, separately: `venv\Scripts\python scripts\relevance_select.py`, which writes `logs/relevance_v1/selection.json`.
  - None of these commands computes a W metric.
  - Rough upper bound: up to about 5-6 h (the v0 durations x 2,160 / 645 units).
- **While the run is active**, the main working tree is not touched and nothing is committed to it. Work goes to a separate git worktree and is merged after the run and the full test suite.

## Decisions before the W check and the Mac benchmark (2026-10-21)

Recorded before any W metric and before any Mac result exists.

1. **Analysis window.** It stays 2025-12-01 ... 2026-08-31 (T = 274 days). Extension is future work. The framing «not detected at this power» is planned in advance.
2. **The consequence of a raised W flag** (record «Model selection with three evaluation frames», item 2):
   - **(i) Calibration flag** (the CITL CI excludes 0 in any layer): recalibrate p for **all** layers, not only the flagged one.
     - Method: a design-weighted, intercept-only recalibration per layer (calibration in the large, slope fixed at 1), fitted on W.
     - Why intercept-only: the flag tests the mean bias, and the per-layer on-topic effective sizes in W are small.
     - The map applied to the corpus is fitted on all of W. The W evaluation of the recalibrated model uses cross-fitted maps.
     - The original and the recalibrated model are reported side by side; the series use the recalibrated p.
     - The per-layer calibration slope with its CI is reported as a diagnostic only. It is not used for the correction.
   - **(ii) Recall flag:** recorded as a limitation only. The model is not retrained after seeing W, so W stays an independent check.
3. **One machine per model.** Each model's pipeline runs end to end on one machine.
   - Relevance (CV, selection, final training, scoring of v5) stays on Windows. Its CV and selection at `488a7ce` are the official ones.
   - The sentiment pipeline (all candidates, selection, final training, scoring) runs entirely on the machine the benchmark favours. That choice is recorded before the first sentiment run.
   - Each output records the machine, the device, the library versions and the commit.

## Byte-exact storage of three more recorded files (2026-10-21)

- Like the unsealed lists, these files are marked `-text` in `.gitattributes` and re-added. Git now stores the CRLF bytes whose SHA-256 is recorded. The SHA-256 of each committed blob equals the recorded one:
  - `data/annotation/recheck/gold_v1.3_recheck_queue.official.json`: `06817f04...` (record «Gold v1.3 recheck queue closed»);
  - `data/annotation/wave2/recheck/wave2_official_queue.official.json`: `ec15f9ab...` (record «Wave-2 official-evaluation queue closed»);
  - `data/annotation/wave2/coder2_calibration_draw.json`: `036ee2aa...` (`coder2_calibration_manifest.json`).
- Before this, git stored them with LF, so a macOS checkout would not have matched these hashes.

## Final relevance model v1 and the scoring of v5: prepared (2026-10-22)

- **Configuration:** `m2|kw=self+parent|par=ru`, from the official selection at `488a7ce`. It runs on Windows (record «Decisions before the W check», item 3).
- **Final M2 = one CV fold whose training fold is all labelled units.** This repeats what each CV fold did:
  - the validation split `relevance_bilstm.validation_split` (1 of 7 group-aware splits, stratified by label, seed 42) sets early stopping, the threshold (recall >= 0.90) and the Platt map;
  - the other 6/7 of the units get the gradient updates;
  - at most 30 epochs, patience 4;
  - `in_training` marks every document of both parts.
- **Checks in `train`:**
  - one epoch of CV fold 0 gives the validation loss stored in the CV part (|Δ| <= 1e-4), so the training path has not changed since `488a7ce`;
  - the network reloaded from `state.npz` (no pickle) gives the same scores as the trained one.
- **Input provenance.** Three tracked files of `scripts/` changed after `488a7ce`, none on the relevance path: `relevance_encoders.py` (memory functions outside Windows), `sentiment_finetune.py` (device) and `sentiment_series.py` (reads the key `relevance_v1`). Each is pinned by its git blob in `relevance_diagnostics.REVIEWED_CHANGES`; any other version counts as a change again.
- **Scored file:**
  - metadata key `relevance_v1`, `stage` final, calibration flag `v1_single_map_platt`;
  - usage: weights of the daily series per layer;
  - `sentiment_series` accepts the key.
- **verify** runs with `--no-share-check`. v1 has no reference fixed before the run, because the diagnostics step is v0 and needs a `kw=none` configuration that M2 does not have. The retention tables stay descriptive.
- **Status:** prepared. The run starts after the author's go.

## Decisions of 2026-10-22: relevance share check, sensitivity, article notes, sentiment design additions, e5 store, agreement check

Recorded before the runs they concern.

**B. Final relevance run.**
- Decisions 1 (final M2 = one CV fold on all units) and 2 (`REVIEWED_CHANGES` pinned by blob) of the record «Final relevance model v1 and the scoring of v5: prepared» are accepted.
- `verify --no-share-check` runs right after `finalize`, for the structural checks only.
- **Share check, reference fixed now from W labels only** (no model output). It is the design-weighted on-topic share per layer with a 95 % CI:
  - method: the W-check bootstrap (`rcv.bootstrap_stats`, near-duplicate groups within the source, percentile), B = 1000, seed 42;
  - code `scripts/relevance_share_check.py` (`449968c`); file `logs/relevance_v1/share_reference.json`, SHA-256 `7eb50df371b7ffac43a6c48397770030d8c72fb18a3b0f5bc174f71ab082088a`. The points equal `observed` in `w_check.json`.

  | layer | W documents (on-topic) | Σw | reference share [95 % CI] | frame documents |
  |---|---:|---:|---|---:|
  | government | 302 (102) | 26,850.0 | 0.2696 [0.2188, 0.3279] | 26,850 |
  | blogger | 347 (117) | 44,164.0 | 0.3514 [0.2891, 0.4128] | 44,164 |
  | mass | 833 (236) | 211,391.6 | 0.1869 [0.1592, 0.2182] | 211,400 |
  | all (description) | 1,482 (455) | 282,405.6 | 0.2205 [0.1956, 0.2449] | 282,414 |

- **The frame** is W's sampling frame (`build_wave2_sample.build_design`):
  - the v5 documents (the v5 window: 274 local days, 2025-12-01 ... 2026-08-31);
  - minus the 620 v0 training documents (gold and the rejection sample: `in_training` of the v0 scored file, SHA-256 `dc44eb06...`);
  - minus the 59 near-copies of them listed in `logs/wave2/design.json` (SHA-256 `0f26b6b8...`);
  - 282,414 documents; SHA-256 of the sorted doc_id list `2e16062c...`.
- **Units.** One document = one unit. A parallel post is one document; its p is the document score from the ru half (variant `par=ru`), and its W label is the document's label.
- **The check** computes the plain mean of `p_on_topic` v1 over the frame documents of each layer, every frame document once, including the W documents.
- **Pass criterion:** in each of the three layers the mean p lies inside the reference 95 % CI, bounds included. The total is reported, not judged.
- **Consequence of a failure:** stop and report. No series is built until the author decides.
- The check runs after this record is committed and after `finalize`: `venv\Scripts\python scripts\relevance_share_check.py check`.

**D. Sensitivity of rule (e)** (accepted design):
- `tfidf_lr` trained on option-(a) labels and on rule-(e) labels in the government layer (official ±1 replaces the raw label; 0 or «нет» keeps it);
- compared on the S_gov, S_blog and S_mass daily series (correlation, mean and max |Δ|) and on the chain test (iii) (statistic, p-value, decision at the registered level);
- it runs on the sentiment machine, after the main sentiment selection, and needs relevance v1;
- **it is a sensitivity report and does not change option (a).**

**E. Article notes on the W check** (`logs/relevance_v1/w_check.json`, `72be40f`):
- Overall recall 0.862 [0.818, 0.901] is below the 0.90 target. Flag (i) is not raised only because the CI upper bound (0.9014) is not below 0.90; it is not reported as «target met».
- **Mass-layer recall 0.805 [0.738, 0.869] is below the 0.90 target.** This is a description, not a flag.
  - Recall refers to the thresholded decision, which matters for the hard-threshold robustness variant.
  - The main series uses p. In the mass layer its calibration is CITL -0.006 [-0.028, 0.015].
- B = 1000 and seed 42 were defaults in the code committed at `a23c536`, before the run. The method was recorded before any run on the new labels.
- The per-layer effective sizes (Kish, design weights only) were computed after the run:
  - government 183 (on-topic 85);
  - blogger 229 (83);
  - mass 469 (142);
  - all 741 (267), as recorded before.
- **Calibration slope, a post-hoc description computed after the run** (no decision depends on it):
  - definition: b in logit P(on-topic) = a + b*logit(p) on the same out-of-fold W predictions, design-weighted logistic regression;
  - same bootstrap, B = 1000, seed 42;
  - code `b30d1e0`; file `logs/relevance_v1/w_check_slope.json`, SHA-256 `e3d31036...`.

  | | slope [95 % CI] |
  |---|---|
  | all | 1.069 [0.957, 1.197] |
  | government | 1.093 [0.847, 1.578] |
  | blogger | 1.042 [0.874, 1.266] |
  | mass | 1.124 [0.967, 1.320] |

**F. Sentiment runner: design additions** (`docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md` §2-§4), recorded before any sentiment run:
1. The class weights (n / (k * n_c)) are counted on the units of the fitting part (the training fold minus the validation split; a parallel post counts twice). The same weights undo the weighting (§4, step 1).
2. Both transformers train on the fitting part only (~ 6/7 of the training fold), so the temperature is fitted on documents the model has not seen.
3. **(Changed by the author.)** The validation split is stratified by the label and grouped exactly like the outer folds: whole near-duplicate groups, and both halves of a parallel post in one group (the split is made on documents). No group is in both the fitting part and the validation part. It reuses the relevance function `relevance_bilstm.validation_split` (the first of 7 `StratifiedGroupKFold` splits, seed 42). Code `19f4133`; test C10 of `tests/test_sentiment_cv.py` with the mutant «группа разрезана».
4. The validation loss for early stopping is the same class-weighted cross-entropy.
5. Data order: fine-tuning epoch e shuffles with seed 42 + e; the BiLSTM uses one generator seeded 42 across its epochs.
6. Warm-up steps: floor(0.1 x total optimizer steps).
7. BiLSTM input length: 256 tokens, as relevance M2.
8. The temperature is fitted on documents (the ru half of a parallel post), T ∈ [0.05, 20].
- **Relevance M2 as run** (read-only, for the article): its inner validation split was grouped. `relevance_bilstm.validation_split` at `488a7ce` uses `StratifiedGroupKFold` with the `group` column (near-duplicate groups across the three files; both halves of a parallel post share the document's group). Test B5 of `tests/test_relevance_bilstm.py` (present since `942a741`) checks this, with the negative control «сплит без групп ловится». Relevance is not changed: its procedure as run was checked on W.

**G. The e5 store for the sentiment pipeline.** It is built on the sentiment machine, with the machine recorded.
- If that machine is Windows: option (b), a provenance record of the existing store (`d04af737...`, built at `04a2e0c` on Windows) plus a small store of the 43 kz halves of the labelled parallel posts.
- If it is the Mac: option (a), the full store rebuilt on the Mac, including the 43 kz halves.
- Decided together with the machine choice, after the Mac benchmark.

**H. New agreement check under v1.3.**
- The design is approved with p from relevance v1: fresh v5 documents, layer x p-band strata 70 / 20 / 5 / 5 %, weights 1/π; the coder-2 package from codebook v1.3 with a v1.3 calibration PDF; the export carries the page-file SHA-256.
- The size (300 or 200) waits for the second annotator's availability. **Nothing is sealed until the author confirms the size.**
- Labels from this check are used only for agreement statistics, never for training or model selection.

**I.** The sentiment dry run runs after the relevance run ends.


## Agreement check under v1.3: pre-registration (2026-10-23)

Recorded before the draw. It completes record H of «Decisions of 2026-10-22»: the author confirmed the size. Code: `scripts/agreement_v13.py`; page `scripts/agreement_tool.html`; import `scripts/coder2_import.py` (kind agreement); the author's form in `scripts/annotation_ui.py` (reduced form). Tests: `tests/test_agreement_v13.py`, `tests/test_annotation_ui_reduced.py`.

**1. Size and order**.
- n = 300, fixed now. No documents are added after any kappa is computed.
- The package order is one random permutation, seed **20261024** (`ORDER_SEED`). Ids `AG-001` ... `AG-300` follow it. Both annotators get the same order.
- **Deadline and fallback.** If not all 300 are labelled by both annotators by 2026-10-28 23:59 (Astana time), kappa is computed on the longest common prefix of that order, provided it has at least 200 documents.
  - Operational rule (proposed in this record; the author confirms before the draw): an item counts for an annotator if it is saved and its **last** save is before 2026-10-29 00:00 +05:00. A re-save after the deadline removes the item from that annotator's labelled set.
  - The times are the save events of the author's UI log (Unix seconds) and the save times in the second annotator's export (ISO with UTC offset, his browser's clock).
  - Fewer than 200 in the common prefix: no kappa is computed under this pre-registration; any later computation is a recorded deviation.

**2. The sample** (design of record H, p from relevance v1).
- Frame: v5 with the relevance v1 scores (`data/filtered/all_documents_v5_scored_v1.parquet`, key `relevance_v1`, stage final). Excluded, in this order:
  - documents without text;
  - labelled documents: `in_training` of v1 and every `doc_id_v3` of `training_labels` (gold, rejection sample, wave 2 with all positions);
  - the 10 calibration documents (point 5);
  - near-duplicates of both, by the wave-2 rule: character 5-grams of the normalised text, Jaccard >= 4/5, exact search (`build_wave2_sample.near_duplicate_pairs`);
  - documents of the calibration stories: fixed text stems per calibration document (`CALIB_STORY_STEMS`, Python `re`, case-insensitive; a group matches when all its stems are found). This keeps the answer of a calibration example away from a sample document of the same story, as `CALIB_OVERLAP` did in wave 2.
- Strata: layer x p band of relevance v1. Bands (proposed in this record; the author confirms before the draw): P0 < 0.05 <= P1 < t <= P2 < 0.5 <= P3, where t is `threshold_p_on_topic` of the scored file, compared in float32. Record H used the v0 bands 0.05 / 0.24 / 0.5; 0.24 was the v0 threshold. A threshold outside (0.05, 0.5) stops the draw.
- Allocation per layer: P3 70, P2 20, P1 5, P0 5 (100 per layer, 300 in total).
- Simple random sampling without replacement within each stratum: stream `stratum_rng(20261023, stratum)`, documents sorted by `doc_id`. π = n_h / N_h, weight 1/π.
- A stratum with N_h < n_h stops the draw (a design error).

**3. Sealing** (as in the wave-2 pre-registration).
- `agreement_v13.py draw` runs only on committed code and only once.
- `sealed/` (git-ignored) holds the full key, the nonce and the draw report: item, document, order, stratum, band, p, N_h, n_h, π.
- `data/annotation/agreement_v13/` (in git) holds:
  - `agreement_v13_doc_ids.txt`, the sorted doc_ids without order or stratum;
  - `agreement_v13_preregistration.json`: the rules (this record), the commitment SHA-256 of the key with its nonce (lines `<item>\t<doc_id>` in order), the SHA-256 of the doc_id list and the stratum table (N_h, n_h, π). It holds nothing per document.
- The sample is sealed by the commit that adds these two files, before any labelling.
- **Use restriction.** These labels are used only for agreement statistics, never for training or model selection.
  - `training_labels.load_manifest` refuses any label file under `data/annotation/agreement_v13/`.
  - `training_labels.load_training_labels` refuses any row whose document is in the doc_id list.
  - A list that is missing or differs from its recorded SHA-256 is refused too.

**4. Rules for both annotators.**
- Codebook v1.3 (`50e9b59`, read from git) and the clarification sheet `docs/AGREEMENT_V13_CLARIFICATIONS.md`.
- The sheet lists every clarification recorded since `50e9b59` that affects relevance or sentiment, each with its commit:
  - #18 Kazakh «жұмыспен қамту», `095f00b`;
  - §3.6 named benefit for a stated group, including social and charity projects, `344baa7`;
  - §3.8 foreign cues, `d15f146`;
  - history and biography in tree step 3, `fcb0af2`.
- The sheet is shown to the author before sealing; the author compares it with the summary given to the second annotator.
- The new page has no in-tool codebook summary, unlike the K2 page (it summarised v1.2.3). Otherwise the second annotator would have a rule source the author does not have.

**5. Calibration.**
- 10 documents outside the sample and outside every labelled set, one per case of the author's list:

  | case | document | language |
  |---|---|---|
  | 1 | `tgpost_@KZgovernment:24734` | kz |
  | 2 | `tgpost_@qazaqstantv:55329` | kz |
  | 3 | `tgpost_@qazaqstantv:56136` | kz |
  | 4 | `tgpost_@samrukkazynaofficial:9050` | kz |
  | 5 | `tgcomment_@atamekenbusiness:573837` | ru |
  | 6 | `tgpost_@tv24kz_kaz:52959` | kz |
  | 7 | `tgpost_@bessimptomno:33627` | ru |
  | 8 | `tgpost_@ulysmedia:24042` | kz |
  | 9 | `tgpost_@kapitalkz:14812` | ru |
  | 10 | `tgpost_@baidildinovoil:2668` | ru |

- Checked on 2026-10-23: none of them is labelled and none is a near-duplicate of a labelled document; 6 are Kazakh.
- The primary annotator labels them first, in the reduced form (`agreement_v13.py calibration-labelling`; positions C-01 ... C-10 shuffled with seed 20261026).
- They go into the v1.3 calibration PDF for both annotators: the primary annotator's label and a one-line reason each.

**6. Reduced form for both annotators.**
- Fields: relevance (economic / `off_topic`) and sentiment (+1 / 0 / -1; `off_topic` sets 0 and requires 0); notes optional. No topics, confidence or code-switching.
- **The author:** a blind file in the annotation UI, the same 300 documents in the same order, with the same text and date (Astana day) as the page.
  - Before the second annotator's export is imported, the primary annotator's labels are frozen: `agreement_v13.py freeze` copies the file and its event log and records their SHA-256 in `agreement_v13_frozen_labels.json`.
  - The import refuses without a valid freeze.
- **The second annotator:** the offline page `AG_labelling_tool.html`. It keeps progress over several sessions: browser storage plus «Сохранить прогресс в файл» / «Восстановить из файла».
- **The page-file hash (open task 4).**
  - The page carries `page_sha256` = SHA-256 of the page file with this 64-character field set to zeros (`coder2_package.page_self_sha256`). A file cannot contain its own plain SHA-256; this is the standard way round it.
  - Any changed byte outside the field breaks it, and the field must hold exactly that value. The plain file SHA-256 is recorded too.
  - Every export carries `page_sha256`. `coder2_import.run_import_agreement` checks it against the page and against the value recorded at the package build, and refuses on any mismatch. It also refuses a different items block, labels outside the form, and an export made without the author's freeze.
  - Incomplete exports are accepted: the deadline rule selects the population.

**7. Statistics** (as the wave-2 kappa answers of 2026-10-19).
- Relevance κ and Gwet AC1 on all documents of the population; sentiment κ and linear-weighted κ on documents both annotators labelled economic; four-class κ {-1, 0, +1, `off_topic`}; percent agreement; prevalence per annotator.
- Unweighted on the sample, with the layer mix reported.
- 95 % percentile bootstrap: documents resampled, subsets recomputed, undefined resamples counted and excluded; B = 2000, seed **20261025**.
- Decision on point estimates: κ >= 0.6 accepted; < 0.6: review the disagreements and revise the codebook as a new recorded version.
- The design-weighted (1/π) estimate: see «The answers before sealing», point 4.

**Status (2026-10-23).**
- The relevance v1 scoring of v5 has not run yet (no `all_documents_v5_scored_v1.parquet`), so the draw waits for it.
- The code and tests are in branch `wt/agreement-2026-10-23` (worktree), merged after the relevance run.
- Order of the remaining steps:
  1. relevance v1 scoring;
  2. merge;
  3. the author confirms the sheet and labels the calibration;
  4. `draw` and sealing commit;
  5. `labelling` and the calibration PDF;
  6. `package`;
  7. labelling until 2026-10-28 23:59;
  8. `freeze`, `import`, `compute`.

### The answers before sealing (2026-10-23, evening)

Recorded before the draw. They replace the «proposed» and «open» items above.

**1. Bands - confirmed.**
- Edges: 0.05 | `threshold_p_on_topic` of v1 | 0.5, compared in float32, intervals [a, b).
- `agreement_v13.py bands` writes the exact float32 edges and the allocation per band into `agreement_v13_bands.json`, with the SHA-256 of the scored file. It runs after `finalize`, and the file is committed before the draw.
- `draw` refuses unless the scored file, its threshold, the edges and the allocation equal that record.
- If the v1 threshold is not strictly between 0.05 and 0.5, `bands` stops before the draw and the author decides. No edges are improvised.

**2. Deadline rule - confirmed** as stated in point 1 above: last save before 2026-10-29 00:00 +05:00; a re-save after the deadline excludes the item.

**3. Fewer than 200 in the common prefix - confirmed.** No kappa is computed under this pre-registration. `compute` writes status `failed_check`, and the result is reported as a failed check.

**4. Statistics.**
- **Primary:** the unweighted Cohen's kappas on the labelled documents of the population, as in the 2026-10-19 plan:
  - relevance on all documents;
  - sentiment on the documents both annotators called economic.
- **Secondary description:** design-weighted (1/π) kappa for relevance, sentiment (both economic) and four classes. The CI is a 95 % percentile bootstrap within strata (layer x band), B = 2000, seed **20261027**.
- **Comparison with wave 2 (κ under v1.2.3) - descriptive only.**
  - The samples differ in on-topic share, and v1.3 was written after reviewing the disagreements with this same second annotator.
  - Reported alongside kappa: the on-topic share of both samples (each annotator) and Gwet's AC1.
  - The wave-2 values are read from `data/annotation/wave2/kappa_drift_totals.json` (primary population, n = 100).

**5. Calibration set approved. The clarification sheet: two candidate rules.**
- **(a) A digest with one economic item in one line -> `off_topic`.** It is already in the v1.3 text (`50e9b59`):
  - §0, tree step 3, last bullet: «Дайджест и календарь событий: один экономический пункт в одну строку -> `off_topic`…»;
  - §3.10, table row «Дайджест (подборка новостей), календарь событий (v1.3)», with the constructed example.
  - Not added to the sheet: the sheet lists only clarifications recorded after `50e9b59`.
- **(b) Charity or cultural projects without a sum -> `off_topic`: not recorded. The author decides the wording, for the agreement check only.**
  - **The v1.3 text contradicts it.** §0, tree step 1, lists «социальные проекты национальных компаний -> `other`» among economic objects, with no condition on a sum.
  - **`344baa7`** says «the topic is `other` when a sum is named» and is silent on the case without a sum. It also says «there is no exception for charity, so that no new boundary between «social» and «economic» projects is drawn».
  - **Counts (read-only).**
    - Source: the training labels of the manifest (gold 500, rejection sample 120, wave 2 1,482), text = text_v5; economic = any topic other than `off_topic`.
    - Markers (Python `re`, case-insensitive):
      - charity: `\bблаготвор`, `\bмеценат`, `\bспонсор`, `\bдемеуші`, `\bқайырымдылық`, `\bcharity\b`, `\bsamruk-kazyna trust\b`, `\bинклюзи`, `\bсоциальн\w* проект`, `\bәлеуметтік жоба`, `\bпожертвов`, `\bмарафон`;
      - culture: `\bкультурн\w* (проект|наслед|мероприят|программ|центр)`, `\bмәдени`, `\bтеатр`, `\bмузе[йяю]`, `\bконцерт`, `\bфестивал`, `\bвыставк`, `\bкөрме`, `\bбиблиотек`, `\bкітапхана`, `\bмұражай`.
    - Groups:
      - **a sum named:** a number followed by млн, млрд, трлн, тыс, мың, миллион, миллиард, триллион, тенге, теңге, тг, ₸, доллар, $, евро, € or рубл, or a currency sign before a number;
      - **money named without a sum:** otherwise one of `\bденьг`, `\bденежн`, `\bсредств`, `\bфинансир`, `\bбюджет`, `\bгрант`, `\bинвестиц`, `\bпожертв`, `\bвыдел(ил|ен|ят)`, `\bпрофинансир`, `\bоплат`, `\bақша`, `\bқаражат`, `\bқаржы`, `\bинвестиция`, `\bсомасы`;
      - **no money named:** neither.

    | markers | group | economic | off_topic |
    |---|---|---:|---:|
    | charity | a sum named | 7 (gold 6, wave 2 1) | 0 |
    | charity | money without a sum | 2 (wave 2 2) | 0 |
    | charity | no money | 0 | 8 (gold 1, rejection 2, wave 2 5) |
    | culture | a sum named | 12 | 5 |
    | culture | money without a sum | 5 | 1 |
    | culture | no money | 7 | 28 |
    | either | a sum named | 19 | 5 |
    | either | money without a sum | 7 | 1 |
    | either | no money | 7 | 34 |

  - **The pattern is not the one required.**
    - Charity splits at «money named vs not»: money without a sum is economic (2 of 2).
    - Culture is mixed in every group.
    - So the rule is not recorded and not added to the sheet. Existing labels are not changed: they were used for model selection (`488a7ce`), the W check and the relevance v1 training.
  - **Limitation:** labels of charity and cultural projects in the training labels are mixed (table above).

**6. One instruction page for both annotators:** `docs/AGREEMENT_V13_INSTRUCTIONS.md`.
- The second annotator receives only the package files: the codebook PDF, the sheet PDF, the calibration PDF, the instruction PDF and the tool. No other summary of the rules, so the sheet must be complete together with the codebook.
- The tool's intro list points to the instruction and does not repeat or change it.

**7. Rule PDFs before the draw.**
- After the author approves the final sheet, the codebook v1.3 PDF (from `50e9b59`) and the sheet PDF are rendered and sent to the second annotator.
- `agreement_v13.py record-pdfs` copies them into `data/annotation/agreement_v13/pdf/` (in git) and records their SHA-256 in `agreement_v13_rules_pdfs.json`.
- `package` refuses PDFs whose SHA-256 differs.
- If the sheet has to change after it is sent: stop and tell the author.

**8. Fields per document, the same for both annotators:**
- shown: the position id (AG-NNN), the date (Astana day), the length in words and the text;
- not shown: channel, author, layer, parent post of a comment, p, band, stratum, weight or any model output. The author's file has no such columns.

**9. Order after the relevance v1 run** (train, score, finalize, verify `--no-share-check`):
1. merge both branches into master;
2. tests of the merged and dependent modules;
3. `bands` and its commit, then `draw` and the sealing commit;
4. `labelling`;
5. the calibration PDF after the primary annotator labels the 10 documents;
6. `package`;
7. the full suite, before the primary annotator starts labelling.
- The share check (`relevance_share_check.py check`, from master after the merge) is read-only and does not block the draw: p is used only for the strata, and 1/π weights are valid for any p. A failed share check blocks only the series.
- **Test fix:** `tests/test_relevance_training_switch.py`, the mutant «dry run пишет метрику», reads data not in git. Without the data it is now `[NOT RUN]` (clean clone) or FAIL (full run), like its scenario S6.

### Rule PDFs rendered, the 5b decision, calibration labels (2026-10-23, night)

**The sheet and the instruction are approved as shown** (`docs/AGREEMENT_V13_CLARIFICATIONS.md`, SHA-256 `46e96d2e...`; `docs/AGREEMENT_V13_INSTRUCTIONS.md`, `bba77979...`).

**5b - the decision: no new clarification.**
- Charity labels follow tree step 1 as written:
  - money named, with or without a sum -> an economic object;
  - no money named -> no economic object.
- National-company social projects stay as in v1.3 §0.
- Culture labels are mixed. **Limitation:** the counts of «The answers before sealing», point 5b. Existing labels are unchanged.

**Rule PDFs, rendered 2026-10-23 before the draw. The author sends them to the second annotator (correction, 2026-10-23: not sent at the time of the draw).**
- Sources:
  - the codebook v1.3 from `50e9b59` (`agreement_v13.py html --what codebook`, HTML SHA-256 `15d53508...`);
  - the sheet (`--what sheet`, `4d2d4613...`);
  - the instruction (`--what instructions`, `22b5fecb...`).
- Printed with headless Chrome 154.0.8037.92: `chrome --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf=<pdf> file:///<html>`.
- `agreement_v13.py record-pdfs` copied them into `data/annotation/agreement_v13/pdf/` (binary in `.gitattributes`) and wrote `agreement_v13_rules_pdfs.json`. `package` accepts only these bytes.

  | file | pages | SHA-256 |
  |---|---:|---|
  | `annotation_guidelines_v1.3.pdf` | 17 | `bf1387684c10183701954fe3ad523099bd38ba193a25d6cc7641cf06fa88b6c9` |
  | `clarifications_v1.3.pdf` | 2 | `acd6a270c49b31d1a3d5c301daa7ba5e6eb3b16dfc0c6228e887b59358ac5990` |
  | `instructions_v1.3.pdf` | 1 | `3724053199923c4c3758a678a76d32e61c83fbed96862925f5085000b9bb75ad` |

- If the sheet or the instruction has to change after this: stop and tell the author.

**Calibration labels** (the author, 2026-10-23, 20:03-20:11, reduced form, positions C-01 ... C-10):
- all 10 are saved, and each equals the answer of its case (`calibration_mismatches` = none);
- C-10 was saved twice, 3 s apart, with the same value;
- notes are empty except case 2, where the author wrote the reason;
- the one-line reasons for the calibration PDF are drafted and shown to the author before the PDF is built.

**The accidental UI start** on `data/annotation/agreement_v13/labelling/agreement_v13_for_labeling.parquet` in the main tree, before any draw, created no file.
- That file did not exist, and the UI stops at «Файл для разметки не найден… Ничего не создано» before any write.
- Checked read-only: there is no `data/annotation/agreement_v13/` and no 2026-10-23 session log in the main tree; `git status` shows no new file from the UI.
- Nothing to remove.

### Band edges and allocation, recorded before the draw (2026-10-23)

- The relevance v1 run ended: train, score, finalize and `verify --no-share-check` at `fd191b9`, clean code; verify `all_ok` true, 283,093 rows.
- `threshold_p_on_topic` of v1 = 0.1861023650264916, strictly between 0.05 and 0.5.
- Edges (float32, intervals [a, b)):

  | band | interval | per layer |
  |---|---|---:|
  | P3 | p >= 0.5 | 70 |
  | P2 | 0.18610236048698425 <= p < 0.5 | 20 |
  | P1 | 0.05000000074505806 <= p < 0.18610236048698425 | 5 |
  | P0 | p < 0.05000000074505806 | 5 |

- Three layers, 300 in total.
- Scored file `data/filtered/all_documents_v5_scored_v1.parquet`: SHA-256 `447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb`; model `2415477b...`.
- The record file is `agreement_v13_bands.json`. `draw` refuses if the scored file or its threshold differs.

### The draw and its seal (2026-10-23)

- **Merge.** Both branches were merged into master by fast-forward to `2213e19`: `wt/sentiment-2026-10-22` and `wt/agreement-2026-10-23`.
- **Tests before the draw:** the merged and directly dependent test files (24), with `SP_FULL_RUN=1`. Both modes: PASS 1,008, FAIL 0, NOT RUN 0.
- **The draw:** `agreement_v13.py draw` at `2213e19`, clean code. The bands record matched the scored file.
- **Frame:** 278,657 of 283,093 documents. Excluded:
  - labelled: 2,102 (`in_training` of v1 = the training labels: 2,102; neither has a document the other lacks);
  - calibration: 10;
  - near-duplicates: 2,259 (4,758 pairs);
  - calibration stories: 65;
  - without text: 0.
- **Strata** (N_h / n_h):

  | stratum | N_h | n_h |
  |---|---:|---:|
  | government P3 / P2 / P1 / P0 | 6,432 / 3,772 / 7,486 / 8,619 | 70 / 20 / 5 / 5 |
  | blogger P3 / P2 / P1 / P0 | 16,592 / 8,607 / 10,228 / 7,925 | 70 / 20 / 5 / 5 |
  | mass P3 / P2 / P1 / P0 | 21,512 / 22,154 / 82,767 / 82,563 | 70 / 20 / 5 / 5 |

- **Sample:** 300; government 100 (kz 45, parallel 21, ru 34), blogger 100 (kz 13, ru 87), mass 100 (kz 9, mixed 2, ru 89). Every draw check passed.
- **Sealed:**

  | what | SHA-256 |
  |---|---|
  | commitment of the key with its nonce (`<item>\t<doc_id>` in order) | `bf578eed0ec987320a00fdd6a57d9dd3dab89bae483f5bbc6d5a77f3416ccad7` |
  | `agreement_v13_doc_ids.txt` (canonical text) | `ee13fce3f1d56202c41455749abda15d883365b0501f402ebc92378895051d1a` |
  | `sealed/agreement_v13_key.parquet` (not in git) | `fce9a677365ab48fe2f94a160372764617c4ebae193d0960bb91891cae0ad9b9` |

- `training_labels` now reads the 300 doc_ids. The training labels still load: 2,102 rows, none in the agreement sample.
- The sample is sealed by the commit that adds `agreement_v13_preregistration.json` and `agreement_v13_doc_ids.txt`, before any labelling.

### Relevance v1 share check: failed in the mass layer (2026-10-23)

`relevance_share_check.py check` ran from master after the merge (read-only), with the reference `share_reference.json` = `7eb50df3...` of record B, copied from the branch's `logs/`.

| layer | frame documents | mean p v1 | reference share [95 % CI] | inside |
|---|---:|---:|---|---|
| government | 26,850 | 0.2763 | 0.2696 [0.2188, 0.3279] | yes |
| blogger | 44,164 | 0.3889 | 0.3514 [0.2891, 0.4128] | yes |
| mass | 211,400 | 0.1576 | 0.1869 [0.1592, 0.2182] | **no** (0.0016 below the lower bound) |
| all (description) | 282,414 | 0.2051 | - | - |

- Summary: `logs/relevance_v1/share_check.json` (not in git), SHA-256 `e06fd005a0f19036bf685941084c58596e3c5c43d00b74c6b07b46eb014c5ccb`.
- **Consequence (record B):** stop and report; no series is built until the author decides.
- It does not block the agreement check (the author, 2026-10-23): p is used only for the strata, and the 1/π weights are valid for any p.

### Calibration PDF and the package (2026-10-23)

- **Calibration reasons approved by the author.** `calibration_v13_answers.json` holds one line per case; case 2 uses the author's own note.
- **Calibration PDF:** `agreement_v13.py calibration-html` builds it from the author's 10 labels (all equal to their cases), the map and the reasons; it is printed with the same Chrome.
  - `data/annotation/agreement_v13/pdf/calibration_v1.3.pdf`, SHA-256 `6bced823aea8dae2de3a2a1c048945778649f5699e83fe2a19eb3d47ff1bca10` (HTML `05ef8573...`).
- **Package:** `agreement_v13.py package` at `fbb23fc`, clean code. Folder `sealed/package/` (not in git).

  | file | SHA-256 |
  |---|---|
  | `AG_labelling_tool.html` (file) | `05aa1e20c48a6ea36504c2f024a91d6189d3ccf9b9182564e77ed70dc8a4a3c3` |
  | page self-hash `page_sha256` (field zeroed) | `9765f4ca...` (in the record) |
  | items block, 300 items | `b211fb6c...` (in the record) |
  | `annotation_guidelines_v1.3.pdf` | `bf138768...` (= the rendered rule PDF) |
  | `clarifications_v1.3.pdf` | `acd6a270...` (= the rendered rule PDF) |
  | `instructions_v1.3.pdf` | `37240531...` (= the rendered rule PDF) |
  | `calibration_v1.3.pdf` | `6bced823...` |

- **Checks.**
  - The package texts, dates and order equal the author's file.
  - The page self-hash holds.
  - In headless Chrome the page shows 300 positions with no script error.
- **What is sent:** the five files above. The folder also holds `agreement_v13_package_manifest.json`, which is internal and is not sent.
- **Fields shown** are the same for both annotators: position id, date, length and text. A channel's own signature line inside a post text (e.g. «📱 @KZgovernment») is part of the text; there is no channel field.

### One package PDF «Разметка — коротко» (2026-10-23, before any labelling)

- **The decision (2026-10-23).**
  - Both annotators get one PDF, «Разметка — коротко». In the package it replaces the codebook, clarification sheet, instruction and calibration PDFs.
  - Made before any labelling: the second annotator has received nothing; the author's file has no saved label (`supersede_package` checks it); the primary annotator starts labelling on 2026-10-24.
- **Content** (`agreement_v13.py brief-html`, code `a793482`):
  - the brief, `docs/AGREEMENT_V13_BRIEF.md`: the author's text with the edits below;
  - appendix A: the 10 calibration documents in the brief's order (example 1 … 10 = case 2, 5, 3, 4, 6, 1, 9, 10, 7, 8): full text, the author's saved labels, the approved one-line reasons («уточнение N» = item N of appendix C);
  - appendix B: the codebook v1.3 from `50e9b59`, in full, rendered as for the codebook PDF;
  - appendix C: the clarification sheet as is.
  - Printed with headless Chrome 154.0.8037.92, the same command as the rule PDFs.
- **Rule check before building.** The first text was checked line by line against the codebook v1.3 and the sheet; the check stopped and was shown to the author.
  - Nine lines differed. The author accepted all nine replacements:
    1. technology, education, science and infrastructure without money, exports and jobs; utility and energy infrastructure is economic (§0);
    2. a transport event without money, not only passengers' money (§3.10);
    3. the missing exclusions: pyramids and smuggling; court costs; explaining an existing fine; an official's appointment outside an economic story; an outage in emergency news (§0);
    4. agriculture: agronomy and weather as an event -> `off_topic` (§0, §3.10);
    5. praise and criticism equally strong -> 0 (§3.1);
    6. evaluations in others' speech, direct or reported, including private persons (§3.3);
    7. other texts: any evaluation by the author (§2.1); the author added «эмодзи в заголовке поста — оформление, не оценка» (§2.1, v1.3);
    8. social projects of national companies without a money condition (§0);
    9. a digest with one item with content -> economic (§0, §3.10).
  - Also accepted:
    - appendix C and the line «где кодбук шире, решает C»;
    - the procedure fixes: a label saved or re-saved after the deadline does not count; the button «Сохранить прогресс в файл»; «не пропуская»;
    - the reports line is text-based («Отчёты госорганов и нацкомпаний (это видно по тексту)»), and the line «Канала, автора, слоя и родительского поста у комментариев не видно» is added.
  - The fraud line in question 4 is the §3.10 wording verbatim, «мошенничество между частными лицами, пирамиды, контрабанда» (choice; the §0 line is edit 6 of «Edits for the next codebook version»).
  - The final text was shown to the author and approved.
- **Example answers:** all 10 equal the author's saved calibration labels. `brief-html` checks it again and stops on any difference.
- **The page.** The first sentence of the help text now reads «Порядок работы, срок и правила — в PDF «Разметка — коротко» рядом с этим файлом.»; the rest is unchanged. The page hash changes; the items block does not.

  | file | SHA-256 |
  |---|---|
  | `labelling_brief_v1.3.pdf` (27 pages, 561,193 bytes; HTML `b8a0d0ed...`) | `53eb749cbfab64c91a6e1878ca9b7c4bd30cbbf6a52bb968583a8d7a02d07030` |
  | `AG_labelling_tool.html` (file) | `804b7bc91284def8b884c644e7e50faf9ba44f93a2dc65fa7f368ed48080b760` |
  | page self-hash `page_sha256` (field zeroed) | `45397089ff9c0a0a7646e049707d621cd8c8716349f46a5bdb0d414534913f19` |
  | items block, 300 items (unchanged) | `b211fb6c...` |

- **Records.**
  - `agreement_v13_rules_pdfs.json` gets `brief`; the codebook, sheet and instruction records are kept unchanged. The PDF copy is `data/annotation/agreement_v13/pdf/labelling_brief_v1.3.pdf`.
  - `agreement_v13_preregistration.json`: the package of 21:25 moved to `superseded_packages[0]`; its folder is `sealed/package_superseded_1/`, files kept, not in git. The new `package` record has the hashes above and was built at `a793482`.
- **Checks.**
  - The page self-hash holds; the page file and the PDF equal the record; the manifest equals the record; no sealed field in the git files.
  - In headless Chrome 154 the page shows «Размечено: 0 / 300, позиция 1 из 300», the new help text and no page error.
  - The tests of the affected modules (`test_agreement_v13.py`, `test_annotation_ui_reduced.py`): pytest PASS 149, FAIL 0, NOT RUN 0; script mode 129 + 20, the same counts.
- **What is sent:** `AG_labelling_tool.html` and `labelling_brief_v1.3.pdf` from `sealed/package/`. The manifest is internal. The four earlier PDFs stay in git as records and are not sent.
- **Pyramid and smuggling documents in the labelled sets** (read-only count; labels are final and unchanged). Amended 2026-10-23: checked against the fraud-story rule, «Known limitation: topic coding of fraud stories (2026-10-19)» (`d5fb56d`).
  - That rule was recorded before the codebook v1.3 was approved (`d5fb56d` is an ancestor of `50e9b59`), and it adds no rule.
    - Its `off_topic` branch is §3.10 «Преступления и коррупция»; the wording is the same in v1.2.3 and v1.3.
    - Its `other` branch is tree step 1 (money, business) with no exception, and §3.10 «Финансовая грамотность».
    - So it is not a clarification for the sheet.
  - Markers: Python `re`, case-insensitive, stems «контрабанд» (covers «контрабанда» in Russian and Kazakh) and «пирамид» (covers «финансовая пирамида», «қаржы пирамидасы»). Forms found: «пирамида» 6, «пирамидасына» 1; no «контрабанд…». Kazakh paraphrases of smuggling (e.g. «заңсыз әкелу») are not covered.

    | set | documents with a marker | economic | `off_topic` |
    |---|---:|---:|---:|
    | gold (500) | 0 | 0 | 0 |
    | rejection sample (120) | 0 | 0 | 0 |
    | wave 2 (1,482) | 7 | 6 | 1 |

  - The 7 wave-2 documents are the 7 «пирамид-» documents of that limitation. Each was checked against the rule; all 7 are consistent with it.
    - 6 `other`:
      - 5 comments defend «Асар Баспана» as a project, not as a fraud story («пирамида емес», «шынайы әділ жоба», «нағыз қара халыққа керек жоба»), or describe its cooperative's trade;
      - 1 is about financial literacy (bank loans put into pyramids, a school subject proposed).
    - 1 `off_topic`: «пирамида емес» with a fair court decision wished for a named person; no organisation or economic activity in the text.
  - **Inconsistent documents: none.** Gold and the rejection sample have no marker; there is no smuggling marker in any set.

### Full suite after the package; two test fixes (2026-10-23)

**Full suite** after the package of 21:25 (`35bfc62`), `SP_FULL_RUN=1`, 21:26-22:08:

| mode | PASS | FAIL | NOT RUN |
|---|---:|---:|---:|
| pytest | 3,051 | 3 | 0 |
| script mode | 3,043 | 3 | 0, and one file stopped with an exception |

The modes differ by 8 checks: the stopped file did not reach them. No failure concerns the agreement check:
- **`test_paper_refs.py`, D7 and V1 (`lazarsfeld1944`):** the known pair of the paper build.
- **`test_relevance_score.py`, S16 «смоук в каталог финальной модели -> отказ»: a defect of the test.**
  - The refusal happened, but the check also required that `models/relevance_v1/final/model.json` does not exist. The author's final model now exists there.
  - The test did not change it: `model.json` and `state.npz` are as written at 20:36; `model.json` SHA-256 `2415477b...` = the record.

**The decisions and what was done.**
1. Not part of this release.
2. **The two tests were fixed, tests first, each with negative controls** (commit `6ce60a0`). Both files in both modes: PASS 95, FAIL 0, NOT RUN 0.
   - **S16** runs the smoke with `MODEL_DIR` patched to a temporary folder with sample files.
     - It checks the refusal (ValueError about the smoke) and that `model.json` and `state.npz` are byte-identical afterwards.
     - It also checks that the real final model files are unchanged.
     - Mutants: «guard removed» (fails earlier with another error, caught by the refusal check) and «guard writes into the model before refusing» (caught by the byte check).
3. Not part of this release.
- The full suite was not rerun after the fixes; the two changed test files were run in both modes.

## Agreement check v1.3: freeze, import and statistics (2026-10-28)

Run as pre-registered («Agreement check under v1.3: pre-registration» and «The answers before sealing»). No label was changed.

**1. Freeze** (`agreement_v13.py freeze`; its record committed in `35b0971`, before the import).
- Frozen at 2026-10-28 18:22:05 UTC (23:22:05 +05:00). No UI or test process was running.
- `agreement_v13_frozen_labels.json`: labels `6dc13d319e94aaf8e58dd2d31ffa905cb72ea5d3a86822f1556c390aed48c62e`, events log `81696c5d27c1ea95b48060b9aaa7d07f93b16f9f5e873c98cf5226cfd82c60b1`.
  - The copies in `labelling/frozen/` (not in git) have these hashes. So do the working file and its log, also after `compute`.
- The author: **300 of 300 saved**; 326 save events; no empty field; no labelled item without a save event and no save event without a label.
- **The author's last save: 2026-10-28 23:14:21 +05:00.** Every item's last save is before the deadline.

**2. Import** (`agreement_v13.py import`, 2026-10-28, after the freeze commit).
- Checks against the package record (`agreement_v13_preregistration.json` -> `package`):

  | check | recorded | page | export |
  |---|---|---|---|
  | page file SHA-256 | `804b7bc9...` | equal | - |
  | page self-hash `page_sha256` | `45397089...` | equal (embedded = recomputed) | equal |
  | items block | `b211fb6c...` | equal | equal |
  | tool version, package id | `agreement-tool 1.0`, `agreement-v13-AG` | - | equal |

- **The export is kept unchanged.** A byte copy is stored where the import reads it, `data/annotation/agreement_v13/coder2_returns/` (git-ignored: the file name contains a person's name).
  - SHA-256 `6346f000083caa6fb2c60bef2119920f0db0bd67c06ae978b8e0871996d778af`: the received file, the copy, and the copy after the import.
- The export: format v2, kind `agreement`, `complete` true, 300 items; started 2026-10-24 22:00:14 +05:00, exported 2026-10-24 23:11:17 +05:00 (the second annotator's browser clock).
- The second annotator: **300 of 300 saved**; 306 save events (4 items re-saved); no empty field.
- **The second annotator's last save: 2026-10-24 23:11:06 +05:00.**
- **The session, as facts.** All 300 items were labelled in one session on 2026-10-24, 22:00-23:11 (71 min).
  - The median interval between consecutive first saves is 12.0 s (10th percentile 4.6 s); no interval is under 2 s.
  - No speed rule was pre-registered for this check, and none is applied.
- Output `coder2_returns/agreement_v13_coder2.parquet` (git-ignored), SHA-256 `2fe76f27b8441b681e6a08b120672f4f04cda85a1672c5235f0e451f35ce5e74`.

**3. Deadline and prefix.**
- Rule: an item counts if its last save is before 2026-10-29 00:00 +05:00. Kappa uses the longest common prefix of the package order, if it holds all 300 or at least 200.
- Author 300, second annotator 300 -> common prefix 300, complete. The 200 minimum did not come into play.
- Population: 300 (government 100, blogger 100, mass 100).
- `compute` ran at 2026-10-28 23:24 +05:00, before the deadline. Both sets were closed by then (the freeze; the export of 2026-10-24), so the time of the run does not change the population.

**4. Statistics** (`agreement_v13.py compute` at `35b0971`, clean code).
- Summary `logs/agreement_v13/agreement_kappa.json` (not in git), SHA-256 `a2748f5978a4e7c182be1a88764956e89e5879ab2f2df0b24a18c2ea1d092ebb`. Values are given to 3 decimals; the file holds full precision.

**Primary statistics (pre-registered):**
- **Relevance κ 0.653 [0.559, 0.740], n = 300: meets the pre-registered 0.6.**
- **Sentiment κ 0.594 [0.472, 0.701], n = 168 (documents both annotators labelled economic): below 0.6 by the point estimate.**
- Neither CI lower bound clears 0.6. The decision follows the point estimate.
- CI: 95 % percentile bootstrap; documents resampled with replacement, subsets recomputed, undefined resamples counted and excluded; B = 2000, seed 20261025; 0 undefined.
- **The design-weighted and the linear-weighted values are secondary. They are not used to claim that the threshold is met.**

| statistic | n | estimate | 95 % CI | % agreement |
|---|---:|---:|---|---:|
| **relevance κ (primary)** | 300 | **0.653** | [0.559, 0.740] | 0.840 |
| **sentiment κ, both economic (primary)** | 168 | **0.594** | [0.472, 0.701] | 0.780 |
| relevance Gwet AC1 | 300 | 0.703 | [0.619, 0.782] | 0.840 |
| sentiment κ, linear weights (secondary) | 168 | 0.640 | [0.527, 0.735] | 0.780 |
| four classes {-1, 0, +1, `off_topic`}, κ | 300 | 0.587 | [0.514, 0.658] | 0.717 |

Secondary description: design-weighted (1/π) κ. 95 % percentile bootstrap within the 12 strata (layer x band), B = 2000, seed 20261027; 0 undefined.

| statistic | n | Σ weights | κ (1/π) | 95 % CI |
|---|---:|---:|---:|---|
| relevance | 300 | 278,657 | 0.806 | [0.734, 0.869] |
| sentiment, both economic | 168 | 41,155 | 0.671 | [0.543, 0.786] |
| four classes | 300 | 278,657 | 0.723 | [0.656, 0.785] |

Prevalence (shares of each statistic's n):

| | primary annotator | second annotator |
|---|---|---|
| economic (of 300) | 0.633 | 0.647 |
| sentiment -1 / 0 / +1 (of 168) | 0.214 / 0.637 / 0.149 | 0.268 / 0.595 / 0.137 |

Counts (rows: author; columns: second annotator):

| relevance, n = 300 | economic | `off_topic` |
|---|---:|---:|
| economic | 168 | 22 |
| `off_topic` | 26 | 84 |

| sentiment, both economic, n = 168 | -1 | 0 | +1 |
|---|---:|---:|---:|
| -1 | 31 | 5 | 0 |
| 0 | 14 | 85 | 8 |
| +1 | 0 | 10 | 15 |

**5. Comparison with wave 2: descriptive only.**
- The samples differ in their economic share, and v1.3 was written after the disagreement review with the same second annotator.
- Wave 2: κ under v1.2.3, primary population n = 100, frozen first pass. Values from `data/annotation/wave2/kappa_drift_totals.json` (SHA-256 `82e2ee85...`). The counts and percent agreement were recomputed read-only from the frozen snapshot and the K2 import (`wave2_kappa.build_kappa_frame`); the recomputed κ equal the recorded ones.

| | v1.3 (n = 300) | wave 2, v1.2.3 (n = 100) |
|---|---|---|
| economic share: primary annotator / second annotator | 0.633 / 0.647 | 0.18 / 0.31 |
| relevance % agreement | 0.840 | 0.830 |
| relevance AC1 | 0.703 [0.619, 0.782] | 0.730 [0.592, 0.850] |
| relevance κ | 0.653 [0.559, 0.740] | 0.551 [0.356, 0.727] |
| sentiment % agreement, both economic | 0.780 (n = 168) | 0.625 (n = 16) |
| sentiment κ, both economic | 0.594 [0.472, 0.701] (n = 168) | 0.368 [-0.091, 0.748] (n = 16) |
| four-class % agreement | 0.717 | 0.770 |
| four-class κ | 0.587 [0.514, 0.658] | 0.441 [0.266, 0.602] |

Wave-2 counts (frozen first pass; rows: author; columns: second annotator):

| relevance, n = 100 | economic | `off_topic` |
|---|---:|---:|
| economic | 16 | 2 |
| `off_topic` | 15 | 67 |

| sentiment, both economic, n = 16 | -1 | 0 | +1 |
|---|---:|---:|---:|
| -1 | 3 | 0 | 0 |
| 0 | 2 | 6 | 2 |
| +1 | 0 | 2 | 1 |

**6. Consequence.** Relevance is accepted. Sentiment is below 0.6, so the pre-registered rule for κ < 0.6 applies. The option chosen is recorded in the next section.

## Agreement check v1.3: the consequence for sentiment κ < 0.6 (criteria, 2026-10-29)

**The pre-registered rule, verbatim.**
- Wave-2 kappa pre-registration, `docs/WAVE2_DECISIONS_2026-10-05.md` at `9ea514f`, «Kappa computation (pre-registered by the author on 2026-10-17, before any second-coder label exists)», item 6:
  > 6. **Interpretation**, pre-registered, applied to the **point estimates** of the primary κ for relevance (1) and sentiment (2):
  >    - >= 0.8 good;
  >    - 0.6-0.8 acceptable;
  >    - < 0.6: review the disagreements and revise the codebook as a new recorded version.
  >
  >    Report whether each CI lower bound clears 0.6, but the decision follows the point estimate. Kappa documents are never relabelled toward the second coder's labels. If the codebook is revised after a low κ, any new agreement estimate uses new documents, not the same 100.
- Agreement-v13 sealing commit `2f2bd91`:
  - `data/annotation/agreement_v13/agreement_v13_preregistration.json`, field `rules.decision`:
    > point estimates of the primary statistics: kappa >= 0.6 accepted; < 0.6 review the disagreements and revise the codebook as a new recorded version
  - `docs/WAVE2_DECISIONS_2026-10-05.md` at the same commit, «Agreement check under v1.3: pre-registration», item 7:
    > - Decision on point estimates: κ >= 0.6 accepted; < 0.6: review the disagreements and revise the codebook as a new recorded version.
- **Relabelling.** Neither text requires relabelling existing labels. The wave-2 text forbids relabelling kappa documents toward the second annotator's labels. It also requires new documents for any new agreement estimate made after a revision.

**Criteria.**
- Hard constraints:
  - (b) the final training labels are not changed: model selection, the W check and relevance v1 used them;
  - (d) no outcome switching: the secondary kappas are not used.
- Among the options that meet both:
  1. (a) literal compliance with the pre-registered text;
  2. then (c): the option does not delay the sentiment pipeline (CV, selection, final training, scoring, daily series) or the chain test, and it is finished by 2026-11-14 (end of the practice);
  3. if still tied, the option that finishes earliest.

**Options.**

| # | option | (b) | (d) | (a) literal | (c) | result |
|---|---|---|---|---|---|---|
| 1 | Review the sentiment disagreements; record a new codebook version (v1.4) for labelling after it; no label changed; no new estimate on these 300 | yes | yes | yes | yes: no input to the pipeline; the author's review time is off the compute path | **chosen** |
| 2 | As 1, and relabel the existing training labels under v1.4 | **no** | yes | yes | no | rejected by (b) |
| 3 | As 1, and a new agreement check on new documents under v1.4 | yes | yes | yes (more than required) | at risk: v1.4, a new draw and package, and both annotators' labelling must fit before 2026-11-14 | rejected: always finishes after 1, so 1 wins on (c) and on time |
| 4 | As 1, and pause the sentiment pipeline until v1.4 exists | yes | yes | yes | **no**: delays the pipeline | rejected by (c) |
| 5 | Claim the threshold with a secondary statistic (linear-weighted 0.640, design-weighted 0.671) | yes | **no** | no | yes | rejected by (d) |
| 6 | Accept sentiment because the CI contains 0.6 or the gap is 0.006 | yes | yes | **no**: «the decision follows the point estimate» | yes | rejected by (a) |
| 7 | Record a limitation only; no review, no new version | yes | yes | **no** | yes | rejected by (a) |
| 8 | Review; new version only if the review finds a rule cause | yes | yes | **no**: the rule revises unconditionally | yes | rejected by (a) |
| 9 | Adjudicate the 300 and add consensus labels to training | **no** | yes | no | no | rejected by (b); also breaks the use restriction of pre-registration point 3 |

**Chosen: option 1. It complies literally, so no deviation is recorded.**
- **Review.**
  - The 37 sentiment disagreements (both annotators economic, different sentiment): primary annotator 0 / second -1: 14; author +1 / second 0: 10; primary annotator 0 / second +1: 8; author -1 / second 0: 5.
  - The queue is prepared read-only in `data/annotation/agreement_v13/coder2_returns/` (git-ignored, beside the import):

    | file | SHA-256 |
    |---|---|
    | `agreement_v13_sentiment_disagreement_review_2026-10-29.csv` (UTF-8 with BOM) | `62b519b1c065c876585f66044e7fafcdef7e07e6fcf41c67ae41f5576e911525` |
    | `agreement_v13_sentiment_disagreement_review_2026-10-29.md` | `8c77391ee01d9114bb8e4987d66dd2062f6cb7f2a595f2fdcd99a4fa1bdde414` |

  - Columns: item, disagreement, date, length, text, both labels, both notes, an empty `cause_owner`. Layer, stratum, p and weight are not in the queue (pre-registration point 8).
  - Causes per item, as in the wave-2 review. Limitation as there: the causes are assigned by the author, who wrote the codebook, not by an independent adjudicator.
- **New version v1.4:** v1.3 plus the open list «Edits for the next codebook version» and the clarifications from the review. It is recorded with its commit when the primary annotator opens it. The codebook is not edited in this step.
- **Scope.**
  - v1.4 applies to labelling done after it.
  - The final training labels of the manifest (gold `de70b29c...`, rejection sample `f718ef34...`, wave 2 `b4809ed9...`) are not changed, and the sentiment pipeline uses them as they are.
  - The article names the instrument of the training labels (v1.3 with the recorded clarifications) and of this agreement estimate (v1.3).
  - The 300 agreement documents are not relabelled; their labels stay for agreement statistics only.
  - No new agreement estimate is part of this option. A later one under v1.4 uses new documents and needs its own recorded design.
- **Time:** the review and the v1.4 draft are author work, in parallel with the compute runs; finished by 2026-11-14.

## Article wording: agreement, the v1.3 recheck and the chain test (descriptive facts, 2026-10-29)

Descriptive facts only, with no causal explanation. Sources: the two records above; the read-only checks below.

**Read-only checks behind the wording.**

*1. v1.3 recheck: relevance changes by queue.*
- Wave 2: frozen snapshot `37ddfe65...` -> v1.3 training-label copy `49ee0874...` («Wave-2 v1.3 recheck queue closed»). The 1,482 sample items, without the drift positions, as in the article table.
- Gold: `c25bb1e5...` (`8edec17`) -> `921addc9...` (`c31a342`).
- A document in several sources counts once, under its highest priority (the queue rule). No document outside the queues changed relevance.

| set | queue source (priority) | documents | `off_topic` -> economic | economic -> `off_topic` |
|---|---|---:|---:|---:|
| wave 2 | v1.3 affected list (1) | 55 | 22 | 0 |
| wave 2 | earlier 29-item queue (2) | 22 | 0 | 1 |
| wave 2 | §3.8 deferred foreign documents with a Kazakhstan marker (3) | 39 | 7 | 0 |
| wave 2 | classifier sweep, band B4 (4) | 88 | 4 | 0 |
| wave 2 | classifier sweep, band B3 (4) | 137 | 11 | 0 |
| wave 2 | fee rule and named-good price (5), topic completeness (6), fast saves (7), jobs marker (8) | 2 + 21 + 5 + 2 | 0 | 0 |
| **wave 2** | **all** | **371** | **44** | **1** |
| gold | likely changed by v1.3 (1) | 12 | 10 | 0 |
| gold | to check under v1.3 (2) | 38 | 23 | 2 |
| gold | §3.8 marker (3) | 17 | 4 | 0 |
| gold | topic completeness (4) | 16 | 0 | 1 |
| gold | fast saves (5) | 12 | 0 | 1 |
| gold | official candidates (a), jobs marker (6) | 41 + 2 | 0 | 0 |
| **gold** | **all** | **138** | **37** | **4** |

- **The classifier sweep does not account for most of the changes.** It gives 15 of the 44 wave-2 changes to economic, or 19 counting the sweep documents queued under a higher priority (B4 5, B3 14). The largest single source is the v1.3 affected list, with 22. Gold had no sweep.
- **How the sweep bands were selected** (record «Sweep list for the same single recheck», 2026-10-19, before any relabelling):
  - wave-2 sample items labelled `off_topic` whose v0 `p_on_topic` falls in the top bands B3-B4 of the wave-2 sampling report;
  - the band edge is p >= 0.238666, the v0 threshold; documents already in the affected list are excluded; 236 documents (B3 143, B4 93);
  - stopping rule set before B4: B3 is relabelled in full only if at least 5 % of B4 change. B4 changed 5 of 93 (5.4 %), so B3 was relabelled in full.

*2. Measurement noise in the chain grid* (`tests/_chain_mc.py` and `tests/test_sentiment_estimate.py` at `95f6f91`; `logs/estimation_mc/chain.json`, SHA-256 `86e44caf...`, run at `95f6f91`, clean).
- Each simulated document carries:
  - on-topic: its layer mean plus that layer-day's process value, plus Gaussian noise with variance m*σ²_layer;
  - off-topic: the common mood of that day plus the same noise.
- m = 1. σ²_layer = the variances of the on-topic sentiment labels: government 0.291, blogger 0.110, mass 0.336, from the 233 labelled on-topic documents of the input (`inputs.labelled`). The layer means are 0.442, -0.073 and -0.612.
- A document is on-topic with probability q = p (calibrated) or with the v0 pattern (q = (0.133 / 0.197)*p ~ 0.675*p for keyword-rejected documents).
- Off-topic mood: AR(1), ρ = 0.8, SD 0.2, plus episodes of ±0.4 that start with daily probability 1/30 and last 3-7 days.
- **Not in the grid:** sentiment misclassification between -1, 0 and +1, and disagreement between annotators. No grid parameter corresponds to κ.
- **So the grid's noise cannot be compared directly with κ = 0.594.** No new simulation was run.

*3. Path-2 size in the chain grid* (`chain.json`): the 32 cells with path 2 = 0 (N0, N2, N2f and the stress cell N2f6, x 4 shapes x 2 calibrations), R = 1,000 each.

| configuration | plain series, P2 rejection rate | deconvolution series, P2 rejection rate |
|---|---|---|
| N0 | 0.216-0.282 | 0.036-0.046 |
| N2 | 0.135-0.282 | 0.033-0.045 |
| N2f | 0.118-0.262 | 0.036-0.043 |
| N2f6 (stress, F = 0.60) | 0.091-0.235 | 0.031-0.045 |
| **maximum** | **0.282** (N2, shape U, v0 pattern; N0, L5, v0 pattern gives the same to 3 decimals) | **0.046** (N0, U, calibrated); stress cell 0.045 (N2f6, L5, v0 pattern) |

**Wording for the article.**
1. **Relevance.**
   - Percent agreement, wave 2 -> this check (descriptive only): relevance 0.830 (n = 100) -> 0.840 (n = 300); sentiment, both economic, 0.625 (n = 16) -> 0.780 (n = 168); four classes 0.770 -> 0.717.
   - Gwet's AC1 was 0.703 [0.619, 0.782], against 0.730 [0.592, 0.850].
   - The gap between the annotators in the economic share was 13 points in wave 2 (31 % vs 18 %) and 1.3 points in this check (64.7 % vs 63.3 %).
   - The two samples differ in their economic share, so the comparison is descriptive.
2. **The codebook revision.**
   - Codebook v1.3 was written after the disagreement review with the same second annotator.
   - In the v1.3 recheck of the author's own labels, relevance changed from `off_topic` to economic in 44 wave-2 documents and from economic to `off_topic` in 1. In the gold set the counts were 37 and 4.
   - The recheck queues were selected purposively (rule triggers, an earlier queue, a foreign-economy marker, a classifier sweep of high-p `off_topic` documents, topic completeness, fast saves). The change counts describe the queues, not the whole sets.
3. **Sentiment.**
   - κ = 0.594 [0.472, 0.701] on the 168 documents both annotators labelled economic is the first informative estimate of sentiment agreement.
   - The wave-2 value 0.368 (n = 16, 95 % CI [-0.09, 0.75]) is not a basis for comparison.
4. **The chain test.**
   - Moderate label reliability is expected to add measurement error to the series and to lower power. This is an expectation, not a result of the chain simulation.
   - In the chain simulation (`chain.json`, `95f6f91`), the path-2 test (P2) on the series without deconvolution rejected the true path-2 null in up to 0.28 of replications (cell N2). On the deconvolution series it rejected in at most 0.046 across all 32 path-2-null cells, including the stress cell (at most 0.045 there).
   - The simulated process puts two mechanisms into the series without deconvolution: an off-topic mood shared by off-topic documents, and noise in the government series, which is the control in the path-2 equation. The 0.28 is not attributed to label error alone.
   - The simulated noise covered document-level Gaussian noise with variance m*σ² of the labels (m = 1), relevance uncertainty through p, and the off-topic mood. Sentiment misclassification and annotator disagreement were not simulated, so κ = 0.594 cannot be mapped onto the grid.
5. **Limitation: the relevance weights** (2026-10-29).
   - The W check validated the out-of-fold predictions of the five fold models. The scoring model is the single final model.
   - Its per-layer mean p on the fixed v5 sample differs from the fold-model average by +0.012 / -0.006 / -0.006 (government / blogger / mass; SE ~ 0.002). The fold models were not saved.
   - The share check failed in the mass layer: the mean p was 0.0016 below the reference interval.
   - The main series use raw p; the per-layer logit-intercept adjustment (α) is the robustness variant.
6. **Descriptive fact: weight of documents below the relevance threshold** (2026-10-29). Over the 283,093 v5 documents of the window, documents with p below the threshold (0.1861) contribute this share of Σp:

   | layer | raw p | with α |
   |---|---:|---:|
   | government | 0.131 | 0.126 |
   | blogger | 0.075 | 0.063 |
   | mass | 0.301 | 0.342 |

## Sentiment selection only on complete OOF; timeline to the chain test (2026-10-29, before the first sentiment run)

No sentiment CV, dry run or Mac benchmark has run yet (`logs/sentiment_v1/` does not exist).

**Rule.**
- Selection (`sentiment_run.py select`) runs only on complete OOF for all five candidates: `tfidf_lr`, `e5_lr`, `bilstm`, `mbert_ft`, `xlmr_ft`.
  - No cutoff and no candidate dropped for time.
  - A candidate that fails technically is fixed and rerun, not excluded.
- A fix may change only technical settings that leave the recorded model unchanged:
  - memory handling;
  - the same effective batch through gradient accumulation;
  - the device: only within the same machine, recorded, and the same for all folds of a candidate.
- A fix may not change the architecture, the input length, the number of epochs, the learning rate or any other recorded setting.
- **If a fix needs a code change, all five candidates are rerun at the new commit.** Every candidate is then computed by the same code, and the provenance check is never bypassed.
- If no such fix works: stop and report.

**The provenance check `select` applies to the OOF files**, verbatim (`scripts/sentiment_run.py`, `select_command`, last changed in `8ee6652`):

```python
    machines = {json.dumps(r["environment_machine"], sort_keys=True) for r in recs.values()}
    commits = {(r["run_identity"] or {}).get("git_commit") for r in recs.values()}
    problems = [what for bad, what in (
        (len(machines) != 1, f"OOF с разных машин: {sorted(machines)}"),
        (len(commits) != 1 or not all((r["run_identity"] or {}).get("code_clean") for r in recs.values()),
         f"OOF разных коммитов или незакоммиченного кода: {sorted(map(str, commits))}"),
```

- The same check also refuses a smoke OOF and different documents, folds, label manifests or document order. It reads `oof_<model>.json` for every model of `SIMPLICITY`, so a missing candidate stops it.
- `environment_machine` = OS, machine and processor (`MACHINE_KEYS`).
- Fold parts are reused only when the commit (clean code), the machine and the settings are the same (`FoldParts.get`).

**Gap against the rule (read-only finding; not fixed).**
- The device is not checked.
  - It is not in the fold-part key or in `select`.
  - The OOF file records the environment of the last invocation only.
  - So a candidate resumed on another device of the same machine would mix devices across its folds without a refusal.
- Micro-batch 4, accumulation 4 and the learning rate are module constants (`sentiment_finetune.py`). Changing them is a code change, so all five candidates are rerun.
- Proposed, for the decision: add the device to the fold-part key and to each fold's record, and make `select` refuse a candidate whose folds differ in device. Done before the first run, this causes no rerun.

**Timeline to the chain-test results** (read-only estimate).
- These are projections, not measurements.
- Sources:
  - `SENTIMENT_MODEL_DESIGN` §6, measured per-unit fine-tuning times of 2026-10-12, projected for ~ 582 units;
  - the Windows benchmarks: `3533373` round median 225.6 s, FT train 141.6 s; `fd191b9` (the Mac reference) 286.6 s, FT train 183.1 s, x1.29;
  - the actual training set, counted read-only with `sentiment_run.build_data`: 722 on-topic documents, 765 units (gold 247, wave 2 455, rejection sample 20), x1.31 against §6.
- Scaled values are linear in units. The second value of a pair is at the `fd191b9` speed.

| step | Windows | Mac |
|---|---|---|
| Mac benchmark | reference exists (`fd191b9`, 1,537 s wall) | ~ 0.5 h (>= 20 min of rounds plus loading); **not run** |
| machine choice, e5 store (record G) | option (b), store of the 43 kz halves: **estimate missing** (minutes expected) | option (a), full store: 8,845 s ~ 2.5 h on Windows (2026-10-12); **Mac missing** |
| dry run, 100 documents | LR + BiLSTM: minutes; with both transformers at 1 epoch ~ 0.75 h (projection) | **missing** |
| CV, all five candidates | §6: 14.7 h at 582 units -> **~ 19 h / 25 h** at 765 units (`mbert_ft` 10.4 h, `xlmr_ft` 8.1 h, `bilstm` <= 0.6 h, LR minutes) | **missing** |
| selection | minutes | minutes |
| final training | `mbert_ft` 2.6 / 3.4 h; `xlmr_ft` 2.0 / 2.6 h; `bilstm` <= 0.6 h; LR minutes | **missing** |
| scoring v5 (283,093) | `mbert_ft` 35.6 / 45.9 h; `xlmr_ft` 30.4 / 39.2 h; `bilstm` 0.23 h; `tfidf_lr` 0.08 h; `e5_lr` minutes | **missing** |
| daily series and deconvolution | **estimate missing** (no recorded run; minutes expected) | **missing** |
| chain test, real data | **no recorded real-data run**; the grid's smoke needed ~ 0.2 s per replication with the CBB (B = 199), so seconds | same |

- Mac values follow from the Mac benchmark: Windows hours x the Mac/Windows ratio of FT train (training), FT inference (scoring) and LaBSE (e5 store).
- **Critical path on Windows, running without pause, no reruns:**
  - a linear model or BiLSTM selected: ~ 21-27 h;
  - `xlmr_ft` selected: ~ 52-67 h;
  - `mbert_ft` selected: ~ 58-75 h.
- **Gates that are not compute:**
  1. the Mac benchmark and the machine choice;
  2. the device-check proposal above;
  3. **the failed relevance share check (record of 2026-10-23): no series is built until the author decides.** It blocks the daily series and so the chain test;
  4. after the dry run the primary annotator starts each long run.
- **Expected finish** (runs from 2026-10-30, the gates cleared in time, no reruns): chain-test results ~ 2026-11-01 if a linear model or BiLSTM is selected, ~ 2026-11-02 to 11-03 if a transformer is selected.
  - A code fix after the CV has started adds a rerun of all five, ~ 1 day.
  - The author's target, early November, is for planning only.

## Relevance v1 share check: the decision (post-hoc, 2026-10-29)

**Post-hoc.** The decision is made after the share check was seen (record of 2026-10-23). It is recorded before any daily series is built and before any sentiment result exists.

**The pre-registered consequence, verbatim.**
- Record B of «Decisions of 2026-10-22», committed in `c2c1bfe`:
  > - **Consequence of a failure:** stop and report. No series is built until the author decides.
- The same rule in the code, `relevance_share_check.CONSEQUENCE` (`449968c`): «failure: stop, report, no series built until the author decides».
- The failure record «Relevance v1 share check: failed in the mass layer (2026-10-23)», `6575223`:
  > - **Consequence (record B):** stop and report; no series is built until the author decides.
- **The consequence leaves the choice to the author.** Literal compliance therefore does not discriminate between the options; the choice rests on the next criteria.

**Read-only analysis requested on 2026-10-23.**
- Inputs:
  - the scored file's `relevance_v1` metadata (Platt map, thresholds);
  - the CV parts of `m2|kw=self+parent|par=ru` at `488a7ce`: each fold model's scores on the fixed v5 sample, its Platt map and threshold;
  - `w_check.json`, `share_check.json` and `share_reference.json` in `logs/relevance_v1/`.
- The fixed v5 sample is `relevance_cv.build_sample`: 1,800 documents, 600 per layer, keyword-pass x layer cells, weights N_h / n_h. Its population is v5 minus the 2,102 labelled documents. The share-check frame is v5 minus the 620 v0 training documents and 59 near-copies; step 4 below carries this difference.
- Scripts and outputs are in a separate folder, not in git. The 2026-10-23 numbers were reproduced.

*Gap decomposition* (from the W reference share to the share-check mean p of the final model; design-weighted means on the samples, plain means on the frame):

| step | government | blogger | mass |
|---|---:|---:|---:|
| reference share (W labels) | 0.2696 | 0.3514 | 0.1869 |
| 1. W calibration: fold models' OOF mean p on W - reference (= W CITL) | +0.0116 | +0.0327 | -0.0060 |
| 2. sample step: fold models, W documents -> fixed v5 sample (mean of the five) | -0.0210 | +0.0275 | -0.0049 |
| 3a. threshold step: the final model's validation-split Platt map, fitted with its threshold, against the fold models' maps, on the same final-network scores | +0.0130 | +0.0156 | +0.0120 |
| 3b. model step: the final network against the fold networks, under the fold maps | -0.0011 | -0.0218 | -0.0182 |
| 4. sample step: final model, fixed v5 sample -> share-check frame | +0.0043 | -0.0166 | -0.0122 |
| **total = share-check mean p - reference** | **+0.0067** | **+0.0374** | **-0.0293** |

*Final model against the five fold models on the fixed v5 sample* (mean p, design-weighted):

| | government | blogger | mass |
|---|---|---|---|
| final model | 0.2720 | 0.4054 | 0.1698 |
| fold models 0-4 | 0.2337, 0.2293, 0.3024, 0.2632, 0.2723 | 0.3880, 0.3796, 0.4390, 0.4194, 0.4320 | 0.2036, 0.1646, 0.1685, 0.1591, 0.1845 |
| average of the five = mean p of their averaged p | 0.2602 | 0.4116 | 0.1761 |
| final - average (SE, stratified by cell) | +0.0119 (0.0023) | -0.0062 (0.0022) | -0.0062 (0.0016) |

*Were the five fold models saved?*
- **No.** The CV parts hold each fold's scores on the fixed v5 sample, its threshold, Platt map and epoch history, not the network weights. `models/relevance_v1/` holds only the final model.
- **Cost of retraining them:**
  - the five fold networks trained 5,873 s ~ 1.6 h in total at `488a7ce` (13-17 epochs per fold, Windows);
  - five scorings of v5 at 759 s each (the final model's run) ~ 1.05 h;
  - so ~ 2.7 h of compute;
  - plus a new command with tests (no code path saves fold models or scores v5 with them) and a reproduction check against the stored parts (validation loss and fixed-sample scores).

**Options.**
- **Hard constraints:**
  - the decision is recorded before any daily series is built or any sentiment result is seen;
  - the main and the robustness variant are both computed and reported;
  - the `relevance_v1` scores are never overwritten; new scores go under a separate metadata key;
  - the agreement-v13 sample, its strata and weights are not changed.
- **All four options meet the hard constraints.**
- **Criteria, in order:**
  1. literal compliance with the quoted consequence: it does not discriminate (above);
  2. consistency with the independent W check, i.e. the calibration in the large per layer of the fold models' OOF predictions;
  3. earliest finish.
- The share-check result of each option is reported below; it is not a selection criterion.
- **Implied CITL** (a read-only approximation): the W CITL plus the option's mean p minus the fold models' average on the fixed v5 sample. It assumes that the option's shift against the fold models on that sample carries over to the W documents.
- **W CITL 95 % CI:** government [-0.0233, 0.0451], blogger [-0.0083, 0.0773], mass [-0.0280, 0.0146].

| option | main / robustness | hard-threshold series | consistency with W | finish | share check of the main p |
|---|---|---|---|---|---|
| **(i)** | raw p of the final model (`relevance_v1`) / per-layer logit-intercept adjustment | p >= 0.1861 (`threshold_p_on_topic`); for the adjusted p the mapped thresholds select the same documents | **yes.** No recalibration, as W raised no calibration flag. W evaluated the procedure whose output on all units is the final model. Implied CITL +0.023 / +0.027 / -0.012: inside all three W CIs | **earliest**: the adjustment is one monotone map, minutes | fails in mass (0.1576 < 0.1592), as recorded |
| (ii) | adjusted p / raw p | adjusted p >= 0.1759 (government), 0.1451 (blogger), 0.2412 (mass): the same documents as raw p >= 0.1861 | **no.** It recalibrates although W raised no calibration flag; the pre-registered recalibration (2026-10-21, item 2 (i)) applies only to a raised flag. Implied CITL +0.017 / -0.012 / +0.017: outside the blogger and mass W CIs | as (i) | passes by construction (each layer's frame mean = reference share) |
| (iii) | average of the five fold models / the final model | fold-average p >= 0.1879, the mean of the five fold thresholds on the p scale (each set at recall >= 0.90 on its validation split); final model p >= 0.1861 | **yes.** W measured these models' OOF calibration; implied CITL = the W CITL. **But the document-level calibration of the average was not checked**: on W the average cannot be evaluated out of fold, because four of the five models trained on each W document. **Retrained fold models are the validated ones only if they reproduce the stored parts**: likely on the recorded machine, but unproven (record of 2026-10-29, «...what the α variant can show...», point 3) | later: ~ 2.7 h compute plus code, tests and a reproduction check | not computed (needs v5 scoring with the fold models); on the fixed v5 sample 0.2602 / 0.4116 / 0.1761, which is not the frame check |
| (iv) | recalibrated or retrained relevance v1 / raw p v1 | recalibration: mapped thresholds, the same documents as (i); retraining: the new model's validation-split threshold | **no.** Recalibration: as (ii). Retraining after W breaks W's independence: «The model is not retrained after seeing W, so W stays an independent check» (2026-10-21, item 2 (ii)) | recalibration as (i); retraining latest (CV, final training, W check, scoring) | unknown |

**Chosen: (i).**
- It complies literally (the consequence leaves the choice to the author), so no deviation is recorded. It is post-hoc.
- (i) and (iii) are both consistent with W; (i) finishes earlier.
- **Main:** the raw `p_on_topic` of relevance v1, key `relevance_v1`, unchanged.
- **Robustness:** p′ = σ(logit p + α_layer). α is fixed now, before any series, as the value at which the plain frame mean of p′ equals the reference share:

  | layer | α | mapped hard threshold |
  |---|---:|---:|
  | government | -0.0691 | 0.1759 |
  | blogger | -0.2978 | 0.1451 |
  | mass | +0.3297 | 0.2412 |

  - The adjusted scores go under a separate metadata key, never into `relevance_v1`.
- **Hard-threshold robustness series:** p >= 0.1861 on raw p. The mapped thresholds select the same documents, so this series is the same under main and adjustment.
- **Limitations recorded:**
  - the final model's mass-layer mean p is 0.0016 below the lower bound of the W reference CI;
  - the final model differs from the W-validated fold models on the fixed v5 sample by +0.012 / -0.006 / -0.006 (2.8-5 SE);
  - the gap decomposition above is descriptive.
- **Rejected:**
  - (ii) and (iv) are not consistent with the W check;
  - (iii) is consistent but finishes later; the document-level calibration of the fold average is unchecked; and retrained fold models would equal the validated ones only if they reproduce the stored parts, which is unproven.
- **Series construction is unblocked** by this record for the share-check gate. The series still need the sentiment scores, and code that applies α under its own key.

## Corrections to the records of 2026-10-29 (2026-10-29)

1. **CI lower bounds** (wave-2 rule, item 6: «Report whether each CI lower bound clears 0.6»).
   - Already stated in `20d913a` («Agreement check v1.3: freeze, import and statistics», point 4): «Neither CI lower bound clears 0.6. The decision follows the point estimate.»
   - The bounds: relevance 0.559, sentiment 0.472. No change.
2. **Chain wording** («Article wording...», item 4), edited in place:
   - «lowers power» is now stated as an expectation, not a simulation result;
   - the statistic is named: the path-2 test (P2) over the 32 path-2-null cells;
   - what the simulated noise covered, and that κ = 0.594 cannot be mapped onto the grid.
3. **Chain sizes reconciled against `chain.json`** (`86e44caf...`, run at `95f6f91`). The numbers are different statistics, and none is wrong.

   | number | recorded in | statistic (deconvolution series) | cell |
   |---|---|---|---|
   | 0.046 | §11 chain-grid results, R1 maximum | P1 (path-1 test) where path 1 = 0 | N1f, L5, calibrated |
   | 0.047 | §11, R2 maximum | D (direct-effect test) where G = 0 | M, L5, v0 pattern |
   | 0.055 | §11, stress maximum (F = 0.60) | P1 in N1f6 | N1f6, L5, calibrated |
   | 0.046 | `4d7f650` | P2 (path-2 test), maximum over the 32 path-2-null cells (N0, N2, N2f, N2f6) | N0, U, calibrated |
   | 0.045 | `4d7f650` | P2 in the stress cell N2f6 | N2f6, L5, v0 pattern |

   - P2 in N2 and N2f only (the R1 component) is at most 0.045 (N2, L5, v0 pattern).
   - The chain test itself rejects in at most 0.034, both in the 40 non-stress null cells and in the 16 stress null cells.
   - The two values of 0.046 coincide. The `4d7f650` numbers are correct for P2; the wording now names P2.
4. **Agreement comparison in the article wording:** all three percent agreements for both checks, descriptive only (item 1).
5. **Sentiment 3x3, descriptive.**
   - No opposite-sign disagreement.
   - All 37 disagreements are adjacent:
     - 0/-1: 19 (primary annotator 0 / second -1: 14; author -1 / second 0: 5);
     - 0/+1: 18 (author +1 / second 0: 10; primary annotator 0 / second +1: 8).
   - On 0/-1 the second annotator is more negative (14 against 5).
   - Added to the header of the review queue's MD file. Its SHA-256 is now `2c5b5183fb62f968e550cd97cb450f40aef773148610bebbb7c5657490ef15d1` (was `8c77391e...`). The CSV is unchanged (`62b519b1...`).
6. **B4 change rate: confirmed.** 5 of the 93 B4 documents changed relevance; none changed only the topic.
   - 88 of the 93 were queued under priority 4 (the sweep), 4 under priority 3 and 1 under priority 2.
   - 4 of the 5 changes are priority-4 documents: the queue-table row «classifier sweep, band B4».
   - The fifth is a B4 document queued under priority 3 (§3.8), and the table counts it there (7 to economic). The stopping rule counts it: «B4 documents reviewed under a higher priority count too».
   - Checked against the frozen snapshot and the v1.3 training-label copy `49ee0874...`.
7. **The device check** (gap in «Sentiment selection only on complete OOF...»): implemented in `af19882`, before any sentiment run.
   - The fold part records the device. Resuming on another device, or from a part without a recorded device, refuses.
   - The OOF file records `fold_devices`. `select` refuses a candidate whose folds were computed on more than one device or without a recorded device.
   - Tests in `tests/test_sentiment_run.py`: U4, U5 and U8, which failed on the old code first.
     - Mutants «продолжение не сверяет устройство» and «select не сверяет устройства фолдов»: both caught.
     - The file: PASS 39 in both modes.
   - **Full suite** with `SP_FULL_RUN=1`, 2026-10-29 01:02-01:50:
     - pytest: PASS 3,100, FAIL 2, NOT RUN 0;
     - script mode: PASS 3,100, FAIL 2, NOT RUN 0.
     - The two failures are the known pair of the paper build: `test_paper_refs.py` D7 and V1 (`lazarsfeld1944`).

## Share-check decision: how the author decided; what the α variant can show; option (iii) reproduction; paper-reference tests (2026-10-29)

Recorded before any daily series is built and before any sentiment result exists.

**1. How the author decided.**
- The author made the share-check decision by delegating it to a pre-specified comparison.
- The general instruction to choose by comparison was given on 2026-10-28 (the author's dating; the first commit made under it, `20d913a`, is at 2026-10-29 00:15 +05:00).
- The criteria for this decision were set in the author's instruction of 2026-10-29, before the comparison was run:
  - the hard constraints;
  - then literal compliance with the quoted consequence;
  - then consistency with the W check;
  - then earliest finish;
  - the share-check result of an option is not a criterion.
- The comparison was then run and recorded in `6649ac8`. This is how «no series is built until the author decides» was fulfilled.

**2. What the α variant can change** (read-only, from `scripts/sentiment_series.py` and, where the code does not exist yet, from `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`). Every place where the level of p enters:

| place | source | can α change it? |
|---|---|---|
| p-weighted series S = Σp*S / Σp per layer-period: main and the variants `ru_only`, `gov_three_bodies`, `weekly`, `no_coordinated`, `host:<group>` | `weights_of`, `layer_series` | **yes** (below) |
| Σp per period (`<series>_sum_w`) | `layer_series` | yes; a descriptive column, not a regressor |
| empty periods (Σp = 0) and the S_gov carry-forward | `layer_series`, `carry_forward` | no: p′ = 0 exactly when p = 0 |
| document counts (`<series>_n_docs`) | `layer_series` | no: they do not depend on p |
| range check p ∈ [0, 1] | `check_docs` | no |
| hard-threshold series, weight 1{p >= 0.1861} | `weights_of(threshold)`, `build_all` | **no** (below) |
| deconvolution ((1 - b)*R_p - (1 - a)*R_{1-p}) / (a - b), a = Σp² / Σp, b = Σp(1 - p) / Σ(1 - p): the series the chain-test decisions use | specification §7 (b) and §11; not in `sentiment_series.py` yet | **yes**, through R_p, R_{1-p}, a and b. Deconvolution assumes calibrated p; under α it assumes that p′ is calibrated. The gap a - b changes too, and with it the noise, which grows as 1/(a - b) |
| off-topic control p < 0.05 ((d), (d′)); high-precision threshold p >= 0.7 ((c)) | specification §7: variants compared, not selected | membership changes if the cut stays at 0.05 or 0.7 on p′; it does not change if the cut is mapped like the hard threshold |
| Kish effective count (Σp)² / Σp² | specification §5-§6, noise diagnostics | yes; diagnostic only |
| provenance check of the scores | `relevance_meta`, `META_KEYS` | not a level effect. The code reads only the keys `relevance_v1`, `relevance_final` and `relevance_v0`, so the α series needs a code change for its own key before it can be built |

- **The hard-threshold series is unchanged by α.** The mapped thresholds σ(logit 0.1861 + α_layer) select the same documents (checked on all v5 documents of the window: identical sets in every layer). So α adds no check there. The hard-threshold series itself remains a separate check of thresholding against p-weighting.
- **In the p-weighted series α is not a common factor.**
  - p′/p ~ e^α for low p and tends to 1 for high p, so normalising by Σp′ does not cancel it.
  - It scales the weight of low-p documents by about e^α and leaves high-p documents almost unchanged. It thus shifts weight between likely off-topic and likely on-topic documents.
  - Each layer has its own α, and each layer's series changes only by its own α.

Weight shares, read-only from the scored v5. All 283,093 documents of the window, no sentiment needed. Below the threshold: p < 0.1861 for raw p, p′ below the mapped threshold for p′ (the same documents).

| layer | documents | below the threshold | share of Σp from documents below: raw p -> p′ | per-day median (IQR): raw p -> p′ | p′/p at p = 0.01 / 0.1861 / 0.5 / 0.9 (e^α) |
|---|---:|---:|---|---|---|
| government | 26,977 | 16,506 (61.2 %) | 0.131 -> 0.126 | 0.151 (0.093-0.225) -> 0.146 (0.089-0.218) | 0.93 / 0.95 / 0.97 / 0.99 (0.93) |
| blogger | 44,374 | 18,716 (42.2 %) | 0.075 -> 0.063 | 0.072 (0.060-0.119) -> 0.061 (0.050-0.102) | 0.74 / 0.78 / 0.85 / 0.97 (0.74) |
| mass | 211,742 | 167,583 (79.1 %) | 0.301 -> 0.342 | 0.310 (0.269-0.382) -> 0.350 (0.308-0.426) | 1.39 / 1.30 / 1.16 / 1.03 (1.39) |

- Mean p over the window's documents, raw -> p′: government 0.2775 -> 0.2708, blogger 0.3898 -> 0.3523, mass 0.1579 -> 0.1873.

**What the α variant can and cannot show.**
- **It can show** how sensitive the p-weighted and the deconvolution series are to one per-layer calibration-in-the-large shift: the shift that makes each layer's frame mean equal its W reference share.
  - In the mass layer, the share of Σp from below-threshold documents rises from 30.1 % to 34.2 %.
  - In the blogger layer, it falls from 7.5 % to 6.3 %.
  - In the government layer, it barely moves (13.1 % -> 12.6 %).
- **It cannot show:**
  - anything about thresholding, because the hard-threshold series is identical under α;
  - whether p is calibrated, because α is fitted to the point estimate of the W reference share, which has its own CI;
  - miscalibration inside a layer (the slope, the keyword-rejected region) or ranking errors, because α keeps the order of documents;
  - errors of the sentiment model.
- **Agreement between the main and the α series is reported only as insensitivity to this per-layer intercept shift**, not as a validation of p or of the series.

**3. Option (iii): would retraining reproduce the validated fold models?**
- The M2 training is seeded and runs on CPU: `torch.manual_seed(42)` and a numpy generator seeded 42 (`relevance_bilstm.SEED`), 4 torch threads. The inputs are pinned (v5, labels, tokenizer revision).
- **Recorded evidence.** The final training at `fd191b9` reproduced the first-epoch validation loss of CV fold 0 with |Δ| = 0.0 (tolerance 1e-4) on the same Windows machine (`logs/relevance_v1/final_model.json`, `checks.cv_fold_reproduction`).
- **Not verified:** the full training of a fold (all epochs, early stopping, threshold, Platt map, fixed-sample scores). `torch.use_deterministic_algorithms` is not set.
- **So reproduction on the recorded machine is likely but unproven.**
  - A retrained fold model counts as the validated one only if its epoch history, threshold, Platt map and fixed-sample scores equal the stored part. Otherwise it is a new model that W did not check.
  - On another machine (the Mac), exact reproduction is not expected.
- Added to the reasons for (iii) in the comparison of `6649ac8`.

**4. Article wording: the limitation of the relevance weights** is item 5 of «Article wording: agreement, the v1.3 recheck and the chain test».

**5. Paper-reference tests D7 and V1** (`tests/test_paper_refs.py`; code of the paper build).
- **D7** (group D, record parsing):
  - Input: `paper_refs.derive("openlibrary", ...)` on an Open Library edition whose `by_statement` is «by Paul F. Lazarsfeld, Bernard Berelson [and] Hazel Gaudet.» (OL15419008M, *The People's Choice*, 1944).
  - Expected: three authors without brackets (Lazarsfeld, Berelson, Gaudet).
  - Got: «Bernard Berelson» / «[» and «] Hazel» / «Gaudet».
- **V1** (group V, the live table `paper/references.json`):
  - Every confirmed field of every entry must equal the value re-derived from its saved record.
  - For `lazarsfeld1944` the recorded authors (Lazarsfeld, Berelson, Gaudet) differ from what the same parser re-derives.
- Both fail on one defect: the parser does not handle «[and]» in an Open Library `by_statement`.
- **Both must pass before the article is submitted.** No fix now.

## Deconvolution in production and the α key; what the chain-test size result covers (2026-10-29)

Done before any sentiment result exists.

**1. The main input to the chain test**, verbatim (`docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`, «Chain simulation: design», committed in `8677fe7`):
> *1. Equations.* The S_blog and S_mass rows of a VAR(7), estimated by OLS equation by equation. Both use the same regressors: a constant and lags 1-7 of S_gov, S_blog and S_mass. HC3; deconvolution series; 267 rows at T = 274.

> - **Measurement as in the blogger grid:** v5 documents (day, layer, p, keyword_pass); `doc_series_mood` with mood ρ = 0.8 (SD and episodes of the dilution grid); m = 1; calibration q = p or the v0 pattern. Plain and deconvolution series from the same documents; the decisions use the deconvolution series, and the plain series is reported.

**2. The estimator in the chain simulation** (`95f6f91`).
- **Where:** `tests/test_sentiment_estimate.py`, `doc_series_mood`, unchanged since `95f6f91`. `tests/_chain_mc.py` -> `replicate` passes its output `deconv` to `chain_tests`.
- **How**, per layer-day (key = layer*T + day, `np.bincount`):
  - a = Σp² / Σp;
  - b = (Σp - Σp²) / Σ(1 - p);
  - R_p = Σp*S / Σp;
  - R_{1-p} = Σ(1 - p)*S / Σ(1 - p);
  - deconvolution = ((1 - b)*R_p - (1 - a)*R_{1-p}) / (a - b).
- **a and b are computed from p under the assumption that p is calibrated** (P(on-topic | p) = p). The simulation does not use the true values here: `a_true` is computed and reported, not used.

| input | class | real-data source |
|---|---|---|
| p per document | (1) observable | `p_on_topic` of the scored v5: key `relevance_v1` (main) or `relevance_v1_alpha` (α) |
| S per document | (1) observable | the sentiment score P(+1) - P(-1), needed for every v5 document |
| layer, day | (1) observable | v5 `actor_type`, `local_day` |
| a, b, R_p, R_{1-p} | computed from (1) | the same formulas |
| the calibration of p, which a and b assume | (2) estimable from labelled documents | out-of-sample only for the five fold models (their OOF predictions on W: calibration in the large and slope). For the final scoring model only in-sample: the W documents are its training units |
| q (true on-topic probability), on-topic status, μ_layer, σ_layer, the signal, the mood | (3) DGP only | used to generate the documents, not by the estimator |

- **No input of the estimator is of type (3).** So nothing stops the work.
- The simulation used no true DGP value where real data must use an estimate. Its size result does include the estimation of a and b from p, but under the calibration that the DGP builds in (next point).

**3. Calibration in the chain-grid DGP.**
- On-topic status is drawn as Bernoulli(q): `on = rng.random(n) < q`.
- q = p in the «calibrated» cells, so p is calibrated by construction there. In the «v0 pattern» cells, q = 0.675*p for keyword-rejected documents and q = p elsewhere.
- **The size result (P2 <= 0.046) holds for these two calibration scenarios only.**
- On real data calibration is not established:
  - the mass-layer share check failed;
  - the scoring model differs from the W-validated fold models (`6649ac8`).
- **The α variant checks only one form of miscalibration:** a per-layer shift of the mean (calibration in the large). It does not check the calibration slope (over- or under-confidence), to which a - b is also sensitive.
- **Calibration slope, already computed:** record E of «Decisions of 2026-10-22» (`c2c1bfe`), quoted:
  > - definition: b in logit P(on-topic) = a + b*logit(p) on the same out-of-fold W predictions, design-weighted logistic regression;
  > - same bootstrap, B = 1000, seed 42;
  > - code `b30d1e0`; file `logs/relevance_v1/w_check_slope.json`, SHA-256 `e3d31036...`.

  | | slope [95 % CI] |
  |---|---|
  | all | 1.069 [0.957, 1.197] |
  | government | 1.093 [0.847, 1.578] |
  | blogger | 1.042 [0.874, 1.266] |
  | mass | 1.124 [0.967, 1.320] |

  - These are slopes of the fold models' OOF predictions on W, not of the final scoring model. They are a post-hoc description; no decision depends on them.
  - **Finding:** the summary file exists in a separate worktree (SHA-256 `e3d31036...`, equal to the record), but not in the main tree's `logs/relevance_v1/`. It was not copied.

**4. The simulation's estimator against the specification** (§7 (b): a = Σp²/Σp, b = Σp(1 - p)/Σ(1 - p), the same formula):

| difference | class |
|---|---|
| b computed as (Σp - Σp²)/Σ(1 - p), not as Σp(1 - p)/Σ(1 - p) | notational; numerically irrelevant (the same quantity up to rounding). Production uses the simulation's form |
| empty layer-days: the grid's inputs have none and no guard; production gives NaN for an empty period, `build_all` carries S_gov, and a flag marks degenerate periods | numerically irrelevant: v5 has no empty layer-day under v0, v1 or α (checked) |
| production also reports a, b and a - b | numerically irrelevant (extra columns) |
| **p of relevance v0 in the grid** (`all_documents_v5_scored.parquet`, key `relevance_v0`), p of v1 in production | **substantive.** The size result P2 <= 0.046 is for the v0 distribution of p. The note of 2026-10-13 (§7) requires (b)'s conclusions to be recomputed with the final relevance classifier before (b) is chosen. Minimum a - b per layer-day under v1: 0.123 / 0.158 / 0.135, against 0.168 / 0.198 / 0.178 under v0 (medians 0.474 / 0.451 / 0.366 against 0.432 / 0.437 / 0.345). **Open for the author:** rerun the chain grid with v1 p (~ 3.2 h of compute plus an input-path change), or record this as a limitation |
| S: Gaussian and unbounded in the grid, a bounded model score in production | substantive for how far the size result applies; not a difference of the estimator |

- **No difference in the estimator itself is substantive, so no deviation from the recorded specification is recorded for it.**

**5. Implementation** (`9b7062e`).
- **Production deconvolution reimplements the simulation's estimator in the same operations and order** (`sentiment_series.deconvolution`, `deconvolution_series`); `build_all` builds it as the variant `deconvolution`.
  - An import is impossible: the estimator is inside `doc_series_mood`, a test function that also generates the documents.
  - The recorded size result holds only for this estimator.
- **Test R9** (`tests/test_sentiment_series.py`):
  - the reference function's source equals the `95f6f91` version, read from git;
  - data: the chain DGP with fixed seeds (cell N2, shape L1, v0 pattern), 12,000 documents, 274 days;
  - the production deconvolution and a - b equal the simulation's **bitwise** in all three layers.
  - Read-only cross-check on real data: under v0 p, production gives minimum a - b of 0.168 / 0.198 / 0.178, the recorded 0.17 / 0.20 / 0.18.
- **The α key** `relevance_v1_alpha` is in `META_KEYS`.
  - `write_alpha_scores` writes α scores only under it: a new file with `doc_id`, `actor_type` and `p_on_topic` as float64. The source is unchanged.
  - `relevance_meta` refuses a file holding more than one score key.
  - `relevance_provenance` refuses α calibration under any other key, and any other scores under the α key.
  - `build_all` takes the per-layer thresholds for α scores only.
  - Test R10, with D1 for degenerate inputs.
- **Failing first:** before the code, 8 checks failed:
  - `deconvolution_series` missing (R9, D1);
  - the α key missing from `META_KEYS`;
  - `write_alpha_scores` missing;
  - the anchors of the four mutants absent.
- **After the code:**
  - the file passes in both modes (PASS 83);
  - four mutants are caught: «знаменатель b = Σp», «веса R_{1-p} = p», «смесь ключей не отклоняется», «α пишется под ключом v1»;
  - the R5 check of the variant list was updated, because `deconvolution` was added.
- **Full suite** `SP_FULL_RUN=1`, 2026-10-29 03:01-03:41: pytest PASS 3,138, FAIL 2, NOT RUN 0; script mode the same. The two failures are the known pair `test_paper_refs.py` D7 and V1.

**6. The α variant is a sensitivity check mainly for the deconvolution series**, not only for the p-weighted series.
- α changes a and b. That moves the deconvolution's calibration assumption, and its noise, which grows as 1/(a - b).
- Minimum a - b per layer-day under α: 0.121 / 0.154 / 0.144 (v1: 0.123 / 0.158 / 0.135).

**7. Updated timeline to the chain-test results.**
- The deconvolution and the α key were coded and tested on 2026-10-29 (about 1.5 h, plus the 40-minute full suite), before any run. They do not move the finish.
- **Code found missing on the critical path** (read-only, 2026-10-29):

  | item | estimate |
  |---|---|
  | the chain test in production: `chain_tests` (P1, P2, D, IUT, Holm, delta method, CBB) exists only in `tests/test_sentiment_estimate.py`; port it with a reproduction test like R9 | 0.5-1 day |
  | sentiment final training and v5 scoring: `sentiment_run.py` has only `cv`, `dry-run` and `select` | ~ 1 day |
  | the series build command: sentiment scores + p (v1 or α) + v5 columns -> `build_all`, including writing the α file | 2-4 h |
  | the `coordinated` column, required by `build_all`: its rule is «Status: proposal» (`docs/COORDINATION_SIGNALS_2026-09-29.md`); the parameters must be fixed in the specification before any regression, then coded, or the author drops the variant | author + ~ 0.5 day |
  | the answer on rerunning the chain grid with v1 p (point 4) | ~ 3.2 h of compute if yes |

- **Constraint:** `select` refuses OOF files from different commits. So no commit to `scripts/` may land between the five CV runs. The code above is written in a worktree and merged before the CV starts or after all five CV runs.
- **New expected finish**, if runs start on 2026-10-30, the decisions above come by then, the code is written in parallel with the CV, and nothing is rerun:
  - a linear model or BiLSTM selected: ~ 2026-11-02 (was ~ 11-01);
  - a transformer selected: ~ 2026-11-03 to 11-04 (was ~ 11-02 to 11-03).
- The shift of about one day comes from the sentiment final-training and scoring code, which the scoring step needs right after the CV.

## Chain grid rerun on relevance v1 and added calibration cells: consequences fixed before the run (2026-10-29)

Recorded before the rerun's code is written and before any smoke or full run. Nothing in this section is chosen after a result.

**1. The records that govern the rerun**, verbatim.
- `SENTIMENT_MODEL_DESIGN_2026-10-11.md` §11, «Deconvolution (b) and the final relevance classifier (record; author's note of 2026-10-13)»:
  > The noise of (b) grows as 1/(a - b), and a and b depend only on p, i.e. on the separation of the relevance classifier. Its bias under miscalibration depends on that classifier's calibration (k above). Every conclusion about (b) in this section was computed with the v0 weights: the gap a - b, the size, the power, the bias and the v0 cells. Each must be recomputed with the final relevance classifier before (b) is chosen or rejected. The expectations set before the run stay as written; the missed a - b expectation stays a dated addendum.
- The same file, «Chain simulation: design» (`8677fe7`), *6. Decision rule*:
  > - **R1, chain size.**
  >   - Criterion: the chain's rejection rate <= 0.075 in every chain-null cell (N0, N1, N2, N1f, N2f x 4 shapes x both calibrations: 40 cells).
  >   - Also the component sizes <= 0.075 where the other path is nonzero: P2 in N2 and N2f, P1 in N1 and N1f. There the chain's size approaches the component's as the other path's power grows; Berger's bound is reached only in that limit.
  >   - Pass -> the chain test stands as specified.
  >   - Fail -> the test is not changed (no re-selection after seeing the results). The maximum size, its cell and its component are reported as a limitation wherever the chain result is stated.
  > - **R2, direct test.** Size <= 0.075 in the M cells (both calibrations) -> it enters the Holm family as specified; otherwise it is a limitation, as in R1.
  >
  > [...]
  >
  > - **R6, re-application.** If the specification later selects another series construction, R1 and R2 are re-applied on that series before finalizing (as rule 5 of the blogger test).
  > - **R7, thresholds.** 0.075 with an MCSE of about 0.007 at R = 1,000. A size of exactly 0.075 passes (<=, with a 10⁻¹² tolerance), as in E17.
- The path-2 size as reported (`4d7f650`, reconciled in `c338e2e`): the maximum P2 rate over the 32 path-2-null cells (N0, N2, N2f, N2f6 x 4 shapes x 2 calibrations), 0.046 on v0 p.

**2. Consequence for the rerun of the recorded cells.**
- **A consequence is recorded** for the chain test: R1-R2 above. The rerun is the recorded grid with one input changed, so R1-R2 apply to it mechanically and unchanged. A failure leaves the test unchanged; the maximum size, its cell and its component are reported as a limitation wherever the chain result is stated.
- **Not recorded:** what a failure on v1 p means for «before (b) is chosen or rejected» in the note of 2026-10-13. Options:

  | option | chosen before the rerun (hard) | literal compliance | validity of the reported path-2 result | finish |
  |---|---|---|---|---|
  | (i) (b) kept; a failure has the R1-R2 consequence only | yes (this record) | **yes:** R1, «the test is not changed (no re-selection after seeing the results)» | the maximum size is stated wherever the chain result is | no extra work |
  | (ii) (b) kept; on a failure the chain result is stated as not size-controlled on v1 p | yes | no: it replaces R1's recorded consequence | higher | no extra work |
  | (iii) (b) rejected on a failure; another construction chosen, R1-R2 re-applied (R6) | yes | no: a re-selection after seeing the results, which R1 excludes. No other construction has chain-grid cells, and the plain series already fails R1 on v0 p (P2 up to 0.28) | unknown until a new grid runs | a new grid and its code |

- **Chosen: (i).** It is the only literal option, so validity and finish are not reached.
- The rerun supplies the v1 recomputation of size, power, product bias and the v0-pattern cells that the note of 2026-10-13 requires. The gap a - b on v1 is in the previous record (its point 4).
- A size failure on v1 does not by itself reject (b).

**3. Added cells.** They are additions to the recorded grid and do not enter R1-R2, as the stress cells do not.
- **Where:** the 16 path-2-null configuration x shape cells of the recorded grid, N0, N2, N2f and N2f6 x L1, L5, U, G. This is the set over which the path-2 size was reported (`4d7f650`).
- **As in the recorded grid:** `dgp_chain`, the mood (ρ = 0.8), m = 1, N_Z = 5,000, `doc_series_mood`, `chain_tests` on the deconvolution series, seeds 9000-9999, R = 1,000 per cell.
- **Without the CBB**, as in Part B. The test decisions do not depend on it: the CBB has its own random stream (`_chain_length_mc`, C3), and the product is descriptive (R4).
- **p** is `p_on_topic` of relevance v1 (`all_documents_v5_scored_v1.parquet`, SHA-256 `447a71c0...`, record of 2026-10-23).
- α_layer is the shift fixed in `6649ac8`: government −0.0691, blogger −0.2978, mass +0.3297.
- β_layer are the bounds of the 95 % CI of the calibration slope (record E, `c2c1bfe`), with three decimals as recorded.
- q applies to every document of the layer.

  | scenario | estimator's p | truth q = P(on-topic) |
  |---|---|---|
  | (a) mean shift | raw p | σ(logit p + α_layer) |
  | (b) slope, lower bound | raw p | σ(β_layer * logit p), β = 0.847 / 0.874 / 0.967 (government / blogger / mass) |
  | (b) slope, upper bound | raw p | σ(β_layer * logit p), β = 1.578 / 1.266 / 1.320 |
  | (c) α estimator, raw truth | p′ = σ(logit p + α_layer) | p |
  | (d) α estimator, α truth | p′ | p′ |

- 5 scenarios x 16 cells = 80 cells, 80,000 replications.
- **Size of a scenario:** the P2 rejection rate in each of its 16 cells. The scenario **holds size** if P2 <= 0.075 in all 16 (R7, the same tolerance).
- The chain rate in the same cells and P1 in N0 are reported next to it. All rates are reported, whatever they are.

**4. Consequences for the added cells.** Options for a scenario that does not hold size:

| option | for | literal compliance | validity of the reported path-2 result |
|---|---|---|---|
| (0) reported only, like the stress cells | (a), (b) | yes: changes neither the test nor its inputs | the result is stated without qualification, although its size is not controlled under a measured calibration |
| (1) a limitation of the path-2 result only | (a), (b) | yes | the result is stated as a level-0.05 test, with a caveat |
| (2) the path-2 result is stated as not size-controlled under that calibration | (a), (b) | yes | **highest:** it states exactly what the cells show |
| (3) p′ (α) as the relevance input of the main deconvolution series; admissible only if (c) and (d) both hold size | (a) | **no:** the main input is raw p v1 and α is the robustness variant (`6649ac8`, option (i)) | would restore size under (a) if (c) and (d) hold |

- Hard constraint, chosen before the run: met by every option, through this record.
- **Chosen for (a): option (2).**
  - Options (0)-(2) are equally literal: the added cells are outside R1-R2, and none of the three changes the test or its inputs.
  - Option (3) is not literal.
  - Among (0)-(2), (2) gives the most valid statement. The finish is the same for all (no extra compute).
- **Chosen for (b): option (2)**, by the same comparison. The statement names the bound («if the calibration slope is at the lower (upper) bound of its 95 % CI»), because the bounds are not point estimates.
- **The statement:** wherever the path-2 result is stated, it is stated as not size-controlled under that calibration, with the maximum P2 rate, its cell and the scenario.
  - The chain result requires the path-2 rejection. Where the chain rate in such a cell also exceeds 0.075, the chain result carries the same statement.
- (c) and (d) have no consequence of their own: they are the condition of option (3), which is not chosen. They are reported.
- A scenario that holds size is reported, and nothing else follows.
- **Asymmetry, recorded:** a failure in a recorded cell keeps R1's wording (a limitation), while a failure in an added cell is stated as «not size-controlled». This follows from the order of the criteria: literal compliance comes before validity.

**5. Code and inputs** (written after this record, tests first).
- A new script `tests/_chain_v1_mc.py`. `tests/_chain_mc.py` and `tests/test_sentiment_estimate.py` are not changed: the grid code is unchanged since `95f6f91`. The recorded cells run through `_chain_mc.replicate` itself.
- **Only p changes.**
  - Days, layers and `keyword_pass` come from the v0 file, as recorded.
  - v1 p is attached by `doc_id`. Both files hold the same 283,093 documents in the same order (checked).
  - The «v0 pattern» cells keep their recorded definition (q = 0.675*p for keyword-rejected documents), now with v1 p.
- **Labels pinned to `95f6f91`** (gold `c25bb1e5...`, rejection sample `ae541557...`), as in `_chain_length_mc`.
  - The v1.3 recheck changed the working label files, which would change μ and σ.
  - The input summary must equal `chain.json`'s: documents, layers, μ, σ², labelled documents, keyword-pass share.
- **Reproduction guard,** before the cells: two recorded cells on v0 p (N2, L1, both calibrations), 1,000 replications each, must equal `chain.json` (`86e44caf...`) exactly in every rate of both series. Otherwise the run stops.

**6. Runtime and machine** (estimate, stated before the run).
- Recorded cells: 76, measured at 3.2 h on 2026-10-19 (`95f6f91`).
- Added cells: 80 x 1,000 x ~ 0.138 s (the Part B smoke rate, no CBB) ~ 3.1 h. The reproduction guard ~ 6 min.
- The two sets run as two parallel processes: ~ 3.5-4.5 h of wall time (estimate). A smoke run measures the rate before the full run.
- **Machine:** the Windows laptop (Intel Core i5-8250U, 4 cores / 8 threads), from a clean worktree at the run commit, with the data files hard-linked.
  - No sentiment CV is running. Its machine is not chosen yet: the Mac benchmark has not run.
  - The grid is planned to finish on 2026-10-29, before the first CV run (planned for 2026-10-30).
  - Its results are recorded and committed before any sentiment result.

**7. Smoke run before the full run** (5 replications per cell, both sets in parallel; the code is in the same commit as this point).
- Recorded cells: 0.174 s per replication, projected 3.67 h at 1,000. Added cells: 0.168 s, projected 3.72 h.
- With the guard (~ 7 min), the full run is expected to take ~ 3.9 h of wall time, on the machine of point 6.
- The input summary equals `chain.json`'s: 283,093 documents, 233 labelled, keyword-pass share 0.3094. v1 p has the v0 document order and no empty value.
- Tests `tests/test_chain_v1_mc.py`: failing first (the module did not exist), then 38 checks pass in both modes, 7 mutants caught.

## The `coordinated` flag: parameters fixed and timing chosen by comparison (2026-10-29, before any sentiment result)

No sentiment CV, dry run or scoring has run (`logs/sentiment_v1/` does not exist), so no sentiment result has been seen.

**1. The proposal, verbatim** (`docs/COORDINATION_SIGNALS_2026-09-29.md`, «Proposed flagging rule», `b2ea2b4`):

> **Rule.** A comment is flagged when it belongs to a **cluster of near-duplicate comments posted by at least 3 distinct accounts within 24 hours**. In detail:
>
> 1. **Normalise** the text: lower-case it; remove URLs, @mentions, digits, punctuation and emoji; collapse whitespace. Only comments of at least **30 normalised characters** take part, because short stock replies («Согласен полностью») repeat across accounts naturally.
> 2. **Link** two comments when their character-5-gram Jaccard similarity is at least **0.8**. A cluster is a connected component of such links.
> 3. **Flag** every comment inside any **24-hour** window of the cluster that holds comments from at least **3 distinct accounts**.
>
> **Implementation.** MinHash (64 permutations, 16 bands x 4 rows, seed 20260929) proposes candidate pairs, and every pair is checked by exact Jaccard similarity. In a bucket of more than 200 texts, each text is compared with the first one only.
>
> **Status: proposal.** The parameters are to be fixed in the pipeline specification before any regression is run. How flagged comments are then treated (excluded, down-weighted, or used for a with/without robustness run) is part of that decision.

- **The planned robustness set** (`scripts/sentiment_series.py`, `249ed16`) holds the variant `no_coordinated`: the three series without the flagged comments. `build_all` refuses to build without the `coordinated` column, so the variant is never dropped silently.

**2. Options.**

| option | parameters fixed before any sentiment result, as written (hard) | does not delay the main chain test | keeps the planned robustness set complete | finish |
|---|---|---|---|---|
| (A) fix them now; implement after the main chain result | yes | yes. `build_all` requires the column, so the main build needs a code change to run without it | yes, later | the variant comes after the chain result |
| **(B) fix them now; implement before the main chain test** | yes | **yes:** about 0.5 day of code and tests, written while the chain grid and the sentiment CV run (>= 19 h of CV compute); the rule itself runs in minutes on the 211,742 comments | yes | **earliest:** the variant is built with the main series |
| (C) drop `no_coordinated` (a change to the planned robustness set) | yes (no parameters) | yes | **no** | earliest, but the set is incomplete |

- **Chosen: (B).**
  - All three options meet the hard constraint and do not delay the main chain test.
  - (C) does not keep the robustness set complete.
  - Between (A) and (B), (B) finishes first and needs no change to `build_all`.
- **Rejected:**
  - (A): later, for no gain;
  - (C): breaks the planned robustness set.
- The main series and the chain test do not depend on the flag: only the variant excludes flagged comments. If the code is late, the main chain test does not wait for it.

**3. The fixed specification** (the proposal as written; nothing tuned on data).
- **Domain:** every comment of v5 (`source` = `telegram_comment`, layer mass: 211,742). Account = `user_hash` (in `raw_metadata`). Time = `date` (UTC).
- **Normalisation:** lower-case; remove URLs, @mentions, digits, punctuation and emoji; collapse whitespace. Comments with fewer than 30 normalised characters take no part.
- **Link:** character-5-gram Jaccard >= 0.8 on the normalised text. A cluster is a connected component.
- **Flag:** every comment inside any 24-hour window of its cluster that holds comments of >= 3 distinct accounts.
- **Candidates:** MinHash, 64 permutations, 16 bands x 4 rows, seed 20260929. Every candidate pair is checked by exact Jaccard. In a bucket of more than 200 texts, each text is compared with the first one only.
- **Treatment:** the with/without robustness run, which is one of the three treatments the proposal names and the one the planned robustness set holds.
  - The main series keep the flagged comments.
  - The variant `no_coordinated` excludes them.
  - Neither exclusion from the main series nor down-weighting is chosen. Both would change the main analysis, which no record plans.
- **Reading of «any 24-hour window»** (implementation; the proposal does not say): windows start at a comment of the cluster and are closed, so t_j - t_i <= 24 h. Every qualifying window can be shifted to start at its earliest comment, so this covers every window.
- **Implementation details the proposal leaves open** (none of them is a parameter of the rule; they affect only which candidate pairs MinHash proposes):
  - the hash of a 5-gram;
  - the permutation family;
  - which characters count as emoji and punctuation (Unicode categories).
  - They are fixed in the code before it runs on the corpus.
- The flag is computed from v5 comments only; no sentiment score enters it.

## Remaining code and the sentiment CV: when it is merged (2026-10-29, before the first sentiment run)

**Correction to point 7 of «Deconvolution in production and the α key» (2026-10-29).** That point says no commit to `scripts/` may land between the five CV runs. The check is stricter.
- `select` compares `run_identity.git_commit`, the HEAD commit of the checkout that ran each candidate (`select_command`, quoted in the record «Sentiment selection only on complete OOF»).
- Any commit in that checkout between the runs makes `select` refuse, including a commit of records only.
- So the five CV runs run from one checkout pinned to one commit: a dedicated worktree on Windows, or the Mac clone. Records are committed elsewhere.

**The code in question:**
- the chain test in production;
- final training and v5 scoring;
- the series build command;
- the `coordinated` flag (option (B) of the previous record).

**Options.**

| option | `select`'s single-commit check never bypassed (hard) | finish |
|---|---|---|
| **(1) merge before the first CV run** | **yes:** CV, final training and scoring run at one commit | **earliest:** final training starts right after `select`, at the OOF commit. `sentiment_cv.py` can be refactored so that the CV and the final training call the same per-fold functions, and the dry run exercises them before any CV |
| (2) write in a worktree on the machine not running the CV; merge after all five CV runs | yes | the same or ~ 40 min later (merge and full suite before the final training, unless merged during the CV). `sentiment_cv.py` cannot change after the CV commit, so the final training re-implements the per-fold steps around the same lower-level functions, and needs a check that the CV code is unchanged |
| (3) merge between CV runs into the CV checkout | **no:** OOF files of different commits; `select` refuses, and passing it would need a bypass | - |

- **Chosen: (1).**
  - (3) fails the hard constraint.
  - (1) is the earliest. It needs the code and the full suite done before the first CV run: expected on 2026-10-29. The CV is planned for 2026-10-30, after the dry run and the Mac benchmark.
- **If the code is not ready** when the primary annotator starts the first CV run, the author decides between waiting and (2). Under (2), `sentiment_cv.py` stays as it was, which costs ~ 2 h of rework.
- **Provenance of the final training and scoring** (part of the code):
  - `final` and `score` refuse unless every `scripts/` module the CV imports is byte-identical at HEAD and at the OOF commit (`git diff`);
  - the code must be clean;
  - the machine and the device must equal the OOF's.
  - So a later fix to the series, chain or flag code does not invalidate the CV. Any change to the training code does: then all five candidates are rerun, as the rule of 2026-10-29 says.
- **Where it is written:** in the main tree on Windows.
  - No CV is running, and no CV machine is chosen.
  - The chain grid runs in its own worktree (`sp_worktrees/chain_v1`, `0bb0bdb`), which the main tree does not touch.

## Amendment to `3053893`: the (a) consequence re-compared on the set criteria; cells (c) and (d); the source of 0.075 (2026-10-29, 06:25 +05:00)

**What had been read when this was recorded.**
- No output of the running grid had been read: no log line and no summary of the full run started from `0bb0bdb`.
- Of the smoke run (5 replications per cell, on v1 p, after `3053893` and before the full run), the last line of each log was seen. That is one cell per set:
  - `N2f6_G_v0_pattern`: chain 0/5, P1 1/5, P2 0/5, D 1/5;
  - `N2f6_G_d_alpha`: chain 0/5, P1 1/5, P2 0/5, D 0/5.
- Also seen were the input fields of the smoke summaries: documents, labelled documents, keyword-pass share, mean p and mean q by layer.
- No other rate was seen.

**1. Why the (a) consequence is re-compared.**
- `3053893` (point 4) rejected option (3), p′ as the relevance input of the main deconvolution series, as «not literal», citing `6649ac8`.
- The set criteria of this decision are:
  - chosen before the run (hard);
  - literal compliance with the note of 2026-10-13;
  - validity of the reported path-2 result;
  - earliest finish.
- `6649ac8` is not among them, and it was made without any evidence on size under miscalibration. A conditional rule recorded before the grid results extends it rather than contradicts it.
- The comparison below uses the set criteria only.

**2. Options for (a)** (the scenario «estimator on raw p, truth σ(logit p + α)»).

| option | chosen before the run (hard) | literal compliance with the note of 2026-10-13 | validity of the reported path-2 result | finish |
|---|---|---|---|---|
| (0) reported only, like the stress cells | yes | yes | lowest: the result is stated without qualification even if size fails under (a) | equal |
| (1) a limitation of the path-2 result only | yes | yes | the result stays a level-0.05 claim, with a caveat | equal |
| (2) the path-2 result stated as not size-controlled under that calibration (`3053893`) | yes | yes | states exactly what (a) shows | equal |
| **(3c) the conditional rule below** | yes | **yes** | **highest:** equal to (2) in every outcome, except when (a) fails and (c) and (d) both hold. Then the decision series is size-controlled under both simulated calibrations (raw truth and α truth), instead of being stated as not size-controlled | **equal:** the α file and the α series are built anyway as the robustness variant; no extra compute |

- Literal compliance: the note of 2026-10-13 requires the conclusions about (b) to be recomputed with the final classifier before (b) is chosen or rejected. The rerun is that recomputation. No option chooses or rejects (b), so all four comply.
- **Chosen: (3c).**
  - It replaces the choice for (a) in `3053893`, point 4.
  - The consequence for (b), the slope cells, is unchanged: option (2).

**3. The rule (3c)**, applied mechanically once the grid is done.
- «Holds size» is as defined in `3053893`, point 3: P2 <= 0.075 in all 16 cells of the scenario.
- **(a) holds size:** raw p stays the relevance input of the main deconvolution series. (c) and (d) are reported only.
- **(a) fails, and (c) and (d) both hold size:** p′ = σ(logit p + α_layer), with the `6649ac8` values, becomes the relevance input of the main deconvolution series. Raw p is reported as robustness.
  - Scope: only the deconvolution series on which the chain test decides. The other series keep raw p as main (`6649ac8`).
  - In practice: the chain-test decisions come from `logs/series_v1_alpha/deconvolution.parquet`; the run on `logs/series_v1/` is reported as robustness.
  - **The switch is justified by size control only.** Cells (c) and (d) are null cells (path 2 = 0), so the power of the p′ estimator was not simulated.
- **(a) fails, and (c) or (d) fails:** the consequence of `3053893` stands. The path-2 result is stated as not size-controlled under the α-shift calibration, with the maximum P2 rate and its cell. The chain result carries the same statement where the chain rate in such a cell exceeds 0.075.

**4. Cells (c) and (d) are in the running grid.**
- They are the scenarios `c_alpha` and `d_alpha` of the set `added` (`tests/_chain_v1_mc.py`, `0bb0bdb`).
- Each covers the 16 path-2-null cells (N0, N2, N2f, N2f6 x L1, L5, U, G), with seeds 9000-9999, R = 1,000 and no CBB.
- No extra run and no extra runtime. Machine: the Windows laptop of `3053893`, point 6.

**5. The source of 0.075.**
- R7 of «Chain simulation: design» (`8677fe7`, 2026-10-19), verbatim:
  > - **R7, thresholds.** 0.075 with an MCSE of about 0.007 at R = 1,000. A size of exactly 0.075 passes (<=, with a 10⁻¹² tolerance), as in E17.
- R1 and R2 use it («<= 0.075»). Its origin is the blogger-test selection rule (§11, «Selection rule, stated before the run and applied mechanically to the results», `d3b1a86`, 2026-10-14), verbatim:
  > 1. **Size criterion.** Keep the tests whose size is <= 0.075 in every null cell of the deconvolution series. The plain-series cells are reported but excluded from the rule, because their size failure comes from the mood, not from the test.
- **For the added cells, 0.075 was set in `3053893`** (point 3), by carrying R7 over, together with the definition «holds size» (all 16 cells). R1-R2 do not cover the added cells.

## Remaining code: chain test, final training and scoring, series build, `coordinated` flag (2026-10-29, before the first sentiment run)

Written in the main tree on Windows, tests first. Merged before the first CV run, by option (1) of the previous record.

**1. The chain test in production** (`scripts/sentiment_chain.py`).
- `chain_tests` and its helpers are copied from the simulation in the same operations and order:
  - `lagged`, HC3 `cov_ols`, `maxt_cv`, `_gmax`, `holm2`, `pw_block_length`, `cbb_index`.
  - An import from `tests/` would be a dependency of production code on test code.
- **Test** `tests/test_sentiment_chain.py`:
  - K1: the reference functions in `tests/test_sentiment_estimate.py` equal their `95f6f91` versions, read from git.
  - K2: on chain-DGP data with fixed seeds, every output of `chain_tests` equals the simulation's **bitwise**. Four cells (N2 L1 and P L5 with the CBB, M U, N1f G) x the deconvolution and plain series.
  - K3: each helper equals the simulation's bitwise.
- **Real-data run.**
  - The decisions use `deconvolution.parquet`, with the CBB; `main.parquet` is reported, without it. The command is `sentiment_chain.py --series-dir ... --out ...`.
  - **Seeds, fixed now, before any series exists:**
    - Z (N_Z = 5,000 draws for the gmax p-values): `default_rng(20261029)`;
    - CBB (B = 199): `default_rng([20261029, 4])`.
- Failing first: the test file ran before the module existed (FileNotFoundError). Then 24 checks pass, 6 of them mutants caught: IUT replaced by «either path»; HC3 without the leverage correction; Holm without adjustment; block length from one series; another Z seed; decisions on `main`.

**2. Final training and v5 scoring** (`scripts/sentiment_final.py`; refactor of `scripts/sentiment_cv.py`).
- **One code path for the fold and the final model.**
  - `sentiment_cv.fit_lr` is the training part of an LR fold: inner CV, temperature, model on the whole part. `run_lr` calls it per fold.
  - `neural_split` and `neural_temperature` are the validation split and the temperature of a neural fold. `run_neural` and `fit_neural` both call them.
  - `make_bilstm_trainer` and `make_ft_trainer` train. `make_bilstm_tp` and `make_ft_tp` are now wrappers over them.
  - `probabilities` gives class-weight removal and temperature.
  - `lr_trained`, `bilstm_trained` and `ft_trained` build the predictor, both after training and after loading a saved model.
- **The refactor does not change the CV:**
  - test F0 runs `run_lr` (TF-IDF), `run_neural` (BiLSTM) and `run_neural` (BERT) with tiny models;
  - OOF p, p_dec and the temperatures equal those of `sentiment_cv.py` at `19f4133` (before the refactor, read from git) **bitwise**.
- **Reproduction of a fold** (test F1). For TF-IDF LR, BiLSTM and BERT, each with tiny models:
  - final training on fold 0's training part, then saving, loading and scoring fold 0's units;
  - result: equal to that fold's CV predictions **bitwise** (p and p_dec), and the temperature is equal.
  - On the same machine; no tolerance was needed.
- `final --model <m>`:
  - only the model `selected` in `selection.json`;
  - the documents and the label manifest must equal the OOF's;
  - provenance as recorded: every `scripts/` module the CV imports (found by a subprocess, 16 files) unchanged since the OOF commit (`git diff`), clean code, the OOF's machine and device;
  - writes `models/sentiment_v1/final/<m>/final.json` with the model files and their SHA-256.
- `score --model <m>`:
  - all 283,093 v5 documents, in parts of 5,000 units, resumable. A part is reused only with the same `final.json`, part, machine and device.
  - S = P(+1) - P(-1) after class-weight removal and temperature. Parallel posts use the Russian half.
  - Output: `data/filtered/all_documents_v5_sentiment_v1.parquet` (doc_id, actor_type, p_neg, p_neu, p_pos, S; key `sentiment_final`) and a summary with sanity counts.
- Failing first (FileNotFoundError), then 36 checks pass, 6 of them mutants caught: scoring the Kazakh half; no temperature; the CV-code check removed; a part of another final model reused; S = p_pos; the selection not checked.
- The existing CV tests still pass. Two mutant anchors of `tests/test_sentiment_cv.py` were moved to the new functions (the same mutations).

**3. The series build command** (`scripts/sentiment_series.py alpha | build`).
- `alpha` writes the α file (`6649ac8` values) under `relevance_v1_alpha`.
- `build`:
  - joins v5, p_on_topic (v1 or α), S (the `sentiment_final` file) and the flag by `doc_id`;
  - refuses: scores that are not final, relevance of v0, document sets ≠ v5, a flag not exactly on the comments;
  - writes every variant of `build_all` (one file each, with a `period` column) and `series_summary.json` (input SHA-256, the threshold, sanity counts).
- Test `tests/test_series_build.py`:
  - failing first (the command did not exist), then 19 checks pass, 4 of them mutants caught;
  - it includes the chain test reading the built directory (267 rows).

**4. The `coordinated` flag** (`scripts/coordination_flag.py`), as fixed in `6ad2923`.
- Output: `data/filtered/coordinated_v5.parquet` (doc_id and the flag of every v5 comment) and a summary of aggregates only, with no account identifier.
- Test `tests/test_coordination_flag.py`:
  - failing first, then 29 checks pass, 6 of them mutants caught;
  - it covers normalisation (Kazakh letters kept), the 30-character floor, Jaccard >= 0.8 (exactly 0.8 links), clusters as connected components (A~B~C with A≁C), the closed 24 h window with 3 accounts, the MinHash parameters and the bucket rule.
- **Implementation detail found by a mutant:** a separate digit-removal step was redundant, because digits are outside the kept Unicode categories (L, M). It was removed; the behaviour is unchanged.

**5. The calibration-slope summary** (record E, `c2c1bfe`) was copied from the sentiment worktree into the main tree's `logs/relevance_v1/w_check_slope.json`.
- SHA-256 `e3d31036145c18dcd822738290492a16c3382f1d35a09b5902da22b5121858ac` before and after.
- `logs/` is not in git.

**6. Tests.**
- Full suite `SP_FULL_RUN=1`, 2026-10-29 05:54-07:01, while the chain grid ran in its own worktree:
  - pytest PASS 3,284, FAIL 2, NOT RUN 0;
  - script mode the same (67 files).
- The two failures are the known pair `test_paper_refs.py` D7 and V1.
- Per changed file, in script mode:
  - `test_sentiment_chain` 24;
  - `test_sentiment_final` 36;
  - `test_series_build` 19;
  - `test_coordination_flag` 29;
  - `test_sentiment_cv` 43;
  - `test_sentiment_run` 39;
  - `test_sentiment_series` 83;
  - `test_chain_v1_mc` 38.
  - All pass, with FAIL 0.

**7. Updated timeline to the chain-test result.**
- The missing code of the previous record is written and tested. It no longer moves the finish.
- **Before the first CV run:**
  - the Mac benchmark (~ 0.5 h) and the machine choice;
  - the dry run;
  - the CV checkout pinned to one commit that contains this code.
- **Critical path after the CV starts:**
  - CV of the five candidates: ~ 19-25 h on Windows;
  - then `select`, `final` and `score`:
    - a linear model or BiLSTM: under 1 h in all;
    - `mbert_ft`: ~ 2.6-3.4 h of training and 36-46 h of scoring; `xlmr_ft`: ~ 2.0-2.6 h and 30-39 h;
  - then the flag (minutes, can run before), the series (minutes) and the chain test (seconds).
- **Expected finish** (CV from 2026-10-30, no reruns):
  - a linear model or BiLSTM: ~ 2026-11-01 (was ~ 11-02);
  - a transformer: ~ 2026-11-02 to 11-03 (was ~ 11-03 to 11-04).
  - This is the estimate of the record of 2026-10-29 «Sentiment selection only on complete OOF», now that the code exists.
- **Commands** are listed in `docs/REBUILD.md`, «Sentiment: from the CV to the chain test».

## Chain grid on relevance v1 and the added cells: results and the recorded rules applied (2026-10-29, before any sentiment result)

**Run.**
- Commit `0bb0bdb`, clean code, from a worktree with the data hard-linked.
- Machine: the Windows laptop (Intel Core i5-8250U), as recorded in `3053893`, point 6. No sentiment CV was running.
- Two parallel processes, 2026-10-29:
  - recorded cells: 05:21:45-09:11:20, 13,769 s;
  - added cells: 05:21:46-09:07:59, 13,568 s.
  - The smoke estimate was ~ 3.9 h.
- The output was first read at ~ 09:12 +05:00.
- At that time no sentiment result existed: `logs/sentiment_v1/` and `models/sentiment_v1/` did not exist.
- Summaries, copied into the main tree's `logs/estimation_mc/` (not in git), SHA-256:
  - `chain_v1.json` `21951043...`;
  - `chain_v1_added.json` `e4e49169...`;
  - logs `run_chain_v1_recorded.txt` `3d3d9f64...` and `run_chain_v1_added.txt` `4702c0c7...`.
  - `chain.json` (v0) is unchanged, `86e44caf...`.
- Sanity:
  - 76 + 80 cells, 1,000 replications each;
  - 283,093 documents;
  - 267 rows per regression;
  - no non-finite series.

**Reproduction guard** (`3053893`, point 5): passed. The cells N2 L1 calibrated and N2 L1 v0 pattern, on v0 p, equal `chain.json` exactly in every rate of both series.

**1. Recorded cells on v1 p: R1 and R2 applied.** These are maxima over the deconvolution series; v0 is `chain.json`.

| rule | quantity | v1 | cell | v0 |
|---|---|---|---|---|
| R1 | chain, 40 chain-null cells | 0.047 | N2f L1 calibrated | 0.034 |
| R1 | P2 in N2, N2f | 0.060 | N2 L1 v0 pattern | 0.045 |
| R1 | P1 in N1, N1f | 0.055 | N1 L5 and N1f L5 calibrated | 0.046 |
| R2 | direct test D, M cells | 0.046 | M U v0 pattern | 0.047 |
| stress (reported only) | any component, N1f6, N2f6 | 0.058 | N1f6 L5 calibrated (P1) | - |

- **R1 passes.** The chain test stands as specified.
- **R2 passes.** The direct test enters the Holm family as specified.
- Option (i) of `3053893`, point 2, is not triggered, since nothing failed.
- **The recomputation required by the note of 2026-10-13 is done** for size, power, product bias and the v0-pattern cells (the v1 gap a - b is in «Deconvolution in production and the α key», 2026-10-29). Under the recorded rules, nothing changes.

**2. Path-2 size as reported** (`4d7f650`): the maximum P2 rate over the 32 path-2-null cells.

| | v1 | v0 |
|---|---|---|
| maximum | 0.061 (N0 L1 v0 pattern) | 0.046 (N0 U calibrated) |
| mean of the 32 cells | 0.051 | 0.040 |
| cells above 0.05 | 17 | 0 |

- On v1 p, the P2 test is at its nominal level on average. On v0 p it was conservative.
- No rule attaches to this maximum other than R1, which passes.

**3. Power and product bias** (calibrated cells, deconvolution series, v1 | v0).

| cell | chain | P2 | relative bias of the product (true 0.07) |
|---|---|---|---|
| P L1 | 0.494 \| 0.403 | 0.566 \| 0.472 | -0.37 \| -0.38 |
| P L5 | 0.409 \| 0.334 | 0.506 \| 0.394 | -0.19 \| -0.22 |
| P U | 0.016 \| 0.011 | 0.089 \| 0.070 | -0.23 \| -0.25 |
| P G | 0.061 \| 0.048 | 0.168 \| 0.131 | -0.27 \| -0.29 |
| Pf L1 | 0.507 \| 0.419 | 0.584 \| 0.481 | -0.31 \| -0.32 |
| Pf L5 | 0.411 \| 0.338 | 0.509 \| 0.394 | -0.16 \| -0.17 |
| Pf U | 0.019 \| 0.013 | 0.091 \| 0.075 | -0.18 \| -0.19 |
| Pf G | 0.067 \| 0.047 | 0.168 \| 0.129 | -0.23 \| -0.21 |

- Power rises on v1 p in every shape. It stays low for the U and G shapes.
- The product's attenuation is about the same as on v0. The product stays descriptive (R4).
- In the M cells, chain power is 0.455 / 0.423 / 0.016 / 0.050 for L1 / L5 / U / G. On v0 it was 0.359 / 0.352 / 0.011 / 0.037.
- **Plain series:** the maximum P2 in N2 is 0.268 (N2 L5 v0 pattern); on v0 it was 0.282. It still fails, as on v0, and is reported only (`d3b1a86`).

**4. Added cells.** P2 on the deconvolution series, 16 cells per scenario. «Holds size» means <= 0.075 in all 16 (`3053893`, point 3).

| scenario | estimator's p | truth q | P2 max (cell) | P2 mean | holds size | chain max | P1 in N0, max |
|---|---|---|---|---|---|---|---|
| (a) mean shift | raw p | σ(logit p + α) | 0.057 (N2f L1) | 0.050 | **yes** | 0.049 | 0.061 |
| (b) slope, lower bound | raw p | σ(β_lo * logit p) | 0.057 (N2f6 U) | 0.051 | **yes** | 0.048 | 0.054 |
| (b) slope, upper bound | raw p | σ(β_hi * logit p) | 0.061 (N2f6 G) | 0.050 | **yes** | 0.052 | 0.053 |
| (c) α estimator, raw truth | p′ | p | 0.060 (N2f6 L1) | 0.050 | **yes** | 0.050 | 0.047 |
| (d) α estimator, α truth | p′ | p′ | 0.057 (N2f6 L1) | 0.052 | **yes** | 0.045 | 0.055 |

- Sanity: the mean p of the estimator and the mean truth q by layer are in `chain_v1_added.json`. For (a), mass p 0.158 against q 0.187, and blogger p 0.390 against q 0.352.
- **Rule (3c) applied** (amendment `d4581d4`): (a) holds size.
  - Raw p v1 stays the relevance input of the main deconvolution series.
  - (c) and (d) are reported only.
  - The p′ switch is not triggered.
- **(b), option (2) of `3053893`:** both bounds hold size, so no «not size-controlled» statement is made. They are reported only.
- No added scenario carries a consequence.

**5. What follows for the chain test.**
- It runs as specified:
  - decisions on `logs/series_v1/deconvolution.parquet`, raw p v1;
  - `logs/series_v1_alpha` is the robustness variant, as in `6649ac8`.
- No limitation from R1-R2 and no calibration statement from the added cells is attached to the chain or path-2 result.
- The `coordinated` flag on v5 was run at `a291cf7` with clean code:
  - 211,742 comments, 163,382 eligible, 107,834 candidate pairs, 11,361 links;
  - 959 clusters of 2 or more comments, 137 of them with >= 3 accounts;
  - **130 comments flagged**, the same count the proposal's diagnostic gave (`b2ea2b4`);
  - 67 s. Output: `data/filtered/coordinated_v5.parquet` (not in git).

## Article wording on relevance v1; power; the added cells; the bound of `no_coordinated`; the CV-machine check (2026-10-29, 16:17 +05:00)

Read-only. Inputs:
- `logs/estimation_mc/chain_v1.json` (`21951043...`), `chain_v1_added.json` (`e4e49169...`) and `chain.json` (`86e44caf...`);
- `all_documents_v5.parquet`, `all_documents_v5_scored_v1.parquet` (`447a71c0...`) and `coordinated_v5.parquet`.

No sentiment result exists (`logs/sentiment_v1/` does not exist). No code was changed.

**1. Chain-test numbers for the article, on v1.**
- These replace the numbers of item 4 of «Article wording: agreement, the v1.3 recheck and the chain test» (`4d7f650`, reconciled in `c338e2e`, point 3).
- Those numbers stay in the file as history, for relevance v0.
- All rates are for the deconvolution series unless the plain series is named. Each cell has R = 1,000 replications.
- The Monte Carlo SE is √(r(1 - r)/R): 0.007 at r = 0.05 and 0.008 at r = 0.061.
- The criterion is the recorded one: a rate <= 0.075 (R7, `8677fe7`). It is not 0.05.

| quantity | cells | v1 | v0 (history) |
|---|---|---|---|
| P2, maximum | the 32 path-2-null cells | **0.061** (N0, L1, miscalibration) | 0.046 |
| P2, mean | same | **0.051** (17 of 32 above 0.05) | 0.040 (0 above 0.05) |
| P2, stress cells (N2f6, F = 0.60) | 8 | **0.056** (N2f6, U, miscalibration) | 0.045 |
| P1, stress cells (N1f6) | 8 | **0.058** (N1f6, L5, calibrated) | 0.055 |
| chain test, maximum | the 40 non-stress chain-null cells | **0.047** (N2f, L1, calibrated) | 0.034 |
| chain test, maximum | the 16 stress chain-null cells (N1f6, N2f6) | **0.046** (N2f6, L1, calibrated) | 0.034 |
| plain series, P2 maximum | the 32 path-2-null cells | **0.269** (N0, L5, miscalibration) | 0.282 |
| θ, median bias | θ = 0.07: P, Pf, Pf6, M | **-0.027 to -0.010** (-39 % to -14 % of θ) | -0.028 to -0.007 |
| θ, coverage of the 95 % CBB interval | same | **0.88-0.92** | 0.89-0.93 |
| θ, coverage of the 95 % CBB interval | θ = 0: N0, N1, N2, N1f, N2f, N1f6, N2f6 | 0.94-1.00 | 0.93-1.00 |

- **The calibration scenarios, as the article names them.**
  - «Calibrated relevance»: q = p.
  - «Miscalibration scenario»: q = 0.675*p for the documents the keyword filter rejects (`keyword_pass` = False), so their relevance is overstated by a factor of about 1.5. The factor is 0.133 / 0.197.
  - The grid's label «v0 pattern» is not the v0 classifier, and the article does not call it that.
- **Wording for the article.**
  - In the chain simulation on the final relevance classifier, each cell had 1,000 replications (Monte Carlo SE about 0.007 at a rate of 0.05). The size criterion was a rejection rate of at most 0.075.
  - The path-2 test (P2) on the deconvolution series rejected a true path-2 null in at most 0.061 of replications across the 32 path-2-null cells, with a mean of 0.051.
  - In the stress cells with feedback 0.60, P2 rejected in at most 0.056.
  - The chain test rejected in at most 0.047 across the chain-null cells, and in at most 0.046 in the stress cells.
  - On the series without deconvolution, P2 rejected in up to 0.27 of replications.
  - The product θ was attenuated by a median of 14-39 %. Its 95 % circular-block-bootstrap interval covered the true θ in 0.88-0.92 of replications.
  - The two calibration scenarios are «calibrated relevance» and «a miscalibration scenario in which relevance is overstated about 1.5-fold for documents rejected by the keyword filter».
  - Power: see point 2.

**2. Power on v1.** The cells are the four configurations with both paths nonzero (P, Pf, Pf6, M), calibrated. Each entry is the range over the four configurations.

| lag form | chain v1 | chain v0 | P1 v1 | P1 v0 | P2 v1 | P2 v0 |
|---|---|---|---|---|---|---|
| L1 (all at lag 1) | 0.455-0.518 | 0.359-0.426 | 0.860-0.869 | 0.849-0.863 | 0.522-0.593 | 0.415-0.497 |
| L5 (all at lag 5) | 0.409-0.423 | 0.334-0.352 | 0.810-0.816 | 0.818-0.825 | 0.506-0.519 | 0.394-0.413 |
| U (uniform over lags 1-7) | 0.016-0.021 | 0.011-0.018 | 0.218-0.251 | 0.216-0.239 | 0.080-0.096 | 0.068-0.077 |
| G (geometric, 0.6^(k-1)) | 0.050-0.070 | 0.037-0.048 | 0.409-0.436 | 0.395-0.423 | 0.124-0.169 | 0.100-0.138 |
| **mean size in the null cells** | **0.017** (56 cells) | 0.013 | **0.049** (32) | 0.043 | **0.051** (32) | 0.040 |

- In the miscalibration scenario (M cells only), chain power is 0.405 / 0.341 / 0.016 / 0.053 for L1 / L5 / U / G. On v0 it was 0.317 / 0.266 / 0.008 / 0.037.
- **Most of the gain in P2 and the chain** comes in L1 and L5: +0.07 to +0.12. In U and G the gain is +0.003 to +0.04.
  - Part of the gain reflects the less conservative v1 test: the mean null size of P2 rose from 0.040 to 0.051, and of the chain from 0.013 to 0.017.
  - The grid does not separate the two.
- **No lag form reaches 0.8 for the chain test** (maximum 0.518, Pf6 L1) or for P2 (maximum 0.593).
  - P1 reaches 0.81-0.87, in L1 and L5 only.
- **Added to the article wording:** at the simulated power, the chain is detected in 41-52 % of replications when its effect sits at one lag. It is detected in at most 7 % when the effect is spread over lags (U, G). So non-detection of the chain is a likely outcome even if the chain exists.

**3. How the added cells map onto the recorded ones.**
- **The recorded path-2-null cells:** 32 = 4 configurations (N0, N2, N2f, N2f6) x 4 lag forms x **2 calibration scenarios**.
  - Calibrated: q = p, with the CBB.
  - Miscalibration: q = 0.675*p for keyword-rejected documents, without the CBB.
- **Each added scenario** has 16 cells = the same 4 configurations x the same 4 lag forms (`added_cells` uses `cm.CONFIGS` and `cm.SHAPES`).
  - **The calibration dimension is replaced** by the scenario. The scenario sets the estimator's p and the truth q for every document, with no keyword-filter factor.
  - Everything else is fixed as recorded:
    - the path, feedback and direct-effect parameters;
    - seeds 9000-9999, with the same seed s for the process, the mood (stream [s, 5]), the document draws ([s, 2]) and Z;
    - N_Z, m and ρ.
  - No CBB, which the decisions do not depend on.
- **So each added cell pairs with the recorded calibrated cell** of the same configuration and form: same seeds, with p and q changed.
  - Scenario (d) is that calibrated cell with p′ in place of p.
  - The miscalibration cells have no added counterpart.

**4. `coordinated`: shares, concentration, and the bound on `no_coordinated`.**
- **Only the mass layer contains flagged comments.** In v5, every comment is in the mass layer (211,742). The government and blogger layers hold posts only.

  | mass layer | value |
  |---|---|
  | flagged comments | 130 |
  | share of the layer's comments | 0.061 % |
  | share of the 283,093 v5 documents | 0.046 % |
  | share of the layer's Σp over the window | 0.086 % (mean p 0.222, against 0.158 for the layer) |
  | days with any flagged comment | 28 of 274 (median 3 flagged comments per day, maximum 26) |
  | over those 28 days: flagged share of the day's Σp | median 0.0024, maximum 0.0249 (2025-12-07: 2 of 200 comments). Above 0.01 on 4 days, never above 0.05 |

- **The bound.**
  - `no_coordinated` is `series(docs[~coordinated])` (`build_all`): the p-weighted main series without the flagged comments.
  - S_gov and S_blog are identical to the main series. S_mass is identical on the 246 days without a flagged comment.
  - On a day where the flagged comments carry a share s of Σp: S_main - S_no_coordinated = s*(S̄_flagged - S_no_coordinated). Since S ∈ [-1, 1], the difference is at most 2s.
  - That is at most 0.005 on the median flagged day, and at most 0.050 on the single largest day.
- **How it is reported.**
  - Agreement of `no_coordinated` with the main series is reported only within this bound: on 28 days, at most 2.5 % of a day's weight is removed.
  - It is not reported as robustness to coordination in general. The flag covers only near-duplicate clusters from >= 3 accounts within 24 h.
  - The variant does not exist for the deconvolution series, on which the chain test decides.

**5. The CV machine.**
- **Trigger:** after the Mac benchmark, the CV is chosen to run on the Mac.
- **Then, before the first CV run:** run the final-training reproduction test (`tests/test_sentiment_final.py`, F1: TF-IDF LR, BiLSTM and BERT, tiny models) on the Mac, on the device the CV will use:
  - CPU for `tfidf_lr`, `e5_lr` and `bilstm` (the BiLSTM trainer has no device option);
  - the `--device auto` device (MPS) for `mbert_ft` and `xlmr_ft`.
- **A gap, recorded.** The F1 fine-tuning case is fixed to `device="cpu"` (`tests/test_sentiment_final.py`, lines 142 and 146).
  - An MPS run needs a device option for that case.
  - It is a test change: tests first, committed before the CV checkout is pinned, so that the pinned commit contains it.
- **Bitwise or a tolerance.**
  - The benchmark's `determinism` block compares inference logits across rounds (`later_rounds_identical_to_r1`, `max_abs_diff_r1`). It does not cover training.
  - If it shows MPS inference is not bitwise repeatable, the tolerance for F1 on MPS is stated in a record before the F1 run.
  - If it shows bitwise inference but F1 on MPS still fails bitwise, that failure is reported. The tolerance is then stated in a record before a rerun.
  - CPU cases stay bitwise.

## Robustness variants and the chain test: subset diagnostics, choice by comparison; θ for the article (2026-10-29, 16:53 +05:00, before any sentiment result)

No sentiment result exists (`logs/sentiment_v1/` does not exist). Everything below was read or computed on v1 p (`447a71c0...`), v5 and the flag file. No sentiment input was used.

**1. The recorded variants: what each is built on, and whether the chain test runs on it now.**

| variant | recorded in | series | chain test now |
|---|---|---|---|
| main | `scripts/sentiment_series.py` (`249ed16`) | p-weighted | run and reported, no decision, no CBB (`sentiment_chain.py`, `a291cf7`) |
| deconvolution | §7 (b), §11, `3053893` | deconvolution | **the decisions** (with the CBB); size from the recorded grid |
| `hard_threshold` | `249ed16` | threshold: weight 1{p >= 0.1861} | no |
| `ru_only` | `249ed16` | p-weighted | no |
| `gov_three_bodies` | §11 «Robustness variants», item 1; `249ed16` | p-weighted, daily, S_gov carried forward. §11 item 1 says «by weekdays or by weeks» | no |
| `weekly` | `249ed16` | p-weighted, 40 weeks (Mon-Sun) | no |
| `host:<group>`: blogger (15 hosts), government (3), news (5) | `249ed16` | p-weighted | no |
| `no_coordinated` | `249ed16`, `6ad2923` | p-weighted | no |
| S_gov without charity and CSR posts | §11 «Robustness variants», item 2 | **not implemented**. §11: «each variant re-runs the primary analysis» | no |
| α | `6649ac8`, `d4581d4` | every series above on p′ (`logs/series_v1_alpha`) | on the α deconvolution series, as robustness; size from the added cells (c) and (d) |

- **`weekly`.** The recorded chain test is not defined for it: lags 1-7 days on 274 daily periods (`read_series` refuses any other length). On 40 weeks it would be a test with lag unit = week that was never specified or simulated.
- **`hard_threshold`.** The chain grid did not simulate it: `_chain_mc.SERIES = ("plain", "deconv")`. The `thr` series of `doc_series_mood` uses τ = 0.7 and was never tested. So any chain test on `hard_threshold` is reported only descriptively, as not size-controlled. The p-weighted plain series reached a path-2 size of 0.269 on v1.
- **The grid's size results were obtained on the full set only.** They do not cover any document subset.

**2. Subset diagnostics on v1 p** (`deconvolution_series`, 274 days). Columns: documents per layer-day (median / minimum), empty layer-days, minimum a - b over non-empty layer-days. The full set is the grid's input.

| variant | government | blogger | mass | degenerate |
|---|---|---|---|---|
| **full set** | 95.5 / 34; 0; **0.1232** | 192.5 / 39; 0; **0.1581** | 830 / 105; 0; **0.1347** | no |
| `ru_only` | 37 / 10; 0; **0.0519** (6 days below) | 157 / 31; 0; 0.1811 | 716 / 90; 0; **0.1063** (1 day below) | **yes** |
| `gov_three_bodies` | 20.5 / 0; **3 empty**; **0.0000** (45 days below; 1 single-document day) | as full | as full | **yes** |
| `no_coordinated` | as full | as full | 830 / 105; 0; 0.1347 | no |
| without charity/CSR (388 government posts) | 94.5 / 33; 0; 0.1232 | as full | as full | no |
| `host:blogger` | as full | as full | 258 / 32; 0; **0.1344** (1 day below) | **yes** (by 0.0003) |
| `host:news` | as full | as full | 524.5 / 60; 0; **0.0680** (4 days below) | **yes** |
| `host:government` | as full | as full | 0 / 0; **256 empty**; 176 documents | **yes**; the chain test is not defined (S_mass is not carried forward) |
| α (full set, p′) | 0.1213 | 0.1543 | 0.1443 | no: its grid (cells (c), (d)) used p′, so this is its grid's minimum |

- **«Degenerate»** means an empty layer-day, or a - b below the grid's minimum **in the same layer**.
  - Per layer, because the noise 1/(a - b) acts with that layer's σ² and counts.
  - Against the overall minimum (0.1232), only `host:blogger` would change, to not degenerate.
- On a single-document layer-day, a - b = 0 exactly: a = b = p. The production series flags it (`<series>_degenerate`).

**3. Options** (the variant definitions, document subsets and parameters are unchanged in every option).

| option | 1. the variants test the reported inference (the chain test on the deconvolution series) | 2. literal compliance with the recorded list | 3. finish |
|---|---|---|---|
| (i) the deconvolution series on each subset, same estimator, chain test, no size claim; replaces the p-weighted subset variants | partly: same test and estimator, but no size result. The full-set size does not cover subsets whose a - b goes down to 0.052 (`ru_only`) or 0.068 (`host:news`) | no: drops the recorded p-weighted variants | code only |
| (ii) as (i), plus the 32 recorded path-2-null cells rerun on each subset's p | **yes**: same test, same estimator, and each subset's own size result | no: drops the p-weighted variants | code + grid ~ 3-4.5 h wall (below) |
| (iii)+(i) the p-weighted variants unchanged; deconvolution versions from (i) added | partly, as (i) | **yes**: the p-weighted variants as recorded; §11 items 1-2 «re-run the primary analysis» | as (i) |
| **(iii)+(ii)** | **yes** | **yes** | as (ii). The grid runs before the CV on the machine not running it. It does not delay the main chain test, which needs the CV and v5 scoring first |

- **Chosen: (iii)+(ii).** It is the only option first on both criteria 1 and 2, so criterion 3 is not reached.
- **Rejected:**
  - (i) and (ii): not literal, since they drop the recorded p-weighted variants;
  - (iii)+(i): a variant's chain result would carry no size result on its own subset.

**4. What is built and run** (code tests-first, committed before the CV checkout is fixed).
- **Series** (`build_all`):
  - every recorded variant unchanged;
  - added: `no_charity`, the p-weighted S_gov without charity and CSR posts, with the §11 markers as written (`благотвор|марафон|инклюзи|қайырымдылық|демеушілік|charity|samruk-kazyna trust`, Python `re`, case-insensitive, government layer only);
  - added: `deconvolution:<v>` for each document-subset variant `v` ∈ {`ru_only`, `gov_three_bodies`, `no_coordinated`, `no_charity`, `host:<group>`}. Each is the production deconvolution on that subset, S_gov carried forward as in the main deconvolution series;
  - `series_summary.json` gives, per variant and layer: empty layer-days, minimum a - b, the full set's minimum and the degenerate flag.
- **Chain test** (`sentiment_chain.py`):
  - the decisions stay on `deconvolution`, and `main` stays reported;
  - added, with a `--variants` option: the chain test on each `deconvolution:<v>` (same settings as the decision run, including the CBB) and on `hard_threshold` (descriptive, not size-controlled);
  - a series that cannot be tested (an empty S_blog or S_mass day, or a non-finite value) is reported as «not defined» with the reason;
  - the α directory is run as recorded: decisions on its `deconvolution` only.
- **Subset grids** (`tests/_chain_subset_mc.py`):
  - the 32 recorded path-2-null cells (N0, N2, N2f, N2f6 x L1, L5, U, G x calibrated / miscalibration) on each testable subset: `ru_only`, `gov_three_bodies`, `no_coordinated`, `no_charity`, `host:blogger`, `host:news`;
  - only the documents change (days, layers, v1 p, `keyword_pass` of the subset). μ and σ² stay the pinned full-set values (labels at `95f6f91`);
  - seeds 9000-9999, R = 1,000, no CBB (the decisions do not depend on it);
  - S_gov is carried forward on empty days, as in production. This changes nothing on the full set, which has no empty layer-day;
  - **guard:** the full set run through the same code must reproduce `chain_v1.json` exactly in every decision rate of both series, for N2 L1 calibrated and N2 L1 miscalibration. Otherwise the run stops.
  - `host:government` is not run: no daily S_mass.
- **Runtime** (estimate, stated before the run):
  - 6 subsets x 32 cells x 1,000 replications;
  - at the full-set rate without CBB (0.170 s per replication with two processes, the added cells of `0bb0bdb`) ~ 9.1 h of process time, an upper bound since the subsets are smaller;
  - three parallel processes ~ 3-4.5 h of wall time;
  - a smoke run (5 replications) measures the rate first.
  - **Machine:** the Windows laptop (i5-8250U), from a clean worktree at the commit of the code, 2026-10-29/30, before any CV run. The results are recorded before any sentiment result.

**5. Consequences, recorded before the subset grids run.**
- **A subset holds size** if P2 <= 0.075 in all its 32 cells (R7, 10⁻¹² tolerance).
- **Holds:** the chain result on its deconvolution series is reported as a robustness check with a size result on that subset.
- **Fails:** that variant's path-2 and chain results are stated as not size-controlled on that subset, with the maximum P2 rate and its cell. Where the chain rate in such a cell also exceeds 0.075, the chain result carries the same statement.
- **The degenerate flag** is reported next to every variant, in every case.
- **Nothing here changes the main test.**
- **Not size-controlled in any case:** `hard_threshold` (not simulated), `weekly` (chain test not defined) and `host:government` (not defined).

**6. Deviations from the recorded specification, with the reason.**
- **`gov_three_bodies` runs the primary analysis on the daily series**, not «by weekdays or by weeks» (§11 item 1).
  - The recorded chain test is defined only on the 274 daily periods.
  - The daily construction with S_gov carried forward is the one in the code since `249ed16`.
  - It is flagged degenerate: 3 empty days, 45 days with a - b below the full set's minimum, and 1 single-document day.
  - The p-weighted daily series is unchanged.
- **No other deviation.** The p-weighted variants, the α variant and `hard_threshold` are as recorded. The deconvolution versions, the charity variant's implementation and the subset grids are additions.

**7. θ for the article: one definition, and the three recorded ranges reconciled.**

| record | statistic | cells | values | correct? |
|---|---|---|---|---|
| §11, chain-grid results (v0, `2decf95`) | median θ̂ and CBB coverage | P x 4 lag forms (4 cells) | median 0.043-0.055 against 0.070 (i.e. -0.38 to -0.22 relative); coverage 0.90-0.93 | yes, for P |
| `40dd993`, point 3 | relative median bias (median θ̂ - θ)/θ | P and Pf x 4 (8 cells) | v1 -0.37 to -0.16; v0 -0.38 to -0.17 | yes, for P and Pf |
| `e913885`, point 1 | median bias, absolute and relative | P, Pf, Pf6, M x 4 (16 cells) | v1 -0.027 to -0.010 (-39 % to -14 %); v0 -0.028 to -0.007 (-40 % to -11 %) | yes. It omitted the undercoverage statement, which is added below |

- The three ranges differ only in their cells. None is wrong, and no record is corrected.
- **The article's definition:**
  - relative median bias (median θ̂ - θ)/θ and the coverage of the 95 % CBB interval;
  - over the 16 cells with θ = 0.07: P, Pf, Pf6 and M x 4 lag forms, calibrated relevance, CBB with B = 199.
- **Values, v1:**
  - relative median bias -39 % to -14 % (median over the cells -24 %);
  - coverage 0.882-0.922 (mean 0.907; MCSE ~ 0.01 per cell).
  - **The interval undercovers:** it is 2.8-6.8 percentage points below its nominal 95 %, in every cell by more than 3 MCSE.
  - v0: -40 % to -11 %; coverage 0.886-0.932.
- **Wording for the article:**
  - The product θ is attenuated: its median estimate lies 14-39 % below the true value across the 16 simulated cells where θ ≠ 0.
  - The circular-block-bootstrap interval with nominal level 95 % covered θ in 88-92 % of replications, i.e. it undercovers by 3-7 percentage points.
  - It is reported as an approximate interval with this undercoverage stated, never as a 95 % interval without it.

## Robustness variants and subset grids: code, smoke and runtime; the F1 device (2026-10-29, before any sentiment result)

Implements the choice (iii)+(ii) of `59ffeda`, tests first. The code is in commit `09f2168`. No sentiment result exists.

**1. Code.**
- **`scripts/sentiment_series.py`.**
  - `subset_masks`: one definition of the document-subset variants, used by both `build_all` and the subset grid.
  - `no_charity`: the §11 markers as written, government posts only. 388 of the 26,977 government posts in v5.
  - `deconvolution:<v>` for each document-subset variant: the production deconvolution on the subset, S_gov carried forward.
  - `deconvolution_diagnostics` in `series_summary.json`: empty layer-days, minimum a - b against the full set's, per layer, the degenerate flag, and whether the chain test is defined.
  - The recorded p-weighted variants are unchanged. `build` reads the v5 text only to compute the charity flag.
- **`scripts/sentiment_chain.py`.**
  - `--variants`: the chain test on each `deconvolution:<v>`, with the decision run's settings (CBB, seeds), plus the degenerate flag from the build summary.
  - `hard_threshold` is run descriptively, labelled «not size-controlled: the chain grid did not simulate the threshold series».
  - A series with an empty or infinite value is reported as «not defined», with the reason.
  - Without `--variants` the run is unchanged (the α directory, as recorded).
- **`tests/_chain_subset_mc.py`**: the subset grids as recorded in `59ffeda`, point 4, including the guard against `chain_v1.json` (`21951043...`).
- **`tests/test_sentiment_final.py`**: `SP_FT_DEVICE` = `cpu` (default) or `mps`, for the fine-tuning case of F0 and F1. The CV run and the final run receive the same device. Any other value refuses, including `auto`, so the F1 device is always named. MPS without MPS fails (`resolve_device` raises); it never falls back to the CPU.

**2. Tests** (each file failed first on the new checks; the mutants are in-memory negative controls).

| file | checks | new mutants caught |
|---|---|---|
| `test_sentiment_series.py` | 105 (was 83) | subset deconvolution on all documents; `no_charity` without exclusion; case-sensitive markers; charity on any layer; degeneracy against the overall minimum; empty day not degenerate |
| `test_series_build.py` | 30 (was 19) | in `sentiment_chain.py`: variants without the CBB; empty values not checked; degeneracy not from the summary |
| `test_chain_subset_mc.py` | 23 (new) | no S_gov carry-forward; CBB in the cells; masks not aligned by `doc_id`; threshold without tolerance; empty mass day allowed |
| `test_sentiment_final.py` | 41 (was 36) | negative controls run once: the final model ignores the device; the environment is not read; `auto` allowed. All three caught |
| `test_sentiment_chain.py` | 24 (unchanged) | - |

- **Full suite** (`SP_FULL_RUN=1`, 2026-10-29 17:13-17:40): pytest PASS 3,345, FAIL 2, NOT RUN 0; script mode (68 files) the same. The two failures are the known pair `test_paper_refs.py` D7 and V1.

**3. Smoke of the subset grids** (5 replications per cell; three processes of two subsets; main tree, the code of `09f2168` before it was committed; 2026-10-29).
- **What was seen.** The printed line per subset. Each rate is out of 5 replications, so 0.2 is one rejection.
  - `ru_only`: P2 maximum 0.2 (N2f L1 miscalibration), mean 0.044, chain maximum 0;
  - `gov_three_bodies`: P2 maximum 0.2 (N2f U calibrated), mean 0.094, chain maximum 0;
  - `host:blogger`: P2 maximum 0.2 (N2 L5 calibrated), mean 0.006, chain maximum 0.2;
  - `host:news`, `no_coordinated`, `no_charity`: all 0.
- No consequence uses these values. The consequences were fixed in `59ffeda` before the smoke.
- **Sanity:**
  - documents: `ru_only` 229,943, `gov_three_bodies` 263,207, `no_coordinated` 282,963, `no_charity` 282,705, `host:blogger` 143,562, `host:news` 210,706;
  - empty layer-days: only `gov_three_bodies`, 3 government days, carried forward;
  - 267 rows per regression in every cell.
- **Runtime** at R = 1,000, projected from the smoke (three processes in parallel):

  | subset | `ru_only` | `gov_three_bodies` | `no_coordinated` | `no_charity` | `host:blogger` | `host:news` |
  |---|---|---|---|---|---|---|
  | hours | 1.09 | 1.24 | 1.29 | 1.19 | 0.73 | 1.09 |

  - In all: 6.6 h of process time.
  - Three processes: `no_coordinated` + `host:blogger`, `no_charity` + `host:news`, `ru_only` + `gov_three_bodies`, each with the guard (~ 5 min).
  - **~ 2.5 h of wall time.** That is within the estimate of `59ffeda` (3-4.5 h), which was an upper bound.
- **Machine:** the Windows laptop (i5-8250U), a clean worktree at `09f2168` with the data hard-linked. No CV is running.

## Undefined deconvolution periods (a - b <= GAP_MIN): the `gov_three_bodies` grid stopped; choice by the recorded criteria (2026-10-29, before any sentiment result)

**1. What happened.**
- The third subset-grid process (`ru_only` + `gov_three_bodies`, clean worktree at `09f2168`, started 17:40) finished `ru_only` at 18:52.
- It then stopped in the first `gov_three_bodies` cell (N0 L1 calibrated): `chain_tests` refused a series with an infinite value. No `gov_three_bodies` cell completed, and no rate of it was printed.
- **Cause.** `gov_three_bodies` has one government day with a single document (2026-07-18).
  - There a = b = p, so a - b = 0 and the deconvolution is 0/0.
  - Its computed value is (1 - a)(R_p - R_{1-p})/0. That is NaN when R_p and R_{1-p} agree to the last bit (S_gov is then carried forward). It is ±inf when they differ by one ulp, and the run stops.
  - For other values of p, a - b = -3.3*10⁻¹⁶ and the value is a finite number with no meaning.
- **The production series did the same.** At `09f2168`, `deconvolution_series` flagged the day degenerate but kept the value. Whether `deconvolution:gov_three_bodies` would be tested or reported «not defined» therefore depended on rounding.
- **Where it occurs** (v1 p; a - b <= GAP_MIN = 10⁻⁹ over non-empty layer-days):
  - `gov_three_bodies`, government: 1 day, 1 document;
  - `host:government`, mass: 4 days, 1-2 documents each. That variant is not defined anyway, since S_mass is empty on 256 days.
  - None in the full set, α, `ru_only`, `no_coordinated`, `no_charity`, `host:blogger` or `host:news`.
- **Not an undefined case.** `gov_three_bodies` also has government days with a - b = 2*10⁻⁶ and 8*10⁻⁶. The estimator is defined there, with noise scaled by 1/(a - b). The subset grid measures exactly this.

**2. Options.** Subsets and parameters are unchanged in every option. The criteria and their order are those of «Robustness variants and the chain test» (2026-10-29).

| option | 1. the variant tests the reported inference, with a size result | result |
|---|---|---|
| **(A)** a layer-day with a - b <= GAP_MIN is empty, like a day without documents. S_gov is carried forward; an S_blog or S_mass day makes the series «not defined». The same rule applies in production and in the grid | **yes**: `gov_three_bodies` gets its grid and its chain test | **chosen** |
| (B) a deconvolution series with such a day is «not defined», and the `gov_three_bodies` grid is not run | no, for `gov_three_bodies` | rejected |
| (C) as at `09f2168` | no: the grid cannot complete, and production depends on the last bit | rejected |

- (A) is the only option that meets criterion 1, so criteria 2 and 3 are not reached.
- The threshold is the existing `GAP_MIN` = 10⁻⁹ of `sentiment_series.py`, which already defines a degenerate period. No new parameter.
- **Deviation from «Robustness variants and the chain test», point 4** («the production deconvolution on that subset, S_gov carried forward as in the main deconvolution series»):
  - a period whose estimator is 0/0 is now empty before the carry-forward.
  - Reason: otherwise the value of that period, and whether the chain test runs at all, is decided by rounding.
- **What it does not change.**
  - The main `deconvolution` series, α and every other subset have no such day, so their values are unchanged bit for bit. The guard (full set) is unaffected.
  - The `ru_only` grid (run at `09f2168`, read before this record) and the four subsets still running at `09f2168` are unaffected for the same reason: on an empty day, and on a day with a - b > GAP_MIN, the rule returns the same value. They are not rerun.
- `gov_three_bodies` stays flagged degenerate.

**3. Code and tests** (tests first; each new check failed on `09f2168`).
- **`scripts/sentiment_series.py`.** `deconvolution_series` leaves a period with a - b <= GAP_MIN empty. Its `_degenerate` flag is unchanged. `carry_forward` then carries S_gov and marks it `S_gov_carried`.
- **`tests/_chain_subset_mc.py`.**
  - `deconv_defined` applies the same rule, before the S_gov carry-forward in `replicate`.
  - `check_testable` refuses an undefined blogger or mass day, and an undefined first government day.

| file | checks | new |
|---|---|---|
| `test_sentiment_series.py` | 108 (was 105) | a - b = 0 (-inf at `09f2168`) and a - b = -3.3*10⁻¹⁶ (0.75 at `09f2168`) -> empty and flagged; S_gov carried. Mutant «value kept at a - b <= GAP_MIN» caught |
| `test_chain_subset_mc.py` | 31 (was 23) | the rule on constructed series. A one-document government day with p = 0.35: 20 seeds run (at `09f2168`, 1 of 20 stops). One-document blogger, mass and first government days are refused. 2 mutants caught |
| `test_series_build.py`, `test_sentiment_chain.py` | 30, 24 | unchanged, pass |

- **Full suite** (both modes): PASS 3356, FAIL 2, NOT RUN 0.
  - The two failures are the known `test_paper_refs` checks D7 and V1 (paper build).
  - **The guard.** In the pytest run, the `conftest` guard flagged two files at teardown, `test_sentiment_estimate` and `test_sentiment_final`. The flagged project files changed between 19:21 and 19:23 and are written by no test: Mac benchmark outputs in `logs/benchmark/` and the agreement-check package PDF.
  - The two files, rerun alone under pytest: PASS 246, FAIL 0, no guard error.

**4. The rerun.**
- `gov_three_bodies` alone, with the guard.
- Clean worktree at this commit, on the same machine.
- ~ 1.3 h (the smoke projection was 1.24 h).
- The consequences of «Robustness variants and the chain test», point 5, apply unchanged.

## Subset grids: results and the recorded consequences applied (2026-10-29, before any sentiment result)

**1. Runs.**
- **Settings.** The 32 path-2-null cells of «Robustness variants and the chain test», point 4, on each subset's v1 p:
  - R = 1,000 per cell, seeds 9000-9999, no CBB;
  - μ and σ² from the labels at `95f6f91`;
  - the Windows laptop (i5-8250U), clean worktrees with the data hard-linked.
- **The runs.**
  - `ru_only`, `no_coordinated`, `no_charity`, `host:blogger` and `host:news`: code `09f2168`, three processes, 17:40-20:08.
  - `gov_three_bodies`: code `1c8f519` («Undefined deconvolution periods»), 19:52-20:50.
- **Guard** (full set; N2 L1 calibrated and miscalibration against `chain_v1.json`): ok in every file, 0 mismatches.
- **Sanity.**
  - 267 rows per regression in every cell.
  - No empty layer-day in any subset except `gov_three_bodies` (3 government days, carried forward).
  - Documents per subset: in the table.

**2. Results.** Rates out of 1,000 replications; MCSE at 0.05 ~ 0.007. «Miscalibration» is the `v0_pattern` scenario. Where several cells share a maximum, all are listed.

| subset | documents (gov / blog / mass) | P2 max (cells) | P2 mean | chain max (cells) | holds size | degenerate (59ffeda) |
|---|---|---|---|---|---|---|
| `ru_only` | 229,943 (10,870 / 36,555 / 182,518) | 0.055 (N2f L1 calibrated) | 0.047 | 0.025 (N2f6 L1 calibrated) | **yes** | yes |
| `gov_three_bodies` | 263,207 (7,091 / 44,374 / 211,742) | **0.104** (N2f L1 miscalibration) | **0.081** | 0.022 (N2 L5 miscalibration; N2 U calibrated; N2f L5 miscalibration) | **no**: P2 > 0.075 in 23 of 32 cells | yes |
| `no_coordinated` | 282,963 (26,977 / 44,374 / 211,612) | 0.053 (N0 L1 miscalibration; N2 L5 miscalibration) | 0.048 | 0.045 (N2f L1 miscalibration) | **yes** | no |
| `no_charity` | 282,705 (26,589 / 44,374 / 211,742) | 0.046 (N2f U calibrated) | 0.037 | 0.035 (N2f L1 calibrated; N2f6 L1 calibrated) | **yes** | no |
| `host:blogger` | 143,562 (26,977 / 44,374 / 72,211) | 0.050 (N2 L5 calibrated; N2 L5 miscalibration; N2f L5 calibrated) | 0.045 | 0.044 (N2 L5 calibrated) | **yes** | yes (by 0.0003) |
| `host:news` | 210,706 (26,977 / 44,374 / 139,355) | 0.068 (N0 L1 miscalibration) | 0.054 | 0.048 (N2 L1 miscalibration; N2f6 L1 miscalibration) | **yes** | yes |

For comparison, the full set (`chain_v1.json`): over the same 32 cells, P2 max 0.061 and mean 0.051. The chain test's maximum was 0.047 (R1, its 40 chain-null cells).

**3. The consequences of point 5, applied mechanically.**
- **Five subsets hold size**: `ru_only`, `no_coordinated`, `no_charity`, `host:blogger` and `host:news`. For each, the chain result on `deconvolution:<v>` is reported as a robustness check with a size result on that subset.
- **`gov_three_bodies` fails.**
  - P2 exceeds 0.075 in 23 of its 32 cells: every N2, N2f and N2f6 cell except N2f U miscalibration (0.075, at the bound, which holds by <=). The 23 failures range from 0.076 to 0.104. All 8 N0 cells hold (0.050-0.059).
  - So the path-2 and chain results of `deconvolution:gov_three_bodies` are stated as **not size-controlled on that subset**: maximum P2 rate 0.104, in N2f L1 miscalibration.
  - The second sentence of the consequence does not apply: no chain rate exceeds 0.075 in any of its cells (maximum 0.022).
  - The p-weighted `gov_three_bodies` series is reported as recorded (§11 item 1), with its deviation (daily).
- The degenerate flag is reported next to every variant (last column of the table), as recorded.
- **Not size-controlled in any case**, as recorded: `hard_threshold` (not simulated), `weekly` (chain test not defined) and `host:government` (not defined).
- Nothing here changes the main test.

**4. Files** (not in git; `logs/estimation_mc/`, SHA-256 prefix):
- `chain_subset_ru_only.json` `5330f6b9`;
- `chain_subset_no_coordinated.json` `49acda8b`;
- `chain_subset_no_charity.json` `82a52af3`;
- `chain_subset_host_blogger.json` `240dfaa0`;
- `chain_subset_host_news.json` `4c28d47f`;
- `chain_subset_gov_three_bodies.json` `2cdf5e35`;
- logs: `run_subset_1.txt` `db646d3b`, `run_subset_2.txt` `5edf1d82`, `run_subset_3.txt` `e874efa4` (shows the stop in `gov_three_bodies`), `run_subset_gov.txt` `492c3980`.

Both worktrees were removed. The data hashes in the main tree are unchanged: v5 `a726e96d`, v0 `dc44eb06`, v1 `447a71c0`, `coordinated` `ff826f8a`.

## Sealed package PDF rewritten on 2026-10-29 and restored; article wording on the subset sizes; `GAP_MIN` as a numerical guard; F1 on the Mac (2026-10-29)

**1. The sealed package PDF.**

**What and when.**
- `data/annotation/agreement_v13/sealed/package/labelling_brief_v1.3.pdf` was found with SHA-256 `25c7eee8...` and 762,428 bytes.
- It is recorded as `53eb749c...`, 561,193 bytes: `c6d3457`, the package manifest, the pre-registration `package.pdfs` and `agreement_v13_rules_pdfs.json`.
- Last write: 2026-10-29 19:23:34 (+05:00). Its creation time is unchanged (2026-10-23 22:51:27), and the package folder has not changed since 2026-10-23 22:51:27. So the file was rewritten in place, not replaced.
- The `conftest` guard of the full pytest run on `1c8f519` caught it, at the teardown of `test_sentiment_final`.

**What changed.**
- It is not an incremental update. The common prefix with the original is 10 bytes; there is one `%%EOF`; `startxref` still reads 513,428 although the file is longer, so the cross-reference table is broken.
- Neither file has annotations, comments, signatures, form fields or XMP metadata.
- The document information is identical: Producer `Skia/PDF m154`, Creator Chrome, CreationDate = ModDate = 2026-10-23 17:50:35 UTC, the title, 27 pages.
- The changed file is the original read as UTF-8 text and written back, verified byte for byte:
  - invalid bytes became U+FFFD (102,520 replacements);
  - CRLF and lone CR became LF;
  - the text was written as UTF-8 with LF.
- So this is a text read and write of a binary file, not an edit of its content.

**Cause: not established.** It is none of the three named possibilities:
- **Not a file saved from Telegram.**
  - Four files were saved from Telegram Web into `logs/benchmark/` at 19:21:42-19:22:38. Each carries a `Zone.Identifier` (`web.telegram.org`); the PDF has none.
  - A browser download renames a temporary file inside the target folder, and the package folder did not change.
- **Not a rebuild by another process.**
  - The package code writes the PDF as bytes (`write_once`), and the page and manifest are unchanged.
  - In every working copy (main tree; worktrees `agreement`, `sentiment`, `step4`), the only writer of the package folder is the package step. The code that reads text with `errors="replace"` or writes with `newline="\n"` never writes back to the file it read.
- **Also excluded:**
  - the test runs: the pytest audit hook recorded no write by the pytest process, and only five project files changed between 19:15 and 19:30 (the four Telegram downloads and the PDF);
  - VS Code: its local history has no entry for the file, and none between 19:00 and 19:45.
- **Not excluded:**
  - a write from another machine over the administrative share `C$`. The only shares are `C$`, `ADMIN$` and `IPC$`; SMB sessions and the Security log need administrator rights;
  - a program not covered above.
  - LF line endings are the default text write on macOS and Linux. That is consistent with a write from the Mac, but not proof.

**Restoration.**
- Evidence copy first, outside the project, hash verified.
- Source (a), the git blob `e6823603` of `data/annotation/agreement_v13/pdf/labelling_brief_v1.3.pdf` in `c6d3457`. The sealed path itself is git-ignored.
- After copying: SHA-256 `53eb749c...`, 561,193 bytes, equal to the record.
- **Independent confirmation:** the author's Mac copy, taken before 29.10, has SHA-256 `53eb749cbfab64c91a6e1878ca9b7c4bd30cbbf6a52bb968583a8d7a02d07030` and 561,193 bytes.

**Everything else matches its record.**
- The package:
  - page file `804b7bc9`;
  - its embedded and recomputed self-hash `45397089`;
  - `items_sha256` `b211fb6c`.
- The superseded package: page, self-hash, items and its four PDFs.
- The rules PDFs in `pdf/`.
- The sealed key `fce9a677` and its salted commitment (`verify_sealed_key`); `doc_ids` `ee13fce3`.
- The frozen agreement labels `6dc13d31` and events `81696c5d` (`frozen_ok`).
- The coder-2 import record (export and page hashes).
- The scored v5 `447a71c0` and the relevance v1 model `2415477b` (pre-registration, bands, draw report).
- v5 `a726e96d`.
- Wave 2: frozen labels `37ddfe65` and events `5d018a05`, the training copy `b4809ed9`, the items map `43f5a453`, and the drift commitment.
- No other mismatch.

**No result is affected.**
- The second annotator labelled on 2026-10-24 from the original file.
- The PDF is not an input to any computation. The agreement files that are inputs (frozen labels, sealed key, coder-2 import) match their records.

**The two `conftest` ERRORs** in the full pytest run on `1c8f519` came from files being saved into the project during the run, not from the tests:
- at the teardown of `test_sentiment_estimate`: `logs/benchmark/PROTOCOL_ADDITION.md` and `benchmark_fd191b9.log`;
- at the teardown of `test_sentiment_final`: the two `benchmark_darwin_*.json` files and the PDF.
- The two files rerun alone: PASS 246, FAIL 0.

**2. Article wording: the degenerate flag and the subset grids.** Added to the article wording:
- The degenerate flag was defined relative to the full-set grid: an empty layer-day, or a - b below the full set's minimum in the same layer.
- Each subset variant now has its own grid on its own p, and its size result is the one reported.
- `ru_only`, `host:blogger` and `host:news` are flagged degenerate but hold size on their own grids.
- `gov_three_bodies` does not hold size (P2 up to 0.104), so its chain result is stated as not size-controlled.

**3. The `GAP_MIN` rule (`1c8f519`) is kept.**
- It is a numerical guard only. A layer-day with one document always gives a = b = p, so the estimator there is 0/0. The rule makes that day empty instead of NaN or ±inf by rounding.
- It does not catch near-zero a - b (`gov_three_bodies` has government days at 2*10⁻⁶ and 8*10⁻⁶). Such days stay in and carry the full noise.
- That is why size is reported per subset grid.

**4. F1 on the Mac.**
- **Command (zsh):** `SP_FT_DEVICE=mps venv/bin/python tests/test_sentiment_final.py`. `docs/REBUILD.md` and the test's docstring had the PowerShell form; both are corrected.
- **Tolerance, recorded before any F1 run on MPS: bitwise.**
- **Basis.**
  - The Mac benchmark at `fd191b9`, `benchmark_darwin_20261029_170100.json` (device mps): 124 rounds of the `xlmr-512-emb-ckpt` fine-tune gave one logits SHA-256, a maximum absolute difference to round 1 of 0.0, and one training loss. Each round: 32 documents, micro-batch 4, accumulation 4, seed 42, from the pretrained state with a fresh optimizer.
  - The CPU run on the Mac, `..._172110.json`: 56 rounds, likewise.
  - This covers what the benchmark measured: one process, XLM-R, one short fine-tune. It does not cover the F1 path (training on the fold, save, load, scoring; mBERT).
- **If F1 on MPS is not bitwise:** stop and report. Any tolerance is recorded before a rerun.

## Sealed PDF: the Mac, script mode and the tests; read-only files; integrity manifest before each pipeline stage (2026-10-29)

**1. The Mac.**
- **The Mac is recorded as unlikely, not excluded.** A mount at 19:23 cannot be ruled out now.

**2. Script mode and the tests.**
- **Timing.** The script-mode run of the full suite on `1c8f519` ran 19:02:15-19:44:09, so 19:23:34 falls inside it. The runner prints no times. The bracket comes from the test logs and the temporary folders the tests create:
  - `test_sentiment_cv` 19:17:11-19:17:33;
  - `test_sentiment_estimate` from 19:17:45;
  - first log line of `test_sentiment_final` at 19:26:41.
  - So at 19:23:34 script mode was running `test_sentiment_estimate`, or at the latest the start of `test_sentiment_final`.
  - pytest was then in `test_sentiment_final` (19:22:17-19:24:00). These are the same two files, and the pytest audit hook recorded no write by them.
- **Search, both modes:**
  - every `tests/test_*.py` and helper `tests/_*.py`, every `__main__` block (script mode only: they add `logger.remove()` and stream setup, nothing else);
  - the scripts the tests call;
  - the JavaScript the tests run.
  - Result: none opens a file under `data/` for writing in text mode, and none rewrites a file it reads (no line-ending or encoding normalisation).
  - The only `errors="replace"` uses are reads or subprocess output, never written back. The only `newline=""` writes go to temporary folders.
  - The only code that writes the package folder is the package step, as bytes.
- **No test or helper could have rewritten the sealed PDF.** Nothing to fix.

**3. Read-only files.**
- **This machine, 2026-10-29:** the read-only attribute is set on the 3 files of `sealed/package/` and on the 4 frozen label files (agreement check and wave 2: labels and events). Hashes are unchanged, and an open-for-write of the PDF is refused.
- **The Mac, after the sync:** the zsh command in `docs/REBUILD.md`.
- **Not on the Mac yet.** The Mac archive did not carry `data/annotation/agreement_v13/labelling/`, so the two frozen agreement files are not on the Mac. They must be part of the sync, or the integrity check stops every stage there.

**4. Integrity manifest before each pipeline stage.**
- **`data/integrity_manifest.json`** (in git): SHA-256 and size of 9 files:
  - the sealed agreement package (page, package manifest, brief PDF);
  - the frozen labels and events of the agreement check and of wave 2;
  - v5;
  - v5 scored with relevance_v1.
  - Each hash is taken from its record and was verified against the file: pre-registration `package`, rules PDFs, the frozen-label records, `training_labels_manifest.json` `v5`, pre-registration `sample.scored`.
  - The package manifest file has no recorded hash. Its content was checked equal to the pre-registration `package` before its hash was taken.
- **`scripts/integrity_manifest.py`:** `require(stage)` stops (SystemExit, nothing written) on any of:
  - a missing manifest;
  - a missing group;
  - a missing file;
  - a different size or SHA-256.
  - Files are read as bytes only.
- **Where it runs.** It is called right after argument parsing, before any work:
  - `sentiment_run.py cv` and `select`;
  - `sentiment_final.py final` and `score`;
  - `sentiment_series.py alpha` and `build`;
  - `sentiment_chain.py`.
  - The dry run is not a listed stage and is not checked.
  - By hand: `venv\Scripts\python scripts\integrity_manifest.py`.
- **Tests first: `tests/test_integrity_manifest.py`**, 28 checks; on the code before, it failed (no manifest, no module).
  - I1: the manifest equals the records in git.
  - I2: on synthetic data, a changed byte, a size, a missing file, a missing manifest or a missing group each stop, with the path and stage; checked files are untouched.
  - I3: every stage calls `require` before its work.
  - I4: the real files pass; the package manifest equals the record; every file in `sealed/package/` is listed; the 7 protected files are read-only. Negative control: with the attribute cleared on one frozen file, I4 failed on exactly that file; the attribute was then restored, hash unchanged.
  - 5 mutants caught.
  - Registry entry `integrity:inputs`.
- **Full suite**, both modes (69 files): PASS 3384, FAIL 2, NOT RUN 0.
  - The two failures are the known `test_paper_refs` D7 and V1 (paper build).
  - No `conftest` error. The read-only attributes broke no test.

## Mac benchmark read; projections; machine and devices chosen; parallel count; the final move (2026-10-29, before the CV checkout is fixed)

**1. The Mac benchmark files** (`logs/benchmark/`, SHA-256 verified against the author's values):

| file | run | SHA-256 |
|---|---|---|
| `benchmark_darwin_20261029_170100.json` | (a), `--device auto` -> MPS | `948f1a63...` |
| `benchmark_darwin_20261029_172110.json` | (b), CPU, 4 threads | `18d49ecd...` |
| `PROTOCOL_ADDITION.md` | protocol | `2b884bac...` |
| `benchmark_fd191b9.log` | job log | `3a4b1d9e...` |

- Both runs were on battery: 60 % at the start of (a), 48 % at the start of (b). Low Power Mode was off.
- The sustained-load check (c) is postponed to AC, before the first CV run, as recorded in `PROTOCOL_ADDITION.md`.
- **Rates** (per unit = per document; 32-document fine-tune, 300-document LaBSE):

| run | rate used | FT train, s/unit | FT inference, s/doc | LaBSE, docs/s |
|---|---|---|---|---|
| Windows `fd191b9`, CPU | median (as in `6a9357e`) | 5.721 | 0.672 | 3.59 |
| Mac (b), CPU 4 threads | median (no drift: last/first round 0.96) | 0.399 | 0.059 | 44.5 |
| Mac (a), MPS | **late run** (rounds in the last 300 s; the round time rose 8.3 -> ~ 10 s) | 0.167 | 0.033 | 80.6 |

- **Device-specific outputs.** On MPS all 124 rounds gave identical logits within one run (one SHA-256, maximum difference 0.0). The CPU run likewise (56 rounds). But the MPS and CPU training losses differ (1.08627 against 1.11154). So a model's outputs are device-specific.

**2. Projections** (hours; method of `6a9357e`).
- **Method.** Windows hours at the `fd191b9` speed x the Mac/Windows ratio of the matching component: FT train for CV and final training, FT inference for scoring, LaBSE for the e5 store.
- **Unit counts** (`6a9357e`): CV and final training on 765 units (722 on-topic documents + 43 kz halves). Scoring on 283,093 units: the recorded rule is «all 283,093 v5 documents ... Parallel posts use the Russian half» (record «Remaining code...», `score`; `SENTIMENT_MODEL_DESIGN`: the document's S is the ru half). So one unit per document, of which 2,000 are parallel. The e5 store (record G, option (a)) is 283,093 + 43 kz halves = 283,136 encodings.
- **Labels:**
  - M = measured model (XLM-R in the benchmark);
  - S = scaled, not measured: `mbert_ft` by the XLM-R ratios; `bilstm`, `tfidf_lr` and `e5_lr` by the CPU transformer ratios;
  - L = LaBSE as a stand-in for the e5 encoder.

| step | model | Windows CPU | Mac CPU | Mac MPS |
|---|---|---|---|---|
| e5 store, full (a) | e5-small (L) | 2.46 (measured 2026-10-12) | 0.20 (<= 1.77 at LaBSE throughput) | 0.11 (<= 0.98) |
| CV | `mbert_ft` (S) | 13.45 | 0.94 | 0.39 |
| CV | `xlmr_ft` (M) | 10.47 | 0.73 | 0.31 |
| CV | `bilstm` (S) | <= 0.78 | 0.05 | - |
| CV | `tfidf_lr`, `e5_lr` (S) | minutes | minutes | - |
| final training | `mbert_ft` / `xlmr_ft` | 3.40 / 2.60 | 0.24 / 0.18 | 0.10 / 0.08 |
| final training | `bilstm` / LR | <= 0.78 / minutes | 0.05 / minutes | - |
| scoring v5 (283,093) | `mbert_ft` / `xlmr_ft` | 45.90 / 39.20 | 4.01 / 3.43 | 2.25 / 1.92 |
| scoring v5 | `bilstm` / `tfidf_lr` / `e5_lr` | 0.23 / 0.08 / minutes | 0.02 / 0.01 / minutes | - |

- **Totals, CV of all five + final training + scoring of the selected model:**

| machine and devices | LR or BiLSTM | `xlmr_ft` | `mbert_ft` |
|---|---|---|---|
| Windows, CPU | 24.9-25.8 | 66.6 | 74.1 |
| Mac, MPS for transformers, CPU for the rest | 0.8 | 2.8 | 3.1 |
| Mac, CPU only | 1.7-1.8 | 5.3 | 6.0 |


**3. Machine: by comparison.**
- **Hard constraints:**
  - CV of all five, selection, final training and v5 scoring on one machine;
  - one device per candidate across all its folds, its final training and its scoring;
  - F1 bitwise on that machine and device (`5581d0a`).
- **The one-device rule is enforced by the code:** the fold-part key holds the device; `select` compares fold devices; final training refuses a device other than its OOF fold devices; scoring uses the final model's device.
- **Options** (a split of the stages across machines violates the first hard constraint and is not an option):

| | Windows laptop, CPU | **Mac** |
|---|---|---|
| hard constraints | F1 passes bitwise on Windows CPU (full suite) | F1 on the Mac's CV devices **pending**. The choice holds only if it passes; otherwise stop and report (`5581d0a`) |
| 1. expected date of the chain-test result | from 2026-10-30: ~ 2026-10-31 to 11-01 (LR or BiLSTM selected), ~ 2026-11-02 to 11-03 (transformer) | from 2026-10-30: about one working day of transfer, checks (full suite, F1, (c)) and the kz-halves store code, then ~ 1-4 h of compute (e5 store, CV, final, scoring). ~ 2026-10-31 for any selected model |
| 2. future reproducibility | the laptop is given away after this semester; no rerun on the same machine afterwards | the Mac stays |
| 3. operational risk | the unexplained in-place rewrite of the sealed PDF on this machine (cause not established); 25-74 h unattended runs | the move itself (checked against the SHA-256 manifest); MPS repeatability across processes not yet measured (F1 pending); thermal behaviour on AC (c) pending |
| 4. earliest finish | 25-74 h of compute | 1-6 h of compute |

- **Chosen: the Mac.** It is ahead on every criterion. The constraint F1 is checked on the Mac before the first CV run.
- **Rejected: Windows.** It is later on the date, it cannot be reproduced on the same machine after the laptop is given away, and it carries the unexplained file rewrite.
- **Limitation, recorded:**
  - After the laptop is given away, relevance v1 cannot be rerun on its official machine (Windows, «one machine per model»).
  - Its artifacts are kept by hash: `models/relevance_v1/final/model.json` `2415477b...`, `data/filtered/all_documents_v5_scored_v1.parquet` `447a71c0...`, and the relevance v1 logs. All are in the transfer manifest.

**4. Devices: by comparison** (criteria: one device per object for its whole life; bitwise repeatability; then time).

| object | options | 1 | 2 | 3 | choice |
|---|---|---|---|---|---|
| `tfidf_lr`, `e5_lr` | CPU only (`resolve_device` returns `cpu` for non-transformer models) | yes | F1 bitwise on CPU covers `tfidf_lr` | minutes | **CPU** |
| `bilstm` | CPU (code); MPS would need a code change | yes | F1 bitwise on CPU covers `bilstm`; LSTM on MPS untested | <= 0.1 h either way | **CPU** |
| `mbert_ft`, `xlmr_ft` | MPS or CPU | yes for both (enforced by code) | on the Mac both devices gave identical logits across rounds within one run; cross-process repeatability measured for neither; F1 pending for both -> no difference established | MPS 2.8-3.1 h against CPU 5.3-6.0 h for the whole pipeline | **MPS** |
| e5 store build | CPU (`relevance_encoders.load_encoder` pins `device="cpu"`); MPS would need a code change | yes (one build, with the 43 kz halves) | the CPU path is the one the store's `verify` checks; MPS encoding was never exercised | CPU 0.20 h (<= 1.77) against MPS 0.11 h (<= 0.98) | **CPU** |

- The current plan stands: CPU for `tfidf_lr`, `e5_lr`, `bilstm`; MPS for `mbert_ft`, `xlmr_ft`. The e5 store is built on CPU.
- **Commands** (devices explicit, never `auto`):
  - `sentiment_run.py cv --model mbert_ft --device mps`, likewise `xlmr_ft`;
  - `--device cpu` for the other three;
  - final training with the same device.
- **F1 coverage.** F1 fine-tunes a tiny BERT through the `mbert_ft` code path, plus `tfidf_lr` and `bilstm`. It checks the code path on the device, not the real backbones. `xlmr_ft` at full size on MPS is covered only by the benchmark, within one process.
- **The e5 store is not ready on either machine.**
  - `e5_inputs` refuses a store built on another machine («decision 3»), so the Mac needs its own store (option (a)).
  - It also needs the 43 kz halves of the labelled parallel posts, while `embed_store.py` keeps only the ru half (`units["half"] != "kz"`).
  - So the store with the 43 kz halves of record G is still code to write, tests first, before the e5 store build. It is written on the Mac after the transfer.

**5. The parallel count.** v5 has 283,093 documents, of which 2,000 are parallel. It is not a cap or a truncation:
- **The code.** `filter_and_annotate.py` assigns `parallel` per post by a rule: Kazakh share of the language-detected paragraph letters in 0.35-0.65, at least 20 letters per block. No limit applies to the label. The only caps nearby are `MAX_CHARS` (20,000 characters per text) and `DEFAULT_POST_LIMIT` (20,000 posts per channel, collection).
- **The recorded statistics.** The v5 report has `by_language.parallel` = 2,000. The e5 store record (2026-10-12) has «2,000 parallel posts stored». v5[`keyword_pass`] gives 854 parallel in its 6,953 government documents, the recorded v4 statistic (`CLASSIFIER_PRECHECK`, H3).
- **The distribution.**
  - By layer: government 1,985 and blogger 15, all posts, 2.8 % of the 71,351 posts.
  - Spread unevenly over 14 channels: 915, 517, 480, 29, 26, 16, 4, 3, 3, 2, 2, 1, 1, 1.
  - Present on 243 days from 2025-12-01 to 2026-08-31, so not cut at any channel or date.
- The round number is a coincidence.

**6. The final move to the Mac.**
- This is the last move of the project, not a two-machine sync. After the Mac verifies the transfer, no commits are made on Windows.
- `scripts/dev/untracked_manifest.py` now:
  - treats `*.session.bak` as a secret;
  - withholds the file name of the agreement-check coder-2 export, as for wave 2.
  - Tests first: `tests/test_untracked_manifest.py`, 12 checks, 4 mutants caught.
- **Backup.** The repository has no remote. The git bundle in the transfer archive is its only copy off this machine. A second copy of the whole archive is required off the Mac before the laptop is wiped.
- **Full suite**, both modes (69 files): PASS 3387, FAIL 2, NOT RUN 0. The two failures are the known `test_paper_refs` D7 and V1.

## Stage comments renamed (2026-10-30)

**1. Scope.**
- History is unchanged.
- Unchanged as well:
  - records, and every file whose hash is recorded (one data file is re-stored with the same bytes, point 9);
  - logs;
  - `paper/` (including its modules, venues, sources and `tests/test_paper_check.py`).
- The change is one commit on Windows, before the transfer to the Mac. It also carries one code fix (point 8) and the line-ending check (point 9).

**2. Not part of this release.**

**3. Not part of this release.**

**4. Not part of this release.**

**5. Stage comments renamed** to «этап NN» (in Kazakh «NN-кезең»), and to «задание» where the task of a stage is meant. Seven scripts:
- `annotation_helpers.py`, `annotation_ui.py`;
- `build_annotation_sample.py`, `fetch_nationalbank_rss.py`, `filter_and_annotate.py`, `parse_nationalbank_web.py`, `utils.py`.

- **`REVIEWED_CHANGES`** (`scripts/relevance_diagnostics.py`) pins the five renames that `changed_code` would otherwise list newly:

  | path | blob |
  |---|---|
  | `build_annotation_sample.py` | `779bbc7e...` |
  | `fetch_nationalbank_rss.py` | `5f20b0f7...` |
  | `filter_and_annotate.py` | `863b85af...` |
  | `parse_nationalbank_web.py` | `b062919a...` |
  | `utils.py` | `e02b26f8...` |

  - `annotation_helpers.py` and `annotation_ui.py` are not pinned. Both are already listed for earlier substantive changes, and pinning would hide those.
- **`tests/test_reviewed_changes.py`** (17 checks) proves each pinned rename non-functional.
  - R2/R3: the AST against `27ea056` is identical except the listed string literals, each listed by category and SHA-256: 6 docstrings, 1 `argparse` description (`build_annotation_sample.py`), 1 report text (`parse_nationalbank_web.py`, the `EXCLUDED_SECTIONS` reason).
  - Comment-only edits leave the AST identical (`filter_and_annotate.py` two comments, `annotation_helpers.py` two comments).
  - `__doc__` is read in none of these modules.
  - N1-N3: a changed number, an unlisted literal and a foreign blob are each caught.

**6. Not part of this release.**

**7. Checks before this commit** (HEAD `27ea056`, outputs in a temporary folder; verbatim):
- `scripts/integrity_manifest.py`: «манифест целостности: файлов 9, расхождений 0» (exit 0).
- `relevance_score.py verify --no-share-check --summary <tmp>`: «Проверка: все проверки пройдены» (exit 0; metadata commit `fd191b9`, `code_clean` True).
- `relevance_diagnostics.py --out <tmp>`, and the same with `--scoring-gap` (exit 1, both):
  `relevance_v0.StaleArtifact: код, который строил и читает входы, изменился с 488a7ce: ['scripts/annotation_helpers.py', 'scripts/annotation_ui.py', 'scripts/coder2_import.py', 'scripts/coder2_package.py', 'scripts/sentiment_series.py', 'scripts/training_labels.py']`.
- `sentiment_series.py alpha --out <tmp>`: exit 0, «манифест целостности: 9 файлов совпадают (этап series)».
- `sentiment_chain.py --series-dir <tmp> --out <tmp>` (exit 1; no series yet):
  `FileNotFoundError: [Errno 2] No such file or directory: '<tmp>\series\deconvolution.parquet'`.
- `sentiment_run.py dry-run --out <tmp>` (exit 0):
  - `tfidf_lr`: «ячейке 1|gold|blogger не с кем слиться в слое blogger»;
  - `e5_lr`: «хранилище v5_e5-small_b.parquet: машина None ≠ {'os': 'Windows', 'machine': 'AMD64', 'processor': 'Intel64 Family 6 Model 142 Stepping 10, GenuineIntel'} (решение 3)»;
  - `bilstm` ran.
  - Its work folder `logs/sentiment_v1/` was created by this check and removed afterwards.
- `HF_HUB_OFFLINE=1 embed_store.py verify --summary <tmp>` (exit 1): point 8.

**8. `embed_store.py verify`: a code error, fixed.**
- Before (HEAD `27ea056`), verbatim:
  ```
  File "...\scripts\embed_store.py", line 378, in verify
    p = reproduce_p(emb, v5, model)
  File "...\scripts\embed_store.py", line 304, in reproduce_p
    out[s:s + chunk] = rcv.platt_apply(model.raw(X), *model.platt)
  File "...\scripts\relevance_score.py", line 158, in raw
    return self.head.raw(X)
  AttributeError: 'NoneType' object has no attribute 'raw'
  ```
- Cause: since `52fe83e` (2026-10-21) `relevance_score.MODEL_DIR` and `SCORED_PATH` point to relevance v1 (M2, no head). `verify` took its defaults from them, but the store reproduces p_on_topic of relevance v0 (M3 head on e5-small, variant b, parallel -> ru). The store itself was not stale; its last passing check (`logs/embed_store/verify.json`, commit `04a2e0c`) used the v0 model and `all_documents_v5_scored.parquet`.
- Fix:
  - `verify` defaults to `models/relevance_v0/final` and `data/filtered/all_documents_v5_scored.parquet`;
  - `reproduce_p` refuses a model without a head with a `ValueError` naming M3.
- Tests first: `tests/test_embed_store.py`, 50 checks. E8 (+1: a model without a head -> `ValueError`) and E10 (3: the defaults) failed 4 on the old code and pass after.
- After the fix, the same command (exit 0), all 12 checks pass:
  - `p_on_topic_reproduced`: 283,093 documents, max |Δp| 0.00099 (tolerance 0.01), 16 threshold flips;
  - `fresh_p_vs_scored`: 200 documents re-encoded, max |Δp| 4.1*10⁻⁷ (tolerance 10⁻⁴).
- `embed_store.py` is not pinned in `REVIEWED_CHANGES` (functional change).
- The store is still rebuilt and verified on the Mac (record G).

**9. Line endings: the Mac's checkout.**
- The bundle of `27ea056` cloned with `-c core.autocrlf=false -c core.eol=lf`. `git ls-files --eol`:
  - every text file is LF in the working tree (302);
  - the 6 `-text` files stored with CRLF stay CRLF;
  - 23 binary and 2 empty files.
- `scripts/integrity_manifest.py` on that clone, with its 9 untracked files copied in: «манифест целостности: файлов 9, расхождений 0» (exit 0). All 9 are untracked and travel byte-exact in the archive.
- **Every recorded SHA-256** was matched. Recorded means 64 hex digits, or a prefix of at least 8 followed by an ellipsis.
  - Searched: the tracked text files of the clone and the untracked text records, 739 files; the coder-2 return folders were not read.
  - Matched against:
    - the clone's files (the Mac's bytes);
    - the Windows working copy;
    - every blob in the history, as stored and with CRLF line endings;
    - the archived files.
  - 1,167 values match a blob or an archived file; 72 match the clone's file.
  - 150 match no file. These are content hashes (commitments, items blocks, page self-hashes, doc_id lists) and files no longer present. None equals any LF or CRLF form of any blob.
  - 18 match only the Windows CRLF copy of a tracked file:
    - `data/annotation/wave2/kappa_drift_totals.json` (`82e2ee85...`): this file, «Comparison with wave 2», and `logs/agreement_v13/agreement_kappa.json`. It is the only one outside `paper/`.
    - `paper/facts.json` (73 facts), `paper/sources/manifest.json` (7), `paper/sources/rerun_checks.json` (3): unchanged here (point 10).
    - `logs/mac_move/untracked_manifest.json` (11 entries). These name untracked files (the backups snapshot, `logs/estimation_mc/`, `logs/truncation_summary_...`) whose bytes equal a tracked file's Windows copy. Those files travel byte-exact and match.
  - Named records:
    - the clarification sheet `46e96d2e...` (`docs/AGREEMENT_V13_CLARIFICATIONS.md`) matches the clone and the blob;
    - the rule PDFs, the codebook PDF `01a5a439...`, the pre-registration's package and key hashes, the sealed wave-2 files and the frozen labels match the clone or the archive.
  - 9 records match the clone and the blob but not the Windows CRLF copy, because they were computed from LF bytes:
    - the clarification sheet;
    - `docs/AGREEMENT_V13_INSTRUCTIONS.md`;
    - `rejection_v1.3_recheck_queue.official.json`;
    - six recheck CSVs.
    They verify on the Mac; no change.
- **`kappa_drift_totals.json`, chosen by comparison:**
  - `text eol=crlf`: the blob stays LF and every checkout writes CRLF. The working copy matches on both platforms; the blob itself does not. No precedent.
  - `-text` and re-add (`git add --renormalize`): the blob is the recorded CRLF bytes, so the working copy and the blob match on every platform. History and record text unchanged. Precedent: `c81dfae` and `e9fe0d9`, the same class of files (`e9fe0d9` used exactly this).
  - **Chosen: `-text` and re-add.** The committed blob's SHA-256 is `82e2ee85...`. The working-copy bytes are unchanged. `agreement_v13.py` reads the file as JSON only.

**10. Paper facts (2026-10-30).**
- The `scripts/utils.py` docstring edit changes the file's SHA-256, which `paper/facts.json` records for `pseudo.hash_hex_chars`. The value (16) is unchanged.
- On Windows `test_paper_facts` F2 reports this one fact stale until the move.
- On the Mac's LF checkout all 73 facts with a recorded source hash are stale anyway:
  - 46 from sources outside `paper/sources/`: 27 `data/filtered/all_documents_v5_report.json`, 13 `data/sources.json`, 3 `data/keywords_economic_discourse.json`, 2 `docs/truncation_summary_wave3_2026-09-06.json`, 1 `scripts/utils.py`;
  - 27 from `paper/sources/v5_aggregates.json`.
- Likewise `paper/sources/manifest.json` and `rerun_checks.json` record the CRLF bytes of the tracked copies in `paper/sources/estimation_mc/`. Their originals in `logs/estimation_mc/` travel byte-exact.
- The paper build rebuilds these on the Mac. `paper/` is not touched here.
- **Open item for the paper build:** hash fact sources with normalized line endings (or the git blob), so that facts do not depend on the platform.

**11. Full suite**, both modes: PASS 3,411, FAIL 3 in each mode (pytest and script mode): `test_paper_refs` D7 and V1 (known), `test_paper_facts` F2 (point 10). No other failure.

## Checks after the cleanup commit; end-to-end check on an LF checkout (2026-10-30)

**1. Commit message.**
- Decision: amend that commit before anything referenced it or left this machine. The message and the removed-files table of the record above now name the removed files by description, each with its git object.
- The cleanup commit is `5711a1b`. Its tree differs from `3a4d72e` only in that table.
- The message check over `27ea056..HEAD` prints nothing.

**2. Checks after `5711a1b`** (the commands of point 7 of the record above; outputs in a temporary folder; verbatim):
- `scripts/integrity_manifest.py`: «манифест целостности: файлов 9, расхождений 0» (exit 0).
- `relevance_score.py verify --no-share-check --summary <tmp>`: «Проверка: все проверки пройдены» (exit 0).
- `relevance_diagnostics.py --out <tmp>`, and the same with `--scoring-gap` (exit 1, both):
  `relevance_v0.StaleArtifact: код, который строил и читает входы, изменился с 488a7ce: ['scripts/annotation_helpers.py', 'scripts/annotation_ui.py', 'scripts/coder2_import.py', 'scripts/coder2_package.py', 'scripts/embed_store.py', 'scripts/sentiment_series.py', 'scripts/training_labels.py']`.
- `sentiment_series.py alpha --out <tmp>`: exit 0, «манифест целостности: 9 файлов совпадают (этап series)».
- `sentiment_series.py build --out-dir <tmp>` (exit 1): the same `FileNotFoundError` as before (`all_documents_v5_sentiment_v1.parquet`).
- `sentiment_chain.py --series-dir <tmp> --out <tmp>` (exit 1): the same `FileNotFoundError` (`<tmp>\series\deconvolution.parquet`).
- `sentiment_run.py dry-run --out <tmp>` (exit 0):
  - the `tfidf_lr` and `e5_lr` refusals are identical to before, character for character;
  - `bilstm` ran;
  - its work folder `logs/sentiment_v1/` was removed.
- `HF_HUB_OFFLINE=1 embed_store.py verify --summary <tmp>`: «Проверка: все проверки пройдены» (exit 0).
- **Compared with before: no refusal added.**
  - The `relevance_diagnostics` refusal is the same; its list adds `scripts/embed_store.py`, the fix of point 8.
  - `embed_store.py verify` went from `AttributeError` (exit 1) to all checks passed.
  - The same checks at `3a4d72e` gave identical lines.

**3. End to end on an LF checkout.** A provisional archive of `5711a1b` was built, extracted and checked, then replaced by the final archive.
- The bundle was cloned with `-c core.autocrlf=false -c core.eol=lf`:
  - HEAD = `WORKING_COMMIT.txt` = `5711a1b`;
  - `untracked/` copied in; no modified tracked file.
- `git ls-files --eol`:
  - 290 text files LF;
  - 7 `-text` files with CRLF as stored, among them `kappa_drift_totals.json` (working copy = blob = `82e2ee85...`);
  - 23 binary.
- `scripts/integrity_manifest.py`: «манифест целостности: файлов 9, расхождений 0» (exit 0).
- The recorded SHA-256 scan, repeated on this clone:
  - CRLF-dependent records remain only in `paper/` (`facts.json`, `sources/manifest.json`, `sources/rerun_checks.json`);
  - and in `logs/mac_move/untracked_manifest.json`, whose entries name untracked files that match byte for byte in the archive.
  - `kappa_drift_totals.json` and the clarification sheet match the clone.
- Full suite (pytest) on that clone: PASS 3,403, FAIL 11, all in `paper/` tests:
  - `test_paper_refs` D7 and V1 (known);
  - `test_paper_facts` S11 (7 files of `paper/sources/estimation_mc/`) and F2 (73 facts; the test label shows the first two);
  - `test_paper_figures` G7. The fresh build on Windows writes CRLF and the LF checkout has LF; not expected on the Mac.
  - No failure outside `paper/`.

**4. Not part of this release.**

**5. Not part of this release.**

## Transfer to the Mac; environment; only working copy (2026-10-30)


**1. Transfer.**
- The hashes:

| file | size, B | SHA-256 |
|---|---|---|
| `final_move.tar` | 2,188,380,160 | `c369b0ebec4b2de8d5e283e4d7aa6457c7a751febad30332e65312c363509a56` |
| `MANIFEST.json` (in the archive) | | `61f1f658ff1611b051a7a6708a502caa7c152cdb3a3d89279d7a90896540d00c` |
| `sentiment_pipeline.bundle` (in the archive) | 135,877,634 | `738175bcb606250e8dcb893ae92533a53f75ccd1f746f9aa2dcc71aee3ad86b7` |

- `final_move.tar.sha256` was written on Windows and ends in CR LF. `shasum -a 256 -c` as shipped looks for a file named `final_move.tar` + CR and fails. The check is `tr -d '\r' < final_move.tar.sha256 | shasum -a 256 -c -`: `final_move.tar: OK`.
- The manifest check of §4 step 3 printed `2247 files OK`.
- The clone is at `98dbfba`, equal to `WORKING_COMMIT.txt`; after the data copy no tracked file is modified.

**2. Not part of this release.**

**3. Not part of this release.**

**4. §4 steps 6-8, done.**
- Python 3.14.2; venv at `~/Projects/diss/kzflow/venv`; `torch 2.14.0`, MPS available; the rest of `requirements.txt` without the Windows lines.
- Models in the Hugging Face cache, at their recorded revisions:

| model | revision |
|---|---|
| `FacebookAI/xlm-roberta-base` | `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` |
| `google-bert/bert-base-multilingual-cased` | `3f076fdb1ab68d5b2880cb87a0886f315b8146f8` |
| `intfloat/multilingual-e5-base` | `d128750597153bb5987e10b1c3493a34e5a4502a` |
| `intfloat/multilingual-e5-small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` |
| `sentence-transformers/LaBSE` | `836121a0533e5664b21c7aacc5d22951f2b8b25b` |

- `chmod a-w` on 7 files (the sealed package 3, the frozen agreement labels 2, the frozen wave-2 labels 2).
- `scripts/integrity_manifest.py`: «манифест целостности: файлов 9, расхождений 0».

**5. Secrets and data collection.**
- `.env` and the Telethon sessions were not transferred.
- Data collection is not needed on the Mac: the window is closed and the corpus frozen. If it is ever needed, a new Telethon session is created here.

**6. Second copy of the archive: pending.**
- Medium: an external USB drive. Its verification against `final_move.tar.sha256` is recorded separately when its output is available.

**7. Only working copy.** From now on this Mac is the only working copy. No commits on Windows.

**8. `3a4d72e`.**
- References:
  - this file: «Checks after the cleanup commit...», point 1 (two lines) and point 2 («The same checks at `3a4d72e` gave identical lines»);
  - none in tracked files otherwise, in `logs/`, `models/`, `data/` or the backups.
- `3a4d72e` was replaced by `5711a1b`. Checks ran on it (the point 2 above); no training or scoring ran on it.

## Parquet through one helper; hang at process exit on the Mac; final line of each stage (2026-10-31)

**1. The hang.** In the script-mode suite of 2026-10-30, `tests/test_codeswitch_scan.py` printed all its checks and then did not exit (2 h 51 min at 0 % CPU; the author killed that child).
- Stack (`sample`, a hang reproduced 2026-10-30):
  - main thread: C `exit()` -> `arrow::internal::ThreadPool::~ThreadPool` -> `Shutdown`, waiting for a worker;
  - worker: `arrow::py::PyReadableFile::~PyReadableFile` -> `PyGILState_Ensure` -> `PyThread_hang_thread` -> `pause`.
- Mechanism: Python 3.14 parks for good a thread that takes the GIL during interpreter shutdown; the process exit then waits for that thread.
- Versions: Python 3.14.2, pandas 3.0.3, pyarrow 24.0.0, macOS 26.7.1, arm64.
- The exact trigger inside the test was not isolated. No upstream report of this hang was found.

| runs of `test_codeswitch_scan.py` or a stand-in | hung |
|---|---|
| the test, before the fix | 10 of 72 |
| minimal read scripts, before the fix | 0 of 170 |
| load, lexicon and scan of the test only, before the fix | 0 of 72 |
| the test, `pd.read_parquet` patched to `LocalFileSystem`, before the fix | 0 of 46 |
| the test, after the fix (`scripts/dev/exit_hang_check.py`, runner pipe, 3 workers) | **0 of 72**, one-sided 95 % upper bound 4.1 % |
| minimal write then exit, after the fix | 0 of 50, upper bound 5.8 % |
| pipeline-like read, merge, write, after the fix | 0 of 50, upper bound 5.8 % |

**2. Which calls pass a Python file to pyarrow** (measured on the versions above: an `open` audit hook, and the argument type reaching `pq.read_table` and `pq.write_table`):

| call on a local path | Python file object |
|---|---|
| `pd.read_parquet(path)` | **yes** (`BufferedReader`) |
| `pd.read_parquet(path, filesystem=LocalFileSystem())` | no |
| `pq.read_table`, also with `filters`; `pq.ParquetFile`; `pq.read_schema`; `pq.read_metadata` | no |
| `DataFrame.to_parquet(path)` | **yes** (`open` for writing) |
| `DataFrame.to_parquet(path, filesystem=LocalFileSystem())`, `pq.write_table`, `pq.ParquetWriter` | no |
| `io.BytesIO` passed to a read | yes, by type (not probed) |

The four write routes gave identical bytes.

**3. The fix (`102fe96`).**
- `scripts/parquet_io.py` opens every local read and write through `LocalFileSystem` and reads bytes through a pyarrow buffer. A Python file object or `None` raises `TypeError`.
- Its writes announce themselves to the audit hook, so the test guard still sees them.
- All 425 direct calls in 74 files of `scripts/`, `scripts/dev/` and `tests/` were replaced, and seven `BytesIO` reads were changed to bytes.
- Guard: `tests/test_parquet_io.py` G1 parses every `.py` in the repository, with negative controls for each kind of call. Exceptions, the complete list:
  - `scripts/parquet_io.py`;
  - `scripts/dev/parquet_fingerprint.py`, the one-off plain read, outside the suite;
  - `paper/`, which belongs to the paper build.
- `tests/test_conftest_paper_guard.py` P3 now writes through a native pyarrow file instead of `pq.write_table`: the check is the same, a write past the hook.
- **Open item for the paper build:** `paper/` holds no `.py` file and no direct call, so nothing is left there. `scripts/paper_facts.py` is under `scripts/` and was replaced like the rest.

**4. Equality.** `scripts/dev/parquet_fingerprint.py record` read each file once with the plain read, each in its own process. `data/parquet_fingerprints.json` holds a hash of values, dtypes, index, Arrow schema and schema metadata for v5, v5 scored with relevance_v1, `coordinated_v5` and the six label files of `training_labels_manifest.json`. Test F1 compares the helper's output with these records for both `read_parquet` and `read_table`; no test performs the plain read. The alpha file and the sentiment scores are series inputs too: alpha is compared below; the sentiment scores do not exist yet.

**5. Provenance.** Before and after the edits, on the same commands:

| check | before | after |
|---|---|---|
| `integrity_manifest.py` | files 9, mismatches 0 | same |
| `relevance_score.py verify --no-share-check` | all checks passed | same |
| `relevance_diagnostics.py`, with and without `--scoring-gap` | refusal below (exit 1) | same text |
| `sentiment_series.py alpha` | exit 0 | exit 0, byte-identical file |
| `sentiment_series.py build`, `sentiment_chain.py` | `FileNotFoundError`, no sentiment scores or series yet | same |
| `embed_store.py verify` | all checks passed | same |

The refusal, verbatim, on both sides: `relevance_v0.StaleArtifact: код, который строил и читает входы, изменился с 488a7ce: ['scripts/annotation_helpers.py', 'scripts/annotation_ui.py', 'scripts/coder2_import.py', 'scripts/coder2_package.py', 'scripts/embed_store.py', 'scripts/sentiment_series.py', 'scripts/training_labels.py']`. **No new refusal.**
- What would have refused without a pin: `changed_code` and `check_inputs` for every edited file that existed at `488a7ce`, and `new_loaded_code` for the new module.
- Everything from relevance v1 cannot be regenerated here (its official machine was the Windows laptop). It stays readable through 16 new blobs in `REVIEWED_CHANGES` and `scripts/parquet_io.py` in `NOT_INPUT_CODE`. Proof: `tests/test_reviewed_changes.py` R5 (the AST of each edited script equals that of `7a302e5` after substituting the calls back) and F1.
- Commit-bound artifacts: the parts of a relevance rerun and of the e5 store are recomputed under a new commit. The e5 store is built after the code is final.
- Regenerated here as a check: `coordinated_v5.parquet` byte-identical, and the alpha file byte-identical.

**6. A process killed after writing its outputs.** A real `SIGKILL` in a separate process, `tests/test_stage_done.py`:

| stage | killed mid-way | killed after all outputs, then rerun |
|---|---|---|
| CV | 2 folds from parts, the rest computed; OOF equal to an uninterrupted run | 5 folds from parts, no fit, same `p` |
| scoring | 3 parts from files, the rest computed; scores equal | all parts from files, file byte-identical |
| e5 encode | 2 parts from files | nothing computed, parts byte-identical |
| series | not tested | **no parts: rebuilt in full, byte-identical** |

- Final training and the chain test were read, not killed: no parts, atomic writes. A rerun redoes them.
- Each stage that still runs now prints `<stage> outputs written and verified` from Python after checking its outputs (`scripts/stage_done.py`): `cv <model>`, `select`, `final <model>`, `score <model>`, `series alpha`, `series build`, `chain`, `e5 encode`, `e5 assemble`, `e5 verify`. A failed check means no line and a refusal. Relevance v1 scripts have no such line.
- A process that printed the line and stays at 0 % CPU can be killed.

**7. Script-mode runner.** A timeout per file, `SP_TEST_TIMEOUT_S`, default 900 s (`de2ae01`). pytest has no such timeout.

**8. Open items.**
- `sentiment_finetune feasibility` on non-Windows: `free_mb` is `None`, so the comparison raises `TypeError`. Not used in CV.
- Expected in the full suite on this Mac: S11 x7, F2, D7, V1, G7 x2, and 2 NOT RUN (Windows memory peaks, `7a302e5`).

## Stages after their final line; the pytest run that outlasted its timeout; sleep during the hang measurements (2026-10-31)

**1. Rule.** A stage that has printed its own final line is never rerun. A stage killed before its final line is rerun from scratch. Series, final training and chain need no resume logic.

**2. Full suite at `097f21c`.** pytest and script mode (72 files): PASS 3,579, FAIL 12, NOT RUN 2. The failures in both modes are the same lines, exactly S11 x7, F2, D7, V1, G7 x2. F1 on MPS and on CPU: exit 0. No hang; the run took 12 minutes under `caffeinate -i`.

**3. The run that outlasted its timeout.** One earlier `pytest`, started without `caffeinate`, printed its summary at 230.43 s while the command was still running at 590 s.
- It ran on HEAD `7a302e5` with the helper edits uncommitted, so before `102fe96`.
- It was not an exit hang. The command ended by itself, unkilled, at 05:13:11, 4 s after a DarkWake at 05:13:07 (`pmset -g log`). A process parked in the exit deadlock does not end by itself.
- It fits sleep. The Mac went into Idle Sleep at 04:17:15 on battery and woke only briefly until then. pytest's timer does not count sleep on macOS; the 590 s and the 66 minutes of the command are wall clock.

**4. Sleep during the hang measurements.** All pre-fix batches ran without `caffeinate` except one, so the log was checked against the 10 of 72:

| batch (local time) | runs | hung | sleep inside the batch |
|---|---|---|---|
| 2 runs to a file, 23:38 | 2 | 0 | no |
| 2 runs, `caffeinate`, stack sampled, 23:38 | 2 | 1 | no |
| pipe and `/dev/null`, 00:08 | 20 | 0 | no |
| `nice` and plain, 00:11 | 24 | 6 | no |
| plain, 01:04 | 24 | 3 | **yes**, 01:07:32 to 01:12:09 |

- That driver measured its 60 s by wall clock, so a run in flight across that sleep could be counted as hung. The three hangs of the last batch are therefore not firm. No run with the `LocalFileSystem` patch interleaved in that batch was counted as hung.
- Excluding it: **7 of 48**. The mechanism does not rest on the rate: the stack was sampled from a live hang.
- The 0 of 72 after the fix ran under `caffeinate` with a monotonic timeout, so it is not affected.
- Long jobs on this Mac run under `caffeinate -i`.

## Sustained-load check (c) on AC; worktree for it (2026-10-31)

Two consecutive `benchmark_machine.py run --device auto` runs, c1 and c2, on AC, at `fd191b9` (dirty = 0), 18:27-19:07, nothing else running. Copies in `logs/benchmark/` (`benchmark_darwin_c1.json` `90cd2bde...`, `benchmark_darwin_c2.json` `de6b7b3f...`, `benchmark_c_job.log`). Compared with run (a), on battery, `benchmark_darwin_20261029_170100.json`:

| run | power | rounds | median round, s | FT train, s/unit, last 300 s | FT inference, s/doc, last 300 s | LaBSE, docs/s, last 300 s |
|---|---|---|---|---|---|---|
| (a) | battery | 124 | 9.86 | 0.1667 | 0.0326 | 80.8 |
| c1 | AC | 124 | 10.05 | 0.1699 | 0.0332 | 79.6 |
| c2 | AC, straight after c1 | 114 | 10.59 | 0.1785 | 0.0348 | 76.3 |

- **Battery against AC.** c1 is within 2 % of (a) on every rate, and slightly slower: AC gives no speed-up.
- **Drift.** The median round rises within c1 from 8.90 s (first quarter) to 10.33 s (last quarter) and is 10.53-10.69 s in c2: +20 % over 40 minutes, flattening in c2. The rate used for the projections (0.167 s/unit) is 7 % optimistic against the end of c2. Beyond 40 minutes it is not measured. No thermal warning was logged.
- **Text and output.** `texts_sha256` = `0222a70a...` in all three, equal to Windows. The FT logits have one SHA-256 (`d86faecb...`) and one training loss (1.0862740728857587) across (a), c1 and c2, over 361 rounds in three processes.

Worktree:
- The sparse settings were in that worktree's `config.worktree`. Git needs `extensions.worktreeConfig = true` in the shared config for that.
- Removed: `git worktree remove`, `git config --unset extensions.worktreeConfig`. Shared config identical to the copy saved before; no `core.sparseCheckout`, no `.git/info/sparse-checkout`; `git status` unchanged; all tracked files present.

Order changed by the author: `sentiment_run.py` is not edited for the repeatability check, a script in `scripts/dev/` does it.

## e5 store on the Mac; dry run; repeatability check before the CV; pinned checkout (2026-10-31)

**1. Store.** Built on the Mac on CPU, on AC, at `44db1e2`, encode 19:49-20:12 (1,381 s computing, 142 parts plus the kz part), then assemble and verify. Summaries in `logs/embed_store/`.
- `models/embeddings_v5/v5_e5-small_b.parquet`, SHA-256 `72f6f3e85af5644f1ec19aac9f591f7d48b1f9c0c873b0ce079279d7e4bb8809`, 283,136 rows: 283,093 v5 documents plus 43 kz halves. Machine in the store: Darwin, arm64, arm. It replaces the Windows store `d04af737...`, which stays in the archive.
- `verify`, all checks passed:

| check | value | tolerance |
|---|---|---|
| `p_on_topic` from the Mac store against the v0 scored file from Windows, 283,093 documents | max \|Δp\| 0.00099, mean 0.00005, p99 0.00036 | 0.01 |
| documents crossing the v0 threshold 0.2387 | 16 | none set |
| fresh encode against the store, 200 documents (10 parallel) | max diff 6.1e-05, 0 violations | half-float bound |
| fresh `p` against the scored file, the same 200 | max \|Δp\| 1.9e-06 | 0.0001 |
| fresh encode of the 43 kz halves against the store | max diff 5.9e-05, 0 violations | half-float bound |
| norms | max deviation 7.6e-05 | 0.002 |

**2. Dry run (§4 step 14)** at `44db1e2`, all five candidates, counters only, 84 documents in 5 folds, shortened training, each candidate twice.
- `bilstm` on CPU, `mbert_ft` and `xlmr_ft` on MPS ran: no NaN, the second run took all 5 folds from parts.
- `tfidf_lr` and `e5_lr` refused the subset, as in earlier dry runs: «ячейке 1|gold|blogger не с кем слиться в слое blogger» (the subset is too small for their inner folds). The input path of `e5_lr` was checked separately on the full data: `e5_inputs` gives 765 x 384, all finite, 43 kz halves found.
- Full set: 722 documents, 765 units, 43 parallel. Work folder `logs/sentiment_v1/` removed.

**3. Repeatability check, recorded before the CV checkout is fixed.** After the pinned checkout and before the first CV run: fold 0 of `xlmr_ft` and of `mbert_ft`, twice each, in separate processes, from the pinned checkout, on MPS, into a directory that `select` never reads (`scripts/dev/train_one_fold.py`, `94958ab`). The OOF of the two runs is compared bitwise. Not bitwise: stop and report; any tolerance is recorded before a rerun.

**4. Pinned checkout.** A detached worktree at the commit of this record, `~/Projects/diss/cv_pinned`, with the untracked files of `data/` and `models/` (without the store parts) hard-linked from the main copy. No commit is made in it between runs; records go on `master` in the main copy.

## Repeatability check before the CV: bitwise on both transformers (2026-10-31)

Result of the check recorded above. Run from the pinned checkout `~/Projects/diss/cv_pinned` at `e484b7b`, on MPS, on AC, fold 0, one process per run; output and logs in `~/Projects/mac_logs/repeat_e484b7b/`, outside the repository, so `select` cannot read them.

| model | run | time | exit | test documents | differing values | max abs diff | temperature, both runs |
|---|---|---|---|---|---|---|---|
| `xlmr_ft` | r1 | 20:20:41-20:25:39 | 0 | 145 | 0 | 0.0 | 0.7297787362875282 |
| `xlmr_ft` | r2 | 20:25:39-20:30:58 | 0 | | | | |
| `mbert_ft` | r1 | 20:30:59-20:37:26 | 0 | 145 | 0 | 0.0 | 0.9574329435482032 |
| `mbert_ft` | r2 | 20:37:26-20:43:10 | 0 | | | | |

Both `compare` runs printed `"bitwise": true` and exited 0, so no tolerance is set. This covers fold 0 on this machine and in separate processes; the other folds are not checked twice. The CV goes ahead from `e484b7b`; this record is on `master` and the pinned checkout stays where it is.

## The five CV runs on the Mac (2026-10-31)

From the pinned checkout `~/Projects/diss/cv_pinned` at `e484b7b`, one process per candidate, no commit in that checkout between the runs; log `~/Projects/mac_logs/cv_e484b7b/job.log`. All five exited 0 and printed their final line.

| candidate | device | power | time | seconds in the OOF | `v5_hours_estimate` |
|---|---|---|---|---|---|
| `tfidf_lr` | cpu | battery | 21:54:08-21:54:24 | 12 | 0.0269 |
| `e5_lr` | cpu | battery | 21:54:24-21:54:29 | 0 | 0.00015 |
| `bilstm` | cpu | battery | 21:54:29-21:58:20 | 227 | 0.0567 |
| `mbert_ft` | mps | AC | 21:58:20-22:23:32 | 1,508 | 1.247 |
| `xlmr_ft` | mps | AC | 22:23:32-22:44:54 | 1,278 | 1.029 |

**Battery.** The three CPU candidates ran on battery. It affects timing only, not the OOF values. The timing does reach the selection rule in one place: `v5_hours_estimate` is the cost in the tie-break («fewer v5 scoring hours»). The order by that estimate is `e5_lr` < `tfidf_lr` < `bilstm` < `xlmr_ft` < `mbert_ft`. The three battery candidates are ordered among themselves with gaps of 2.1 and 174 times, and they are 18 times below the nearest AC candidate. The effect of battery on CPU time was not measured; the ratio between `xlmr_ft` and `mbert_ft`, 1.21, was measured with both on AC.

**OOF files**, all five identical in each of these: 722 rows in `p` and in `p_dec` (3 columns), 722 distinct documents, 0 NaN, rows sum to 1, the same documents in the same order, the same folds (145, 144, 145, 144, 144), labels manifest `0fc15c5d...`, commit `e484b7b`, `code_clean` true, `git_dirty` false, not a smoke run, machine Darwin, arm64, arm, 5 temperatures, 0 folds reused. Each candidate ran all folds on one device, as in the table.

**Fold 0 from the CV against the repeatability runs.** For `xlmr_ft` and `mbert_ft`, the OOF rows of fold 0 and the part file `cv_parts/<model>_fold0.json` were compared with both `onefold_<model>_fold0_r1|r2.json`: 145 documents in the same order, the same settings, 0 differing values in `p` and `p_dec`, bitwise equal, temperature equal. The same result came from the one-fold script and from the CV, in four plus two separate processes. The other folds were each trained once.

## Sentiment selection: `xlmr_ft` by the fallback; limitation; two analyses fixed before any series or chain result (2026-11-01)

**1. Selection.** `logs/sentiment_v1/selection.json` in the pinned checkout (not in git), SHA-256 `67f4f721068dbdf8e7d34b50f7a2cdb7cd2a0f3aca90c1b9012f7073648bd1eb`, at `e484b7b`, rule of `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md` §5, B = 1000, seed 42, 722 documents. **Selected: `xlmr_ft`, by the fallback branch.** No candidate passed G1 and G2, so `eligible` is empty, `indistinguishable` is empty and the tie-break was not applied. The flag: «no candidate passed G1/G2; selected by the primary metric among models passing G0 - decision».

**Decision: `xlmr_ft`,** accepted as the output of the pre-registered fallback (lowest MSE among candidates passing G0). Choosing `e5_lr` or `mbert_ft` now would rest on a criterion defined after seeing the CV results.

| candidate | MSE(S) | G0: MSE - baseline, 95 % CI (baseline 0.4477) | G1 recall +1 / -1 (min 0.50) | G2 cells failed, of 6 | calibration slope | Brier | macro-F1 | `v5_hours_estimate` |
|---|---:|---|---|---:|---:|---:|---:|---:|
| **`xlmr_ft`** | **0.3070** | -0.1407 [-0.1682, -0.1110] pass | 0.600 / 0.800 pass | 3 | 1.00 | 0.415 | 0.639 | 1.029 |
| `mbert_ft` | 0.3089 | -0.1388 [-0.1724, -0.1040] pass | 0.692 / 0.695 pass | 4 | 0.90 | 0.407 | 0.655 | 1.247 |
| `e5_lr` | 0.3174 | -0.1303 [-0.1632, -0.0976] pass | 0.554 / 0.650 pass | 1 | 0.88 | 0.439 | 0.635 | 0.00015 |
| `tfidf_lr` | 0.3304 | -0.1173 [-0.1335, -0.1004] pass | **0.423** / 0.755 **fail** | 2 | 1.85 | 0.447 | 0.675 | 0.0269 |
| `bilstm` | 0.3436 | -0.1041 [-0.1353, -0.0680] pass | 0.546 / 0.775 pass | 3 | 0.82 | 0.452 | 0.580 | 0.0567 |

G2 cells failed: design-weighted CITL, with |CITL| > 0.05 and a 95 % CI that excludes 0.

| candidate | cell | CITL | 95 % CI |
|---|---|---:|---|
| `xlmr_ft` | gold\|blogger | +0.120 | [0.019, 0.222] |
| `xlmr_ft` | gold\|government | -0.108 | [-0.190, -0.037] |
| `xlmr_ft` | wave2\|blogger | +0.094 | [0.042, 0.145] |
| `mbert_ft` | gold\|blogger | +0.111 | [0.027, 0.208] |
| `mbert_ft` | gold\|government | -0.100 | [-0.189, -0.018] |
| `mbert_ft` | wave2\|blogger | +0.071 | [0.016, 0.123] |
| `mbert_ft` | wave2\|mass | +0.099 | [0.013, 0.178] |
| `e5_lr` | gold\|government | -0.126 | [-0.223, -0.033] |
| `tfidf_lr` | gold\|government | -0.219 | [-0.307, -0.141] |
| `tfidf_lr` | wave2\|government | -0.120 | [-0.156, -0.082] |
| `bilstm` | gold\|blogger | +0.126 | [0.032, 0.227] |
| `bilstm` | wave2\|blogger | +0.087 | [0.033, 0.136] |
| `bilstm` | wave2\|government | +0.054 | [0.004, 0.106] |

Transformer vs LSTM (reported, not deciding), paired CIs: `mbert_ft` - `bilstm` MSE [-0.068, -0.003], macro-F1 [0.038, 0.116]; `xlmr_ft` - `bilstm` MSE [-0.066, -0.008], macro-F1 [0.020, 0.100]. The figures of the selected model are optimistic: it was chosen from several on the same data.

**2. Separate bootstrap CIs: descriptive, not part of the rule.** Computed read-only after the selection with `sentiment_select.paired_diff_ci` (B = 1000, seed 42, groups whole within strata); not in `selection.json` and in no file. They decide nothing.

| candidate | MSE(S), 95 % CI | MSE - `xlmr_ft`, point and 95 % CI | macro-F1, 95 % CI |
|---|---|---|---|
| `xlmr_ft` | [0.2795, 0.3370] | - | [0.605, 0.671] |
| `mbert_ft` | [0.2747, 0.3441] | +0.0019 [-0.0257, 0.0294] | [0.621, 0.692] |
| `e5_lr` | [0.2848, 0.3505] | +0.0104 [-0.0191, 0.0398] | [0.599, 0.672] |
| `tfidf_lr` | [0.3144, 0.3478] | +0.0234 [-0.0022, 0.0479] | [0.638, 0.710] |
| `bilstm` | [0.3118, 0.3791] | +0.0366 [0.0083, 0.0664] | [0.543, 0.616] |

**3. Limitation of S levels by layer.** On the labelled documents `xlmr_ft` fails G2 in three cells: S is above the labels for bloggers (+0.120 in gold, +0.094 in wave 2) and below them for government in gold (-0.108). The levels of S by layer carry this limitation wherever they are stated. No correction is applied. Its effect on the chain test has not been examined.

**4. Analysis (1), fixed now: robustness by sentiment model.**
- **What.** The chain test is also run on scores from `mbert_ft` and `e5_lr`. The main result stays on `xlmr_ft`. These runs are reported as robustness only and change neither the selection nor the main result. Each is reported with its own G2 failures from point 1.
- **Why these two.** They pass G0 and G1, and the descriptive CI of their MSE difference from `xlmr_ft` contains 0. `tfidf_lr` also has a CI containing 0 (lower bound -0.0022); it is left out because it fails G1. This reason is stated wherever the set is named.
- **When.** After the main chain test; it does not delay it.
- **Code needed.** `sentiment_final.py` only, tests first, committed after the main chain test:
  - `final` refuses any model other than the selected one. A `--robustness` option accepts only `mbert_ft` and `e5_lr`, while `selection.json` still names `xlmr_ft`, and writes to `models/sentiment_v1/robustness/<model>/`;
  - `score --robustness` reads from that folder and writes `data/filtered/all_documents_v5_sentiment_v1_<model>.parquet` through the existing `--out`. Parts are already named by model, and their key includes the hash of the final model;
  - nothing else changes: `sentiment_series.py build --scores ... --out-dir logs/series_v1_<model>` and `sentiment_chain.py --series-dir ... --out logs/chain_v1/chain_test_<model>.json` exist, without `--variants`. `sentiment_series` already records the model of the scores;
  - the v5 scoring path of `e5_lr` (units of parallel documents against the store) has not been run on real data; it gets its own test before the run.
- **No own size grids.** The subset variants needed them because their documents differ. Here only S changes. The grid reads days, layers, v1 p and `keyword_pass`, and takes μ and σ² pinned from the labels at `95f6f91`; it reads no sentiment scores (`tests/_chain_mc.py`, `tests/_chain_v1_mc.py`). A rerun for either model would have identical inputs and seeds, so it would reproduce `chain_v1.json`. The full-set size result therefore applies to all three. It carries the same limit for all three: the grid simulates Gaussian document noise, not the errors of any classifier (record of the agreement statistics), so it is not a size result under each model's own error structure.
- **Time, estimates.** `mbert_ft`: final ~ 8 minutes (full data against about 5 minutes per fold), scoring ~ 1.25 h by its `v5_hours_estimate`. `e5_lr`: final and scoring minutes. Series and chain per model: not measured; the main runs will give the rate.

**5. Analysis (2), fixed now: independent descriptive check on the agreement-v13 documents.**
- **Population.** The 168 documents both annotators called economic, the population of the recorded κ = 0.594.
- **Separation, confirmed.**
  - The 300 doc_ids, read through `training_labels.agreement_doc_ids` (SHA-256 checked against the pre-registration), share 0 documents with the 722 CV documents.
  - They share 0 with the 2,102 rows of `load_training_labels`; the 722 are a subset of those rows.
  - The manifest lists 0 files under `data/annotation/agreement_v13/`. `load_manifest` and `load_training_labels` refuse such files and rows (record of the pre-registration, point 3).
  - The frame excluded the 2,102 labelled documents and, by the same draw, 2,259 near-duplicates of labelled and calibration documents (draw report).
- **So:** the final `xlmr_ft` scores from the v5 scoring are used, and the analysis is called an independent check. It is independent of the training documents and of the selection. It is not independent of the annotator on the author's side: the same person labelled the training documents. The comparison with the second annotator does not share that.
- **Use restriction.** The pre-registration says these labels are used «only for agreement statistics, never for training or model selection». This check touches neither training nor selection. Model-against-annotator statistics are a new use, added here by the author, after the labels were frozen and before any model score on these documents exists.
- **Statistics, each against the primary annotator's labels and against the second annotator's labels:**
  - MSE of S against the label, macro-F1;
  - unweighted Cohen's κ with the estimator behind 0.594: `agreement_v13.stat_pairs` subset, `cohen_kappa`, percentile `bootstrap`, B = 2000, seed 20261025, documents resampled and subsets recomputed;
  - linear-weighted κ by the same path, next to 0.640;
  - design-weighted κ (1/π), `weighted_kappa`, `stratified_bootstrap`, B = 2000, seed 20261027, next to 0.671.
- **Hard label of the model.** The v5 scores file holds only the corrected probabilities. The primary hard label is argmax of q, the class-weighted output before correction: the decision used for G1 and macro-F1 in the selection. Argmax of the corrected p is reported next to it. S comes from the scores file. q comes from a short rescoring of these documents with the saved final model (`score_units`); the rescored p is compared with the file and the maximum difference is reported.
- **Control.** Before any model figure, the script must reproduce the recorded human values through the same code path (0.594, 0.640, 0.671 and their CIs) from the frozen labels, or stop.
- **Reading.** Parallel documents are scored by the Russian half, as in the v5 scoring; their number among the 168 is reported. The population is conditioned on both annotators calling a document economic, so it is easier on relevance than the corpus and says nothing about the relevance step. Aggregates only, no output per document. Descriptive only; it does not change the selection. `scripts/dev/`, tests first, after the v5 scoring.

## Final `xlmr_ft` and the v5 scores: integrity; independent check on the agreement documents (2026-11-01)

**1. Runs.** From the pinned checkout at `e484b7b`, MPS, on battery; log `~/Projects/mac_logs/final_e484b7b/job.log`. `final` 01:44:59-01:50:14, `score` 01:50:14-02:18:08; both exited 0 and printed their final line. Scoring took 1,673 s; the projection was 1.03 h. Power and time do not enter the scores.

**2. Integrity only.** No aggregate of the scores by layer, day or channel was computed and no series was built: the pre-series amendment is not decided yet.

| item | value |
|---|---|
| `models/sentiment_v1/final/xlmr_ft/final.json`, SHA-256 | `e435a17e32855a37829e754377885118eeb06f6b358889dc6c3c7da3c2b7c2c4` |
| `model.pt`, SHA-256 (1,112,251,087 bytes) | `f3b2dc8a7440a761fdbac5fb3e925e456ce4f69c370b47dcf923376b164a65ef`, equal to `final.json` |
| final: commit, OOF commit | `e484b7b`, `e484b7b`; `code_clean` true, `git_dirty` false, CV modules changed: none |
| final: documents, units, temperature | 722, 765, 1.0761534918838174 |
| final: labels manifest and settings against the OOF, model against `selection.json` | equal; `xlmr_ft` |
| final: machine, device | Darwin, arm64, arm; mps |
| `data/filtered/all_documents_v5_sentiment_v1.parquet` (in the pinned checkout), SHA-256 | `051cc1e0de1df057f8e19205f0f2195fb7297966566707777c5cc6e1ee6a42ac` |
| metadata of the scores | stage final, `final_sha256` equal to the file above, v5 SHA-256 `a726e96d...` equal to v5 |
| rows; against v5 | 283,093; same `doc_id` in the same order, all distinct, same `actor_type` |
| missing or non-finite values | 0 in every column |
| range of `p_neg`, `p_neu`, `p_pos` over all three | [0.00523, 0.97269] |
| range of S | [-0.86054, 0.77854] |
| max \|sum of p - 1\|; max \|S - (`p_pos` - `p_neg`)\| | 3.3e-16; 0 |
| chunks | 57 computed, 0 reused, 57 part files |
| integrity manifest | 9 files, 0 mismatches |

**3. Independent check on the agreement documents** (analysis (2) of the record above). Code `scripts/dev/agreement_model_check.py`, `tests/test_agreement_model_check.py`, commit `5dbb75b`, tests first. Summary `logs/agreement_v13/agreement_model_check.json` (not in git), SHA-256 `e8e7c47d9462577ca1202b927860d83a6eb616db3d855021aed87f29195b18e6`. Aggregates only.

**This population is conditional.** These are the documents both annotators called economic, a subset selected on human agreement and likely easier than the corpus. The check is conditional on it and says nothing about documents where the annotators differ on relevance. Descriptive only; it does not change the selection.

- **Control.** The recorded human values and their CIs were reproduced through the same code before the model loaded: maximum difference 0.0, on the frozen labels, with `agreement_kappa.json` `a2748f59...`.
- **Rescoring.** The p of the 300 rescored documents against the scores file: maximum difference 4.4e-08 (tolerance 1e-4).
- **Population.** 168 documents, 12 of them parallel, scored by the Russian half. 0 undefined resamples.

| comparison | hard label | % agreement | κ (unweighted) | κ (linear) | κ (design-weighted) | macro-F1 |
|---|---|---:|---|---|---|---|
| **primary annotator vs second annotator (recorded)** | - | 0.780 | **0.594** [0.472, 0.701] | **0.640** [0.527, 0.735] | **0.671** [0.543, 0.786] | - |
| model vs primary annotator | **argmax q (primary)** | 0.726 | 0.546 [0.430, 0.646] | 0.583 [0.466, 0.683] | 0.596 [0.468, 0.721] | 0.703 [0.620, 0.770] |
| model vs second annotator | **argmax q (primary)** | 0.631 | 0.398 [0.275, 0.510] | 0.472 [0.353, 0.573] | 0.503 [0.369, 0.627] | 0.611 [0.525, 0.685] |
| model vs primary annotator | argmax p | 0.839 | 0.684 [0.572, 0.786] | 0.684 [0.563, 0.789] | 0.677 [0.530, 0.812] | 0.789 [0.706, 0.860] |
| model vs second annotator | argmax p | 0.756 | 0.537 [0.410, 0.654] | 0.564 [0.437, 0.679] | 0.577 [0.425, 0.708] | 0.709 [0.620, 0.785] |

| MSE of S against | estimate | 95 % CI |
|---|---:|---|
| primary annotator | 0.174 | [0.124, 0.233] |
| second annotator | 0.230 | [0.177, 0.292] |

| shares among the 168 | -1 | 0 | +1 |
|---|---:|---:|---:|
| primary annotator | 0.214 | 0.637 | 0.149 |
| second annotator | 0.268 | 0.595 | 0.137 |
| model, argmax q | 0.244 | 0.476 | 0.280 |
| model, argmax p | 0.214 | 0.673 | 0.113 |

**Reading.**
- The primary hard label, argmax q, was fixed before these results. The argmax p rows are higher, but they do not replace it.
- The two rules differ in their shares: argmax q labels +1 about twice as often as either annotator. S and the series use neither hard label. MSE is the row that concerns S.
- The model learned from the primary annotator's labels, so the comparison with the author shares an annotator. The comparison with the second annotator does not, and its figures are lower on every statistic.
- The CIs of the model and of the human pair come from one resampling scheme, but no paired CI of the difference between them was computed. The tables state no such comparison.
- MSE here is not comparable with the OOF MSE of the selection: the populations differ.

## Agreement-document check: additions (2026-11-01). Descriptive only

Code at `1848733` (`scripts/dev/agreement_model_check.py`, tests A10, A11, with negative controls). Summary `logs/agreement_v13/agreement_model_check_2.json` (not in git), SHA-256 `84514d7b1ac6ef4ae856820ea2060112e346246265c49646ec7c262e525dfdd9`. All figures of the earlier summary were unchanged in this run. Labelled documents only; aggregates only.

**1. References on the S scale,** 168 documents.
- **Human vs human: MSE 0.2202.** The author's calculation is confirmed: 37 disagreements, all adjacent, 37/168, and the code gives the same value.

| MSE against | S (continuous) | argmax p, coded -1/0/+1 | argmax q, coded -1/0/+1 |
|---|---:|---:|---:|
| primary annotator | 0.174 | 0.214 | 0.327 |
| second annotator | 0.230 | 0.280 | 0.405 |

- The hard-label rows are discrete against discrete and directly comparable with 0.2202. The S column is not.
- **A continuous score has a built-in MSE advantage over any discrete label.** It can sit between classes and lose little on either side. Equal MSE on S therefore does not mean human-level agreement.

**2. Paired bootstrap differences,** model minus human, against the second annotator: the same document resamples for both terms, percentile, B = 2000, seed 20261025, 0 undefined.

| difference | argmax q | argmax p |
|---|---|---|
| κ(model, second) - κ(second) | -0.197 [-0.313, -0.082] | -0.058 [-0.163, +0.052] |
| MSE(hard label, second) - MSE(second) | +0.185 [+0.096, +0.288] | +0.060 [-0.025, +0.152] |

MSE(S, second) - MSE(second), **a different scale** (continuous against discrete): +0.010 [-0.054, +0.075]. By the point above, a CI containing 0 here is not evidence of human-level agreement.

With the primary hard label, argmax q, the model agrees with the second annotator less than the author does, and both CIs exclude 0. With argmax p, both CIs contain 0.

**3. The +1 rate, and S.**
- **S is computed from the adjusted p, not from q.** `sentiment_cv.probabilities`: `apply_temperature(uncorrect(q, weights), T)`. `sentiment_final.score_command`: `S = probs[:, 2] - probs[:, 0]` on that p; the scores file holds only p and S. `sentiment_series.assemble_docs` reads the column S of that file. q reaches neither the file nor the series.
- **So the +1 rate of argmax q does not carry into S as such.** It comes from the class weights, which the adjustment removes.

| labelled documents | share +1 in labels | argmax q | mean q(+1) | argmax p | mean p(+1) | mean S - mean label |
|---|---:|---:|---:|---:|---:|---:|
| OOF, author's labels, 722 | 0.180 | 0.244 | 0.308 | 0.055 | 0.177 | +0.023 |
| check, author's labels, 168 | 0.149 | 0.280 | 0.272 | 0.113 | 0.178 | +0.038 |
| check, second annotator's labels, 168 | 0.137 | 0.280 | 0.272 | 0.113 | 0.178 | +0.104 |

- **Limitation, recorded next to the G2 blogger over-estimate.** Out of fold, mean p(+1) matches the labels (0.177 against 0.180). On the check it is above them (0.178 against 0.149 and 0.137), and mean S is above the mean label against both annotators. The overall offset is small against the primary annotator's labels and larger against the second annotator's, on a selected subset. It has the same sign as the blogger cells of G2. A residual positive offset in S on labelled documents is therefore a limitation of S levels. It says nothing about any layer, day or channel of the corpus: no such aggregate was computed.
- Argmax p under-predicts +1 out of fold (0.055 against 0.180). Hard labels of either rule are used only for analyses that use hard labels.

**4. For item 7 of the pre-series amendment.** The series are built from S, so the model's error is simulated on the S scale: S is drawn conditional on the human label from the empirical distribution of S given that label, by layer and language where the counts allow. Two scenarios, on labelled documents only (validation data, not an aggregate of the corpus scores):

| scenario | bias direction |
|---|---|
| out-of-fold CV against the primary annotator's labels | out of fold, but the labels come from the annotator of the training labels: shared annotator habits count as correct, so it can understate error |
| the independent check against the second annotator's labels | the subset was selected on human agreement and is likely easier (understates error); differences from the second annotator include that annotator's own deviations (overstates model error) |

Neither bounds the true error. A hard-label confusion matrix is used only for analyses that use hard labels.

## Pre-series amendment, Stage 1: classification and proposal (message, 2026-11-01). Nothing is decided and no code is written

Read-only. Nothing changes in the primary test until the author decides. Timing classes: (i) blocks series construction, implemented and in the grid run before series; (ii) recorded now, run after the primary test; (iii) recorded now for the dissertation, 5th trimester.

**Criteria for every choice:** validity of the reported chain test; no choice informed by real data; then cost and time.

### 0. What of the real scores has been seen

- **No real S series, sentiment plot, aggregate of the v5 sentiment scores or real lag coefficient has been computed or seen.** `logs/series_v1` and `logs/chain_v1` do not exist in the main copy or in the pinned checkout. The only v5 scores file was written 2026-11-01 at 02:18.
- **Earlier reports.** The earlier research report and the conference paper: their results come from a synthetic dataset, T = 200; the report lists the real series as the next stage. Both `.docx` texts were searched for result terms; the PDF was not opened.
- **Written by the recorded scoring stage.** `all_documents_v5_sentiment_v1_summary.json` holds document counts by layer and by language, chunk counts and the count of empty S. These are counts of documents, not of scores. Output of the pre-recorded pipeline. `final.json` holds the temperature.
- **Seen on the real scores, all overall:** row count, missing values, hashes, the minimum and maximum of p and of S.
- **Seen on labelled documents only (not an aggregate of the corpus):**
  - `selection.json`: OOF metrics, CITL by layer cell and by language, 2026-10-31;
  - the agreement-document check, 168 documents, with overall means, 2026-11-01;
  - label statistics by layer: μ and σ² of the grids, from `95f6f91`, 233 labelled documents.
- **Could these inform a choice below?** The only two that could are the G2 cells and the label statistics, and only for item 7 and item 13. Item 7 uses them by the author's design, as validation data. Item 13 below uses none: SESOI is set in scale units and its feasibility is read from simulated SDs.

### 1. Classification

| # | item | status | class |
|---|---|---|---|
| 1 | equations, statistic, selection | covered | - |
| 2 | standard errors under serial correlation | **gap** | (i) |
| 3 | stationarity with a fixed reaction | partly (function exists, no reaction) | (ii) |
| 4 | calendar, events | **gap** (`Event` exists; not in the chain test) | day-of-week cell (i); variants (ii) |
| 5 | placebo, negative controls | **gap** | (ii) |
| 6 | channels entering mid-window | **gap** | (ii) |
| 7 | sentiment-model error in the grid | partly | (i) |
| 8 | channel calibration bias, composition | partly (`host:` only) | offset cell (i); variants (ii) |
| 9 | small denominators | partly | (ii) |
| 10 | off-topic coverage of the training labels | **gap**: assumption not stated | (ii), statement only |
| 11 | S_mass from comments only | **covered**: identical to the main series | none |
| 12 | cumulative-effect test | partly (C7 computed, not tested) | grid (i); real test (ii) |
| 13 | SESOI, TOST, MDE, Type S/M | **gap** | SESOI now; grid (i); real TOST (ii) |
| 14 | interpretation rules | **gap** | (ii), recorded now |
| 15 | out-of-period replication | partly | (iii); portability check in Stage 2 |
| 16 | reliability reporting | partly | (ii) |
| 17 | dissertation's final test | **gap** | (iii) |
| 18 | probability gold sample | **gap** | (iii) |
| 19 | review and codebook v1.4 | covered, date proposed | (iii), due 2026-11-14 |

### 2. Items

**Item 1. Covered.** `scripts/sentiment_chain.py`, `chain_tests`: «Строки S_blog и S_mass VAR(K), МНК по уравнениям на общих регрессорах (константа и лаги 1..K S_mass, S_gov, S_blog), HC3».
- Both equations hold a constant and lags 1-7 of all three series, so **own lags are included**, on 267 rows.
- P2: max |t| over the lags of S_blog in the S_mass equation. P1: max |t| over the lags of S_gov in the S_blog equation. D: lags of S_gov in the S_mass equation. Chain: P1 and P2 (intersection-union), `p_chain` = max(p1, p2); Holm over {chain, D}.
- The description is confirmed: max |t|, lags 1-7, no lag selection, HC3, critical value simulated (`maxt_cv`: 1 - α quantile of max |z| under corr(V), 5,000 draws, seed `Z_SEED`). **No lag selection exists in the test,** so there is nothing to repeat inside a replication; VAR order by information criteria is a robustness report only (§11).
- Recorded power on v1, `chain_v1.json`, `0bb0bdb`, deconvolution series, R = 1,000, calibrated:

| cell | L1: P1 / P2 / chain / Holm chain | L5 | U | G |
|---|---|---|---|---|
| P | 0.860 / 0.566 / 0.494 / 0.432 | 0.810 / 0.506 / 0.409 / 0.333 | 0.218 / 0.089 / 0.016 / 0.007 | 0.409 / 0.168 / 0.061 / 0.032 |
| Pf | 0.863 / 0.584 / 0.507 / 0.446 | 0.812 / 0.509 / 0.411 / 0.331 | 0.234 / 0.091 / 0.019 / 0.008 | 0.433 / 0.168 / 0.067 / 0.033 |
| M | 0.869 / 0.522 / 0.455 / 0.337 | 0.811 / 0.519 / 0.423 / 0.313 | 0.228 / 0.080 / 0.016 / 0.008 | 0.429 / 0.124 / 0.050 / 0.023 |

The message's L1 ranges are confirmed, with their source: P1 0.86-0.87, P2 0.52-0.59 and chain 0.46-0.52; the upper ends (0.593, 0.518) come from the stress cells Pf6 (record of `40dd993`). The Holm chain rate is lower than the chain rate in every cell above.

**Item 2. Gap, (i).** HC3 was decided on 2026-10-13. The chain DGP has u ~ N(0, 0.15²) **iid** in S_mass and ν iid in S_blog (`dgp_chain` is called without ρ). The only persistent noise is the off-topic mood, ρ = 0.8, which the deconvolution removes when p is calibrated. **So the recorded size results do not cover residual serial correlation of the kind real daily series may have,** and the grid never measured it. The design already says this: «The classical Wald test is valid here because the simulated errors are serially uncorrelated. For real data the specification must not assume this.»

| option | validity | data dependence | recorded evidence | cost |
|---|---|---|---|---|
| HC3 with a residual check and a **switching rule** | a pretest changes the test: its size must be simulated with the switch | decision depends on real residuals | none | grid cells + switch |
| HAC, fixed-b (Newey-West, 1.3√T ~ 21) | built for it | none | E11 (T = 200, 300 replications): HAC Wald over 7 lags 0.173, fixed-b 0.110-0.123; no published table check | same cells |
| EWC | built for it | none | none | same cells |
| **Proposed: HC3 unless the grid fails it; all three computed in the same AR cells; Ljung-Box reported, no switch on real data** | 7 own lags may absorb much of the AR; to be measured | **none: decided on simulation only** | - | same cells |

Consequence fixed now: HC3 stays if its P1 and P2 size is <= 0.075 in every AR cell. Otherwise the primary moves, before any series exists, to whichever of EWC or fixed-b holds size, by higher power at L1. If neither holds: HC3 stays and the result is stated as not size-controlled under serial correlation, with the maximum rate. Ljung-Box at lags 7 and 14 on both real equations is reported; a rejection flags the result and does not change the test.

**Item 3. Partly, (ii).** `sentiment_estimate.stationarity` exists with a verdict (`stationary`, `unit_root`, `inconclusive`); no reaction is recorded and the chain test does not call it. Run on the three deconvolution series only after the amendment is final. Reaction fixed now: **the primary does not change.** Any verdict other than `stationary` on any series adds a Toda-Yamamoto variant (8 lags, the first 7 tested), reported next to the primary, labelled not size-controlled. Rejected: differencing on the verdict, a pretest that changes the estimand.

**Item 4. Gap.** The chain test has no deterministic terms. The design notes «almost every 8-day window contains a low government weekend day». `Event` exists in `sentiment_estimate`, not in `chain_tests`.
- **(i) cell:** a common day-of-week pattern with different phase by layer, to measure size without and with 6 dummies. Rule: dummies enter the primary only if the test without them exceeds 0.075 and the test with them does not. This is the one route by which the primary changes, and it depends on simulation only.
- **(ii) variants:** day of week plus official holidays of Kazakhstan; plus event dummies. The list of events (National Bank base-rate decisions, other official announcements) is taken from primary sources and committed before any series exists, ~ 1 h. No event is chosen by looking at S.

**Item 5. Gap, (ii).** No placebo anywhere in code or records. The grid's `doc_series_mood` has an off-topic series; production does not.
- Lead placebo: leads 1-7 of S_gov added to the S_blog equation, and of S_blog to the S_mass equation, max |t| at the same level. Reverse directions reported descriptively. The same test on the off-topic series (p < `P_OFF`).
- **Rule:** a rejection of a lead on a path whose main test is positive downgrades that path from «evidence of directional influence» to «association not separable from common shocks», and the chain with it. A positive off-topic test adds the same statement. Null placebos do not upgrade anything.

**Item 6. Gap, (ii).** Measured on document counts only, by layer and channel:

| mass-layer channel | first day | last day | documents |
|---|---|---|---|
| @atamekenbusiness | 2026-02-05 | 2026-08-31 | 11,291 |
| @ForbesKaz | 2026-04-28 | 2026-08-31 | 174 |
| @ulysmediatg | 2026-07-24 | 2026-08-31 | 5,333 |
| @tv24kz_rus / @tv24kz_kaz | 2026-05-10 / 05-14 | 2026-05-26 | 74 / 101 |
| @qazaqstantv | 2026-08-29 | 2026-08-29 | 1 |
| @manualanomics | 2025-12-01 | 2026-05-25 | 159 |

These 7 hold 17,133 of 211,742 mass documents (8.1 %). In the blogger and government layers every channel starts by 2025-12-04 and ends after 2026-08-26. Variants: fixed panel (mass without these 7); step dummies at the three substantial entries. Bai-Perron on the real series, diagnostic only. **Reaction:** a detected break changes nothing in the primary; it is reported, and if it coincides with a listed entry date it is named as such.

**Item 7. Partly, (i).** What the grid covers: document noise √m*σ_layer*e, m = 1, in **every** layer including S_gov (σ² gov 0.2907, blogger 0.1104, mass 0.3356, labels at `95f6f91`); off-topic mood; calibration q = p and the v0 pattern.
- **N2 is A1 = 0.35, B2 = 0, G = 0.25:** nonzero path 1, null path 2, with a direct effect. P2 there: 0.043-0.060 on v1.
- **Correction to the message: M is A1 = 0.35, B2 = 0.20, G = 0,** the cell **without** a direct effect, the null for D. The direct effect is in the other configurations (G = 0.25).
- **Not covered:** the sentiment model's error, and high noise in S_gov (m = 1 only).

Proposed cells:
- **Model error on the S scale,** two scenarios, as recorded in the additions above: S ~ empirical(S | human label, layer, language), from documents with a real sentiment label only. Off-topic documents (1,380, sentinel 0) are not used; off-topic sentiment in the DGP stays the mood model. On-topic y_i is drawn with E[y] = μ_layer + signal, with the neutral share of the layer's labels held fixed (an assumption of the simulation).
- **Minimum count fixed now, before any distribution is computed: 20 documents per label in a layer x language cell.** Below it, pool over language, then over layer, and record which cells were pooled. Label counts only (no S) already show that pooling will be common: of the 722, government has 1 document labelled -1, and blogger/kz has 4 and 2 for -1 and +1.
- **High noise in S_gov:** m_gov ∈ {4, 16} with the direct effect G = 0.25, null path 2 (N2 and the other null configurations): the false path-2 rate.

Consequence fixed now: a size above 0.075 under a model-error or a gov-noise scenario cannot be cured by a switch of test. The path-2 and chain results are stated as not size-controlled under that scenario, with the maximum rate and its cell.

**Item 8. Partly.** `host:blogger` and `host:news` exist, with their own size grids. Channels: @zakonkz 32.1 % and @qumash_kz 26.9 % of the mass layer, then @Zanamiviehali 9.4 %, @tengri_live 6.0 %. **The composition moves:** @zakonkz falls from 44.2 % in December to 21.4 % in August.
- (i) one grid scenario: a fixed offset per channel, SD 0.10 (twice the G2 tolerance, a scale choice), applied to each document by its real channel, so the real composition moves it.
- (ii) variants: equal channel weights; S demeaned within channel (the daily-series form of channel fixed effects); leave-one-out of @zakonkz and of @qumash_kz.

**Item 9. Partly, (ii).** Guard: a - b <= `GAP_MIN` -> day empty, carried forward (`1c8f519`). a - b per layer-day on v1 (p only, 274 days each):

| layer | min | 1 % | 5 % | median | 95 % | max | days < 0.15 | days < 0.20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| government | 0.123 | 0.183 | 0.285 | 0.474 | 0.610 | 0.705 | 2 | 4 |
| blogger | 0.158 | 0.240 | 0.319 | 0.451 | 0.503 | 0.533 | 0 | 1 |
| mass | 0.135 | 0.189 | 0.254 | 0.366 | 0.440 | 0.489 | 1 | 4 |

The largest amplification is 1/0.123 ~ 8. The grid runs on the same real p, so its size results already include these days. Proposal: **no new rule in the primary;** a variant treating layer-days with a - b < 0.15 as empty (3 layer-days). 0.15 is fixed here from p only.

**Item 10. Gap in the statement, (ii).** The sentiment model trains on the 722 on-topic documents. The 1,380 off-topic documents carry 0 and are excluded. **So the training labels do not cover off-topic text,** yet every v5 document gets an S. Stated as an assumption of the deconvolution: sentiment error does not depend on p. It cannot be tested from the training labels. Goes in the article.

**Item 11. Covered: no variant needed.** All 211,742 mass documents are comments, and all comments are in the mass layer (records of 2026-10-29). A comments-only S_mass is the main series.

**Item 12. Partly.** C7 is computed for θ; no 1-df test exists. Proposal: t on C7 with HC3 for P1 and P2, chain by intersection-union; **two-sided**: the max |t| test is two-sided, and no record states a sign. Holm over the three. A first reading from recorded SDs, **approximate, not a result**: in P the z is about 1.6-1.8 for P2 and 2.6-3.2 for P1.
- **It helps U and G** (recorded P2 0.089 and 0.168, P1 0.218 and 0.409), because the sum is the same whatever the shape.
- **It does not target P2 at L1:** at about 0.35-0.45 it is below the recorded 0.52-0.59. The low L1 P2 stays.
- Implemented in the grid so that size and power exist; on the real series it runs after the primary.

**Item 13. Gap.** MDD80 exists for another test (design, «on the true scale»); nothing else.
- **SESOI proposed: C7 = 0.20 on each path.** A full one-class shift upstream moves one downstream document in five by one class within 7 days. A scale unit, no statistic of real S. It equals the B2 simulated since 2026-10-19; for θ it gives 0.04.
- Rejected: 0.10 (one in ten): the 90 % half-width from the recorded SDs is 0.14 on P1 and 0.21 on P2, so TOST could never pass.
- **Consequence stated now:** at 0.20, TOST can pass on P1. On P2 the half-width is about equal to the SESOI, so a null on P2 will usually read «inconclusive», not «no effect». Choosing a larger SESOI to make it pass would be tuning; that is not proposed.
- Grid: MDE curves from an effect sweep at T = 274, A1 and B2 each over {0.05, 0.10, 0.15, 0.20, 0.30, 0.40}; Type S and Type M from the same replications.

**Item 14. Gap, (ii).** No interpretation rule exists for the chain. Recorded now, applied to Holm-adjusted decisions on the deconvolution series:

| outcome | statement |
|---|---|
| chain | evidence consistent with the two-step path at this level; temporal precedence only |
| only P1 | government leads bloggers; no evidence for the second step; TOST status of P2 given |
| only P2 | bloggers lead the mass; first step not shown; D reported |
| nothing | not detected, **not** evidence of absence; recorded power and TOST status given |
| variants disagree | the primary stands as reported; the claim is called fragile and the disagreeing variants are named |

Robustness label «robust» requires both: the same sign of C7 in all size-controlled variants, and significance in at least 2 of the 3 sentiment models. The 3 models share labels, so this does not cover label error.

**Item 15. Partly, (iii).**
- **Documents after 2026-08-31 exist.** Raw Telegram: 7,864 documents in 53 files, latest 2026-09-08 20:09 UTC, the tail of the collection run. `all_documents_v5_collection_window.parquet`: 6,926 dated from 2026-09-01; also in the v3 and v4 collection-window files (1,479 and 2,265). v5, its scores and every label file end on 2026-08-31.
- **Viewed:** no record of any of them being read, labelled or scored; records hold counts only. This count was made on dates alone.
- **Proposed window:** 2026-09-01 to 2026-12-31, T = 122 (extended T = 396), frozen `xlmr_ft` (`e435a17e...`) and relevance v1, the same 30 channels. Collected once, after 2027-01-07 (7 days for comment threads). Stopping rule: the date is fixed; no look before it; a channel that disappears is recorded and stays out. The existing September tail is not used. **The 5th-trimester date is not in the records; the author confirms that the window fits.**
- **Portability in Stage 2:** 1,000 scored documents, seeded, stratified by layer; tolerance fixed now: max |Δp| <= 0.01, the store's tolerance.
- **Recorded power for longer windows:** `chain_length.json`, `d9c9a517`, **v0 p**, 2026-10-19, upper bound (repeated documents, no drift). P, L1: chain 0.403 / 0.541 / 0.605 at T = 274 / 335 / 365; L5: 0.334 / 0.480 / 0.494. Nothing is recorded on v1 or for T = 122 or 396.

**Item 16. Partly, (ii).** Coded: κ, linear κ, AC1 for relevance only. Not coded: Krippendorff's α, AC1 for sentiment. Event logs give labelling time for both annotators. OOF by language: CITL only; OOF by layer: G2 only; language shares by layer: in `chain_v1.json` inputs.

**The W check is confirmed from `logs/relevance_v1/w_check.json`** and the record: overall recall 0.862 [0.818, 0.901], mass layer 0.805 [0.738, 0.869]; same model, sample and design weights. The article reports both with their labels. Also recorded: government 0.930 [0.870, 0.987], blogger 0.977 [0.951, 0.996].

**Item 17, (iii). Proposed: (b).**

| option | size | effect on the article | power at the planned T |
|---|---:|---|---|
| (a) replication alone, T = 122 | α | none | low; from the grid after Stage 2 |
| **(b) extended window, committed now unconditionally** | **α, no spending** | none | highest available; from the grid after Stage 2 |
| (c) group-sequential | α overall | **changes the pre-registered test** | article's power falls; from the grid |

- **(b) keeps the final test's size without alpha spending,** because the extension and the specification do not depend on the article's result and the dissertation claims only the final test. No «significant at either look» is made. The two tests overlap and are positively dependent, so they are not two independent confirmations, and this is stated.
- It holds only if nothing else changes after the article's result: models, channels, window and test all frozen.
- **(c) is needed only if one claim may rest on either look.** At information 274/396 = 0.69, O'Brien-Fleming-type spending gives an interim nominal level of about 0.018 and about 0.044 at the end (analytic, normal approximation). For max |t| and the intersection-union chain the boundaries would have to come from the joint null distribution of the statistic at both looks, simulated per path; the chain inherits them by IU. It gains nothing the dissertation needs.
- (a) is a clean out-of-sample test but has the least power. It can be reported next to (b) as a description.

**Item 18, (iii).** **A DSL-type correction does not apply to the daily lag regression at a feasible size.** It needs the gold label per unit of analysis with known probability. Here that is 822 layer-days; with 2,000 documents, about 2 per layer-day, and the correction term would add noise of the order of the label error to each daily regressor, itself an errors-in-variables problem. Combining it with the relevance deconvolution is the audit's open question and stays open; both labels (relevance and sentiment) are collected so that it can be studied.

**What the sample still gives:** bias and drift of the model by layer x month. Design: stratified random by layer x month x language under v1.4. Precision target: 95 % half-width 0.15 on the mean of S - y per layer x month (27 cells), using the recorded OOF MSE 0.307 (validation data) -> 52 on-topic documents per cell, 1,404 in total; at the on-topic share 0.63 of the agreement sample ~ 2,230 documents. Labelling at the recorded median 17.6 s ~ 11 h, up to ~ 20 h by the recorded ratio of actual to median time. Half-width 0.10 needs 4,970 documents, ~ 24-44 h: not proposed.

**Item 19, (iii). Covered; date proposed.**
- **Queue: 37 sentiment disagreements** of the agreement check (primary annotator 0 / second -1: 14; author +1 / second 0: 10; primary annotator 0 / second +1: 8; author -1 / second 0: 5).
- **Keep apart:** gold v1.3 recheck, 37 changes `off_topic` -> economic; wave-2 recheck queue, 37 of 41 relevance changes; 37 new topic-only checks (21 wave 2, 16 gold).
- **Due:** 2026-11-14 (end of the practice). **Proposed: 2026-11-10.**
- **Confirmed from the record:** v1.4 applies to labelling done after it, which includes the sample of item 18. The training labels of the manifest and the frozen agreement labels stay final.

### 3. The proposed amendment (dated 2026-11-01, not final)

**Class (i), one grid run.** Base: `chain_tests`, `dgp_chain`, `doc_series_mood`, v1 p, seeds 9000-9999, R = 1,000, no CBB. Guard: the base must reproduce `chain_v1.json`, or the run stops.

| scenario | item | variants |
|---|---:|---:|
| AR errors in the S_mass and S_blog equations, ρ ∈ {0.3, 0.6}; HC3, fixed-b and EWC in the same replications | 2 | 2 |
| day-of-week pattern, without and with dummies | 4 | 1 |
| model error on S: OOF/author; check/second annotator | 7 | 2 |
| S_gov noise, m_gov ∈ {4, 16} | 7 | 2 |
| channel offsets, SD 0.10 | 8 | 1 |

- **Cells:** 8 scenarios x 10 configurations (N0, N1, N2, N1f, N2f, N1f6, N2f6, P, Pf, M) x 4 shapes = 320. MDE sweep: 12 effects x 4 shapes = 48. Item 17 at T = 396: P, N1, N2 x 4 shapes = 12, on v1. **380 cells.**
- **Criterion:** P1 and P2 size <= 0.075 in all null cells; consequences as in items 2, 4 and 7. Reported: power, MDE, Type S/M, the C7 test.
- **Cost, estimate:** code with tests first ~ one working day. Grid: 380,000 replications at the recorded Windows rate of 0.18 s ~ 19 h of process time, ~ 5-6.5 h wall with 3-4 parallel processes. **The rate on this Mac has not been measured;** a smoke run measures it first.

**Class (ii), fixed now, run after the primary test:** items 3, 4 (variants and the event list, committed before any series), 5, 6, 8 (variants), 9, 12 (real test), 13 (TOST), 16. Item 10 and item 14 are statements fixed now. **Robustness by sentiment model** stays as recorded.

**Class (iii):** items 15, 17 (b), 18, 19.

**No change to the primary** unless item 2 or item 4 fails on simulation, by the rules above. No rule depends on real sentiment data. Item 11 needs nothing.

**Decisions needed from the author:** the amendment as a whole; SESOI 0.20; the window of item 15 against the 5th-trimester date; (b) in item 17; 2026-11-10 in item 19. Stage 2 waits for them.

## Pre-series amendment: the decisions and the values fixed before any series (2026-11-01)

Decisions on `a09bfe6`. Accepted as recorded, with the additions below. Where this record differs from `a09bfe6`, this record stands.

**1. Inference (item 2).** AR(1) residual values for the new cells, a priori: **ρ = 0.2, 0.5, 0.8**, in the S_mass and S_blog equations. Rationale: 0.8 is the mood AR(1) already in the DGP, 0.5 is the other mood value of the earlier grids, 0.2 a mild case. The innovation SD is scaled by √(1 - ρ²), so the stationary SD of the errors stays 0.15 and 0.18 and only persistence changes. This needs no real series.
- **Rule, on the simulation only.** HC3 stays if it holds size (<= 0.075) in every AR null cell. Otherwise the primary switches, before series construction, to the inference that holds size in all null cells, choosing between EWC (ν = 0.4*n^(2/3) = 17 at n = 267) and Newey-West with fixed-b critical values (bandwidth 1.3*√n = 21), first by size, then by power.

**2. Weekday cell (item 4).** If size fails in the weekday cell without dummies, day-of-week dummies enter the primary; otherwise they stay a variant.

**3. Channel cell (item 8).** If size fails in that cell, the primary series switches to the variant that holds size (equal channel weights or channel fixed effects, by size, then power); otherwise it stays a variant.

**4. Fallback for 1-3.** If no inference or variant holds size in every relevant null cell: the one with the smallest maximum size across those cells, and that worst-cell size is reported as a limitation. Nothing here uses real series.

**5. Magnitudes of the new cells.** From labelled data and document counts only.

| cell | value | source |
|---|---|---|
| AR | ρ above | a priori |
| weekday | on-topic S shifted by 0.12*f(layer, weekday): f is the weekday profile of v5 **document counts**, (count/mean - 1) scaled to maximum absolute value 1 | 0.12 = largest absolute design-weighted CITL of the selected model on labelled documents (gold\|blogger 0.1196) |
| channel | offset per channel ~ N(0, 0.09²), drawn per replication, added to every document by its real channel, so the recorded monthly composition moves it | 0.09 = root mean square of the 6 G2 cells of `xlmr_ft` (0.1196, -0.1077, -0.1105, 0.0942, 0.0267, 0.0104) |
| S_gov noise | m_gov ∈ {4, 16} | multipliers of the recorded noise grid |

The channel SD replaces the 0.10 of `a09bfe6`. The weekday shifts this gives, Monday to Sunday: government +0.001, +0.089, +0.038, +0.046, +0.025, -0.079, -0.120; blogger +0.038, +0.056, +0.054, +0.051, +0.038, -0.120, -0.116; mass +0.033, +0.048, +0.047, +0.046, +0.052, -0.106, -0.120.

**6. Small denominators (item 9).** **Floor a - b = 0.15,** fixed now from relevance p only (3 of 822 layer-days are below it). In the variant, a layer-day below 0.15 is treated as empty and carried forward. The primary keeps the `GAP_MIN` guard, because the grid already runs on these days.

**7. Interpretation rules (item 14), word for word.** Applied after the primary test to Holm-adjusted decisions on the deconvolution series.
- **Chain (P1 and P2 both reject, chain survives Holm):** «Evidence consistent with the two-step path at the pre-registered level; this is temporal precedence, not proof of causation.»
- **Only path 1:** «Government sentiment leads blogger sentiment; no evidence for the second step.» The TOST status of path 2 is given.
- **Only path 2:** «Blogger sentiment leads mass sentiment; the first step is not shown.» D is reported.
- **Nothing:** «The chain was not detected. This is not evidence of absence.» The recorded power and the TOST status of both paths are given.
- **Variants disagree:** «The primary result stands as reported; the claim is fragile.» The disagreeing variants are named.
- **Robustness:** the label «robust» requires both the same sign of C7 in all size-controlled variants and significance in at least 2 of the 3 sentiment models. The 3 models share labels, so this does not cover label error.
- **Placebo (item 5):** a rejection of a lead on a path whose main test is positive downgrades that path, and the chain with it, to «association not separable from common shocks». Null placebos upgrade nothing.

**8. Post-window documents (item 15).** The 7,864 raw documents dated 2026-09-01...09-08 stay unviewed. The SHA-256 of the 53 raw files that hold them, and of the 3 derived collection-window files, is in `docs/AMENDMENT_POST_WINDOW_FILES_2026-11-01.json`; only date columns were read. The replication window is collected afresh as a whole after it closes, so all its months come from one collection. Those earlier documents are not used.

**9. Sign and lags.** The draft paper and the draft dissertation use positive β (β₁ = 0.25, β₂ = 0.45) and lags 3 and 1 only as parameters of a synthetic example (T = 200). **These are not a pre-registered sign or lag; the tests stay two-sided.**

**10. SESOI (item 13).** The author accepted 0.20 per path **if** C7 = 0.20 is the effect size already recorded in the design before any data.
- **Path 2: yes.** B2 = 0.20 in the chain grid (`tests/_chain_mc.py` `CONFIGS`, design §11, 2026-10-19). It is on the C7 scale, in raw S units: b_k sum to 1, so Σ b_k*B2 = C7 = 0.20. β₂ = 0.20 is also the power point of the 2026-10-13 grid.
- **Path 1: no.** The effect recorded for path 1 is A1 = **0.35**. So 0.20 on path 1 rests only on the scale rationale of `a09bfe6`. **Open for the author.** The grid stores C7 and its SE, and reports TOST at both 0.20 and 0.35 on path 1, so no rerun is needed.
- TOST uses the 90 % CI, is reported even if inconclusive, and the SESOI is not changed after the grid.
- **The half-width.** The 0.21 of `a09bfe6` is the **90 %** half-width: 1.645 x 0.128 (SD of C7_P2 over replications, N0, L1, `chain_v1.json`). It is a rough figure from a recorded SD, not a grid result. **The sentence of `a09bfe6` that a null on P2 will usually read «inconclusive» is withdrawn.** The sweep's value is recorded instead: TOST pass rate under a true zero, by path and shape, at T = 274, 335, 396, 456, 547, and the first T where it reaches 0.5 and 0.8.

**11. Replication window (item 15).** 2026-09-01...2026-12-31, T = 122, extended T = 396; collection after 2027-01-07. The 5th trimester runs December 2026 - February 2027.

**12. Dissertation's final test (item 17): option (b).** The out-of-period window alone is also reported, as a secondary result.
- **The two windows come from collections made at different lags after posting** (comments accumulate or are deleted over time), so **the pooled primary includes a step dummy at 2026-09-01,** fixed now.
- **Collection dates.** Window 1: wave 3 (run `2026-09-06_225312_58d618`, 2026-09-06 to 2026-09-07, 26 channels) and the eight added channels (2026-09-08 to 2026-09-09). v5 was rebuilt from these raw files on 2026-10-01 (`2026-10-01_042952_19a349`). Window 2: after 2027-01-07; the dates are recorded when it runs.

**13. Review and v1.4 (item 19):** by 2026-11-10.

**14. PDFs and other documents (no real data seen).** The check of `a09bfe6` covered the `.docx` texts only. Now also checked: every PDF in the repository, the transfer archive (extras and untracked, including the tar) and the older trees: 8 distinct PDFs by SHA-256, plus the evidence copy in the tar. All are real PDFs; none is a ZIP of page images, and no seminar or attestation document is in these trees. Text extracted with PDFKit and searched:

| document | content | real S series, sentiment plot over time, real lag coefficient |
|---|---|---|
| the earlier research report (PDF), 13 pages | same report as the `.docx`: synthetic check T = 200; Table V: human label shares of the gold set; Fig. 1: the labelling interface; the real series are «the next stage» | none |
| codebook v1.2.3 and v1.3, clarifications, calibration, brief, instructions | labelling rules; S_gov named only in an explanation | none |
| `paper/figures/chain.pdf` | chain diagram | none |
| conference paper `.docx`, 24 embedded images | synthetic pipeline; the images checked (the largest and one other) are a diagram and an equation; the text states the data are synthetic | none |

The 22 other images were not opened one by one. `paper/sources/estimation_mc/` holds simulation grids only.

**Result: none of them contains a real S series, a sentiment plot over time or a real lag coefficient.** Table V of the earlier report shows human label shares, not model scores.

**15. Recall, for the article.** Confirmed from `logs/relevance_v1/w_check.json`: `overall.recall_on` 0.8622 [0.8183, 0.9014] (n = 1,482, 455 on-topic) and `by_layer.mass.recall_on` 0.8048 [0.7381, 0.8694]; relevance v1, same sample, design-weighted. The article quotes both with these labels.

**16. For the article, from the independent check.**
- On the primary hard label (argmax q), agreement with the second annotator is lower than human agreement: κ difference -0.197 [-0.313, -0.082].
- On argmax p the difference is -0.058 [-0.163, 0.052]: not significant and not evidence of equivalence.
- The series use S from the sentiment model's adjusted class probabilities, whose mean exceeds the mean label (+0.023 out of fold, +0.104 against the second annotator), recorded with the G2 blogger over-estimate.
- **Naming.** The sentiment class probabilities and the relevance probability get distinct names in the article: relevance probability p, sentiment class probabilities π̂₋₁, π̂₀, π̂₊₁ (S = π̂₊₁ - π̂₋₁).

**17. Grid, replacing the table of `a09bfe6`.** 10 scenarios (base, AR x 3, weekday, model error x 2, S_gov noise x 2, channel) x 10 configurations x 4 shapes = 400 cells. MDE sweep 48. T cells 44: N0 at T = 335, 396, 456, 547; P, N1, N2 at T = 396; N0, P, N1, N2 at T = 122; every T > 274 with the step dummy. **492 cells.** HC3, EWC and fixed-b are computed in the same replications, so one run decides. The base must reproduce `chain_v1.json`.

## Pre-series amendment, Stage 2: portability, code and speed (2026-11-01)

**Relevance v1 portability: passed.** `scripts/dev/relevance_portability.py`, `8e596be`, 1,000 scored documents, seed 20261101, equal by layer (blogger 334, government 333, mass 333; 23 parallel), against the recorded p of `all_documents_v5_scored_v1.parquet`, tolerance fixed before the run: max |Δp| <= 0.01. **Max |Δp| 3.0e-07, mean 1.6e-08, p99 1.8e-07, 0 violations.** Summary `logs/relevance_v1/portability_mac.json`.

**Code for class (i).** `tests/_chain_amend_mc.py` and `tests/test_chain_amend_mc.py`, tests first, with negative controls. No production script changed: the chain test, the series and the scores are as they were. `scripts/sentiment_chain.py` changes only if a rule fires.

**Model-error distributions.** Built from labelled documents only; no statistic of S was printed or read. With the minimum of 20 documents per label fixed before they were built, cells (layer x language x label) resolve to: OOF against the author, 722 documents: 12 own cell, 16 pooled over language, 8 pooled over layer; check against the second annotator, 168 documents: 2 own cell, 10 pooled over language, 24 pooled over layer. Per-cell list in `logs/estimation_mc/amend/pools.json`. The check scenario is therefore close to one distribution per label, which is itself a limit of that scenario. Neutral share of the layer's labels (the assumption of the label draw): government 0.709, blogger 0.812, mass 0.281.

**Guard.** The base cell N2 L1 at R = 1,000 reproduces `chain_v1.json` exactly (P1, P2, D, chain). All 40 base cells are checked again at the merge.

**Speed on this Mac (smoke, R = 100 on real inputs):** per replication, base 0.017 s, AR 0.015, weekday 0.020, model error 0.025, S_gov noise 0.015, channel 0.047, T = 122 0.010, T = 396 0.023, T = 547 0.029. **Total for 492 cells at R = 1,000: 2.78 process-hours.** About 45-60 minutes with 4 parallel processes on the 4 performance cores (estimate). The grid is much cheaper than the 19 h estimated in `a09bfe6` because it computes only the deconvolution series, with no CBB, on this machine.

## Pre-series amendment: checks before the grid (2026-11-01)

**1. SESOI on path 1: 0.20,** the same as path 2 and on the same scale (raw S units, C7). Author's reason: neither value was recorded as a SESOI for path 1; 0.35 (A1) is the effect the power grid was built around, not the smallest effect of interest, and a larger SESOI makes an equivalence claim easier. 0.20 on both paths is the stricter and symmetric choice. **TOST at 0.35 is not reported,** and the grid no longer computes it (`3bfd85e`). This replaces point 10 of the decisions record on path 1.

**Disclosure.** Before this decision the output of the guard cell N2 L1 was read: simulated rates at SESOI 0.20 and 0.35, and median 90 % half-widths (P1 0.162, P2 0.208). This cell is under a nonzero path 1 and is simulation only. Of these, only the EWC and fixed-b sizes were reported to the author. No full grid output exists.

**2. The a - b floor 0.15 (relevance p only).**

| layer | layer-days below 0.15, of 274 | which | minimum |
|---|---:|---|---:|
| government | 2 | 2026-03-07 (0.125), 2026-03-23 (0.123) | 0.123 |
| blogger | 0 | - | 0.158 |
| mass | 1 | 2026-08-30 (0.135) | 0.135 |

- **What the rule does.** It is a **variant**; the primary keeps the `GAP_MIN` guard (1e-9), which never fires on v1. In the variant such a layer-day is treated as empty and takes the layer's previous value.
- **How the day enters the regression.** The row stays. The carried value is the dependent variable of that day (for blogger and mass) and enters lags 1-7 of the next 7 rows. **Usable rows: 267 in each equation,** in the primary and in the variant.
- **A difference to carry into the variant's code.** Production `carry_forward` fills only government by default (`CARRY_LAYERS`), and `chain_tests` refuses a series with empty values. The variant must pass all layers, or the mass day of 2026-08-30 stops it.
- **The grid.** Primary: `deconv` has no guard, identical on v1 because the minimum is far above 1e-9; the base cells reproduce `chain_v1.json`. **The floor was not in the grid until now.** It is now a series in the base cells, carrying all layers, with the same 267 rows, so the variant has a measured size (`3bfd85e`).
- **Keep 0.15, by comparison:**

| option | layer-days | rows | verdict |
|---|---:|---:|---|
| **0.15, carried forward** | 3 of 822 | 267 | **kept:** alters few days, no rows lost |
| 0.20, carried forward | 9 of 822 | 267 | alters three times as many days; no recorded gain |
| 0.15, rows dropped | 3 of 822 | up to 24 fewer | breaks the positional lags |

**3. What TOST tests.** **The sum of the 7 lag coefficients (C7) of the tested path:** C7_P1 is the sum over the lags of S_gov in the S_blog equation; C7_P2 over the lags of S_blog in the S_mass equation. Pass: the 90 % CI of C7, from its own SE, lies inside ±0.20. The amendment fixed SESOI as «C7 = 0.20», and the code does this.

**The 0.128 behind the 0.21** is the SD of C7_P2 over replications (N0, L1, deconvolution series, `chain_v1.json`), not an HC3 SE: 1.645 x 0.128 = 0.21.

| option | what equivalence means | recorded basis | verdict |
|---|---|---|---|
| **sum C7** | no cumulative effect of 0.20 or more | the scale of the SESOI and of B2 | **fixed** |
| one lag | needs a lag chosen in advance; none is pre-registered | none | rejected |
| all 7 lags within ±0.20 | no single-lag effect that large; 7 CIs, each wider relative to its effect | the SESOI was not defined per lag | rejected |

**Limitation, recorded:** the main test is max |t| over lags, and TOST is on the sum. Lag coefficients of opposite sign can cancel, so a TOST pass does not exclude an effect at single lags. It is reported as «no cumulative effect of the SESOI size».

**4. Critical values of EWC and fixed-b.** **Each method already used its own simulated reference distribution, combined with the max over lags;** neither the HC3 value nor normal quantiles were reused. `bank(n)`: EWC, z ~ N and a Wishart-type W from ν = 17 cosine weights, so one coefficient is t with ν degrees of freedom; fixed-b, Gaussian series of length n with the Bartlett estimator at bandwidth 21, demeaned. For each replication the bank is transformed by that replication's correlation of the lags and max |t| is taken. So the size of 0.081 and 0.087 was not a mix-up of reference distributions.

Checked now by tests (G11): one coefficient gives 2.121 against t(17) 2.110; size on iid data with the own value 0.053 (EWC) and 0.054 (fixed-b); the same statistic with the normal max value 0.117 (negative control).

**Two remaining unfair points, fixed before the grid (`3bfd85e`):**
- HC3 has a leverage correction; EWC and fixed-b had no finite-sample correction. Both now have n/(n - k), the form of the earlier grids (E11). This was changed after seeing 0.081 and 0.087, on simulation only.
- The bank had 2,000 draws against 5,000 for HC3. Now 5,000.

Guard cell N2 L1, P2 size, R = 1,000: HC3 0.053 (unchanged, equal to `chain_v1.json`), **EWC 0.067, fixed-b 0.071** (were 0.081, 0.087).

**5. Disagreement review: five causes.** The wave-2 record, quoted: ambiguous rule 8, second annotator's error 9, genuinely ambiguous text 4, rule gap 1, author's error 1, total 23. Confirmed. The earlier reply listed three; the instructions now use all five.
- «Ambiguous rule»: a rule exists, but its wording allows both labels. «Rule gap»: no rule covers the case. «Second annotator's error» and «author's error»: the rule is clear and that label does not follow it. «Genuinely ambiguous text»: the rule is clear, but the text supports both readings.
- Header of the `.md` updated. The `.csv` gains a column `cause_allowed`; the existing columns are unchanged in all 37 rows, `cause_owner` still empty.
- New SHA-256: `.csv` `acba14c2a2ad34b0e5b127da6f10856d3fa449044211d8ee965eed95ca46c6a2` (was `62b519b1...`); `.md` `0228d4266bad9029a1381456194ec3845143fe2841f3b5fb38c42fd46453cca0` (was `2c5b5183...`). Previous versions in `backups/agreement_v13_review_2026-11-01/`.

**6. Seen data: author's statement, next to the check of the decisions record, point 14.** The seminar of 2026-04-10 (presentation outside the repository) had slides titled «Preliminary results», «Topic modelling» and «Sentiment half-life». The sentiment half-life was computed on synthetic data only, and no sentiment value computed from real data (series, plot, persistence estimate or lag coefficient) was shown. The topic-modelling slide concerns topics, not sentiment. **This rests on the author's statement; the presentation was not checked here.**

**7. Speed after these changes (smoke, R = 100):** base 0.030 s per replication, AR 0.019, weekday 0.027, model error 0.028, S_gov noise 0.019, channel 0.057, T = 122 0.015, T = 396 0.029, T = 547 0.037. **Total 3.65 process-hours,** about 1-1.25 h with 4 parallel processes (estimate).

## Pre-series amendment: grid results, decisions by the recorded rules, final text (2026-11-01)

**Run.** `tests/_chain_amend_mc.py` at `4824bca` from the pinned checkout, code clean, 492 cells, R = 1,000, seeds 9000-9999, 05:04-06:12 on battery, all stages printed their final lines. Guard: 40 base cells equal `chain_v1.json`, 0 mismatches. 4.52 process-hours measured. Summary `logs/estimation_mc/chain_amend.json`, SHA-256 `c41cfd88df1269a32dba9374ddc7c804a267a2b47aead5ecc2b6c0aa4a45562a`. Simulation only: no real series exists and no statistic of the real scores was read. Monte Carlo SE of one rate near 0.05 is 0.007.

### 1. Decisions by rules 1-4

| rule | measured | decision |
|---|---|---|
| 1. Inference | HC3, base and AR: max 0.059 (N1f6 L5, ρ = 0.8, P1), 0 of 224 rates above 0.075 | **HC3 stays** |
| 2. Weekday | without dummies: max 0.146 (N2f6 G, P2), 26 of 56 above 0.075; with dummies: max 0.057, 0 of 56 | **rule fires: day-of-week dummies enter the primary** |
| 3. Channel | main series: max 0.058, 0 of 56 | **main series stays;** equal weights (0.055) and channel fixed effects (0.057) stay variants |
| 4. Fallback | not reached | none |

### 2. Size in all null cells at T = 274

The null rates are those of `NULL_RATES`: 56 per scenario. Largest rate over the four shapes, HC3, main series.

| scenario | N0 P1/P2/chain | N1 P1/chain | N2 P2/chain | N1f P1/chain | N2f P2/chain | N1f6 P1 | N2f6 P2 | M D |
|---|---|---|---|---|---|---|---|---|
| base | .056/.054/.004 | .055/.020 | .054/.045 | .055/.024 | .057/.047 | .058 | .055 | .044 |
| AR 0.2 | .052/.041/.002 | .050/.026 | .055/.047 | .053/.026 | .053/.046 | .056 | .054 | .052 |
| AR 0.5 | .053/.040/.003 | .055/.020 | .048/.039 | .049/.019 | .051/.043 | .048 | .052 | .048 |
| AR 0.8 | .051/.044/.002 | .051/.013 | .047/.039 | .051/.012 | .050/.044 | .059 | .052 | .052 |
| weekday, no dummies | .075/.137/.007 | .076/.027 | .128/.082 | .090/.030 | .134/.093 | .118 | .146 | .065 |
| weekday, dummies | .052/.046/.003 | .053/.017 | .057/.047 | .053/.020 | .050/.040 | .052 | .048 | .041 |
| model error, OOF | .044/.040/.002 | .045/.003 | .048/.003 | .048/.002 | .047/.008 | .052 | .039 | .044 |
| model error, check | .052/.041/.003 | .052/.007 | .054/.017 | .058/.009 | .055/.015 | .063 | .056 | .058 |
| S_gov noise m = 4 | .056/.053/.004 | .053/.021 | .063/.026 | .052/.020 | .062/.024 | .054 | .066 | .044 |
| S_gov noise m = 16 | .055/.051/.001 | .055/.020 | **.082**/.012 | .056/.019 | **.082**/.016 | .061 | **.081** | .050 |
| channel | .053/.050/.004 | .050/.020 | .053/.041 | .053/.020 | .054/.045 | .052 | .058 | .043 |

Largest rate per scenario for the three inferences; the count is of rates above 0.075, of 56.

| scenario | HC3 | EWC | fixed-b |
|---|---:|---:|---:|
| base | .058 (0) | .074 (0) | .081 (2) |
| AR 0.2 | .056 (0) | .072 (0) | .076 (1) |
| AR 0.5 | .055 (0) | .064 (0) | .075 (0) |
| AR 0.8 | .059 (0) | .072 (0) | .074 (0) |
| weekday, no dummies | .146 (26) | .148 (37) | .158 (36) |
| weekday, dummies | .057 (0) | .076 (2) | .083 (5) |
| model error, OOF | .052 (0) | .077 (2) | .079 (3) |
| model error, check | .063 (0) | .086 (5) | .085 (5) |
| S_gov noise m = 4 | .066 (0) | .078 (4) | .085 (5) |
| S_gov noise m = 16 | .082 (3) | .095 (11) | .093 (12) |
| channel | .058 (0) | .065 (0) | .073 (0) |

- **S_gov noise m = 16:** the only HC3 failure outside the weekday cell without dummies: path 2, shape L1, with path 1 present (N2, N2f, N2f6). The excess over 0.075 is within one Monte Carlo SE of it. Rules 1-4 do not cover this cell, so it changes nothing and is **reported as a limitation.** The chain rate in these cells is 0.012-0.016.
- **Other T, HC3, largest null rate:** T = 122 0.032; 335 0.043; 396 0.046; 456 0.044; 547 0.060. At T = 122 the test is conservative (0.025-0.032). EWC at T = 122 reaches 0.069 and fixed-b 0.077.
- **The a - b floor variant:** HC3 max 0.059 (0 of 56), 267 rows.
- **C7 tests (normal critical value), HC3:** base max 0.081 (2 of 32 above 0.075), AR 0.8 0.058, channel 0.090 (2), weekday with dummies 0.079 (2), S_gov noise m = 16 0.104 (9). These are secondary tests and no rule uses them; reported as measured.

### 3. Power of the chain at the recorded effects (A1 = 0.35, B2 = 0.20), T = 274 unless stated, HC3

| scenario | L1 | L5 | U | G |
|---|---:|---:|---:|---:|
| base, no dummies | .494 | .409 | .016 | .061 |
| base, after Holm | .432 | .333 | .007 | .032 |
| **weekday, dummies (the only cell of the final specification)** | **.434** | **.363** | **.018** | **.047** |
| same, after Holm | .393 | .291 | .003 | .024 |
| AR 0.2 | .422 | .302 | .012 | .039 |
| AR 0.5 | .317 | .194 | .006 | .032 |
| AR 0.8 | .214 | .131 | .005 | .023 |
| **model error, OOF** | **.013** | **.003** | **.004** | **.003** |
| **model error, check** | **.078** | **.068** | **.014** | **.020** |
| S_gov noise m = 4 | .364 | .257 | .017 | .063 |
| S_gov noise m = 16 | .128 | .107 | .011 | .032 |
| channel | .476 | .388 | .012 | .064 |
| T = 396, step dummy | .743 | .670 | .033 | .132 |
| T = 122 | .053 | .031 | .001 | .007 |

Paths in base: P1 .860, .810, .218, .409; P2 .566, .506, .089, .168. Chain on C7 tests in base: .187, .361, .352, .291, so the sum has more power for spread-out shapes and max |t| for concentrated ones.

**Model error is the largest loss in the grid.** With S drawn from the model's scores given the label, median C7_P1 under A1 = 0.35 falls from 0.257 to 0.088 (OOF) and 0.178 (check), shape L1, and the chain falls to 0.013 and 0.078. Size holds there. The effects in these cells are on the label scale. So at the recorded effect sizes and with the model error measured on labelled documents, the chain would rarely be detected. When the result is «not detected», **the recorded power quoted is both rows,** base and model error.

### 4. MDE at 80 % power, base, no dummies (interpolated on the sweep; «> 0.40» = not reached by 0.40)

| | max \|t\| | C7 test |
|---|---|---|
| P1 | L1 .329, L5 .358, U > .40, G > .40 | L1 .388, L5 .283, U .297, G .335 |
| P2 | L1 .269, L5 .275, U > .40, G > .40 | L1 > .40, L5 .359, U .365, G .400 |

### 5. Type S and Type M, base, among rejections, C7 against the true value

| | Type S | Type M |
|---|---|---|
| P1 at A1 = 0.35, T = 274 | 0-0.005 | 0.76-0.89 (below 1: attenuation) |
| P2 at B2 = 0.20, T = 274 | 0.012-0.034 | 1.10-1.32 |
| C7 test, P2, T = 274 | 0 | 1.51-1.62 |
| P1, T = 396 | 0-0.001 | 0.75-0.89 |
| P2, T = 396 | 0-0.020 | 1.04-1.42 |
| P1, T = 122 | 0-0.012 | 0.96-1.11 |
| P2, T = 122 | 0.063-0.078 | 1.21-1.78 |
| C7 test, P2, T = 122 | 0-0.010 | 2.59-2.79 |
| sweep, effect 0.05, T = 274 | P1 0.26-0.37; P2 0.16-0.24 | P1 1.58-2.14; P2 2.27-2.55 |

### 6. TOST at SESOI 0.20 on C7, true zero (N0), by shape L1, L5, U, G; T > 274 with the step dummy

| T | P1 | P2 |
|---:|---|---|
| 122 | .019, .035, .036, .026 | .000, .000, .000, .000 |
| 274 | .516, .601, .588, .550 | .022, .021, .029, .027 |
| 335 | .657, .730, .716, .681 | .063, .072, .080, .075 |
| **396** | **.779, .833, .835, .805** | **.147, .143, .157, .155** |
| 456 | .839, .893, .895, .865 | .254, .256, .281, .272 |
| 547 | .935, .964, .961, .950 | .382, .408, .426, .406 |

- **First T with pass rate >= 0.5:** P1 274, all shapes (T = 122 is far below). P2 not reached by 547.
- **First T with pass rate >= 0.8:** P1 L1 456; L5, U, G 396. P2 not reached by 547.
- Median 90 % half-width, N0 L1: P1 .138 at T = 274, .113 at 396, .093 at 547; P2 .222, .183, .151.
- **Extrapolation, not a grid result:** with half-width falling as 1/√n from T = 547, P2 reaches 0.5 near T ~ 620 and 0.8 near T ~ 980.
- With dummies, T = 274 (weekday cell): P1 .502, .598, .576, .529; P2 .019, .015, .024, .024.

**False passes, measured.** Pass rate when the true effect is not below the SESOI, T = 274.

| truth | base | AR 0.2 | AR 0.5 | AR 0.8 | S_gov m = 4 | S_gov m = 16 | OOF | check |
|---|---|---|---|---|---|---|---|---|
| A1 = 0.20, sweep | **.103-.131** | | | | | | | |
| B2 = 0.20, sweep | .008-.017 | | | | | | | |
| A1 = 0.35 (N2) | .003-.009 | .007-.037 | **.075-.165** | **.337-.612** | **.069-.194** | **.872-.933** | **.178-.207** | .006-.019 |
| B2 = 0.20 (N1) | .002-.006 | .031-.040 | **.176-.199** | **.566-.676** | .002-.008 | .003-.006 | .000 | .000 |

At T = 396, B2 = 0.20: .036-.044.

Two causes, both visible in the medians of C7. Noise in the lagged regressor attenuates C7: base A1 = 0.20 gives a median near 0.15, and m = 16 takes A1 = 0.35 to 0.05-0.07. With persistent errors the own lags absorb part of the effect: at ρ = 0.8 median C7_P1 is 0.056 against 0.257 in base, in line with the algebra of an AR(1) error, where the sum of the lag coefficients shrinks by about 1 - ρ.

**Consequence for the reading, recorded.** SESOI and TOST stay as fixed. **The wording of the checks record, «no cumulative effect of the SESOI size», is too strong on its own:** a pass means C7 of this regression lies within ±0.20, and this can occur under a larger true effect at the rates above. Every TOST status is reported with this table next to it. A P1 pass needs the most care, because P1 carries the regressor noise of S_gov.

### 7. The n/(n - k) correction of EWC and fixed-b

**It was added after their guard-cell sizes (0.081, 0.087) were seen, on simulation only, as the standard small-sample correction matching HC3's leverage correction.** The full grid decides their size in every null cell (table in section 2): with the correction EWC stays <= 0.075 in base and AR (max 0.074) and exceeds it in the measurement cells; fixed-b exceeds it in base (0.081, 2 of 56). Neither was chosen, because HC3 holds.

### 8. The `carry_forward` difference: fixed test-first (`ca78869`)

`sentiment_series.floor_variant` takes the output of `deconvolution_series`, blanks a layer-day with a - b < `GAP_FLOOR` (0.15) in **any** layer and carries **all** layers. Test D2: government, blogger (two days in a row) and mass days below the floor, equal bit for bit to the grid's `apply_floor`; same rows, no empty values; strict <; a first day below the floor stays, as in the grid; flags; the primary series unchanged and `carry_forward`'s default unchanged. Three mutants caught (government only, first-day guard removed, <=). It failed before the code. `test_sentiment_series.py` PASS 121, FAIL 0 in script mode, passed under pytest; ruff clean. Not yet wired into `build_all` or `sentiment_chain`: that is class (ii), after the primary test, and it has not run on real series.

### 9. Backups

`backups/agreement_v13_review_2026-11-01/` **was inside the repository tree** (ignored by git, created there on 2026-11-01), against the rule since 2026-10-30. Moved to `~/Projects/diss/backups/backups/agreement_v13_review_2026-11-01/`, next to the other backups; hashes unchanged (`62b519b1...`, `2c5b5183...`); the empty folder removed. This replaces the path in point 5 of the checks record.

### 10. The amendment, final

Where this differs from earlier records of 2026-11-01, this stands.

**Primary, fixed before any series.** Deconvolution series with relevance v1 p and `xlmr_ft` S; 274 days, 267 rows. OLS of S_blog and S_mass on a constant, lags 1-7 of the three series and **six day-of-week dummies by calendar date** (28 regressors). **HC3,** max |t| with the simulated critical value (5,000 Z). P1, P2, D; chain as IUT; Holm over {chain, D}. Decisions from the same rules and wording as the decisions record, point 7. Replication: T = 396 primary with the step dummy at 2026-09-01 and the dummies; the out-of-period window alone (T = 122) is secondary.

**Reported with it.** C7 tests; TOST at 0.20 on both paths with the false-pass table; power with the model-error rows; S_gov noise m = 16 as a limitation.

**Variants.** They inherit the dummies. Added: the primary without dummies, because it is the other arm of rule 2. The weekly variant has no dummies. Channel weights and fixed effects, the a - b floor (carrying all layers) and the subsets stay variants.

**One check remains before any series, because rule 2 fired.** All other results above are for the regression **without** dummies, except the weekday row. HC3 with dummies under AR errors, the sweep and T = 122 and 396 with dummies have not been measured. Rule 1 requires the primary to hold size in every AR null cell before series construction, so it is applied to the primary as it now stands: **the base and AR null cells, the sweep and the T cells are run with the dummies. If HC3 exceeds 0.075 in an AR null cell, rule 1 applies with the dummies (EWC or fixed-b, by size, then power), before any series.** Otherwise nothing changes, and power, MDE, Type S/M and TOST are quoted from that run. Simulation only.

**Unchanged.** No aggregate of the real scores by layer, day or channel until this check is read. Class (ii) after the primary test; class (iii) in the 5th trimester; the 7,864 post-window documents stay unviewed.

## Check with dummies: author's scope, fixed before the run; the current model-error scenarios (2026-11-01)

**Accepted.** The check with dummies runs. The revised TOST reading stands, with this addition: **a TOST statement refers to the coefficient on the observed S scale, which measurement error attenuates, not to the true effect.**

**Code done.** `2b46fe9`: `sentiment_chain.calendar_exog`, six dummies by calendar date (Sunday base) and the step at 2026-09-01 when the window crosses it; `run_chain` uses them by default; the regression without them is in the summary as `without_dummies`. Without `exog`, `chain_tests` equals the grid's function bit for bit. Checked against the grid's `inference`. `read_series` still accepts only the 274-day window; T = 396 needs that changed in class (iii).

**Scope, fixed now, simulation only.**
1. With dummies and the same seeds: every null cell (base, AR 0.2/0.5/0.8, both model-error scenarios, S_gov m = 4 and 16, channel), the MDE sweep, T cells 122, 274, 396, 547, and TOST.
2. A labels-only scenario, separating discretisation from model error.
3. A bracketing scenario for within-label dependence, for both error sources; neither bound is chosen after the results.
4. Per layer and scenario: E[S | label], attenuation on the daily-mean scale, the implied observed effect, the signal share of daily-mean variance, and power at an observed-scale effect equal to the base case.
5. Power and TOST at T = 396 under both model-error scenarios and both bracketing scenarios.
6. Type S and Type M for P1, P2 and the chain under the same four scenarios, four shapes, T = 274 and 396.
7. Why OOF loses more power than the check (0.013 against 0.078, L1), using the figures of item 4; candidates: purposive CV queues; check documents selected through agreement; fold models against the final model; cell pooling under the minimum of 20.

**Interpretation rules (item 14), fixed now.** Reference power 0.80. For the test being read (P1, P2 or the chain), «power» is power under measured error at the recorded effect sizes, the minimum over L1, L5, U, G and over the two bracketing bounds. The upper-bound power is reported and does not gate. Below 0.80: a non-significant result is «not detected» and is not read as evidence of absence. At 0.80 or more: a non-significant result alone is still not read as absence; absence of an effect of SESOI size on the observed scale may be stated only with a TOST pass, next to the false-pass rate under measured error. A significant result is reported at any power, with Type S and Type M under measured error, for both bounds and all four shapes. After the run and before any series, the full wording of item 14 is written with these figures and recorded.

**Runtime rule.** Above 3 hours after the smoke: first the null cells with dummies, labels-only and bracketing at T = 274 and 396; the sweep and T = 122 and 547 in a second run.

**The current model-error scenarios, from the code (`tests/_chain_amend_mc.py`, `draw_labels`, `draw_scores`, `doc_series`).**
- **(a) Independent within a label: yes.** Given the label, S is a uniform draw from the pool of that layer x language x label, whatever the latent value.
- **(b) Document-level latent sentiment: no, for the labels.** The label depends only on the layer-day mean e = μ_layer + signal and a uniform draw. The DGP's document value e + σ*z is overwritten for on-topic documents and has no link to the label. Off-topic documents keep mood + σ*z and do not pass through a pool.
- **The mapping has no thresholds.** E[y] = clip(e, -1, 1); P(y = 0) = min(neutral share, 1 - |e|); the rest is split so that the mean holds.
- **Effect scale.** A1 and B2 enter the latent signal. In base, E[S] = e, so they are on the observed scale. Under model error, e is the expected label, so they are on the label scale.
- **Sources.** μ: mean label of on-topic documents in the 233-document labelled set of the chain grid (government 0.4423, blogger -0.0729, mass -0.6118). Neutral share: the 722 OOF documents. The check scenario uses the same mapping, so the two scenarios differ only in their S | label pools.

Label shares (-1, 0, +1):

| layer | implied at e = μ | OOF labels, 722 | check labels, 168 |
|---|---|---|---|
| government | .000, .558, .442 | .006, .709, .285 | .053, .825, .123 |
| blogger | .131, .812, .058 | .117, .812, .072 | .232, .714, .054 |
| mass | .665, .281, .053 | .518, .281, .201 | .527, .236, .236 |

**Recorded as an assumption that the model-error power figures depend on:** the neutral share matches the OOF labels at the blogger and mass means, but the mapping does not reproduce the labelled shares, and at the government mean the neutral constraint binds (|e| > 0.291), so that layer has no negative labels at e = μ.

**Item 3, confirmed by the author.** Rank by the layer-day mean e: the same labels, the same drawn values and the same seeds as the lower bound, only the assignment differs; within layer x language x label over the whole window, ties within a day broken at random. **It is a deliberately extreme upper bound: a real model sees the text, not e. It gates nothing under item 14.** Its null cells run too, because a significant real result would be read against it. Any cell where the upper bound falls below the lower bound is shown separately.

**Item 4, confirmed by the author.** λ of a layer: the slope of the daily on-topic mean of S on e, within replications, configuration P, shape L1, seeds 8000-8199, per scenario. A1* = A1*λ_gov/λ_blog, B2* = B2*λ_blog/λ_mass, G* = G*λ_gov/λ_mass. Signal share: R² of the daily deconvolution series on e. Clip hits are reported before the run.

**Off-topic documents.** They keep mood + σ*z without model error in the error scenarios. **This makes power under measured error optimistic,** because real scores on off-topic documents also carry error that the deconvolution has to absorb.

**(a) The 233 documents.** The on-topic documents of two files at `95f6f91`: gold 214 (the 2026 draw of 500 from the eligible documents of corpus v1, stratified mass 55 %, blogger 30 %, government 15 %) and recall 19 (the 120 documents the keyword filter rejected).
- **μ is a mean of human labels, not of S,** unweighted (`_correction_mc.inputs`).
- **Not a strict subset of the 722:** 229 of the 233 are in it. 4 are no longer on-topic after the v1.3 recheck (gold blogger 2, gold mass 2). 15 of the 229 have changed labels.
- **Why the means differ: mainly composition, then the recheck.**

| layer | 233, labels at `95f6f91` | same documents, labels now | documents added | 722 |
|---|---:|---:|---|---:|
| government | .442 (52) | .385 | gold 11 at .455; W 102 at .206 | .279 |
| mass | -.602 (83, of the 85) | -.590 | gold 15 at -.067; W 236 at -.237 | -.317 |

The gold draw comes from corpus v1, the keyword-filtered corpus. W is drawn from the whole v5 frame, 282,414 documents, with weights 1/π.

**(b) W.** W's on-topic documents carry sentiment labels (no null) and all are in the 722: **government 102, blogger 117, mass 236, total 455.** No layer is below the minimum of 20, so the unweighted fallback is not used. Design-weighted, CI by the bootstrap of the W check (B = 1,000, seed 42).

| layer | | W-weighted [95 % CI] | unweighted 722 |
|---|---|---|---:|
| government | μ | .180 [.089, .274] | .279 |
| | neutral | .791 [.698, .872] | .709 |
| | +1, -1 | .195 [.122, .283], .015 [.000, .046] | .285, .006 |
| blogger | μ | -.040 [-.125, .051] | -.045 |
| | neutral | .805 [.722, .876] | .812 |
| | +1, -1 | .077 [.032, .142], .117 [.056, .184] | .072, .117 |
| mass | μ | -.272 [-.413, -.121] | -.317 |
| | neutral | .271 [.202, .351] | .281 |
| | +1, -1 | .228 [.159, .301], .500 [.405, .587] | .201, .518 |

**Second mapping, fixed now:** μ and the neutral share from these W values, the same formula. It runs for labels-only and both bounds with OOF pools, all four shapes, T = 274 and 396, null cells included. Both mappings are reported. The constraint P(0) <= 1 - |e| still binds on days when |e| is large, so the neutral share reached over days is below the input; `calib.json` reports the document shares.

**Item 14, the rule replaced before the run.** The rule recorded above, word for word: «For the test being read (P1, P2 or the chain), «power» is power under measured error at the recorded effect sizes, the minimum over L1, L5, U, G and over the two bracketing bounds. The upper-bound power is reported and does not gate.» Forms U and G are below 0.80 even in base without model error (chain 0.016 and 0.061 at T = 274, 0.033 and 0.132 at T = 396), so this rule would always return «not informative».

**The rule now.** Reference power 0.80, per lag form. For each form F, power is taken at the lower bound and under the worse mapping, cell by cell; where only the primary mapping is run (check pools, T = 122 and 547), the primary gates.
- **At least 0.80:** a non-significant result may be stated as: an effect of the recorded size and form F would likely have been detected.
- **Below 0.80:** the result is reported as not informative for form F.
- **All four forms are always reported,** whichever way they fall. The upper-bound power is reported and does not gate.
- **A statement of absence of an effect of SESOI size** still requires a TOST pass reported next to its false-pass rate under measured error.
- **A significant result** is reported at any power, with Type S and Type M under measured error, for both bounds and all four forms.

**Choices needed to compute the rule, fixed now, before any result.**
- **Two error sources.** A form's value is the lower of OOF and the check, because neither source is to be chosen after the results. Each source is reported.
- **The chain gates on the decision after Holm** (`holm_chain`), because point 7 of the decisions record applies to Holm-adjusted decisions. P1 and P2 gate on their own tests.
- **Measured error at T = 122 and 547.** The rule names these T, and the earlier T cells were base only. Both bounds with both error sources, primary mapping, are added for N0, N1, N2, P, and P, N1, N2 are added at T = 547 in base.
- **False pass at the SESOI.** The rule needs it on the observed scale, which no cell gave. Cells FP1* and FP2* are added: observed path effect 0.20 (A1 = 0.20*λ_gov/λ_blog; B2 = 0.20*λ_blog/λ_mass), the other path zero, four bounds, four shapes, T = 274 and 396.
- **Power at the observed effect equal to base:** primary mapping, the four bounds, T = 274.
- **Type M** is given against the nominal effect and against the implied observed effect.

**Grid.** `tests/_chain_dummies_mc.py`, `tests/test_chain_dummies_mc.py`: 1,032 cells: scenarios 360, sweep 48, T 48, brackets 328, second mapping 168, observed-scale 80. HC3, EWC and fixed-b in the same replications, so rule 1 can be applied from one run. Guard: without dummies, 6 cells must equal `chain_amend.json`, including the dummies series of the weekday cell; the W values must equal the labels.

**Order of writing.** The grid module was written before its test file, against the author's order. The tests then ran against it, with 11 mutants caught; the later fixes in this record (λ on days without on-topic documents, the stages) were test-first.

**Calibration, before the run (`calib.json`, seeds 8000-8199; labelled pools and simulated series only).**

| scenario | λ government, blogger, mass | R² government, blogger, mass | implied observed A1, B2 |
|---|---|---|---|
| base | 1.00, 1.00, 1.00 | .579, .856, .663 | .349, .200 |
| labels | .98, 1.00, 1.00 | .602, .808, .643 | .356, .199 |
| labels, W | 1.00, 1.00, 1.00 | .642, .806, .583 | .351, .200 |
| OOF, lower | .172, .177, .252 | .103, .249, .185 | .360, .284 |
| OOF, upper | .532, .839, 1.957 | .513, .847, .873 | .552, .466 |
| OOF, lower, W | .262, .170, .252 | .193, .234, .176 | .227, .296 |
| OOF, upper, W | .653, .840, 2.133 | .584, .850, .901 | .450, .508 |
| check, lower | .261, .455, .579 | .162, .596, .459 | .610, .254 |
| check, upper | 1.050, 1.185, 1.903 | .765, .903, .805 | .395, .321 |
| S_gov m = 4 | 1.00, 1.00, 1.00 | .280, .856, .663 | .349, .200 |
| S_gov m = 16 | 1.01, 1.00, 1.00 | .093, .856, .663 | .347, .200 |

E[S | label] (-1, 0, +1): OOF government -.433, .201, .300; blogger -.172, .068, .156; mass -.478, -.230, .028. Check government -.472, .228, .422; blogger -.471, .020, .423; mass -.672, .069, .422.

Effects in the DGP for an observed effect equal to base (A1*, B2*, G*): OOF lower .340, .141, .171; OOF upper .222, .086, .068; check lower .201, .157, .113; check upper .310, .125, .138.

**Clip hits.** In the DGP at the nominal and the starred effects, all four shapes: government 0.01 % of days, blogger and mass 0.00 %: no hits that matter. e at ±1, primary mapping: government 1.3 %, blogger 0.0 %, mass 0.6 %; second mapping: 0.1 %, 0.0 %, 0.0 %. The neutral constraint binds on 72.5 %, 41.6 %, 18.5 % of days under the primary mapping and 51.4 %, 38.2 %, 0.2 % under the second. **Document label shares reached over days (-1, 0, +1), primary:** government .022, .518, .461; blogger .158, .758, .084; mass .649, .264, .086. **Second:** government .062, .698, .240; blogger .141, .758, .100; mass .476, .271, .252.

**Speed and the split.** Smoke, R = 100: 10.27 process-hours. The previous grid measured 1.24 times its smoke estimate, so about 12.7 process-hours, 3.2 h with 4 processes. **This exceeds 3 hours, so the recorded split applies.** First run 824 cells: the null cells with dummies, labels-only, bracketing, second mapping and observed-scale cells at T = 274 and 396. Second run 208 cells: the MDE sweep and T = 122, 547.

## Check with dummies: chain decision, item 4 wording, item 7, stage 3 (2026-11-01). Before stage 1 is read

The author's order, 2026-11-01: `~/Projects/diss/grid_pinned` and what a running stage imports stay untouched until the stages finish. Everything below is in the main repository. The added decisions of the record above are accepted, the test-after deviation is accepted as recorded, `holm_chain` was to be checked first.

**1. The chain decision: what is recorded, word for word.**
- `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`, «Chain simulation: design», `8677fe7`, *2. Inference*: «**The chain is supported only if both paths reject at 0.05.** [...] This is an intersection-union test (Berger 1982) [...]»; «**So no multiplicity correction applies to the chain claim.**»; «**Holm family** (family-wise α = 0.05): {H_chain, with p = max(p₁, p₂); H_direct, government -> mass given bloggers}. The smaller p-value is tested at 0.025; if it rejects, the larger is tested at 0.05.»; «**Path 1 and path 2 are reported as components of the chain,** each with its p-value, not as separate confirmatory claims. If either is claimed on its own, it joins the Holm family below.»
- This file, point 7 of the decisions: «Applied after the primary test to Holm-adjusted decisions on the deconvolution series.»; «**Chain (P1 and P2 both reject, chain survives Holm):** [...]».
- This file, final text of the primary: «P1, P2, D; chain as IUT; Holm over {chain, D}.»

**What `holm_chain` computes.** `holm2(p_chain, D_p)` with `p_chain = max(P1_p, P2_p)`: the smaller of p_chain and D_p against 0.025, then the larger against 0.05; `holm_chain` is the result for p_chain. It applies no Holm across P1 and P2. `chain` is `P1 and P2`, without adjustment.

**Reading.** `holm_chain` is the chain's decision as recorded: the record itself places H_chain in a family with H_direct. «No multiplicity correction» stands in the bullet on the intersection-union test, about P1 and P2; the Holm family follows it. So item 14 keeps gating on `holm_chain`, and the unadjusted `chain` is reported next to it (`chain_iut` in `gate_table`; it does not gate). The C7 tests' `c7_holm_*` (Holm over P1, P2 and their maximum) are the secondary tests of item 12 and gate nothing.

**Stored.** Every cell keeps both rates, `chain` and `holm_chain`, per series and inference, in `rates`; `summarize` keeps every boolean decision. Either can be read without a rerun. Decisions per replication and p-values are not kept. Type S and Type M of the chain are conditional on `chain` rejections only.

**Gap, found in this check.** The design says a path claimed on its own joins the Holm family. Item 14 here gates P1 and P2 on their own unadjusted tests, and the outcomes «only path 1» and «only path 2» rest on point 7's «Holm-adjusted decisions». No three-member family is computed for the paths, and p-values are not stored, so the power of a path under such a family cannot be read from these cells. The stored P1 and P2 rates are therefore upper bounds for it. Recorded as a limitation.

**The 4824bca figures.** L1 .494 (`P_L1_base`, `main`) and .434 (`P_L1_weekday`, `dow`) are unadjusted `chain`, from `chain_amend.json`; after Holm .432 and .393. The model-error rows .013 and .078 are also unadjusted; after Holm .004 and .054. **Like with like:** gating figures of the new grid compare with the Holm figures, `chain` with `chain`. .434 comes from a DGP with weekday shifts; the new grid has no weekday cell, so new `P_L1_base` (dummies, no shifts) compares with .494 for the cost of the regressors, and not with .434.

**2. Stage 3.** Four cells `Rstar_{L1,L5,U,G}_model_cv_W`: W mapping, OOF lower bound, T = 274, effects A1* = .539, B2* = .135, G* = .260 from λ of that scenario. They run after ALL DONE, from their own commit, into their own summary `logs/estimation_mc/chain_dummies_stage3.json`. They gate nothing and enter no table of item 14. Clip hits at these effects: government 0.007 %, blogger at most 0.018 %, mass 0. Test D14 compares every stage 1 and 2 cell, their order, parts, seeds, replication count and W values with the module at `fa6b223`, `replicate` bit for bit on three cells, and the dependencies with `git diff`.

**3. Item 4, corrected wording.** The λ ratio gives the effect on the observed scale. The expected OLS estimate is further attenuated by the reliability of the lagged regressor. **Noise in the regressor is what makes the estimated effect smaller,** so the loss is not «noise rather than a smaller effect». Single-lag approximation: A1*λ_blog/λ_gov*R²_gov and B2*λ_mass/λ_blog*R²_blog; `calib.json`, seeds 8000-8199, no new cells.

| scenario | A1 observed | A1 attenuated | B2 observed | B2 attenuated |
|---|---:|---:|---:|---:|
| base | .349 | .202 | .200 | .171 |
| labels | .356 | .214 | .199 | .161 |
| labels, W | .351 | .225 | .200 | .161 |
| OOF, lower | .360 | .037 | .284 | .071 |
| OOF, lower, W | .227 | .044 | .296 | .069 |
| OOF, upper | .552 | .284 | .466 | .395 |
| OOF, upper, W | .450 | .263 | .508 | .432 |
| check, lower | .610 | .099 | .254 | .151 |
| check, upper | .395 | .302 | .321 | .290 |
| S_gov m = 4 | .349 | .097 | .200 | .171 |
| S_gov m = 16 | .347 | .032 | .200 | .171 |

The cells Rstar equalise the observed-scale effect, not the attenuated one: R² stays, so at A1* the implied attenuated coefficient under OOF lower is .35*.103 = .036. **Their power is therefore not expected to reach base.**

**4. Item 7. Summary** `logs/estimation_mc/dummies/item7.json` (not in git), SHA-256 `b108ecb4ed97ed229ef3b934753e221611b35d11c3cc188e6f857994485ea5c9`: labelled documents only, aggregates only; a mean over fewer than 3 documents is not shown. Percentile bootstrap, B = 10,000.

Pooling, minimum 20 documents per label (36 cells each): OOF 12 at cell level, 16 at layer, 8 at all layers; check **2** at cell level, 10 at layer, **24** at all layers. Mass layer (n in cell -> level used, n in the pool used, mean of the pool):

| mass | OOF -1 | OOF 0 | OOF +1 | check -1 | check 0 | check +1 |
|---|---|---|---|---|---|---|
| ru | 106 cell | 80 cell | 35 cell, .025 | 26 cell | 11 -> all, 100, .069 | 12 -> all, 23, .422 |
| kz | 61 cell | 14 -> layer, 94, -.238 | 30 cell, .047 | 3 -> layer, 29, -.684 | 1 -> all, 100, .069 | 1 -> all, 23, .422 |
| mixed | 6 -> layer, 173, -.477 | 0 -> layer, 94, -.238 | 2 -> layer, 67, .037 | 0 -> layer, 29, -.684 | 1 -> all, 100, .069 | 0 -> all, 23, .422 |
| parallel | 0 -> layer, 173, -.477 | 0 -> layer, 94, -.238 | 0 -> layer, 67, .037 | 0 -> layer, 29, -.684 | 0 -> all, 100, .069 | 0 -> all, 23, .422 |

The other two layers are in the summary. **The check's .422 is not a mass figure.** Every mass +1 cell of the check is pooled to the 23 +1 documents of all layers, which is why E[S | +1] is .422 in all three layers. The OOF .028 is a mass figure.

Without pooling (n, mean S, 95 % CI):

| layer, label | OOF | check |
|---|---|---|
| government 0 | 117, .201 [.180, .222] | 47, .228 [.172, .281] |
| government +1 | 47, .300 [.274, .327] | 7, .257 [.078, .426] |
| blogger -1 | 26, -.155 [-.249, -.067] | 13, -.097 [-.163, -.040] |
| blogger 0 | 181, .066 [.044, .087] | 40, .024 [-.024, .071] |
| blogger +1 | 16, .236 [.155, .314] | 3, .443 [.226, .597] |
| mass -1 | 173, -.477 [-.520, -.431] | 29, -.684 [-.774, -.556] |
| mass 0 | 94, -.238 [-.318, -.158] | 13, -.364 [-.605, -.081] |
| **mass +1** | **67, .037 [-.067, .141]** | **13, .507 [.322, .630]** |

Government -1: OOF 1 document, not shown; check 3, -.047 [-.118, -.005]. Check minus OOF for mass +1: **+.470 [+.265, +.641]**. Pooling did not create the gap; it hid part of it.

Candidate causes, mass +1:

| candidate | figures | reading |
|---|---|---|
| cell pooling | above | explains why .422 is not a mass figure, not the gap |
| language | ru only: OOF 35, .025 [-.110, .163]; check 12, .488 [.291, .616] | no |
| annotator | same check documents, author's labels: 14, .520 [.344, .636]; 13 of those 14 also +1 by the second annotator | no |
| selection through agreement | all documents the author called economic and +1, whatever the second annotator's relevance: 17, .470 [.298, .603] | at most a small part |
| purposive CV documents | OOF gold 6, -.220 [-.487, .040]; W 61, .062 [-.047, .169]; W design-weighted .109 [-.052, .248]; W weighted, p >= 0.5: 43, .160 [-.011, .308]; check p >= 0.5: 12, .495 [.294, .628] | part: the gap falls from .47 to about .33 |
| fold against final model, or chance | not separable from these figures. Temperature is not it: final 1.076, folds .730-1.185. Fold models were not saved. Check n = 13 | open |

**What it implies for the final model.** On fresh mass documents it separates the labels more than the folds do: +1 minus -1 is 1.19 against .51. The approximate slope (m₊ - m₋)/2, while the neutral constraint does not bind, is .595 against .257 (recorded λ .579, .252, so the approximation holds). Government and bloggers show no such gain: the unpooled check gives .152 (+1 on 7 documents, -1 on 3) and .270, against pooled λ .261 and .455; the OOF slope for bloggers is .195. So:
- The OOF lower bound may be pessimistic for the mass layer of the final model, on 13 and 29 documents.
- The lagged regressors of the two paths are S_gov and S_blog, and there the final model shows no such gain. The check's λ and R² for these layers are inflated by pooling across layers, so **the check cells' power is likely overstated and is not a statement about each layer.** Its R² for government and bloggers come from the same pools.
- Nothing changes in the rule: the form's value stays the lower of OOF and check, fixed before the results. The check cells are reported with this limitation.

## Chain decision settled; path family; calibration finding; item 7 diagnostics planned (2026-11-01). Before stage 1 is read

**1. Clarifying note on the design record.** The sentence «So no multiplicity correction applies to the chain claim» in `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md` («Chain simulation: design», `8677fe7`) stays as written; records are append-only. **It refers to combining P1 and P2 inside the intersection-union test:** no correction is applied for testing the two paths when the chain's own decision is formed. It does not exempt the chain from the Holm family recorded directly below it, {H_chain, H_direct}. The article states the two steps separately, so that it does not reproduce the ambiguity. **Accepted by the author:** `holm_chain` gates under item 14; the unadjusted `chain` is shown next to it. New figures are compared with .432 (`holm_chain`, 4824bca, L1 without dummies).

**2. Paths inside the three-member family.** The stored P1 and P2 rejection rates are upper bounds on their power within the Holm family, so they gate only downward, for that path and form:
- **Below 0.80:** «not informative».
- **At or above 0.80:** the path result is not stated as informative unless the family power is computed in a targeted rerun that stores p-values.

**3. Calibration finding, which the grid will confirm (item 4 table).**
- **Discretisation is not the source of the power loss:** labels-only keeps the attenuated coefficients at base level (A1 .214 against .202, B2 .161 against .171).
- **The loss comes from the within-label independence of S in the lower bound.** The bracket on the attenuated A1 is wide, .037 to .284 out of fold.
- **The government layer is the bottleneck:** R² .103, attenuated A1 .037.

**4. Item 7 diagnostics, fixed before they run.** They run only after STAGE 3 DONE, with no CPU or MPS load during the grid. Descriptive; **they gate nothing.** Code `scripts/dev/fold_models_check.py`, tests `tests/test_fold_models_check.py`.

*(a) Fold against final model.* The earlier repeatability check, word for word from the record above: «Both `compare` runs printed `"bitwise": true` and exited 0, so no tolerance is set. This covers fold 0 on this machine and in separate processes; the other folds are not checked twice.» For `xlmr_ft`: 145 test documents, 0 differing values, max abs diff 0.0, temperature 0.7297787362875282 in both runs. **So bitwise is expected.**
- **Retraining.** The five fold models of `xlmr_ft`, from the pinned CV checkout `~/Projects/diss/cv_pinned` at `e484b7b`, not `grid_pinned`, with its code and data: `sc.run_neural` with the trainer of `make_ft_tp`, the recorded seeds, MPS, one process per fold. The environment must equal the OOF file's, or the run stops. Output in `~/Projects/mac_logs/folds_e484b7b/`, outside both the checkout and the CV output root, so `select` never reads it.
- **Verification.** p, p_dec and the temperature of the retrained folds against the stored OOF on the 722, bitwise; the maximum absolute difference is reported. **If the match is not exact: stop and report before any scoring.** Any tolerance would be recorded before a rerun.
- **Scoring.** After an exact match: each saved fold model is reloaded, must reproduce its fold's stored p (tolerance on reload 1e-4, as for the check's rescoring), and scores the 300 agreement documents. The final model is rescored by the same path and must equal the scores file (same tolerance). Scores per document stay in that output directory and are not displayed.
- **Report, 168 documents, second annotator's labels** (labels next to them): each layer x label, per fold model and for the mean over the five: n, mean S, percentile bootstrap CI (B = 10,000), next to the final model; mass +1 next to .507. Paired CI of final minus mean of folds.
- **Reading, fixed now.** If the fold models on these documents reach about the final model's figure (the paired CI contains 0), the fold-against-final explanation is rejected and the gap is about the documents. If they stay near the out-of-fold .037 (the paired CI is above 0), the final model does separate more than the folds on fresh documents. Anything between is reported as it stands. n = 13 limits both.
- **Runtime, not measured yet because nothing may load the machine during the grid:** from the recorded runs, about 5.3 min per fold, so about 27 min for training, and about 2-3 min for scoring: **about 30 min.** On AC.

*(b) Within-label signal.* On the 168, with the final model's S: within each author-label stratum, mean S by the second annotator's label, n and bootstrap CI per cell; a mean over fewer than 3 documents is not shown. Contrasts between the second annotator's labels within a stratum, with CI. This is evidence of whether S carries signal beyond the primary annotator's label, which is what separates the two bounds: at the lower bound S is independent of the latent within a label. Limits: the disagreements are all adjacent (37 of 168), and the second annotator's label has its own error.

**Blinding.** Aggregates only, enforced by `assert_aggregates`. No per-document score is shown to the author until the disagreement review is done (by 2026-11-10), so that the review stays blind to the model.

## Corrections after stage 1 outputs were seen (2026-11-01). No rule, cell or threshold changes
Every entry here was made after stage 1 outputs were seen. No real series exists and no real-score aggregate has been computed.

**Stage 1 reading, accepted by the author.** Summary `chain_dummies.json` from `fa6b223`, SHA-256 `410b8a0d0219cf99efea5cfd04f5bcb7f34de72cdce2cde4b497b56a8ddac624`, 824 cells, 1,000 replications; read with `gate_table` at `c6941b0`, whose numbers and labels equal the stored ones on all 24 shared keys.
- **Rule (a) not triggered:** HC3 maximum .073, 0 of 1,092 null rates above .075 (EWC 45, fixed-b 70). HC3 stays; the dummies stay in the primary. T = 122 and 547 wait for stage 2.
- **Item 14 gate:** not informative for every form at T = 274 and 396. The gating source is always the out-of-fold lower bound. `holm_chain` base L1 .404 against .432.

**1. Scale and power.** OLS t-statistics do not change when any series is multiplied by a constant, so λ by itself does not change power. Power depends on the latent effect and on how much of each daily series is noise (its R² on e), not on the observed-scale effect. The calibration agrees: the upper bound's R² (government .513, blogger .847, mass .873) is close to or above base (.579, .856, .663), and its powers track that.
- **Withdrawn.** The stage 1 report said that the high upper-bound power comes largely from the stretched effect. The cells Rstar test a smaller latent effect (B2* ~ .086 in the out-of-fold upper bound), not the same effect without the stretched scale. Their low power does not show what that sentence said.
- **Verified directly.** Replicate `P_L1_model_cv`, seed 9000, T = 274, with the dummies, production `chain_tests`, each series multiplied in turn (S_gov x 5.814, S_blog x 5.650, S_mass x 1.957). P1 maximum t stays 1.231519765740 and P2 stays 2.074961703554, largest relative difference 4.4e-14; the p-values are identical. C7 changes, as it must (C7_P2 -.23787 to -.46552 under S_mass x 1.957). Permanent test K9 in `tests/test_sentiment_chain.py`, with noise in a series as the negative control.
- **Reading from now on.** The observed scale matters only for scale-dependent quantities: TOST against the fixed SESOI of 0.20, and Type M on the observed scale. Rstar, including stage 3, is read only for those. The cells stay as they ran.
- **Item 4 rationale.** The author's rationale, «separate the loss from noise from a smaller effect on the observed scale», rested on the same mistake; this file carries it as «power at an observed-scale effect equal to the base case» (item 4 of the list of checks). The attenuated coefficients of the item 4 table depend on scale too, so they are not comparable as power figures.

**2. Calibration finding: the government bottleneck is rejected.** Under the out-of-fold lower bound P2 is weaker than P1 in every form, on both mappings and at both T (L1, T = 274: .069 against .097 primary, .065 against .112 W). The attenuated-coefficient argument ignored noise in the outcome series and the smaller nominal B2. The rest of the finding stands: labels-only keeps most of the power (L1, T = 274: P1 .837 against .838, P2 .457 against .537, W .375), and within-label independence is the larger loss (out-of-fold lower to upper: P1 .097 to .761, P2 .069 to .721).

**3. Holm family, settled after stage 1 outputs were seen.** `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`, `8677fe7`: «**Path 1 and path 2 are reported as components of the chain,** each with its p-value, not as separate confirmatory claims. If either is claimed on its own, it joins the Holm family below.» A family is fixed before results, and point 7 of the decisions provides conditional single-path claims («Only path 1», «Only path 2»), so both paths are members: **the family is {chain, D, P1, P2}.** This replaces «three-member family» in the entries above.
- **Grid.** `holm_chain` from `holm2` is an upper bound and gates only downward, like P1 and P2. The label «likely detected» in `gate_table` is not applied to it. The grid is not changed.
- **Production.** `scripts/sentiment_chain.py` computes Holm over the four members for every decision of point 7 before the primary test runs. Shown to the author before series construction; the commit follows that review.
- **It could not have been steered by the outputs:** every gate is below 0.80 under either family, and no real data have been seen.

**For the full item 14 text, written after all stages and the diagnostics.** Under the out-of-fold lower bound a significant P2 has a wrong-sign probability of .145-.242 at T = 274 (.079-.159 at T = 396), and chain Type S and Type M are not estimable there (1-15 rejections).

**Item 7 diagnostics, wording.** Above, «the fold-against-final explanation is rejected» is replaced: with n = 13 a paired CI that contains 0 means **«not supported»**, and the width of the CI is given. If folds 1-4 do not reproduce bitwise, the run stops at verify as designed. That is a finding (out-of-fold reproducibility then holds for fold 0 only), not a reason to set a tolerance.

## Holm family as code alignment; placebo calibration planned; stage 2 read (2026-11-01). After stage 1 and stage 2 outputs were seen
**1. How the four-member family is recorded.** It is the code brought into line with the record of `8677fe7`, **not a new rule.** Grid powers, computed for `holm2`, serve for this family only as upper bounds, and decisions from them go only downward: «not informative» under `holm2` means «not informative» for the family of four. The converse does not hold, and that is covered by the existing rule of a targeted rerun storing p-values at power 0.80 or more. The author reviewed the code: on equal p, `chain` sorts after `D`, `P1` and `P2`, and because p_chain is the larger of the path p-values, the chain is rejected if and only if both paths are.

**2. Placebo calibration, before the primary test.** The recorded rule says a rejected lead placebo downgrades a positive main result, but how often the placebo fires under a true chain has not been measured. Daily series are persistent and leads may correlate with lags, and the max |t| critical value simulated for the lag regression need not hold for leads. A small seeded simulation on the frozen DGP, without real series, reports the placebo's rejection rate in the null cells (its size) and in the cells with a true forward chain and no reverse effect (the rate at which it would wrongly downgrade a true positive), in base and under both error sources at the lower bound. **Report only: the downgrade rule is not changed without the decision, and any change is recorded as made after grid results.**

Fixed before it runs: `tests/_placebo_mc.py`, T = 274, primary mapping, the dummies, HC3, 60 cells (base, out-of-fold lower, check lower x N0, N1, N2, M, P x four forms; none has feedback), 1,000 replications with the grid's seeds, so the main decisions must equal the stored grid (guard). Leads 1-7 of S_gov in the S_blog equation and of S_blog in the S_mass equation, as in item 5, on rows with all leads available (T - 14). The rejection rate is given with the lead block's own simulated critical value, and with the critical value of the lag block of the main regression alongside. The downgrade rate is conditional on the path's or the chain's rejection, with n. The off-topic placebo of item 5 is not part of this.

**3. Stage 2 read.** `chain_dummies.json` from `fa6b223`, 1,032 cells, SHA-256 `fd37df37dae783599dc1c5fc25c2e21700ecba4eddffabaa14cbb319f8a0eb05`; the 824 cells of stage 1 are unchanged. Read with `gate_table` at `c6941b0`.
- **Rule (a), final: not triggered.** HC3 maximum .073, 0 of 1,372 null rates above .075 (EWC 69, fixed-b 109). At T = 122 HC3 is conservative: maximum .035. At T = 547 maximum .072.
- **Gate, final: not informative for every form at T = 122, 274, 396 and 547.** The largest gating values at T = 547 are P1 .202 and P2 .121, `holm_chain` .010.
- **Base power with dummies, L1:** `holm_chain` .024, .404, .709, .909 at T = 122, 274, 396, 547.
- **TOST under the null at T = 547, base:** P1 .933-.963, P2 .376-.423. Under measured error P2 is at most .043. P2 never reaches .50 in base at any T of the grid.
- **Upper below lower:** one cell, `T122_P_U_model_check_up`, `chain` .002 against .003, one rejection apart at the floor.

## Item 7 diagnostics read; outcomes with D; variants; placebo calibration settled (2026-11-01). After grid and diagnostics outputs were seen, before any real data
**1. Repeatability.** All five fold models reproduce their stored out-of-fold scores bitwise in a separate process on this machine: 722 documents, 0 differing values, max abs diff 0.0, temperatures equal (`e484b7b`, `~/Projects/mac_logs/folds_e484b7b/verify.json`, 2026-11-01 23:21-23:43, started on battery, then AC). Until now only fold 0 had been checked. Reload of the saved fold models: max abs diff 0.0. Final model rescored by the same path: 4.4e-08, within 1e-4.

**2. Fold against final model.** `logs/estimation_mc/dummies/item7_folds.json` (not in git), aggregates only, B = 10,000. Mass +1, second annotator's labels, n = 13:

| model | mean S | 95 % CI |
|---|---|---|
| fold 0 | -.252 | -.395, -.095 |
| fold 1 | .283 | .126, .382 |
| fold 2 | .384 | .222, .495 |
| fold 3 | .431 | .275, .539 |
| fold 4 | .379 | .177, .547 |
| mean of the five | .245 | .106, .351 |
| final | .507 | .322, .630 |

**Final minus mean of folds: +.262, paired CI [.180, .335], width .155.** The CI is above 0, so the final model does separate more than the folds on these documents, and the fold explanation is not «not supported». The mean of folds does not stay near the out-of-fold .037 either, so under the rule fixed in advance this falls between the two readings and is reported as it stands: of the gap from .037 to .507, the part from .037 to .245 is not a difference between models. With the primary annotator's labels, n = 14: final .520, folds .255, difference +.265 [.187, .332].

Limits: n = 13. The paired CI resamples documents only, with the five models fixed, so it omits variation between trainings. Fold 0 is far from the others; the mean of the other four is .369 (no CI computed). In the same table the final model is also more extreme for mass -1 (-.138 [-.178, -.081]) and blogger -1 (-.096 [-.133, -.060]); government 0 and +1 and mass 0 contain 0. These gate nothing: the rule of item 14 stands.

**3. Within-label signal.** `item7_within.json`, 168 documents, final model's S. Author's label x second annotator's label; no cell has fewer than 3 documents except the two empty ones.

| primary annotator | second -1 | second 0 | second +1 |
|---|---|---|---|
| -1 | -.629 [-.733, -.502], n 31 | -.150 [-.493, .181], n 5 | n 0 |
| 0 | -.122 [-.255, -.025], n 14 | .042 [-.021, .101], n 85 | .242 [.099, .375], n 8 |
| +1 | n 0 | .413 [.317, .511], n 10 | .518 [.356, .626], n 15 |

Contrasts: author -1, second 0 minus -1: +.480 [.116, .860]. Author 0: second 0 minus -1: +.164 [.049, .311]; second +1 minus -1: +.364 [.189, .555]; second +1 minus 0: +.200 [.043, .349]. Author +1, second +1 minus 0: +.105 [-.081, .257]. **Within the primary annotator's label, S rises with the second annotator's label, and four of five CIs exclude 0.** S is not independent of the latent within a label as the lower bound assumes, so the lower bound is not attained on this evidence. Limits as recorded: the disagreements are adjacent, the second annotator's label has its own error, and the contrasts overlap. The gate of item 14 stays on the lower bound.

**4. Lead placebo: true effects and role of each lead (accepted).** F = 0 throughout.

| cell | A1 | B2 | G | lead P1 | lead P2 | lead D |
|---|---|---|---|---|---|---|
| N0 | 0 | 0 | .25 | size | size | false downgrade |
| N1 | 0 | .20 | .25 | size | false downgrade | false downgrade |
| N2 | .35 | 0 | .25 | false downgrade | size, flagged | false downgrade |
| M | .35 | .20 | 0 | false downgrade | false downgrade | size, flagged |
| P | .35 | .20 | .25 | false downgrade | false downgrade | false downgrade |

The two flagged cells are size by the values, but another true channel may leak through noisy series. **D gets the same lead placebo as the paths:** leads 1-7 of S_gov in the S_mass equation, same level, same downgrade wording applied to the D statement. Decided after grid results and before the placebo calibration and any real data.

**Quotes settled for the calibration.** `a09bfe6`, item 5: «Lead placebo: leads 1-7 of S_gov added to the S_blog equation, and of S_blog to the S_mass equation, max |t| at the same level.» The lags stay alongside the leads, on T - 14 rows. Added to the plan of the entry above: downgrade rates conditional on `holm4_P1`, `holm4_P2` and `holm4_direct`, the unadjusted ones alongside; `holm4_direct` and D in every cell; the 12 cells of M at T = 396 (base and both lower bounds x four forms), which have no grid cell to guard against.

**5. Outcomes under Holm-4, approved.** `27a0c2e`, point 7 stays for the four patterns with D not rejected. **No pattern with D rejected is reported as «Nothing».** With D rejected:
- **Nothing + D:** «The chain was not detected; government sentiment leads mass sentiment over and above blogger sentiment. This is temporal precedence, not proof of causation, and not evidence of absence of the chain.» The recorded power and the TOST status of both paths are given.
- **Only path 1 + D:** «Government sentiment leads blogger sentiment and, over and above blogger sentiment, mass sentiment; no evidence for the second step.» The TOST status of path 2 is given. **This is the pattern a true chain with an unreliable blogger series would produce.**
- **Only path 2 + D:** «Blogger sentiment leads mass sentiment, and government sentiment leads mass sentiment over and above blogger sentiment; the first step is not shown.»
- **Chain + D:** «Evidence consistent with the two-step path at the pre-registered level, and government sentiment leads mass sentiment over and above blogger sentiment; this is temporal precedence, not proof of causation.»
- **Added to all four:** «Because the measured blogger series is unreliable, a lead over and above it can also arise from influence through bloggers that the series does not capture; the simulated rate of this is reported.»

D is a lead over and above the measured blogger series, not a demonstrated direct route.

**The simulated rate.** Measured on the reported decision, `holm4_direct`, in the cells with a true chain and G = 0: M only. Stored grid (`fd37df37...`), T = 274, n = 1,000 per cell: `holm_direct` at most .038 at the lower bounds, unadjusted D at most .057. `holm_direct` is an upper bound for `holm4_direct` on the same p-values, so **the rule below cannot trigger at T = 274.** M is not in the grid at T = 396, so that rate comes from the calibration.

**Fixed now, before any real data:** if the Holm-4 D rate in those cells exceeds 0.075 under measured error at the lower bound, every D statement above adds that D is not size-controlled under measured error, with the rate.

**6. Variants disagree, approved.** A variant disagrees when, in any size-controlled variant, the outcome of point 7 under Holm-4 differs or the sign of C7 differs. `hard_threshold` is descriptive and excluded. **Variants, with their status now, marked «measured without dummies»:**

| variant | status from the subset grids (`09f2168`, `1c8f519`), no dummies |
|---|---|
| `ru_only`, `no_coordinated`, `no_charity`, `host:blogger`, `host:news` | hold size |
| `gov_three_bodies` | does not hold size (P2 up to .104) |
| `host:government` | out: the test is undefined |

The primary and `run_variant` now include the dummies, so before any real data the recorded null cells (32 per subset, same seeds and replications) are rerun with the dummies, and each variant's status is taken from that run. This measures the property the recorded rule names for the specification actually used; the rule does not change. **The size of the variants under model error is not measured.**

**7. Item 12, for its report.** In base, max |t| reaches 0.80 for neither the U nor the G form at any effect size in the sweep. C7 does for most of them (P1 U .307, P1 G .348, P2 U .372; P2 G is not reached by C7 either). So the secondary cumulative test is the only one that targets effects spread over the week; this is stated where item 12 is reported.

## Placebo calibration, subset size with dummies, seeds, the critical value (2026-11-02). After grid, diagnostics and calibration outputs were seen, before any real data
**1. Variants' size status with dummies, final.** `logs/estimation_mc/chain_subset_dummies.json` (not in git), SHA-256 `bc60c2d455eaf9ee3049e8bca909f23332ed6675202b41ffdd0d5b2df1f214f6`, code `ea9d515`, 2026-11-02 01:45-02:16, on battery. The recorded 32 null cells per subset, seeds 9000-9999, 1,000 replications, 267 rows, deconvolution series, the primary's six dummies. Guard: without dummies, cell N2 L1 calibrated equals the stored summary on all six subsets. The rule is the recorded one: P2 at most 0.075 in all 32 cells.

| variant | with dummies: P2 max (cell), cells above .075, chain max | without dummies: P2 max, cells above .075 | status |
|---|---|---|---|
| `ru_only` | .060 (N2 L1 miscalibration), 0, .021 | .055, 0 | **size-controlled** |
| `no_coordinated` | .050 (N2 L5 calibrated), 0, .037 | .053, 0 | **size-controlled** |
| `no_charity` | .045 (N2f U calibrated), 0, .034 | .046, 0 | **size-controlled** |
| `host:blogger` | .046 (N2f L1 miscalibration), 0, .039 | .050, 0 | **size-controlled** |
| `host:news` | .060 (N0 G miscalibration), 0, .043 | .068, 0 | **size-controlled** |
| `gov_three_bodies` | .093 (N2f L1 calibrated), **16**, .020 | .104, 23 | **not size-controlled** |

`host:government` stays out: the test is undefined. These status marks replace «measured without dummies». The list is the same as before; it follows mechanically from the rule. **The size of the variants under model error is not measured.** Only the five size-controlled variants count under «variants disagree».

**2. For the item 14 text: the placebo calibration.** `logs/estimation_mc/placebo_calibration.json` (not in git), SHA-256 `9b04481787a030dfd52f8a7578a2128f7f5b53675c10940bdf22a144af977c48`, code `ea9d515`, 72 cells, 1,000 replications, guard 0 mismatches on 60 cells. Accepted. **The downgrade rule stays as recorded.**
- **(i)** Under a true chain the rule downgrades about .065-.089 of detected chains (either lead firing), so a downgrade does not by itself show that the chain is spurious.
- **(ii)** The leads' sensitivity to real common shocks is not measured, so a null placebo shows nothing, as already recorded.
- **(iii)** Measurement-error leakage was checked only at the lower bounds. In base the P1 lead fires .046-.063 in M at T = 396 against .033-.037 at T = 274: a possible small leak growing with T, with no size cell at T = 396 to compare. Recorded for the dissertation.
- **Rule .075 for D: not triggered.** Largest Holm-4 D rate in M at the lower bounds: .023 at T = 274 and .017 at T = 396 (unadjusted D at most .057 and .054). The D statements stay without the «not size-controlled» addition, with the shared sentence and these measured rates.
- Lead rates: no cell above .075 in any role; largest .063 (P1, base, T = 396). Own critical value against the lag block's: largest difference .003.

**3. For the item 14 text: what the diagnostics add.**
- **Between-model variance in the out-of-fold pools.** The pools mix five fold models whose behaviour differs widely on the same documents (mass +1, n = 13: fold 0 -.252, folds 1-4 .283-.431). The out-of-fold error scenario therefore contains between-model variance that a single final model does not have, which may be one reason it overstates the final model's error. The gate stays as recorded.
- **Lower bound.** The within-label contrasts (4 of 5 CIs exclude 0) show that the final model's S carries signal within the primary annotator's label, so the lower bound is not attained on these data. The gate stays at the lower bound. The article may say that realistic power lies above it, not by how much.
- **Training instability.** The final model is one training draw, and the paired CI of +.262 resamples documents with the models fixed, so it does not show that the final model is better than another training run would be.

**4. Seed variants, class (ii), fixed before any training.**
- **Seeds: 20261102 and 20261103.** The final XLM-R is retrained with each, same data and settings, in the pinned CV checkout `e484b7b`. The seed sets the classifier head's initialisation and the training order; the validation split stays as recorded.
- **Default-seed control.** The seed path with the recorded seed 42 must reproduce the `e484b7b` final model bitwise, or the run stops before the two seeds.
- **Timing.** Training and the 168-document check run before the primary test. Corpus scoring and the chain test on the seeds are class (ii), after the primary test.
- **The check.** κ and MSE against both annotators and mass +1 mean S, aggregates only. Per-document scores stay hidden until the author's review is done.
- **Role.** A different outcome of point 7 under Holm-4, or a different sign of C7, in any seed variant makes the result «fragile» under «variants disagree». Seeds do not count toward «2 of 3 sentiment models».
- **Limits.** The seed variants are a robustness check, not a size-controlled test: no grid was run on them. **The primary model does not change whatever the seeds show.**

**5. Item f: the max |t| critical value, as the code computes it.** `scripts/sentiment_chain.py`:
```python
def maxt_cv(V: np.ndarray, Z: np.ndarray, alpha: float = 0.05) -> float:
    """Критическое значение max|t| при H0: квантиль 1 - α max|z|, z ~ N(0, corr(V)); Z — N(0, 1), draws x q."""
    d = np.sqrt(np.diag(V))
    L = np.linalg.cholesky(V / np.outer(d, d))
    return float(np.quantile(np.abs(Z @ L.T).max(axis=1), 1 - alpha))
```
Constants: `N_Z = 5000`, `LAG_RANGE = 7`, `ALPHA = 0.05`, `Z_SEED = 20261029`; Z is `np.random.default_rng(Z_SEED).standard_normal((N_Z, LAG_RANGE))`. V is the 7 x 7 block of the HC3 matrix of the analysed regression. `_gmax` rejects when max |t| exceeds this value, and its p is the share of max |z| at or above max |t| on the same Z.
- **Confirmed.** It is the 1 - α quantile of max |z|, z ~ N(0, corr(V)), from the analysed regression's HC3 matrix with fixed Z draws. It adapts to the analysed regression and is not taken from the simulation. It is not a block bootstrap: the circular block bootstrap is used only for the interval of θ.
- **What its validity rests on.** Joint normality of the seven t-statistics under the null in a sample of this size; HC3 estimating V well enough, with corr(V) treated as known; errors with no serial correlation left after lags 1-7 and the dummies, because HC3 is not robust to autocorrelation; 5,000 draws for the quantile. None of these is proved for these series. The evidence is the measured size of the grid (HC3 at most .073 in 1,372 null rates), on simulated data.

## Before any series, items a-h (2026-11-02). After grid, diagnostics and calibration outputs were seen, before any real data
**a. Holm-4 against `holm2`.** Measured in the calibration cells (`9b044817...`): 60 grid cells at T = 274 and 12 cells of M at T = 396. Across them Holm-4 is never more lenient than `holm2`. **Base, chain, HC3:**

| cell | form | `chain` | `holm_chain` (`holm2`) | `holm4_chain` | P1, then `holm4_P1` | P2, then `holm4_P2` | `holm_direct`, then `holm4_direct` |
|---|---|---|---|---|---|---|---|
| P, T = 274 | L1 | .450 | .404 | **.307** | .838, .735 | .537, .413 | .532, .481 |
| | L5 | .369 | .289 | **.208** | .774, .602 | .481, .314 | .386, .327 |
| | U | .014 | .004 | **.001** | .190, .077 | .089, .027 | .058, .040 |
| | G | .049 | .024 | **.015** | .380, .210 | .148, .057 | .113, .075 |
| M, T = 396 | L1 | .678 | .569 | **.501** | .975, .927 | .697, .534 | .043, .036 |
| | L5 | .678 | .564 | **.501** | .937, .859 | .727, .581 | .038, .035 |
| | U | .025 | .009 | **.003** | .342, .134 | .089, .019 | .028, .015 |
| | G | .094 | .045 | **.022** | .603, .368 | .151, .060 | .027, .020 |

**P at T = 396 has only the `holm2` upper bound:** `holm_chain` .709, .606, .014, .069 (L1, L5, U, G). The calibration has M at T = 396, not P. **Every other grid cell also has only the `holm2` upper bound:** 972 of the 1,032 grid cells and the 4 cells of stage 3, including all upper-bound cells, mapping W, labels-only, AR, S_gov m, channel, T = 122 and 547, and the sweep. Every gate stays «not informative» under either family, because Holm-4 is not more lenient. Lower-bound figures are in the calibration summary.

**b. Sign reporting, fixed now.** For each path, the production report gives the sign of the coefficient at the lag of the maximal |t|, the sign of C7, and the implied sign of the indirect effect, sign(C7_P1 * C7_P2). The tests stay two-sided. **Proposed wording, for the approval.** A chain with C7 of opposite signs on the two paths: «Evidence consistent with a two-step path at the pre-registered level, with opposite signs on the two steps (first step [sign], second step [sign]), implying an indirect association of [sign]; this is temporal precedence, not proof of causation.» Where the sign at the maximal-|t| lag differs from the sign of C7 on a path, the two are given side by side and that path's direction is not stated in words.

**c. Event list (item 4).** It had not been fixed before now. `a09bfe6` requires it «from primary sources and committed before any series exists». **Compiled now:** `docs/EVENT_LIST_2026-11-02.json`, from pages of the National Bank and gov.kz read on 2026-11-02, each with its URL; nothing comes from the corpus. Base-rate decisions: nine dated rows, eight taken (2025-11-28 to 2026-10-23) and one planned (2026-12-04); announcement and effective dates are kept apart. Official holidays of 2026: 14 dates.
- **Open, not resolved:** Constitution Day (2026-08-30, day off 08-31) is in the production calendar of December 2025 and absent from the gov.kz article updated 2026-04-22. The text of the law could not be read by the fetch used here.
- **Not compiled:** «other official announcements»; the record names no source or rule for them.
- **Limit:** holidays of December 2025 have no 2025 document behind them.

**d. Deviation table.** `docs/DEVIATIONS_2026-11-02.md`: every change from `8677fe7` on, with date, commit, what, why and what was known. **The author's wording «simulation results only, no real data» is not exact for all rows,** so each row states it: no real series and no aggregate of real scores by layer, day or channel existed at any row, but labels, CV metrics on labelled documents and integrity checks of the scores did, and from `88666fd` aggregates of S on the 168 labelled agreement documents too.

**e. Carry-forward in the primary test.** From p and document counts only (283,093 documents, T = 274, the grid's inputs): **empty layer-days 0, 0, 0** (government, blogger, mass; least documents in a layer-day 34, 39, 105), so the carry-forward rule does not act on missing days in the main series. Where it acts:
- `gov_three_bodies`: 3 empty government days;
- `sentiment_series.floor_variant`: layer-days with a - b < 0.15 are blanked and carried: 3 of 822 (government 2, blogger 0, mass 1);
- periods with a - b <= `GAP_MIN` in any variant, where they occur (none in the main series: smallest a - b .1232, .1581, .1347);
- `host:government` is undefined and not carried, since the dependent S_mass is never carried.
The series itself has not been built; this is the count of documents behind it.

**f. The critical value** is recorded in the entry above (`bfd3947`).

**g. Replication window, for the dissertation.** The 7,864 early-collected documents (2026-09-01...09-08, hashed in `docs/AMENDMENT_POST_WINDOW_FILES_2026-11-01.json`, unviewed) stay unviewed. The replication window uses only the collection made after 2027-01-07 for every day, including 09-01...09-08. Matching the early files to the late collection by message id only (no text, no scores) gives a per-layer deletion rate for those days, computed and reported before any replication series is read.

**h. Models archived.** `~/Projects/diss/backups/backups/models_e484b7b_2026-11-02/`, 6.2 GB, outside the repository: the final `xlmr_ft` and the five retrained fold models, each with `final.json`, `verify.json`, and `MANIFEST.json` with the environment (SHA-256 `70d732fb724e598d70a6453ddba1392273ca49fdd940451d1094b2bd053e6237`). SHA-256 of `model.pt`: final `f3b2dc8a7440a761...`, folds 0-4 `cd55d826ff0ea315...`, `c16e9e4aa8b07892...`, `96f9bcf0f394c79b...`, `a7b8a9d3a4e285d2...`, `f664aec5573328a6...`; the manifest holds them in full. Each matches its `final.json` and its source.

## Item i: production report, freeze guard, full item 14 text (2026-11-02). After grid, diagnostics and calibration outputs were seen, before any real data
**1. Production (`scripts/sentiment_chain.py`, `3bd5c07`).** Implemented test-first; every entry implemented is quoted here.
- **Outcomes.** `27a0c2e`, point 7, and the entry `88666fd`: eight outcomes (`chain`, `only_P1`, `only_P2`, `nothing`, `chain_and_D`, `only_P1_and_D`, `only_P2_and_D`, `only_D`), each with its approved wording. No pattern with D rejected reads «nothing».
- **TOST.** `4824bca`: «Pass: the 90 % CI of C7, from its own SE, lies inside ±0.20.» «It is reported as «no cumulative effect of the SESOI size».» `707ecac`: «**The wording of the checks record, «no cumulative effect of the SESOI size», is too strong on its own:** a pass means C7 of this regression lies within ±0.20, and this can occur under a larger true effect at the rates above.» `6ff3f21`: «**a TOST statement refers to the coefficient on the observed S scale, which measurement error attenuates, not to the true effect.**» `27f9249`: «**A statement of absence of an effect of SESOI size** still requires a TOST pass reported next to its false-pass rate under measured error.» C7, its SE, the half-width and the TOST pass equal `_chain_amend_mc.inference` (HC3) bitwise (test K11). The reading is carried in the output as `tost_reading`. The false-pass rates come from the grid summary; the code does not recompute them.
- **Signs.** Coefficient at the maximal-|t| lag, C7, indirect effect, conflict and opposite-sign flags. The opposite-sign wording of the entry above is not in the code until approved.
- **Placebo.** `a09bfe6`, item 5, and D from `88666fd`. `lead_tests` equals the calibration's function bitwise (K12); `downgraded` applies the recorded rule to the Holm-4 decisions. Reverse directions are descriptive, without a decision.
- **Variants disagree.** `27a0c2e`: «**Variants disagree:** «The primary result stands as reported; the claim is fragile.» The disagreeing variants are named.» With the approved definition: a different outcome under Holm-4 or a different sign of C7, over the five size-controlled variants.
- **Not implemented, open.** The off-topic placebo of item 5, «The same test on the off-topic series (p < `P_OFF`)»: production has no such series, adding it changes `sentiment_series.py`, which the guard now pins, and the record does not say whether «the same test» is the lead test or the main test. The robustness label over 3 models and the seed comparison come with class (ii).

**2. Freeze guard, full list (`d14_frozen`, `tests/test_chain_dummies_mc.py`), against `fa6b223`.**
- **Whole files:** `tests/_chain_amend_mc.py`, `tests/_chain_mc.py`, `tests/test_sentiment_estimate.py`, `scripts/sentiment_series.py`, `scripts/parquet_io.py`, `scripts/config.py`.
- **Functions of `scripts/sentiment_chain.py`:** `lagged`, `cov_ols`, `maxt_cv`, `pw_block_length`, `cbb_index`, `_gmax`, `holm2`, `chain_tests`, `calendar_exog`, `frame_periods`, `read_series`, and `run_chain`, whose body is compared up to its two insertions (`family_decisions`, `report_details`).
- **Constants of that file at `fa6b223`:** `LAG_RANGE`, `ALPHA`, `SERIES_ORDER`, `N_Z`, `B_BOOT`, `Z_SEED`, `DECISION`, `REPORT`, `N_PERIODS`, `STEP_DATE`, `DECONV_PREFIX`, `THRESHOLD_VARIANT`, `SUBSET_SIZE`, `THRESHOLD_SIZE`.
- **Also:** cell definitions and parts of stages 1 and 2, seeds, modes, mapping W, and `replicate` bitwise against `fa6b223`.
- **Coverage of what computes P1_p, P2_p, D_p and p_chain.** Lag construction: `lagged`. Dummies and the step: `calendar_exog`, its dates from `frame_periods` and `read_series`, the window from `config`. The deconvolution input: `sentiment_series.py`, read through `parquet_io`. HC3: `chain_tests`, `cov_ols`. Critical value and p: `maxt_cv`, `_gmax`, `Z_SEED`, `N_Z`. Holm: `holm2`. Z and the exogenous columns: `run_chain`. **Covered.** The input files themselves are checked by the integrity manifest, not by this guard. `holm`, `family_decisions` and the report functions are new and have their own tests, not a freeze.
- **Order.** The guard was changed after the freeze, in `6b10410` with other changes and in `3bd5c07`. Accepted by the author for the first; history is not rewritten.

**3. Full item 14 text.** Applied after the primary test to Holm-4 decisions on the deconvolution series. Numbers from `chain_dummies.json` (`fd37df37...`), `chain_dummies_stage3.json`, `placebo_calibration.json` (`9b044817...`), `chain_subset_dummies.json` (`bc60c2d4...`).

*Size.* HC3 holds: maximum .073, 0 of 1,372 null rates above 0.075, with the primary's dummies, under both error sources at both bounds.

*Decision and wording.* Point 7 and the outcomes with D above. D is a lead over and above the measured blogger series, not a demonstrated direct route; the simulated rate behind the shared sentence is at most .023 at T = 274 and .017 at T = 396 at the lower bounds, so D is reported without a «not size-controlled» addition.

*A non-significant result.* Reference power 0.80, on the lower bound, the smaller of out-of-fold and check, the worse mapping, per form L1, L5, U, G. **Under this gate a non-significant result is «not informative» for every form of P1, P2 and the chain at T = 122, 274, 396 and 547.** Largest gates: P1 .202, P2 .121, chain .010, all at T = 547. These are `holm2` or unadjusted rates, upper bounds on the power within the family of four, so they gate only downward. All four forms are reported. Upper-bound power is reported and does not gate. It is not stated that an effect would likely have been detected.

*The lower bound is pessimistic, by an unknown amount.* The within-label contrasts (4 of 5 CIs exclude 0) show that the final model's S carries signal within the primary annotator's label, so the lower bound is not attained on these data. The article may say that realistic power lies above it, not by how much. The out-of-fold pools also mix five fold models (mass +1, n = 13: fold 0 -.252, folds 1-4 .283-.431), so that scenario contains between-model variance a single final model does not have, which may be one reason it overstates the final model's error. The final model is one training draw; +.262 (paired CI [.180, .335]) resamples documents with the models fixed and does not show it is better than another training run would be. The gate stays.

*What limits power.* Mainly within-label independence at the lower bound. Discretisation is a smaller part (L1, T = 274: P2 .537 to .457, W .375; P1 unchanged). The government bottleneck was rejected: under the out-of-fold lower bound P2 is weaker than P1 in every form, on both mappings and at both T. λ does not limit power: t-statistics do not depend on scale.

*Base power with dummies, for reference.* T = 274, L1: `holm_chain` .404, `holm4_chain` .307. U and G stay near zero at every T. **In base, max |t| reaches 0.80 for neither U nor G at any effect size in the sweep; C7 does for most of them (P1 U .307, P1 G .348, P2 U .372; P2 G not reached). The secondary cumulative test is the only one that targets effects spread over the week; this is stated where item 12 is reported.**

*A significant result* is reported at any power, with Type S and Type M under measured error, both bounds and all four forms. **Under the out-of-fold lower bound a significant P2 has a wrong-sign probability of .145-.242 at T = 274 (.079-.159 at T = 396), and chain Type S and Type M are not estimable there (1-15 rejections).** Type M on the observed scale, from the same cells, and Rstar only for this and for TOST.

*Signs.* The tests are two-sided. For each path the sign at the maximal-|t| lag, the sign of C7 and the implied sign of the indirect effect are given. The wording for opposite signs awaits the author.

*Absence.* A statement of absence of an effect of SESOI size requires a TOST pass, reported with: that it refers to C7 on the observed S scale, which measurement error attenuates, not to the true effect; that it does not exclude an effect at single lags; and its false-pass rate. Under measured error at T = 274 and 396: P1 false pass .306-.523 at the out-of-fold lower bound against a pass rate under a true zero of .394-.677, so at the lower bounds a P1 pass barely separates the two. **P2 passes at most .002 under measured error at these T, so a statement of absence on P2 is not available there.**

*Placebo.* A rejected lead on a positive path downgrades that path, and the chain with it, to «association not separable from common shocks»; a rejected lead of D downgrades the D statement. Lead size: no cell above 0.075. Under a true chain the rule downgrades about .065-.089 of detected chains, so a downgrade does not by itself show the chain is spurious. The leads' sensitivity to real common shocks is not measured, so a null placebo shows nothing. Leakage from measurement error was checked only at the lower bounds; in base the P1 lead fires .046-.063 in M at T = 396 against .033-.037 at T = 274, a possible small leak growing with T, with no size cell at T = 396 to compare.

*Variants.* Size-controlled with dummies: `ru_only`, `no_coordinated`, `no_charity`, `host:blogger`, `host:news`. `gov_three_bodies` is stated as not size-controlled; `hard_threshold` is descriptive; `host:government` is undefined. Their size under model error is not measured. A different outcome under Holm-4 or a different sign of C7 in a size-controlled variant, or in a seed variant, makes the claim fragile, and the variant is named. Seeds do not count toward «2 of 3 sentiment models», were not size-tested, and do not change the primary model.

*Holm.* The family {chain, D, P1, P2} is the code brought into line with `8677fe7`, settled after stage 1 outputs were seen; it could not have been steered by them, since every gate is below 0.80 under either family and no real data had been seen.

**Correction to the item 14 text above, same day.** «P2 passes at most .002 under measured error at these T» holds for N0 and FP2*. Over all cells with B2 = 0 under measured error at T = 274 and 396 the largest is .014 (`T396_N2_L1_model_check`). The conclusion stands: a statement of absence on P2 is not available there.

**Second correction, same day.** The largest is .022 (`T396_N2_U_model_check`), not .014, as the check printed after the sentence above was written. The conclusion stands.

## The decisions of 2026-11-03, recorded 2026-11-05; off-topic reading rule fixed before its calibration run; seeds; commit discipline. After grid, diagnostics and calibration outputs were seen, before any series

**0. Order.** The off-topic reading rule (item 2) is committed before the off-topic calibration is run; the run is made at a commit that contains it; after the run only the outcome, which branch of the rule applies, is recorded.

**1. Signs (decision 1).** Approved wording for a chain with opposite signs of C7 on the two steps, as implemented in `scripts/sentiment_chain.py` (`7add5c7`, `OPPOSITE_SIGNS`): «Evidence consistent with a two-step path at the pre-registered level, with opposite signs on the two steps (first step {first}, second step {second}), implying an indirect association of {indirect}; this is temporal precedence, not proof of causation.» If on either path the sign at the maximal-|t| lag differs from the sign of C7, the signs are given by path and no sign of the indirect association is stated (`sign_statement`).

**2. Off-topic reading rule (decisions 2 and 6), fixed before the run.** Per path: the P1 and P2 path tests on the off-topic series (p < `P_OFF`). The off-topic test is a valid negative control only if it holds size and the economic transmission does not leak into it. **The recorded downgrade of item 5 stays if both hold:**
- **(a)** its rejection rate in the null cells is at most 0.075 in base and at both lower bounds;
- **(b)** its rejection rate over all replications in the true-chain cells is at most 0.10 in base and at both lower bounds. Unconditional, because detected chains are too few at the lower bounds; the rate among detected chains is reported alongside where n >= 30.

**Otherwise** the off-topic test is reported descriptively and its downgrade is not applied, recorded as a deviation decided before any series (deviation table, row 23). **In either case** both rates are reported with n, and, where n allows, the combined rate at which detected chains are downgraded by the lead placebo or the off-topic test together. The combined rate is computed only from the same replications, never combined across separate runs; if it cannot be computed it is reported as «not computed».

**Assumption.** The calibration rests on the DGP's assumption that off-topic mood is shared by the three layers; no data have checked it. The scheme's own limit stands (`tests/_offtopic_mc.py`): model error changes only on-topic S, so the error source barely acts on this series.

**Terms as computed (`tests/_offtopic_mc.py`), fixed with the rule.** T = 274, the 60 grid cells of the placebo calibration at that T, 1,000 replications per cell, seeds of the grid. Base = `base`; the lower bounds = `model_cv` (out-of-fold) and `model_check`. Null cells of P1: A1 = 0 (`N0`, `N1`); of P2: B2 = 0 (`N0`, `N2`). True-chain cells: A1 ≠ 0 and B2 ≠ 0 (`P`, `M`). (a) and (b) are read per cell: a bound holds when no cell's rate is above it. A detected chain is a chain rejection under Holm-4; the rate among detected chains is pooled over the four shapes per configuration and scenario. A cell where only the tested path is true (P1 in `N2`, P2 in `N1`) is outside (a) and (b) and is reported descriptively. The lead placebo is computed on the same replications with the production `lead_tests` and `downgraded`, and its rates are checked against `placebo_calibration.json` (`9b044817...`).

**3. Holidays (decision 3).** Constitution Day is not a holiday in 2026: Law of the Republic of Kazakhstan of 2026-06-11 № 306-VIII, in force 2026-07-01, moved it from 30 August to 15 March. **Limitation:** sourced from secondary reports (gos24.kz 2026-06-26, pro1c.kz 2026-06-25, mybuh.kz 2026-06-12, the pro1c.kz production calendar); the law text at adilet.zan.kz needs JavaScript and could not be read. December 2025: 16 December only. Entered in `docs/EVENT_LIST_2026-11-02.json` with the URLs.

**4. Events (decision 4).**
- **Base-rate decisions:** the nine rows of the event list. The 2026-09-04 (16,25 %) and 2026-10-23 (15,75 %) values were rechecked against the press-release titles on 2026-11-05. 2026-12-04 is marked «scheduled».
- **Inflation releases** of the Bureau of National Statistics over the whole analysis window including the dissertation extension, 2025-12-01 to 2026-12-31, from stat.gov.kz/ru/release-calendar, read 2026-11-05: twelve dates, 2025-12-01 to 2026-11-02, all released.
- **Status rule.** Dates already in an official schedule are entered, marked «scheduled» if after the date of entry; dates not yet in a schedule are added from it once published, before any replication series is built. **Pending now:** the inflation release of December 2026 (reference month November 2026), not in the calendar on 2026-11-05; the effective date and rate of the 2026-12-04 base-rate decision.
- **Tax Code 2026: left out,** because it could not be dated from the law text. Recorded as a deviation (deviation table, row 22).
- **Other official announcements: not included,** recorded as a limitation: no source list or inclusion rule was fixed in advance.

**5. Variants floor, equal weights and channel FE (decision 5): size-controlled.** Grid with dummies `chain_dummies.json` (code `fa6b223`), T = 274, HC3, 1,000 replications, largest rate in the null cells: floor .053 (`N2_L1_base`, P2), equal weights .052 (`N1f6_G_channel`, P1), channel FE .051 (`N1f6_U_channel`, P1); none above 0.075. Floor is measured in `base`, equal weights and channel FE in `channel`. They are in `SIZE_CONTROLLED` (`7add5c7`). Their size under model error is not measured, as for the other variants. Production does not build them yet; ported before any series (item 9).

**6. Deviation-table line (decision 6).** `docs/DEVIATIONS_2026-11-02.md`, rows 20-23 added in this commit.

**7. Item f, the AR cells (decision 7).** Size held: with dummies, HC3, T = 274, largest null rate .056 (ρ = 0.2), .050 (ρ = 0.5), .058 (ρ = 0.8, `N1f6_L5_ar08`, P1), none above 0.075 (`chain_dummies.json`, `rule1`). **Whether residual autocorrelation remained after the seven own lags is unknown:** the grid stored no residual statistic.

**8. Breusch-Godfrey (decision 8).** Orders 1-7 on the residuals of the P1 and P2 equations, descriptive only, no switching rule (`breusch_godfrey`, `BG_NOTE`, `7add5c7`).

**9. Port of floor, equal weights and channel FE to production; freeze guard change recorded before the edit (2026-11-05).** Test first, before any series.
- `scripts/sentiment_series.py` gains new functions for channel weights within a layer-day, the weighted deconvolution and within-channel S, each checked bit for bit against the grid's `channel_weights`, `deconv` with weights and `within_channel` (`tests/_chain_amend_mc.py`) on synthetic data, and the floor series through the existing `floor_variant`. `build_all` gains the three series under `DECONV_PREFIX` + `floor`, `equal_weights`, `channel_fe`, the names in `SIZE_CONTROLLED`.
- **Guard (`d14_frozen`, `tests/test_chain_dummies_mc.py`), following `2ee175f`:** every function and constant of `sentiment_series.py` at `fa6b223` stays pinned; `build_all` is compared without the insertions, whose text is listed in `SERIES_INSERTIONS` next to the `off_topic` insertion. New functions are not frozen; they have their own tests. Re-pinned after: the guard holds the port commit's insertion list, and a mutant of a frozen function, constant or of `build_all` outside the listed insertions must still be found.

**10. Relevance-count aggregate on the real corpus (item 2).** Computed on 2026-11-03 at 00:13 local time (2026-11-02 19:13 UTC), before the off-topic series was coded (`2ee175f`), to learn whether that series has empty layer-days: documents with p < 0.05 by layer and day from relevance v1, on the grid's inputs (283,093 documents, T = 274). Totals 101,479 (government 8,920, blogger 8,332, mass 84,227); empty layer-days 0, 0, 0; least documents in a layer-day 6, 4, 48; median 29, 29, 310. **It contains no sentiment value.** Not recorded at the time; recomputed on 2026-11-05 from the same inputs, identical. Deviation table, row 20.

**11. Seeds.** `logs/estimation_mc/dummies/seed_check.json` (not in git), SHA-256 `405f4d11e22d5cd55ba5bd31256bbf5939d74451df7bc22bc0fe6769082fade0`. The 168 agreement documents (population 300); seed 42 reproduces the `e484b7b` final model (`default_seed_is_final_model`: true; largest difference to the check pool 4.1e-8).

| seed | author κ argmax p / q | author MSE | author mass +1 (n = 14) | coder 2 κ argmax p / q | coder 2 MSE | coder 2 mass +1 (n = 13) |
|---|---|---|---|---|---|---|
| 42 | .684 / .546 | .174 | .520 | .537 / .398 | .230 | .507 |
| 20261102 | .636 / .590 | .174 | .507 | .558 / .420 | .227 | .499 |
| 20261103 | .673 / .566 | .173 | .522 | .527 / .379 | .224 | .507 |

**Reading.** The three seeds agree closely (mass +1 .499-.507 against coder 2 and .507-.522 against the author; κ within .05; MSE within .006), so the final model is not an unusual training draw, and the fold 0 behaviour (mass +1, fold 0 -.252 against .283-.431) comes from its training data, not from the seed. **The seed variants therefore do not test sensitivity to the training data;** the fold models show that sensitivity. A fold-model robustness is a dissertation item, not added now. Seed corpus scoring and the chain test on the seeds stay class (ii), after the primary test.

**12. Commit discipline.** `4d875d1` was committed with failing tests: two mutant checks of `tests/test_offtopic_mc.py` were not caught; fixed in `75ec2d7`. From now on a commit runs only if its tests pass: the test command and `git commit` are joined by `&&`, never by `;`.

## Off-topic reading rule: definitions settled by the author before the run (2026-11-05). Replaces «Terms as computed» of item 2 above where they differ; no off-topic calibration output exists
1. **True-chain cells:** `P` and `M` (A1 ≠ 0 and B2 ≠ 0). Agreed.
2. **Single-path cells are not descriptive-only.** The downgrade is applied per path and the Holm-4 outcomes include single-path results, so leakage matters wherever the tested path is true. For each path, **(a)** is read over every cell where that path is false, including cells where only the other path is true (P1: `N0`, `N1`; P2: `N0`, `N2`); **(b)** over every cell where that path is true: the true-chain cells and the single-path cells (P1: `N2`, `P`, `M`; P2: `N1`, `P`, `M`). No cell stays descriptive-only.
3. **Per-cell reading:** a bound is met if no cell exceeds it, the convention of rule (a) of the grid. Agreed; n is reported per cell.
4. **n >= 30 among detected chains counts distinct replications,** not replication x form pairs, because the four forms share replications (the same seeds). The rate among detected chains is reported per form (cell) where n >= 30; a row pooled over the forms is given only with that caveat, its n the number of distinct replications.

## Off-topic calibration read: which branch of the rule applies, per path (2026-11-05). After its outputs were seen, before any series
**Run.** Code `6e96fec` (clean), 4 parts and merge exit 0, 2026-11-05 14:19:55-14:28:55, AC power. Summary `logs/estimation_mc/offtopic_calibration.json` (not in git), SHA-256 `f4d9bc6c118ac3a41fd585a98579a772b762e9590c9553523ff1c05aa840839e`. 60 cells at T = 274, 1,000 replications each, seeds of the grid. Mismatches with the grid 0, with the placebo calibration 0; off-topic test undefined in 0 replications.

| path | part | base: max (cell), cells above | model_cv: max (cell), cells above | model_check: max (cell), cells above | holds |
|---|---|---|---|---|---|
| P1 | (a) path false, 8 cells, bound 0.075 | .040 (`N0_U_base`), 0 | .039 (`N0_L1_model_cv`), 0 | .037 (`N0_L1_model_check`), 0 | yes |
| P1 | (b) path true, 12 cells, bound 0.10 | .042 (`M_L5_base`), 0 | .040 (`N2_U_model_cv`), 0 | .039 (`P_U_model_check`), 0 | yes |
| P2 | (a) path false, 8 cells, bound 0.075 | .097 (`N2_L1_base`), 8 | .099 (`N2_U_model_cv`), 8 | .099 (`N2_U_model_check`), 8 | **no** |
| P2 | (b) path true, 12 cells, bound 0.10 | .097 (`P_L1_base`), 0 | .100 (`M_L1_model_cv`), 0 | .098 (`P_U_model_check`), 0 | yes |

n = 1,000 in every cell.

**Detected chains (Holm-4), per form with n >= 30 distinct replications:** `M_L1_base` n = 243: off-topic P1 .041, P2 .074, off-topic downgrade .115, lead placebo downgrade .091, combined .189; `M_L5_base` n = 214: .028, .079, .107, .070, .173; `P_L1_base` n = 307: .036, .088, .124, .078, .192; `P_L5_base` n = 208: .029, .082, .111, .067, .173. Every other form has n < 30 (largest 22, `P_L1_model_check`): not computed, in particular at both lower bounds.

**Branch, by the rule of `2e3a4d3` with the definitions of `6e96fec`:**
- **P1: the recorded downgrade stays.** (a) and (b) hold in base and at both lower bounds.
- **P2: the off-topic test is reported descriptively and its downgrade is not applied,** because (a) fails: all 8 cells where P2 is false exceed 0.075 in base and at both lower bounds. Recorded as a deviation decided before any series (deviation table, row 24).
- **Production:** `scripts/sentiment_chain.py` still carries the off-topic test as report only (`OFFTOPIC_STATUS`); applying the P1 downgrade and labelling P2 descriptive is a code change to be made test-first before any series.

## Off-topic calibration: applied combined rate, the lead-placebo rates of the two calibrations, P2's off-topic size, commit discipline (2026-11-05). After its outputs were seen, before any series
**1. Combined rate under the rule as it applies.** The «combined» column of the reading above counts a detected chain as downgraded when the lead placebo or the off-topic test on **either** path rejects; the P2 off-topic downgrade is not applied, so that column is **not the applied rate**. It is kept only as a labelled extra: «combined, including the P2 off-topic downgrade that is not applied». The applied rate is P1 off-topic or lead placebo among detected chains (Holm-4), per form with n >= 30. **The stored outputs cannot give it:** each cell stores counts only (detected n, off-topic P1, off-topic P2, off-topic downgrade, lead downgrade, combined, seeds of detected chains), not the joint of the P1 off-topic rejection and the lead downgrade in a replication. From the counts it lies between the larger and the sum of the two:

| form | n | P1 off-topic among detected | lead downgrade among detected | applied rate, bounds | extra: combined incl. P2 |
|---|---|---|---|---|---|
| `M_L1_base` | 243 | 10 | 22 | .091-.132 | .189 |
| `M_L5_base` | 214 | 6 | 15 | .070-.098 | .173 |
| `P_L1_base` | 307 | 11 | 24 | .078-.114 | .192 |
| `P_L5_base` | 208 | 6 | 14 | .067-.096 | .173 |

The exact applied rate needs a rerun with the joint stored; not done without the decision. Item 14 gets the applied rate once it exists.

**2. Lead-placebo downgrade: the two calibrations.** Per cell they are identical: with the Holm-4 chain as denominator, `M_L1_base` 22/243 = .0905, `M_L5_base` 15/214 = .0701, `P_L1_base` 24/307 = .0782, `P_L5_base` 14/208 = .0673 in both (`placebo_mismatches` 0 checks the Holm-4 chain rate and the three lead rates per cell). The ranges differ by aggregation:
- **«.065-.089» (recorded 2026-11-02 from `placebo_calibration.json`, `ea9d515`):** base, true-chain configurations `P` and `M`, rows pooled over the four forms (replication x form pairs), at T = 274 and 396, and both denominators: the low end is `P` at T = 274 with the unadjusted chain as denominator (57/882 = .065), the high end `M` at T = 396 with the Holm-4 chain (91/1027 = .089).
- **«.067-.091» (off-topic calibration, `6e96fec`):** base, T = 274 only, per form with n >= 30 distinct replications, Holm-4 chain as denominator: the four forms L1 and L5 of `P` and `M`.
- **Item 14 cites** the per-form Holm-4 rates with n >= 30 distinct replications, the definition of `6e96fec` and the family production decides with: base, T = 274: .067-.091 (both calibrations); T = 396 (placebo calibration only, `M`): base .074-.104 (n = 501), check lower bound .040-.091 (n = 50, 44). No form reaches n >= 30 at the lower bounds at T = 274. «.065-.089» is replaced in item 14.

**3. P2's off-topic test is itself oversized.** Its rates are about the same where P2 is false and where it is true (.097-.099 against .097-.100, base and both lower bounds): no sign of leakage beyond the null rate. Its cause is not established by this run.
- **Hypothesis, not tested here.** The off-topic series share one mood component across the three layers; if it is persistent, lagged off-topic blogger mood predicts off-topic mass mood with no transmission, and the P2 off-topic test rejects.
- **From the DGP code, without a run.** `t.mood_series` (`tests/test_sentiment_estimate.py`), called in `scenario_series` (`tests/_chain_dummies_mc.py`) with ρ = `cm.RHO` = 0.8: one series per day for all three layers, AR(1) with stationary SD 0.2 plus episodes (start probability 1/30 a day, length 3-7 days, amplitude ±0.4). In `doc_series` a document's S is the layer's economic mean if the document is drawn on-topic (probability p) and `mood[day]` if drawn off-topic, plus noise. The economic signal (`am.dgp_ar`) has no mood term. So mood enters the documents of every layer, but as a component of a series only the off-topic series (p < 0.05: almost all documents drawn off-topic); the economic series is the deconvolution, which separates on-topic from off-topic documents by p, so mood reaches it only through estimation error. **The P2 off-topic result reflects this DGP choice.**
- **Open:** the hypothesis does not explain why P1 holds size (.037-.040 where P1 is false). The asymmetry is a dissertation item, not a change now.

**4. Commit discipline.** In `6e96fec` the script-mode loop of the commit command used `|| break`, so a failing file would not have stopped the commit. All 14 files passed, so it had no effect. Fixed in `54b8554`: the loop runs in a subshell that exits non-zero on the first failing file.

## Item 6 before the edit: the freeze-guard change, in full (2026-11-05). Before any pinned file is edited
**`scripts/sentiment_series.py` (whole file pinned at `fa6b223`, checked part by part since `2ee175f`).** As item 9 of the 2026-11-03 decisions above, made exact:
- `build_all` gains one line after the dictionary of the main series, `out.update({...})`, adding `deconvolution:floor` = `floor_variant(deconvolution_series(docs))`, `deconvolution:equal_weights` = `carry_forward` of the weighted deconvolution with equal channel weights, `deconvolution:channel_fe` = `carry_forward(deconvolution_series(...))` on within-channel S. That line, its newline included, goes into `SERIES_INSERTIONS` next to the `off_topic` insertion; `build_all` is compared with `fa6b223` without both.
- New functions, not frozen, each with its own tests: `channel_weights` (1 / documents of the channel in the layer-day; channel = `channel_or_portal`, as `real_inputs` of the grid), `within_channel_S` (S minus the mean of its layer x channel over the window plus the layer mean), `deconvolution_weighted` and `deconvolution_series_weighted` (the estimator with document weights, the formula of the grid's `deconv` with `w`). Tests: bit for bit against `channel_weights`, `within_channel` and `deconv` of `tests/_chain_amend_mc.py`; with unit weights the weighted series equals `deconvolution_series` in every column.
- Every function and constant of `fa6b223` stays pinned. After the port the guard holds this insertion list; its negative controls (a changed constant, a changed `build_all` outside the insertions) must still be caught, and each listed insertion must occur exactly once in the file.

**`scripts/sentiment_chain.py` (pinned by part: `CHAIN_FROZEN` functions and the constants of `fa6b223`).** The off-topic rule as it applies (`54b8554`): P1 downgrade, P2 descriptive. It changes `OFFTOPIC_STATUS`, `offtopic_adds`, `offtopic_test` and `run`, none of which is pinned (`run` is not in `CHAIN_FROZEN`; the off-topic names did not exist at `fa6b223`). **The guard does not change for this file.**

## Item 6 done: variants ported, off-topic rule applied in production (2026-11-05). Before any series
- **`scripts/sentiment_series.py`:** `channel_weights`, `within_channel_S`, `deconvolution_weighted`, `deconvolution_series_weighted`; `build_all` gains the one recorded insertion line (`deconvolution:floor`, `deconvolution:equal_weights`, `deconvolution:channel_fe`). Tests R13 (`tests/test_sentiment_series.py`): bit for bit against the grid's `channel_weights`, `within_channel` and `deconv` with weights; unit weights equal `deconvolution_series` in every column, on the D1 degenerate inputs too; eight mutants caught.
- **Guard re-pinned (`tests/test_chain_dummies_mc.py`):** `SERIES_INSERTIONS` holds the `off_topic` insertion and the variant line; each occurs exactly once; every function and constant of `fa6b223` unchanged.
- **`scripts/sentiment_chain.py`:** `OFFTOPIC_APPLIED = ("P1",)`; `offtopic_result` gives the P1 downgrade and the chain with it, and P2 as descriptive with its p; the summary carries `downgraded_placebo_or_offtopic`, the union with the lead-placebo downgrade. Three mutants caught. `tests/_offtopic_mc.py` keeps its own `adds_of` over both paths: it is the calibration's code at `6e96fec` and is not changed.
- **`tests/test_series_build.py`:** the expected number of deconvolution series in the build summary goes from 7 to 10, the three named.

## Before the off-topic rerun; item 14's placebo citation; a test-first exception (2026-11-05). Before any series
**1. Rerun of the off-topic calibration, decided before it runs.** It was decided **after the bounds of the applied combined rate were seen** (.067-.132 over the four forms with n >= 30, record above), **only to compute this one descriptive quantity:** among detected chains (Holm-4), per form, the rate of «P1 off-topic or lead placebo», the rule production now applies. **The (a)/(b) branches stay as read from `6e96fec`** (`54b8554`): P1 downgrade stays, P2 descriptive; nothing in the rerun can change them.
- **Code (`tests/_offtopic_mc.py`, test first):** the counter `applied` per cell, rates per form where n >= 30 and «not computed» otherwise. Every existing counter keeps its meaning; the both-path column `combined` is labelled «as run at 6e96fec, not applied».
- **Check against `6e96fec`:** outputs go to `logs/estimation_mc/offtopic_applied/` and `offtopic_calibration_applied.json`, so the `6e96fec` outputs stay. The merge checks the SHA-256 of `offtopic_calibration.json` (`f4d9bc6c...`) and compares every existing counter of every cell with it (timing excluded); the mismatch count is reported, expected 0; a wrong hash or any mismatch stops the merge.

**2. Item 14 cites the lead-placebo downgrade per form, Holm-4, n >= 30 distinct replications:** T = 274: .067-.091 (both calibrations); T = 396 (`M`, placebo calibration only): base .074-.104 (n = 501), check lower bound .040-.091 (n = 50, 44). **This replaces «.065-.089»** of the 2026-11-02 record, because per-cell values are identical in the two calibrations and the old range pooled the four forms, both T and both denominators (unadjusted and Holm-4 chain).

**3. P2 off-topic and the DGP mood:** accepted as recorded above.

**4. Exception to test-first.** `tests/test_series_build.py` (expected deconvolution series in the build summary 7 -> 10, the three named) was updated **after** the module change in `89c9431` made it fail, not before. A mechanical expectation; recorded as an exception to test-first.

**5. Suite at `89c9431` (a check of the production code; the final suite runs on the final HEAD).** 82 files; pytest 3 failed, 88 passed (items); checks PASS 4,246, FAIL 12, NOT RUN 2, the same in both modes. FAIL: `test_paper_facts` S11 x7 and F2, `test_paper_refs` D7 and V1, `test_paper_figures` G7 x2, exactly the accepted list, article-stage items that must pass before submission. NOT RUN: `test_relevance_bilstm` B1 and `test_relevance_encoders` E5, Windows memory API, a platform skip on macOS. Run without `HF_HUB_OFFLINE`: no download in the logs, no file in the Hugging Face cache newer than the run's start; the model-loading tests seen call with `local_files_only=True`.

## Off-topic rerun read; item 14, final text (2026-11-05). Before any series
**1. Rerun read.** Code `2d33af6` (clean), 4 parts and merge exit 0, 2026-11-05 15:37:36-15:46:19, AC power, `HF_HUB_OFFLINE=1`. Summary `logs/estimation_mc/offtopic_calibration_applied.json` (not in git), SHA-256 `375c859a13723dab5c5a6c474f71fcb9a90323aa7a08a88160e5797c570a275b`. 60 cells; mismatches with the grid 0, with the placebo calibration 0; reference `6e96fec` hash correct, mismatches 0; `downgrade_stays` P1 true, P2 false, as read before. **Applied rate: P1 off-topic or lead placebo among detected chains (Holm-4), per form with n >= 30 distinct replications:**

| form | n | P1 off-topic | lead placebo | both | applied | rate | bounds from the counts |
|---|---|---|---|---|---|---|---|
| `M_L1_base` | 243 | 10 | 22 | 2 | 30 | .123 | .091-.132 |
| `M_L5_base` | 214 | 6 | 15 | 1 | 20 | .093 | .070-.098 |
| `P_L1_base` | 307 | 11 | 24 | 1 | 34 | .111 | .078-.114 |
| `P_L5_base` | 208 | 6 | 14 | 1 | 19 | .091 | .067-.096 |

Each rate lies within its bounds. Every other form has n < 30: not computed, at both lower bounds in particular. The both-path column, «as run at `6e96fec`, not applied», is not cited.

**2. Item 14, final text.** Applied after the primary test to Holm-4 decisions on the deconvolution series. It supersedes the text of item i (2026-11-02) and its two corrections. Numbers from `chain_dummies.json` (`fd37df37...`), `chain_dummies_stage3.json`, `placebo_calibration.json` (`9b044817...`), `chain_subset_dummies.json` (`bc60c2d4...`), `offtopic_calibration.json` (`f4d9bc6c...`) and `offtopic_calibration_applied.json` (`375c859a...`).

*Size.* HC3 holds: maximum .073, 0 of 1,372 null rates above 0.075, with the primary's dummies, under both error sources at both bounds.

*Decision and wording.* Point 7 and the outcomes with D above. D is a lead over and above the measured blogger series, not a demonstrated direct route; the simulated rate behind the shared sentence is at most .023 at T = 274 and .017 at T = 396 at the lower bounds, so D is reported without a «not size-controlled» addition.

*A non-significant result.* Reference power 0.80, on the lower bound, the smaller of out-of-fold and check, the worse mapping, per form L1, L5, U, G. **Under this gate a non-significant result is «not informative» for every form of P1, P2 and the chain at T = 122, 274, 396 and 547.** Largest gates: P1 .202, P2 .121, chain .010, all at T = 547. These are `holm2` or unadjusted rates, upper bounds on the power within the family of four, so they gate only downward. All four forms are reported. Upper-bound power is reported and does not gate. It is not stated that an effect would likely have been detected.

*The lower bound is pessimistic, by an unknown amount.* The within-label contrasts (4 of 5 CIs exclude 0) show that the final model's S carries signal within the primary annotator's label, so the lower bound is not attained on these data. The article may say that realistic power lies above it, not by how much. The out-of-fold pools also mix five fold models (mass +1, n = 13: fold 0 -.252, folds 1-4 .283-.431), so that scenario contains between-model variance a single final model does not have, which may be one reason it overstates the final model's error. The final model is one training draw; +.262 (paired CI [.180, .335]) resamples documents with the models fixed and does not show it is better than another training run would be; the three seeds agree closely (mass +1 .499-.507 against coder 2), so the final model is not an unusual draw, and the fold 0 behaviour comes from its training data, not the seed. The gate stays.

*What limits power.* Mainly within-label independence at the lower bound. Discretisation is a smaller part (L1, T = 274: P2 .537 to .457, W .375; P1 unchanged). The government bottleneck was rejected: under the out-of-fold lower bound P2 is weaker than P1 in every form, on both mappings and at both T. λ does not limit power: t-statistics do not depend on scale.

*Base power with dummies, for reference.* T = 274, L1: `holm_chain` .404, `holm4_chain` .307. U and G stay near zero at every T. **In base, max |t| reaches 0.80 for neither U nor G at any effect size in the sweep; C7 does for most of them (P1 U .307, P1 G .348, P2 U .372; P2 G not reached). The secondary cumulative test is the only one that targets effects spread over the week; this is stated where item 12 is reported.**

*A significant result* is reported at any power, with Type S and Type M under measured error, both bounds and all four forms. **Under the out-of-fold lower bound a significant P2 has a wrong-sign probability of .145-.242 at T = 274 (.079-.159 at T = 396), and chain Type S and Type M are not estimable there (1-15 rejections).** Type M on the observed scale, from the same cells, and Rstar only for this and for TOST.

*Signs.* The tests are two-sided. For each path the sign at the maximal-|t| lag, the sign of C7 and the implied sign of the indirect effect are given. A chain with opposite signs of C7 on the two steps is reported in the approved wording: «Evidence consistent with a two-step path at the pre-registered level, with opposite signs on the two steps (first step {first}, second step {second}), implying an indirect association of {indirect}; this is temporal precedence, not proof of causation.» If on either path the sign at the maximal-|t| lag differs from the sign of C7, the signs are given by path and no sign of the indirect association is stated.

*Absence.* A statement of absence of an effect of SESOI size requires a TOST pass, reported with: that it refers to C7 on the observed S scale, which measurement error attenuates, not to the true effect; that it does not exclude an effect at single lags; and its false-pass rate. Under measured error at T = 274 and 396: P1 false pass .306-.523 at the out-of-fold lower bound against a pass rate under a true zero of .394-.677, so at the lower bounds a P1 pass barely separates the two. **P2: over all cells with B2 = 0 under measured error at these T the largest pass rate is .022 (`T396_N2_U_model_check`), so a statement of absence on P2 is not available there.**

*Placebo.* A rejected lead on a positive path downgrades that path, and the chain with it, to «association not separable from common shocks»; a rejected lead of D downgrades the D statement. Lead size: no cell above 0.075. Under a true chain the rule downgrades, per form with n >= 30 distinct replications and the Holm-4 chain as denominator, .067-.091 of detected chains at T = 274 (base) and .074-.104 at T = 396 (base; check lower bound .040-.091), so a downgrade does not by itself show the chain is spurious. The leads' sensitivity to real common shocks is not measured, so a null placebo shows nothing. Leakage from measurement error was checked only at the lower bounds; in base the P1 lead fires .046-.063 in M at T = 396 against .033-.037 at T = 274, a possible small leak growing with T, with no size cell at T = 396 to compare.

*Off-topic negative control.* The path tests on the off-topic series (documents with p < 0.05), with the primary's dummies and level. Calibration at T = 274, read by the rule fixed before its run: **on P1 the downgrade applies:** where P1 is false its rate is at most .040, where it is true at most .042, in base and at both lower bounds; an off-topic rejection on P1 with a positive main test downgrades P1, and the chain with it, as the placebo does. **On P2 the test is reported descriptively with its p and does not downgrade:** all 8 cells where P2 is false exceed 0.075 (.097-.099) in base and at both lower bounds. Its rates are about the same where P2 is true (.097-.100): no sign of leakage beyond the null rate; the P2 off-topic test is itself oversized and the cause is not established. A candidate, not tested: in the simulation the off-topic mood is one persistent series shared by the three layers (AR(1), ρ = 0.8, plus episodes), a component of the off-topic series only, so lagged off-topic blogger mood can predict off-topic mass mood with no transmission; this does not explain why P1 holds size. Under a true chain, P1 off-topic or the lead placebo downgrades .091-.124 of detected chains (per form, n >= 30, base, T = 274); no form reaches n >= 30 at the lower bounds. The calibration rests on the simulation's assumption that off-topic mood is shared by the three layers, which no data have checked.

*Variants.* Size-controlled with dummies: `ru_only`, `no_coordinated`, `no_charity`, `host:blogger`, `host:news`, and floor (.053), equal weights (.052) and channel FE (.051). `gov_three_bodies` is stated as not size-controlled; `hard_threshold` is descriptive; `host:government` is undefined. Their size under model error is not measured. A different outcome under Holm-4 or a different sign of C7 in a size-controlled variant, or in a seed variant, makes the claim fragile, and the variant is named. Seeds do not count toward «2 of 3 sentiment models», were not size-tested, and do not change the primary model; they do not test sensitivity to the training data, which the fold models show.

*Residual autocorrelation.* Size held in the AR cells (ρ = 0.2, 0.5, 0.8: at most .058, none above 0.075). Whether residual autocorrelation remained after the seven own lags is unknown: the grid stored no residual statistic. Breusch-Godfrey orders 1-7 on the P1 and P2 residuals are reported descriptively, with no switching rule.

*Holm.* The family {chain, D, P1, P2} is the code brought into line with `8677fe7`, settled after stage 1 outputs were seen; it could not have been steered by them, since every gate is below 0.80 under either family and no real data had been seen.

**3. Check counts before `2d33af6`.** 955 checks in 14 files = 885 (the 13 record-reading files before `89c9431`) + 9 added to `tests/test_sentiment_chain.py` in `89c9431` (147 -> 156: six checks of the applied off-topic rule and three mutants) + 61 in `tests/test_offtopic_mc.py`.


## Corrections to the records of 2026-11-05 and item 14 as corrected (2026-11-05). Before any series
**1. Applied rate.** The range of «P1 off-topic or lead placebo» among detected chains is **.091-.123**, not .091-.124 (item 14 above and deviation row 26). 30/243 = .12346, which rounds to .123, as the table of the same record shows; .124 came from rounding twice: the rate was first shown to four decimals (.1235) and that was rounded to three.

**2. Off-topic P2 and P1 rates: maxima per scenario, not cell ranges.** «.097-.099» (where P2 is false) and «.097-.100» (where P2 is true), in item 14 above and in the records of `54b8554` and `a92b508`, are the largest rate in base, `model_cv` and `model_check`. Over all cells: where P2 is false, 24 cells (8 per scenario), .088-.099, all above 0.075; where P2 is true, 36 cells, .087-.100. Likewise «.037-.040» for P1 where it is false (`a92b508`) is the range of the maxima; over the 24 cells .034-.040; where P1 is true, 36 cells, .036-.042. The branches do not change.

**3. TOST.** «A pass rate under a true zero of .394-.677» is mapping A (`N0`, out-of-fold lower bound, T = 274 and 396), as are the false-pass cells (`FP1*`, .306-.523); with mapping W the `N0` rate reaches .849 (`T396_N0_U_model_cv_W`).

**4. Every other number of item 14 checked** against its source: `chain_dummies.json` (size .073, 1,372 rates, 0 above; gates .202, .121, .010; MDE of C7 .307, .348, .372; Type S .145-.242 and .079-.159; chain rejections 1-15; discretisation .537, .457, .375; `holm_chain` .404; P2 TOST .022; AR at most .058; variants .053, .052, .051), `placebo_calibration.json` (D .023 and .017; P1 lead .046-.063 and .033-.037; `holm4_chain` 307/1000; per-form downgrades 22/243, 15/214, 24/307, 14/208, 52/501, 37/501, 4/44, 2/50), the off-topic summaries, `seed_check.json` and the item 7 diagnostics record (fold 0 -.252, folds 1-4 .283-.431, +.262 [.180, .335], 4 of 5). No other correction.

**5. The event inclusion rule was fixed on 2026-11-03.** The record of `2e3a4d3` (item 4, last point) and `EVENT_LIST` said «no source list or inclusion rule was fixed in advance»; that is wrong. **The decision 4 of 2026-11-03, verbatim:** «Other official announcements: limiting the list to base-rate decisions would narrow what item 4 recorded, which is a deviation. Instead, add only events whose dates were fixed in advance by an official schedule or by law, from primary sources: (a) the monthly official inflation releases of the Bureau of National Statistics; (b) the entry into force of the 2026 tax changes (the new Tax Code / VAT), dated from the law text. Nothing chosen by salience or from the corpus. If a category cannot be dated from a primary source, leave it out and record that as a deviation. Also recheck the base-rate values for 2026-09-04 and 2026-10-23 against the National Bank's own press releases; they lie outside the main window, and only the dates enter the dummies.» So the rule was fixed before any series: only events whose dates were fixed in advance by an official schedule or by law, from primary sources. It narrows «other official announcements» of `a09bfe6` item 4. Categories considered under it: (a) inflation releases, included; (b) the 2026 tax changes, left out as a deviation (not dated from the law text). Deviation row 22 is rewritten accordingly, and `EVENT_LIST` states the rule.

**6. «The same test» of `a09bfe6` item 5.** It follows the lead placebo, so it was ambiguous. **The decision 2 of 2026-11-03, verbatim:** «Off-topic test: "the same test" means the primary path tests (P1 and P2, lags 1-7, max|t|, same level) run on the off-topic series (p < P_OFF), as a negative-control outcome; a rejection on a path whose main test is positive adds the recorded statement. Before it is used, calibrate it like the lead placebo, simulation only: its rejection rate in the null cells and in the cells with a true chain (where low-p on-topic documents can carry the true signal into the off-topic series), in base and at both lower bounds, T = 274, with n. Report only; the rule does not change without my decision. The change to the pinned sentiment_series.py goes test-first, with the guard updated part by part, in its own commit. If the DGP's off-topic documents (mood + σ*z) make this calibration uninformative, say so.» It was read, before any series, as the primary path tests on the off-topic series, not the lead test. Deviation row 21 says so.

**7. Item 14, final text as corrected.** It supersedes the text of item 2 of the record above, which stays as written; the three changes are those of points 1-3.

*Size.* HC3 holds: maximum .073, 0 of 1,372 null rates above 0.075, with the primary's dummies, under both error sources at both bounds.

*Decision and wording.* Point 7 and the outcomes with D above. D is a lead over and above the measured blogger series, not a demonstrated direct route; the simulated rate behind the shared sentence is at most .023 at T = 274 and .017 at T = 396 at the lower bounds, so D is reported without a «not size-controlled» addition.

*A non-significant result.* Reference power 0.80, on the lower bound, the smaller of out-of-fold and check, the worse mapping, per form L1, L5, U, G. **Under this gate a non-significant result is «not informative» for every form of P1, P2 and the chain at T = 122, 274, 396 and 547.** Largest gates: P1 .202, P2 .121, chain .010, all at T = 547. These are `holm2` or unadjusted rates, upper bounds on the power within the family of four, so they gate only downward. All four forms are reported. Upper-bound power is reported and does not gate. It is not stated that an effect would likely have been detected.

*The lower bound is pessimistic, by an unknown amount.* The within-label contrasts (4 of 5 CIs exclude 0) show that the final model's S carries signal within the primary annotator's label, so the lower bound is not attained on these data. The article may say that realistic power lies above it, not by how much. The out-of-fold pools also mix five fold models (mass +1, n = 13: fold 0 -.252, folds 1-4 .283-.431), so that scenario contains between-model variance a single final model does not have, which may be one reason it overstates the final model's error. The final model is one training draw; +.262 (paired CI [.180, .335]) resamples documents with the models fixed and does not show it is better than another training run would be; the three seeds agree closely (mass +1 .499-.507 against coder 2), so the final model is not an unusual draw, and the fold 0 behaviour comes from its training data, not the seed. The gate stays.

*What limits power.* Mainly within-label independence at the lower bound. Discretisation is a smaller part (L1, T = 274: P2 .537 to .457, W .375; P1 unchanged). The government bottleneck was rejected: under the out-of-fold lower bound P2 is weaker than P1 in every form, on both mappings and at both T. λ does not limit power: t-statistics do not depend on scale.

*Base power with dummies, for reference.* T = 274, L1: `holm_chain` .404, `holm4_chain` .307. U and G stay near zero at every T. **In base, max |t| reaches 0.80 for neither U nor G at any effect size in the sweep; C7 does for most of them (P1 U .307, P1 G .348, P2 U .372; P2 G not reached). The secondary cumulative test is the only one that targets effects spread over the week; this is stated where item 12 is reported.**

*A significant result* is reported at any power, with Type S and Type M under measured error, both bounds and all four forms. **Under the out-of-fold lower bound a significant P2 has a wrong-sign probability of .145-.242 at T = 274 (.079-.159 at T = 396), and chain Type S and Type M are not estimable there (1-15 rejections).** Type M on the observed scale, from the same cells, and Rstar only for this and for TOST.

*Signs.* The tests are two-sided. For each path the sign at the maximal-|t| lag, the sign of C7 and the implied sign of the indirect effect are given. A chain with opposite signs of C7 on the two steps is reported in the approved wording: «Evidence consistent with a two-step path at the pre-registered level, with opposite signs on the two steps (first step {first}, second step {second}), implying an indirect association of {indirect}; this is temporal precedence, not proof of causation.» If on either path the sign at the maximal-|t| lag differs from the sign of C7, the signs are given by path and no sign of the indirect association is stated.

*Absence.* A statement of absence of an effect of SESOI size requires a TOST pass, reported with: that it refers to C7 on the observed S scale, which measurement error attenuates, not to the true effect; that it does not exclude an effect at single lags; and its false-pass rate. Under measured error at T = 274 and 396: P1 false pass .306-.523 at the out-of-fold lower bound against a pass rate under a true zero of .394-.677 (mapping A, as the false-pass cells; with mapping W up to .849), so at the lower bounds a P1 pass barely separates the two. **P2: over all cells with B2 = 0 under measured error at these T the largest pass rate is .022 (`T396_N2_U_model_check`), so a statement of absence on P2 is not available there.**

*Placebo.* A rejected lead on a positive path downgrades that path, and the chain with it, to «association not separable from common shocks»; a rejected lead of D downgrades the D statement. Lead size: no cell above 0.075. Under a true chain the rule downgrades, per form with n >= 30 distinct replications and the Holm-4 chain as denominator, .067-.091 of detected chains at T = 274 (base) and .074-.104 at T = 396 (base; check lower bound .040-.091), so a downgrade does not by itself show the chain is spurious. The leads' sensitivity to real common shocks is not measured, so a null placebo shows nothing. Leakage from measurement error was checked only at the lower bounds; in base the P1 lead fires .046-.063 in M at T = 396 against .033-.037 at T = 274, a possible small leak growing with T, with no size cell at T = 396 to compare.

*Off-topic negative control.* The path tests on the off-topic series (documents with p < 0.05), with the primary's dummies and level. Calibration at T = 274, read by the rule fixed before its run: **on P1 the downgrade applies:** where P1 is false its rate is at most .040, where it is true at most .042, in base and at both lower bounds; an off-topic rejection on P1 with a positive main test downgrades P1, and the chain with it, as the placebo does. **On P2 the test is reported descriptively with its p and does not downgrade:** all 24 cells where P2 is false (8 per scenario) exceed 0.075 (.088-.099) in base and at both lower bounds. Its rates are about the same in the 36 cells where P2 is true (.087-.100): no sign of leakage beyond the null rate; the P2 off-topic test is itself oversized and the cause is not established. A candidate, not tested: in the simulation the off-topic mood is one persistent series shared by the three layers (AR(1), ρ = 0.8, plus episodes), a component of the off-topic series only, so lagged off-topic blogger mood can predict off-topic mass mood with no transmission; this does not explain why P1 holds size. Under a true chain, P1 off-topic or the lead placebo downgrades .091-.123 of detected chains (per form, n >= 30, base, T = 274); no form reaches n >= 30 at the lower bounds. The calibration rests on the simulation's assumption that off-topic mood is shared by the three layers, which no data have checked.

*Variants.* Size-controlled with dummies: `ru_only`, `no_coordinated`, `no_charity`, `host:blogger`, `host:news`, and floor (.053), equal weights (.052) and channel FE (.051). `gov_three_bodies` is stated as not size-controlled; `hard_threshold` is descriptive; `host:government` is undefined. Their size under model error is not measured. A different outcome under Holm-4 or a different sign of C7 in a size-controlled variant, or in a seed variant, makes the claim fragile, and the variant is named. Seeds do not count toward «2 of 3 sentiment models», were not size-tested, and do not change the primary model; they do not test sensitivity to the training data, which the fold models show.

*Residual autocorrelation.* Size held in the AR cells (ρ = 0.2, 0.5, 0.8: at most .058, none above 0.075). Whether residual autocorrelation remained after the seven own lags is unknown: the grid stored no residual statistic. Breusch-Godfrey orders 1-7 on the P1 and P2 residuals are reported descriptively, with no switching rule.

*Holm.* The family {chain, D, P1, P2} is the code brought into line with `8677fe7`, settled after stage 1 outputs were seen; it could not have been steered by them, since every gate is below 0.80 under either family and no real data had been seen.

## Events: three common-shock dates and the base-rate recheck; item 14: second correction; deviation-table header (2026-11-05). Before any series
**1. Three common-shock events: not included.** 15 March 2026 (constitutional referendum), 1 July 2026 (new Constitution in force; Mazhilis and Senate dissolved) and 23 August 2026 (Kurultai election), as listed in `docs/RECALL_CHECK_2026-09-29.md` §E, which says «Dates are from official sources» but records no source for any of them. They are not among the categories of decision 4 of 2026-11-03, and decision 4 excludes choice by salience. **Recorded as a limitation** (`EVENT_LIST`, `not_included`; deviation table, row 22). If the 1 July date of §E is right, the inflation-release dummy on 2026-07-01 coincides with it, so the event variant could not separate the two.

**2. Base-rate recheck against the text of the National Bank's press releases** (pages read 2026-11-05):
- 2026-09-04, «О снижении базовой ставки до 16,25% по итогам прогнозного раунда», https://nationalbank.kz/ru/news/press-relizy/20266: «Комитет по денежно-кредитной политике Национального Банка Республики Казахстан принял решение установить базовую ставку на уровне 16,25% годовых с коридором +/- 1 п.п.»
- 2026-10-23, «О снижении базовой ставки до 15,75%», https://nationalbank.kz/ru/news/press-relizy/20503: «Комитет по денежно-кредитной политике Национального Банка Республики Казахстан принял решение установить базовую ставку на уровне 15,75% годовых с коридором +/- 1 п.п.»
Both values stand. The author noted a secondary report of 2026-10-23 quoting 16.75 %; it was not read here, and the release text is the source.

**3. Item 14, second correction.** The text of point 7 of the previous record, with these sentences replaced:
- *A non-significant result*, «These are `holm2` or unadjusted rates, upper bounds on the power within the family of four, so they gate only downward.» -> «The chain's gate is the rate of `holm_chain` (Holm over P1 and P2, gating the chain); the gates of P1 and P2 are unadjusted rates. Both are upper bounds on the power under Holm-4 (Holm over chain, D, P1 and P2), so they gate only downward.»
- *Base power with dummies*, «T = 274, L1: `holm_chain` .404, `holm4_chain` .307.» -> «T = 274, L1: chain power .404 under `holm_chain`, .307 under Holm-4.»
- *Base power with dummies*, «C7 does for most of them (P1 U .307, P1 G .348, P2 U .372; P2 G not reached).» -> «C7 does for most of them; these are minimum detectable effects at 80 % power, effect sizes (A1 for P1, B2 for P2) and not rates: P1 U .307, P1 G .348, P2 U .372; P2 G not reached.»
- *A significant result*, «Type M on the observed scale, from the same cells, and Rstar only for this and for TOST.» -> «Type M is also reported on the observed scale, from the same cells; Rstar is used only for that Type M and for TOST.»
- *Decision and wording*, «the simulated rate behind the shared sentence is at most .023 at T = 274 and .017 at T = 396 at the lower bounds» -> «the simulated Holm-4 rate of D behind the shared sentence is at most .023 at T = 274 and .017 at T = 396 at the lower bounds, the maxima over the eight cells with a true chain and G = 0 (`M`; `model_cv` and `model_check`, four forms) at each T, both in `model_check`, L1»
- *Absence*, «P1 false pass .306-.523 at the out-of-fold lower bound» -> «P1 false pass at the observed-scale SESOI (cells `FP1*`) at the out-of-fold lower bound .306-.319 at T = 274 and .473-.523 at T = 396 (.095-.288 at the check lower bound; .523 is the largest over all recorded cells under measured error)»; and after «so at the lower bounds a P1 pass barely separates the two.» add «In the stress cells, rerun with the dummies at T = 274 without model error, false passes are higher: P1 at A1 = 0.35 with S_gov noise m = 16 .872-.936 (`N2`; .829-.936 over all 24 cells with A1 = 0.35), P2 at B2 = 0.20 with AR ρ = 0.8 .569-.679 (`N1`; .539-.709 over all 24 cells with B2 = 0.20); the amendment grid without dummies (`4824bca`) recorded .872-.933 and .566-.676 for the same `N2` and `N1` cells.»
- *The lower bound is pessimistic*, «(mass +1 .499-.507 against coder 2)» -> «(mass +1 .499-.507 against coder 2's labels and .507-.522 against the author's)»
- *Holm*, whole paragraph -> «Holm-4, the family {chain, D, P1, P2}, is the code brought into line with `8677fe7`, settled after stage 1 outputs were seen, when no real series existed. Known then (deviation row 14, `6b10410`): labels, relevance p, CV metrics, v5 score integrity and the first model check on the 168 agreement documents. That check reported, as aggregates of S: MSE of S 0.174 [0.124, 0.233] against the primary annotator's labels and 0.230 [0.177, 0.292] against the second annotator's (`5dbb75b`); and, in its additions (`1848733`), mean S minus mean label +0.038 against the author and +0.104 against the second annotator, mean p(+1) 0.178, MSE(S, second) - MSE(second) +0.010 [-0.054, +0.075], and on the 722 out-of-fold documents mean S minus mean label +0.023 and mean p(+1) 0.177. The choice changes no gate, and Holm-4 is the more conservative family (Holm-4 chain .307 against .404, T = 274, L1).»

**4. Deviation-table header, corrected by an appended note** (`docs/DEVIATIONS_2026-11-02.md`): aggregates of S on the 168 agreement documents existed from the first model check (`5dbb75b`, 2026-11-01, before row 7), not from row 16; row 16 added the item 7 diagnostics.

## Series built (author: «build the series», 2026-11-05). Build and integrity checks only; no test
**Gate.** Final suite at `460081e`, `HF_HUB_OFFLINE=1`, AC power: pytest 3 failed, 88 passed; checks PASS 4,256, FAIL 12, NOT RUN 2 in 82 files, the same in both modes. FAIL exactly the accepted list (`test_paper_facts` S11 x7 and F2, `test_paper_refs` D7 and V1, `test_paper_figures` G7 x2); NOT RUN `test_relevance_bilstm` B1 and `test_relevance_encoders` E5 (Windows memory API).

**Run.** `venv/bin/python scripts/sentiment_series.py build --scores ~/Projects/diss/cv_pinned/data/filtered/all_documents_v5_sentiment_v1.parquet`, code `460081e` (clean), 2026-11-05 16:58:16-16:58:21, exit 0, final line printed; integrity manifest 9 of 9 files. The scores file is not in the main tree at the default path, so it was read from the pinned checkout, where it was written (record of 2026-11-01, SHA-256 `051cc1e0...`, equal). Window 2025-12-01 to 2026-08-31, 274 days; v5 holds only documents of the window and `deconvolution_series` refuses any document outside it, so nothing dated 2026-09-01 or later entered. Final `xlmr_ft` scores only; `seed_scores.npz` and `fold_scores.npz` were not opened. No test, regression, correlation or plot; no S value or per-document score was printed. Outputs `logs/series_v1/` (not in git).

**Inputs.**
- v5 `data/filtered/all_documents_v5.parquet` `a726e96db679d48752be8e8f5d3ca2fd93b4ce1501e825e31bfa9a2111048d26`
- relevance v1 `data/filtered/all_documents_v5_scored_v1.parquet` `447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb`, key `relevance_v1`, threshold 0.1861023650264916
- sentiment `~/Projects/diss/cv_pinned/data/filtered/all_documents_v5_sentiment_v1.parquet` (pinned checkout `e484b7b`) `051cc1e0de1df057f8e19205f0f2195fb7297966566707777c5cc6e1ee6a42ac`, model `xlmr_ft`, OOF commit `e484b7b`
- coordinated `data/filtered/coordinated_v5.parquet` `ff826f8a030cac69ed0b78cbd9cfaaf0fc1a5172b0dcd205aac263f2d8a20a22`, flagged 130

| file | SHA-256 |
|---|---|
| `main.parquet` | `8dda9ac3960a2560109783ffa0c5d9ebf6212469ee667c6df3ac86e5792f596c` |
| `hard_threshold.parquet` | `7a9d18bfbda5a2cd73de44818925ff59819e62a999060c3deb784ec25ebc5637` |
| `ru_only.parquet` | `331049092368fdefd85d99fecd9c08b7440bb80b369d8e5d4b05e7af7288fb2a` |
| `weekly.parquet` | `681138b6385e87d9ce8651a73baec27d40f027252b406443491da522e493d595` |
| `off_topic.parquet` | `24954ba01f2fc7066a4158578b2fec3ef4e522f72bda6cbc07f4fe52aec7a6f4` |
| `deconvolution.parquet` | `026899b1a4d1f13b560f59bd55f737bf469d54c5ac85b79c8e2f357f4e6d1f5c` |
| `deconvolution_floor.parquet` | `8a16788d4f300fae03044ad2f457dcc260bc18c739ded21178555dc0aafc7c68` |
| `deconvolution_equal_weights.parquet` | `1334d86ebaf9fc38834f8645970ad6b24584d619620bb438049989bf982a0f51` |
| `deconvolution_channel_fe.parquet` | `8389518bbd9b540446d6db421359ae2bcb3261ec3d476034f4421324dce8a950` |
| `gov_three_bodies.parquet` | `e42e063e728970201ad3655995286e41a5c5aa48e5a8c7fb3db86a3e96dba422` |
| `no_coordinated.parquet` | `467ac4cfe5363ab0e62370443b065edf360b3eeff1de494d0e7db212899babe8` |
| `no_charity.parquet` | `338933e9184aa3cbff91ad02221fbd266cf76f056f6c7f403ee855d845c80ff1` |
| `host_blogger.parquet` | `13ba5493bcf6b1736a525f89b1f3e64d498d686fa5b1c9c6d28e996684964d83` |
| `host_government.parquet` | `7b04e012dfe08d004aec6e3c884c37f8656d718f6ea4e43e9bfa0c1191e7670d` |
| `host_news.parquet` | `5713b5f0ba6d4f71e7034523db4ecd0d6d79d3d3a3060109bdf47fb6f8b70fb0` |
| `deconvolution_ru_only.parquet` | `aa7a8e373abd760abe165f3e3b7f1435cb7165682c527dac992533f5e14730c3` |
| `deconvolution_gov_three_bodies.parquet` | `abae5fa372e94d0785cfc48fbdaef50fa72d7dd09f0130d10c69e2b7966a1c80` |
| `deconvolution_no_coordinated.parquet` | `8b87e3e183225d9688628989e69017a7b086f207a8c86587771be495c1cc7fe0` |
| `deconvolution_no_charity.parquet` | `5005576d0328b538a4ded7e930f45cb1c9640f85c1464e7d3dbe68d447f706a1` |
| `deconvolution_host_blogger.parquet` | `71e25c8d32681c1ffb2b904b4a91191f197288a1b38dafa4e82eb5016954235b` |
| `deconvolution_host_government.parquet` | `8bcad30f3de7372434944a0f023ddf3082809e4fa230d9519af51ab73a3ccb53` |
| `deconvolution_host_news.parquet` | `2b808d8747709b611eaa8d6f4744ef636f83e38909c0036ac34f44293b0fae11` |
| `series_summary.json` | `f5ca97801d521cb5482ab73f5ada35499cbaf8d793f8e072cdfaf9d1177dce27` |

**Sanity.** 283,093 documents (government 26,977, blogger 44,374, mass 211,742; ru 227,943, kz 50,032, parallel 2,000, mixed 1,899, other 1,219); null p 0, null S 0; charity posts 388; 22 series.

**Per series** (all three layers, daily series 274 periods, `weekly` 40 weeks). Counts are government / blogger / mass; «under» counts non-empty layer-days with a - b < 0.15 (deconvolution series only).

| series | empty days | carried forward | under a - b 0.15 | missing after carry | deconvolution diagnostics: degenerate, testable |
|---|---|---|---|---|---|
| `main`, `hard_threshold`, `ru_only`, `weekly`, `off_topic`, `no_coordinated`, `no_charity`, `host:blogger`, `host:news` | 0 / 0 / 0 | 0 / 0 / 0 | - | 0 / 0 / 0 | - |
| `gov_three_bodies` | 3 / 0 / 0 | 3 / 0 / 0 | - | 0 / 0 / 0 | - |
| `host:government` | 0 / 0 / 256 | 0 / 0 / 0 | - | 0 / 0 / 256 | - |
| `deconvolution` (primary) | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 1 | 0 / 0 / 0 | no, yes |
| `deconvolution:floor` | 0 / 0 / 0 | 2 / 0 / 1 | 2 / 0 / 1 | 0 / 0 / 0 | no, yes |
| `deconvolution:equal_weights` | 0 / 0 / 0 | 0 / 0 / 0 | 1 / 0 / 0 | 0 / 0 / 0 | yes, yes |
| `deconvolution:channel_fe` | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 1 | 0 / 0 / 0 | no, yes |
| `deconvolution:ru_only` | 0 / 0 / 0 | 0 / 0 / 0 | 8 / 0 / 1 | 0 / 0 / 0 | yes, yes |
| `deconvolution:gov_three_bodies` | 3 / 0 / 0 | 4 / 0 / 0 | 45 / 0 / 1 | 0 / 0 / 0 | yes, yes |
| `deconvolution:no_coordinated`, `deconvolution:no_charity` | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 1 | 0 / 0 / 0 | no, yes |
| `deconvolution:host:blogger` | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 1 | 0 / 0 / 0 | yes, yes |
| `deconvolution:host:news` | 0 / 0 / 0 | 0 / 0 / 0 | 2 / 0 / 9 | 0 / 0 / 0 | yes, yes |
| `deconvolution:host:government` | 0 / 0 / 256 | 0 / 0 / 0 | 2 / 0 / 14 | 0 / 0 / 260 | yes, no |

- As recorded before the build (item e, 2026-11-02): the primary has no empty layer-day, 3 of 822 layer-days under the floor (government 2, mass 1), carried in `floor`; `gov_three_bodies` has 3 empty government days; `host:government` is undefined (S_mass empty).
- «Degenerate» is the build's descriptive flag (an empty layer-day or a - b below the full set's minimum in the same layer); for `equal_weights` the weighted a - b is not the full set's a - b. «Testable» is false only for `deconvolution:host:government`.

**Guard.** The freeze guard (`d14_frozen`, `tests/test_chain_dummies_mc.py`) passed in the final suite at `460081e`; the build ran at that commit with a clean tree, so the pinned code is the code the guard checked.

## Primary test run (word, 2026-11-05). Once, no rerun
**Checks before the run.**
1. **Decision series:** `logs/series_v1/deconvolution.parquet`, SHA-256 `026899b1a4d1f13b560f59bd55f737bf469d54c5ac85b79c8e2f357f4e6d1f5c`. Records: «decisions on `logs/series_v1/deconvolution.parquet`, raw p v1» (`40dd993`, 2026-10-29); «Primary, fixed before any series. Deconvolution series with relevance v1 p and `xlmr_ft` S; 274 days, 267 rows.» (the amendment, final, 2026-11-01). `main.parquet` (`8dda9ac3...`) is the p-weighted series: «run and reported, no decision, no CBB» (`59ffeda`); `sentiment_chain.run` reads it as `REPORT`.
2. **Score files.** Main tree `data/filtered`: `all_documents_v5_scored.parquet` (relevance v0, `dc44eb06...`), `all_documents_v5_scored_v1.parquet` (relevance v1, `447a71c0...`); no sentiment file. `~/Projects/diss/cv_pinned/data/filtered`: the same two, and `all_documents_v5_sentiment_v1.parquet` (`051cc1e0...`), recorded as the `xlmr_ft` v5 scores in «Final `xlmr_ft` and the v5 scores: integrity» (`7aed2fc`, 2026-11-01). The build used raw relevance p v1: `all_documents_v5_scored_v1.parquet`, `447a71c099404854f4087c3dc821b23d969d160aaaafea8e43a0212c72bf30fb`, key `relevance_v1`, one threshold (not the per-layer thresholds of α).
3. **α series: not built** (no `all_documents_v5_scored_v1_alpha.parquet`, no `logs/series_v1_alpha`). Records: «`logs/series_v1_alpha` is the robustness variant, as in `6649ac8`» (`40dd993`); «α ... on the α deconvolution series, as robustness» (`59ffeda`). No record names a time for it; the amendment, final, puts variants in class (ii), after the primary test.
4. **Disagreement review.** The only rule: «No per-document score is shown to the author until the disagreement review is done (by 2026-11-10), so that the review stays blind to the model.» It does not tie the primary test or its reading to the review; the report shows no per-document score.
5. **What the primary report computes.** The amendment, final: «Primary ... P1, P2, D; chain as IUT; Holm over {chain, D}. Decisions from the same rules and wording as the decisions record, point 7.» (Holm-4 since `6b10410`); «Reported with it. C7 tests; TOST at 0.20 on both paths with the false-pass table; power with the model-error rows»; «Class (ii) after the primary test». Item i (`164d529`, 2026-11-02) defines the production report: outcomes with their wording, TOST, signs, lead placebo with the downgrade applied to the Holm-4 decisions, reverse directions, variants disagree; later records add the off-topic test (P1 downgrade, P2 descriptive, `89c9431`) and Breusch-Godfrey (`7add5c7`); the regression without dummies is in the summary as `without_dummies` (`2b46fe9`). The audit list of `a09bfe6` put item 5 (placebo) in class (ii); item i, later, puts it in the report on the primary decision. The variants (floor, equal weights, channel FE, `ru_only` and the other subsets) are class (ii), after the primary test: the run is made without `--variants`, although `docs/REBUILD.md` lists the command with it.

**Run.** `venv/bin/python scripts/sentiment_chain.py --series-dir logs/series_v1 --out logs/chain_v1/chain_test.json`, at `335f6be`, whose code equals `460081e` (only this file changed between them), clean; 2026-11-05 17:08:15-17:08:16, exit 0, final line printed; integrity manifest checked. One `FutureWarning` from statsmodels (`acorr_breusch_godfrey` return type), no effect on the values.

**Output.** `logs/chain_v1/chain_test.json` (not in git), SHA-256 `21006f44bc0fc8604ef45dae2b86a0015f21cbe5d10dee3e4f526287b16b1e62`. Inputs recorded in it: `deconvolution.parquet` `026899b1...`, `main.parquet` `8dda9ac3...`. 274 periods, 267 rows, 28 regressors, Z seed 20261029, N_Z 5,000, CBB B = 199, seed [20261029, 4].

**Decision (Holm-4 over {chain, D, P1, P2}), deconvolution series:** outcome `nothing`, «The chain was not detected. This is not evidence of absence.» P1 p .1704, P2 p .6162, D p .2444, chain p .6162; no Holm-4 rejection. Lead placebo: P1 lead rejected (p .0192), no downgrade (the P1 main test is not positive); off-topic: P1 p .9048, P2 p .5338 (descriptive); downgraded: none.

## Primary report: what it holds against the records; compliance table (2026-11-05). From `chain_test.json` (`21006f44...`) and the records only; nothing rerun or computed
**The run, as reported.** Holm-4 outcome `nothing` on `logs/series_v1/deconvolution.parquet`; the decision stands as run. The v5 sentiment scores exist only in the pinned checkout: `~/Projects/diss/cv_pinned/data/filtered/all_documents_v5_sentiment_v1.parquet` (`051cc1e0...`), the path the build used (`--scores`); `docs/REBUILD.md` is corrected in a separate commit.

**1. C7 tests (item 12).** Recorded family: «t on C7 with HC3 for P1 and P2, chain by intersection-union; two-sided ... Holm over the three» (`a09bfe6`, item 12); «Reported with it. C7 tests» (`707ecac`, the amendment, final); in the grid «secondary tests and no rule uses them» (`707ecac`, §2). **The output holds C7 and its HC3 SE** (P1 0.174, SE 0.0863; P2 -0.181, SE 0.558), **not the t statistics, p values or Holm decisions of the C7 tests: not computed.**

**2. Holm-4 adjusted p: not in the output.** `family_decisions` stores the Holm-4 decisions only (all four not rejected). Raw p: P1 .1704, P2 .6162, D .2444, chain .6162.

**3. θ.** Defined for the article in «θ for the article» (`59ffeda`, 2026-10-29): relative median bias and coverage of the 95 % CBB interval; «It is reported as an approximate interval with this undercoverage stated, never as a 95 % interval without it.» Output: θ -0.032, delta-method z -0.32, CBB [-0.266, 0.176], B = 199. The sign rule (decision 1 of 2026-11-03, item 14): «no sign of the indirect association is stated in words; both signs of each path are given»; on P2 the signs differ (lag 2 +, C7 -). **No record says how θ is reported under that rule.** «In words» does not exclude the interval; the author decides between the interval without a verbal sign and not reporting θ.

**4. Post hoc, descriptive, no decision: SE of C7 against the grid.** The grid with dummies stores, per cell, only the median of the 90 % half-width (`hw90_*_median`), not its distribution: **no 95th percentile is stored.** T = 274, HC3, range of the cell medians: base P1 .132-.172, P2 .178-.244 (88 cells); out-of-fold lower bound P1 .128-.163, P2 .325-.391 (92); check lower bound P1 .187-.217, P2 .241-.315 (52). Realized: P1 .142, P2 .918. The «about 0.21» is the figure of `a09bfe6`: 1.645 x 0.128, the SD of C7_P2 over replications in `N0`, L1, `chain_v1.json` (without dummies), «a rough figure from a recorded SD, not a grid result» (`27a0c2e`); the base cell medians with dummies have median .212.

**5. Gates per form, T = 274** (`chain_dummies.json`, `gate_table`). Cells `P_<form>_model_cv` (mappings A and W) and `P_<form>_model_check` (A), config P (A1 0.35, B2 0.20, G 0.25), 1,000 replications; gate = the smaller lower-bound rate over the two sources, the worse mapping; P1 and P2 unadjusted, the chain `holm_chain` (Holm over P1 and P2); upper bound reported, does not gate.

| test | form | OOF lower A / W | check lower A | gate | OOF upper A / W | check upper A |
|---|---|---|---|---|---|---|
| P1 | L1 | .097 / .112 | .212 | .097 | .761 / .827 | .956 |
| P1 | L5 | .093 / .134 | .227 | .093 | .662 / .717 | .888 |
| P1 | U | .065 / .077 | .116 | .065 | .168 / .170 | .173 |
| P1 | G | .071 / .090 | .170 | .071 | .341 / .367 | .437 |
| P2 | L1 | .069 / .065 | .333 | .065 | .721 / .722 | .648 |
| P2 | L5 | .066 / .049 | .212 | .049 | .642 / .668 | .636 |
| P2 | U | .050 / .053 | .078 | .050 | .131 / .119 | .098 |
| P2 | G | .054 / .049 | .112 | .049 | .215 / .205 | .177 |
| chain | L1 | .005 / .003 | .038 | .003 | .494 / .563 | .601 |
| chain | L5 | .001 / .004 | .029 | .001 | .374 / .428 | .530 |
| chain | U | .002 / .000 | .003 | .000 | .010 / .006 | .008 |
| chain | G | .000 / .000 | .007 | .000 | .042 / .042 | .044 |

P2 .069 and chain .005 (out-of-fold, mapping A, L1) are the mapping-A rates; the gate takes the worse mapping, W: .065 and .003.

**6. Compliance table.** «Flag» marks a requirement of class (i) or of the primary report that the output does not hold.

| requirement | record | class | in `chain_test.json` | value | flag |
|---|---|---|---|---|---|
| 1 max \|t\|, lags 1-7, own lags, HC3 | `a09bfe6` item 1 | covered | `deconvolution` P1, P2, D, chain | p .1704, .6162, .2444, .6162 | |
| 2 HC3 held by the grid with dummies | `a09bfe6` item 2; `707ecac` | (i) | `n_regressors` 28 | grid max .058 | |
| 2 «Ljung-Box at lags 7 and 14 on both real equations is reported; a rejection flags the result» | `a09bfe6` item 2 | (i), report | - | not computed (Breusch-Godfrey 1-7 is, decision 8) | **flag** |
| 3 ADF/KPSS stationarity of the three deconvolution series; reaction: primary unchanged, a non-stationary verdict adds a Toda-Yamamoto variant | `a09bfe6` item 3 | (ii) | - | not computed | |
| 4 six day-of-week dummies by date | `707ecac` rule 2 | (i), primary | `n_regressors` 28 | in the regression | |
| 4 holiday and event-dummy variants (event list final) | `a09bfe6` item 4; `2e3a4d3` | (ii) | - | not computed | |
| 5 lead placebo, downgrade on Holm-4 decisions, D lead | `a09bfe6` item 5 (ii); `164d529` item i (report); `88666fd` | report (later record) | `lead_*`, `downgraded` | P1 lead rejected .0192, no downgrade | |
| 5 reverse directions, descriptive | `a09bfe6` item 5; item i | report | `reverse` | .0272, .229 | |
| 5 off-topic: P1 downgrade, P2 descriptive | `54b8554`, `89c9431` | report | `offtopic` | .9048, .5338 | |
| 6 channels entering mid-window: fixed panel, step dummies, Bai-Perron diagnostic | `a09bfe6` item 6 | (ii) | - | not computed | |
| 7 model-error rows (out-of-fold, check, both mappings) | `a09bfe6` item 7; `707ecac` «power with the model-error rows» | (i), report | - (grid) | item 14 gates, table above | |
| 8 channel grid scenario | `a09bfe6` item 8 | (i) | - (grid) | equal weights .052, channel FE .051 | |
| 8 equal weights, channel FE, leave-one-out of @zakonkz and @qumash_kz | `a09bfe6` item 8 | (ii) | - | not run; leave-one-out not built | |
| 9 a - b floor variant | `a09bfe6` item 9 | (ii) | - | built, not run | |
| 10 statement: sentiment error does not depend on p | `a09bfe6` item 10 | (ii), statement | - | for the article | |
| 11 comments-only S_mass | `a09bfe6` item 11 | covered: it is the main series | - | - | |
| 12 C7 tests, Holm over three | `a09bfe6` item 12 (ii); `707ecac` «Reported with it» | report | C7, SE only | t, p, Holm not computed | **flag** |
| 13 TOST at 0.20 on both paths with the false-pass table | `707ecac`; `4824bca` | report | `tost_*`, `hw90_*`, `tost_reading` | both fail; table in item 14 | |
| 14 interpretation rules, item 14 text | `27a0c2e`; `d36f5f8`, `460081e` | report | `item7_outcome`, `item7_statement` | `nothing` | |
| `707ecac` «S_gov noise m = 16 as a limitation» | `707ecac` | report, statement | - | only in item 14's TOST sentence (false passes); no separate limitation sentence | **flag** |
| signs by path, sign conflict | `ce8661c` b; decision 1; `7add5c7` | report | `sign_*`, `sign_statement` | P2 conflict; no indirect sign | |
| Breusch-Godfrey 1-7, descriptive | decision 8; `7add5c7` | report | `breusch_godfrey` | p >= .320 | |
| regression without dummies | `707ecac` (variant), `2b46fe9` (in the summary) | variant, in summary | `without_dummies` | `nothing` | |
| item i «variants disagree» | `164d529` item i | report per item i; variants (ii) per `707ecac` | - (needs `--variants`) | not computed | **flag** |
| robust label: same sign in all size-controlled variants and 2 of 3 models | `27a0c2e` point 7 | (ii) | - | not computed | |
| replication T = 396 with the step | `707ecac` | primary, window 2 | - | data not collected (after 2027-01-07) | |
| items 15, 17, 18, 19 | `a09bfe6` | (iii) | - | later | |
| item 16 agreement statistics | `a09bfe6` | (ii) | - | not in this report | |

**The class question, recorded as an inconsistency.** For the lead placebo the later record was applied: item i (`164d529`) over the class (ii) of `a09bfe6` item 5. Item i also puts «variants disagree» in the production report, but the variants were treated as class (ii) by `707ecac` («Class (ii) after the primary test») and not run. «Later record wins» was applied to the placebo and not to «variants disagree»; the author decides.

## Add-on to the primary report: rules fixed before it is computed (2026-11-05). After the primary run; before Ljung-Box, the C7 tests or the Holm-4 adjusted p are computed
**Ljung-Box (audit item 2), as recorded:** «Ljung-Box at lags 7 and 14 on both real equations is reported; a rejection flags the result and does not change the test.» and «Ljung-Box reported, no switch on real data» (`a09bfe6`). **«Flags the result»:** the decision of the primary test stays as run; the report attaches the flag to it. **The record fixes neither the level nor the degrees of freedom.**
- **Level, fixed now:** 0.05, `ALPHA` of the recorded tests.
- **Degrees of freedom, fixed now:** Ljung-Box at lags 7 and 14 with `model_df` = 0, and at lag 14 also with `model_df` = 7 (at lag 7 the adjustment leaves no degrees of freedom). **The flag is raised if any of the three rejects at 0.05.** Reason: with lagged dependent variables `model_df` = 0 under-rejects, so it alone would be the lenient choice; the Ljung-Box reference distribution is approximate, which is why Breusch-Godfrey is reported alongside. Breusch-Godfrey stays descriptive; decision 8 of 2026-11-03 assumed that no residual check was recorded, which was wrong.
- **Residuals:** of the P1 (S_blog) and P2 (S_mass) equations of the primary regression, the same design as `breusch_godfrey` (constant, lags 1-7 of the three series, six dummies), 267 rows.

**C7 tests (audit item 12), as recorded:** «t on C7 with HC3 for P1 and P2, chain by intersection-union; **two-sided** ... Holm over the three» (`a09bfe6`); in the grid «C7 tests (normal critical value), HC3 ... secondary tests and no rule uses them» (`707ecac`). **Fixed now:** t = C7 / SE(C7) with the stored HC3 SE; two-sided p from the standard normal, as in the grid; chain p = the larger of the two (IUT); Holm at 0.05 over {P1, P2, chain}, the production `holm`; Holm-adjusted p reported.

**Holm-4 adjusted p:** step-down Holm adjustment of the stored raw p of {chain, D, P1, P2}, capped at 1, monotone.

**Reproduction first.** The add-on (`scripts/chain_addon.py`) reruns the production `run_chain` on `logs/series_v1/deconvolution.parquet` and must reproduce, exactly, the stored C7, SE(C7), p of P1, P2, D and the chain, and the Breusch-Godfrey p of `chain_test.json` (`21006f44...`); its own regression fits must give the same Breusch-Godfrey values. Any mismatch stops it before anything is written. Output `logs/chain_v1/chain_addon.json`; `chain_test.json` is not touched.

## Add-on read; m = 16 in item 14; θ; compliance completed (2026-11-05). After the primary run
**A. Add-on.** `venv/bin/python scripts/chain_addon.py --series-dir logs/series_v1 --chain logs/chain_v1/chain_test.json --out logs/chain_v1/chain_addon.json`, code `df791b2` (clean), 2026-11-05 17:47:04-17:47:05, exit 0; integrity manifest 9 of 9. **Reproduction: 0 mismatches** (C7, SE(C7), p of P1, P2, D and the chain, Breusch-Godfrey p; its own fits give the same Breusch-Godfrey values; input hash equal). Output `logs/chain_v1/chain_addon.json` (not in git), SHA-256 `82d4ed4afe510c817e09c552168791a100c1e18852681b1d5cdbcb6b532669c3`; `chain_test.json` unchanged (`21006f44...`). 267 rows.

**A1. Ljung-Box (audit item 2), by the rule recorded before it was computed.**

| equation | lag 7, model_df 0 | lag 14, model_df 0 | lag 14, model_df 7 | flag |
|---|---|---|---|---|
| P1 (S_blog) | Q 0.231, p 1.000 | Q 6.995, p .935 | Q 6.995, p .429 | no |
| P2 (S_mass) | Q 0.193, p 1.000 | Q 5.643, p .975 | Q 5.643, p .582 | no |

**The recorded flag is not raised.** The decision stands; Breusch-Godfrey (orders 1-7, p >= .320) stays descriptive.

**A2. C7 tests (audit item 12):** t = C7 / SE(C7), HC3, two-sided normal p (as in the grid); chain by IUT; Holm over {P1, P2, chain} at 0.05.

| test | C7 | SE | t | p | Holm-adjusted p | Holm decision |
|---|---|---|---|---|---|---|
| P1 | 0.174 | 0.0863 | 2.015 | .0439 | .132 | not rejected |
| P2 | -0.181 | 0.558 | -0.324 | .746 | 1.000 | not rejected |
| chain (IUT) | - | - | - | .746 | 1.000 | not rejected |

The author's hand value for P1 (p ~ .044-.045) uses t with 239 df (.045); the recorded convention is the normal (.0439). The Holm decision is the same under both.

**A3. Holm-4 adjusted p** (raw -> adjusted): P1 .1704 -> .682; D .2444 -> .733; P2 .6162 -> 1.000; chain .6162 -> 1.000. No rejection, as run. Equal to the author's hand values.

**A4. Post hoc, descriptive, no decision.** Observed S scale, 274 days: SD of S_gov 0.138, S_blog 0.0777, S_mass 0.251; residual SD of the P1 equation 0.0636, of the P2 equation 0.235. **The grid did not store series or residual SDs** in any cell, observed-scale cells included; it stores, per cell, the median and SD of C7 over replications (for example `Rstar_L1_model_cv`: SD of C7_P1 0.095, of C7_P2 0.202; `Rstar_L1_model_check`: 0.114, 0.169) and the median 90 % half-width. **The DGP on the latent scale** (`t.dgp_chain`): S_gov AR(1) 0.6 with η ~ N(0, 0.20²); S_blog AR(1) 0.3 plus the path terms and ν ~ N(0, 0.18²); S_mass 0.05 plus the path terms and u ~ N(0, 0.15²), all clipped to [-1, 1]. Mapping to the observed series (`calib`, configuration P, L1, seeds 8000-8199): slope λ of the daily on-topic mean of S on the latent e, gov / blog / mass, base 1.002 / 1.000 / 1.000, out-of-fold 0.172 / 0.177 / 0.252, check 0.261 / 0.455 / 0.579; R² of the deconvolution series on e, base .579 / .856 / .663, out-of-fold .103 / .249 / .185, check .162 / .596 / .459. In the P2 equation the real residual SD (0.235) is large against the real SD of its regressor S_blog (0.0777); this is where SE(C7_P2) = 0.558 comes from, against simulated half-widths .178-.391. No figure here is used for any decision.

**Deviation, recorded (row 28).** Ljung-Box (A1) and the C7 tests (A2) were pre-registered (`a09bfe6` item 2, item 12; `707ecac` «Reported with it») but missing from the production code; they were computed after the primary run. Their definitions and reactions were fixed before any series; the degrees-of-freedom rule and the level of A1 were fixed after the primary run but before Ljung-Box was computed (`df791b2`). Decision 8 of 2026-11-03 assumed no residual check was recorded, which was wrong: Ljung-Box sets the flag, Breusch-Godfrey stays descriptive.

**B. Item 14, appended correction: S_gov noise m = 16 as a limitation.** `707ecac`: «Reported with it. C7 tests; TOST at 0.20 on both paths with the false-pass table; power with the model-error rows; S_gov noise m = 16 as a limitation.» and «**S_gov noise m = 16:** the only HC3 failure outside the weekday cell without dummies: path 2, shape L1, with path 1 present (N2, N2f, N2f6). The excess over 0.075 is within one Monte Carlo SE of it. Rules 1-4 do not cover this cell, so it changes nothing and is **reported as a limitation.** The chain rate in these cells is 0.012-0.016.» Those figures are from the grid without dummies (`4824bca`): P2 null rate .082 (N2 and N2f, L1), .081 (N2f6); chain (IUT, unadjusted) power under m = 16 .128 / .107 / .011 / .032 (L1, L5, U, G). Item 14 adds: «*S_gov noise m = 16.* With noise sixteen times the document variance in S_gov, the government series is a weak measure of its latent mood. Without dummies the path-2 test exceeded 0.075 in that cell (.082, within one Monte Carlo SE). With the primary's dummies (`chain_dummies.json`, T = 274, HC3, 1,000 replications) the largest path-2 rate where path 2 is false is .073 (`N2f6_L1_gov_m16`; N2, N2f, N2f6 x four forms .059-.073), the size of a false path-2 rejection. Power at A1 = 0.35, B2 = 0.20 (`P`): the unadjusted chain .115 / .088 / .012 / .026 and `holm_chain` .071 / .043 / .003 / .009 (L1, L5, U, G), the share of replications in which the chain is declared; P1 alone .161 / .189 / .107 / .125. Holm-4 was not measured in these cells (only the `holm_chain` upper bound, record of items a-h). The noise attenuates C7_P1 (median 0.05-0.07 at A1 = 0.35, `4824bca`), which also drives the TOST false passes stated under *Absence*.»

**C. θ.** As «θ for the article» (`59ffeda`) records it: the approximate CBB interval [-0.266, 0.176] (B = 199), stated with its undercoverage (simulated coverage of the nominal 95 % interval 0.88-0.92, 3-7 points below), never as a 95 % interval without it. By decision 1 of 2026-11-03 no sign of the indirect association is stated in words, because on P2 the sign at the maximal-|t| lag (+, lag 2) differs from the sign of C7 (-).

**D. Compliance table, rows completed** (the table of the previous record, with A1 and A2 now computed).

| requirement | record | class | where | value | flag |
|---|---|---|---|---|---|
| 1 max \|t\|, lags 1-7, own lags, HC3, critical value from 5,000 Z | `a09bfe6` item 1 | covered | `chain_test.json` `deconvolution` | p .1704, .6162, .2444, .6162 | |
| 2 Ljung-Box lags 7 and 14 | `a09bfe6` item 2 | (i), report | `chain_addon.json` `ljung_box` | no flag | computed after the run (row 28) |
| 5 lead placebo, D lead, downgrade | `a09bfe6` item 5; item i `164d529`; `88666fd` | report | `chain_test.json` `lead_*`, `downgraded` | P1 lead .0192, no downgrade | |
| 5 reverse directions | `a09bfe6` item 5; item i | report | `reverse` | .0272, .229 | |
| 5 off-topic | `54b8554`, `89c9431` | report | `offtopic` | .9048, .5338 | |
| 7 model-error rows, out-of-fold and check, both mappings | `a09bfe6` item 7; `707ecac` | (i), report | grid; item 14 and the gate table of the previous record | gates and upper bounds per form | |
| 9 a - b floor variant | `a09bfe6` item 9 | (ii) | built (`deconvolution:floor`) | run in step E | |
| 10 statement: sentiment error independent of p | `a09bfe6` item 10 | (ii), statement | article | statement, not a computation | |
| 12 C7 tests, Holm over three | `a09bfe6` item 12; `707ecac` | report | `chain_addon.json` `c7_tests` | P1 .0439 (Holm .132), P2 .746, chain .746; no rejection | computed after the run (row 28) |
| 13 TOST at 0.20 on both paths with the false-pass table | `707ecac`; `4824bca` | report | `chain_test.json` `tost_*`, `hw90_*`; false-pass table in item 14 | P1 C7 0.174 ± 0.142, P2 -0.181 ± 0.918: both fail | |
| 14 interpretation rules and item 14 text | `27a0c2e`; `d36f5f8`, `460081e`, this record | report | `item7_outcome`, `item7_statement` | `nothing` | |
| 16 agreement statistics (Krippendorff's α, AC1 for sentiment) | `a09bfe6` item 16 | (ii) | - | not computed | |
| power with the model-error rows | `707ecac` | report | grid (`chain_dummies.json` `gate`), item 14 | gate .000-.097 per test and form, all «not informative» | |
| S_gov noise m = 16 as a limitation | `707ecac` | report, statement | item 14, B above | stated | |
| item i «variants disagree» | `164d529` | report per item i; variants (ii) per `707ecac` | step E | run in step E | |

No row is now class (i) or in the report and not computed, except «variants disagree», which step E computes.

## Variants, class (ii), run once (2026-11-05). After the primary test
**Run.** `venv/bin/python scripts/sentiment_chain.py --series-dir logs/series_v1 --out logs/chain_v1/chain_test_variants.json --variants`, at `417c7cd` (code of `df791b2`; `sentiment_chain.py` unchanged since `460081e`), clean, on the series of `335f6be`; 2026-11-05 17:51:08-17:51:10, exit 0; integrity manifest 9 of 9. Reads `series_summary.json` and the series files of `logs/series_v1` only: no `seed_scores.npz`, no `fold_scores.npz`, no α series. The primary, recomputed in the same run, equals `chain_test.json` (p, C7, outcome). Output `logs/chain_v1/chain_test_variants.json` (not in git), SHA-256 `2155150e148b0f3c7fa5a861f3734ab952083410e9fd11159866026bb8b5c23c`; `chain_test.json` unchanged.

**Size-controlled variants** (item 14, «Variants»; Holm-4 outcome and sign of C7; primary: `nothing`, C7_P1 +, C7_P2 -):

| variant | Holm-4 outcome | P1 / P2 / D / chain p | C7_P1, C7_P2 | signs | disagrees |
|---|---|---|---|---|---|
| `ru_only` | nothing | .0304 / .6152 / .627 / .6152 | 0.081, 0.181 | +, + | **yes: sign of C7_P2** |
| `no_coordinated` | nothing | .1718 / .6142 / .2408 / .6142 | 0.174, -0.164 | +, - | no |
| `no_charity` | nothing | .1554 / .6648 / .1906 / .6648 | 0.168, -0.206 | +, - | no |
| `host:blogger` | nothing | .0982 / .5358 / .2478 / .5358 | 0.178, -0.685 | +, - | no |
| `host:news` | nothing | .2186 / .8432 / .7258 / .8432 | 0.178, -0.063 | +, - | no |
| floor | nothing | .1376 / .7752 / .2438 / .7752 | 0.178, -0.306 | +, - | no |
| equal weights | nothing | .7326 / .38 / .5068 / .7326 | 0.108, -0.219 | +, - | no |
| channel FE | nothing | .2596 / .961 / .4302 / .961 | 0.113, -0.133 | +, - | no |

**Variants disagree** (8 checked, 0 undefined, 0 missing): `deconvolution:ru_only`, sign of C7_P2. By the approved wording (`27a0c2e`, `88666fd`): «The primary result stands as reported; the claim is fragile.», the variant named.

**Not size-controlled or descriptive:** `gov_three_bodies` (not size-controlled): `only_P1` (Holm-4 P1 rejected, P1 p .0108, P2 .6768, D .9638), C7 0.004, -0.027, no downgrade; `hard_threshold` (descriptive): `nothing`, P1 .1514, P2 .8652, D .5294, C7 0.131, 0.034. **`host:government`: not testable** (S_mass empty in 260 periods).

## Checks of the variants output; ADF/KPSS (audit item 3) fixed before it runs (2026-11-05). After the primary test and the variants
**1. ru_only against the primary, C7_P2.** Primary -0.181125 (SE 0.558243, t -0.324); `ru_only` +0.180758 (SE 0.567425, t +0.319). The magnitudes differ in the fourth decimal and the SEs differ; they agree to three decimals only, so no trace was required. The two read different files (`deconvolution.parquet` `026899b1...`, `deconvolution_ru_only.parquet` `aa7a8e37...`), and `ru_only` differs from the primary on all 274 days of every layer.

**2. C7 by variant** (C7, SE, t; descriptive): primary P1 +0.173976 (0.086334, +2.015), P2 -0.181125 (0.558243, -0.324); `hard_threshold` +0.130634 (0.067667, +1.931), +0.034257 (0.582558, +0.059); floor +0.178143 (0.086816, +2.052), -0.306348 (0.559566, -0.547); equal weights +0.107595 (0.165236, +0.651), -0.218685 (0.321735, -0.680); channel FE +0.112845 (0.077106, +1.463), -0.132651 (0.510058, -0.260); `ru_only` +0.080941 (0.070111, +1.154), +0.180758 (0.567425, +0.319); `gov_three_bodies` +0.003803 (0.006121, +0.621), -0.027108 (0.480964, -0.056); `no_coordinated` +0.173806 (0.086339, +2.013), -0.163565 (0.560003, -0.292); `no_charity` +0.167543 (0.083338, +2.010), -0.205971 (0.553294, -0.372); `host:blogger` +0.178277 (0.088557, +2.013), -0.684649 (0.425959, -1.607); `host:news` +0.177662 (0.085984, +2.066), -0.063270 (0.796147, -0.079). **Days differing from the primary deconvolution series, government / blogger / mass:** floor 2 / 0 / 1; `no_coordinated` 0 / 0 / 28; `no_charity` 131 / 0 / 0; `gov_three_bodies` 274 / 0 / 0; `host:blogger`, `host:news`, `host:government` 0 / 0 / 274; `ru_only`, equal weights, channel FE and `hard_threshold` 274 / 274 / 274. The three values near 0.178 are 0.178143, 0.178277 and 0.177662: not equal. C7_P1 moves in the host variants, which change only the mass layer, because the P1 equation (S_blog) holds lags 1–7 of S_mass as controls (`chain_tests`: «лаги S_mass — контроли»); `no_coordinated` changes 28 mass days and moves it by 0.0002. **No variant is built on top of another:** in `build_all` the floor series is `floor_variant(deconvolution_series(docs))`, equal weights and channel FE start from all documents, and each subset from `docs[keep]`.

**3. host:government:** 256 empty mass days (no documents) plus 4 mass days with documents and a - b <= `GAP_MIN` (empty by the degeneracy guard) = 260 periods with S_mass not finite.

**4. Ljung-Box order.** `chain_addon.json` was written at 2026-11-05 17:47:05, after `df791b2` (committed 17:46:58). No code computing Ljung-Box ran on the real series before it: no smoke run of the add-on on real data; its tests use synthetic series; the build, the primary run and the variants run compute no Ljung-Box.

**5. Audit item 16.** «AC1 relevance 0.703» is relevance: «relevance Gwet AC1 | 300 | 0.703 | [0.619, 0.782]», recorded in `20d913a` (2026-10-29). `logs/agreement_v13/agreement_kappa.json` holds `relevance_ac1` only; **Krippendorff's α and AC1 for sentiment are not computed.**

**gov_three_bodies.** Item 14: «`gov_three_bodies` is stated as not size-controlled». Its `only_P1` (Holm-4 P1 rejected, P1 p .0108) is reported descriptively and **does not count toward fragility**: «variants disagree» checks the size-controlled variants only.

**ADF/KPSS, audit item 3, as recorded.** `a09bfe6`: «`sentiment_estimate.stationarity` exists with a verdict (`stationary`, `unit_root`, `inconclusive`) ... Run on the three deconvolution series only after the amendment is final. Reaction fixed now: **the primary does not change.** Any verdict other than `stationary` on any series adds a Toda-Yamamoto variant (8 lags, the first 7 tested), reported next to the primary, labelled not size-controlled. Rejected: differencing on the verdict, a pretest that changes the estimand.» The function (`scripts/sentiment_estimate.py`, `5c8b6fd`, test E8): ADF with a constant, lag by AIC (statsmodels default maximum 12*(n/100)^¼, 15 at n = 274); KPSS with a constant, bandwidth `auto`; level `ALPHA` = 0.05; verdict `stationary` if ADF rejects and KPSS does not, `unit_root` if KPSS rejects and ADF does not, `inconclusive` if both or neither reject.

| ADF rejects (unit root) | KPSS rejects (stationarity) | verdict | reaction |
|---|---|---|---|
| yes | no | `stationary` | none |
| no | yes | `unit_root` | Toda-Yamamoto variant |
| yes | yes | `inconclusive` | Toda-Yamamoto variant |
| no | no | `inconclusive` | Toda-Yamamoto variant |

**Fixed now, where the record leaves it open, toward triggering the reaction:**
- **Series:** S_gov, S_blog and S_mass of `logs/series_v1/deconvolution.parquet` (`026899b1...`), all 274 days as built, not deseasonalised: the record names the series, and the chain test uses them as they are.
- **Deterministic terms: a constant, no trend,** as the function: the primary regression has no trend, and a trend term would let a trending series pass both tests as trend-stationary, so the constant alone is the option more likely to trigger.
- **ADF lag: AIC, as the function and so the record.** Not changed, because the record names the function; a fixed long lag would lower ADF power and trigger more often, which is stated here as the alternative not taken.
- **«Any series»:** the reaction is triggered if any of the three verdicts is not `stationary`.
- **KPSS p outside the statsmodels table** is reported at the bound with `p_bounded`; the verdict uses that p.
- The reaction itself (the Toda-Yamamoto variant) is not run in this step.

## ADF/KPSS run once (audit item 3, class (ii); author, 2026-11-05)
**Run.** `venv/bin/python scripts/stationarity_check.py --series-dir logs/series_v1 --out logs/chain_v1/stationarity.json`, code `b387374` (clean), on `deconvolution.parquet` (`026899b1...`) of `335f6be`; 2026-11-05 18:06:41-18:06:42, exit 0; integrity manifest 9 of 9. Output `logs/chain_v1/stationarity.json` (not in git), SHA-256 `7445fb57f5169b5b6684157e1fb6ef8f726430db0ca2ded3b0bd5dffb086e3f5`. 274 days each.

| series | ADF stat, p (lags by AIC) | ADF rejects | KPSS stat, p (bandwidth) | KPSS rejects | verdict |
|---|---|---|---|---|---|
| S_gov | -4.495, .0002 (7) | yes | 1.255, <= .01 at the table bound (5) | yes | `inconclusive` |
| S_blog | -3.636, .0051 (15) | yes | 0.876, <= .01 at the table bound (3) | yes | `inconclusive` |
| S_mass | -2.463, .1247 (14) | no | 0.429, .0646 (3) | no | `inconclusive` |

**Reaction triggered** (no series `stationary`): by `a09bfe6` item 3 a Toda-Yamamoto variant (8 lags, the first 7 tested) is added next to the primary, labelled not size-controlled; the primary does not change. **The variant was not run in this step.**

## Stationarity mapping; the Toda-Yamamoto variant fixed before it runs (2026-11-05). After the primary test
**Mapping of the two tests (function `sentiment_estimate.stationarity`, `5c8b6fd`, 2026-10-13):** `verdict = ("stationary" if adf_rejects and not kpss_rejects else "unit_root" if kpss_rejects and not adf_rejects else "inconclusive")`, at `ALPHA` = 0.05. The rule of `a09bfe6` (2026-11-01): «Any verdict other than `stationary` on any series adds a Toda-Yamamoto variant», so **`inconclusive` counts as not stationary.** Both were fixed before any series existed.
- **The audit request** (2026-10-31): «Stationarity: ADF and KPSS per series, run only after the amendment is final, with a reaction fixed now if they disagree (for example a Toda-Yamamoto robustness variant).» **The recorded rule changed that wording:** the two tests disagree exactly in the `inconclusive` cases (both reject, or neither rejects); the rule also triggers when they agree on a unit root (`unit_root`). It is broader than the request. All three series here are `inconclusive`, so the reaction is triggered under either wording.

**Toda-Yamamoto variant, as recorded:** «a Toda-Yamamoto variant (8 lags, the first 7 tested), reported next to the primary, labelled not size-controlled» (`a09bfe6` item 3). Nothing else is recorded. **Fixed now, so that the variant differs from the primary only by the extra lag:**
- the primary's equations: P1 (lags of S_gov in the S_blog equation, lags of S_mass as controls), P2 (lags of S_blog in the S_mass equation), D (lags of S_gov in the S_mass equation); chain by IUT, `p_chain` = the larger of the P1 and P2 p;
- regressors: a constant, **lags 1-8 of all three series, own lags included**, and the primary's six day-of-week dummies (`calendar_exog`); 274 - 8 = 266 rows, 31 regressors;
- statistic: the primary's, **max |t| over lags 1-7 of the tested regressor**, HC3 covariance, simulated critical value and p from the same 5,000 Z (`Z_SEED`); the eighth lag is not tested;
- decisions: Holm-4 over {chain, D, P1, P2}, the production `family_decisions`; no CBB, no TOST, no placebo;
- **not size-controlled** (never simulated in the grid), so it is reported next to the primary and, by item 14 («A different outcome under Holm-4 or a different sign of C7 in a size-controlled variant, or in a seed variant, makes the claim fragile»), **does not count toward fragility.**
- Check before it is used: with 7 lags in place of 8 the same code must reproduce the primary's P1, P2 and D (statistic and p) exactly.

## Toda-Yamamoto variant run once; persistence, post hoc (2026-11-05)
**2. Run.** `venv/bin/python scripts/chain_ty.py --series-dir logs/series_v1 --chain logs/chain_v1/chain_test.json --out logs/chain_v1/chain_ty.json`, code `2a1870b` (clean), on `deconvolution.parquet` (`026899b1...`) of `335f6be`; 2026-11-05 18:18:41-18:18:42, exit 0; integrity manifest 9 of 9. Check passed: with 7 lags the same code reproduced the primary P1, P2, D and chain exactly. Output `logs/chain_v1/chain_ty.json` (not in git), SHA-256 `52cf583a08ddf36e9b515a6e33480e93480c2cfe402ffd803915e34b5270313f`. 266 rows, 31 regressors. **Not size-controlled; does not count toward fragility.**

| test | max \|t\| over lags 1-7 | p | Holm-4 | primary p | differs from the primary |
|---|---|---|---|---|---|
| P1 | 2.050 | .2310 | not rejected | .1704 | no |
| P2 | 1.527 | .5864 | not rejected | .6162 | no |
| D | 1.894 | .3110 | not rejected | .2444 | no |
| chain (IUT) | - | .5864 | not rejected | .6162 | no |

Holm-4 outcome `nothing`, as the primary: «The chain was not detected. This is not evidence of absence.»

**3. Post hoc, descriptive, no decision.**
- **ρ in the grid's AR cells is error autocorrelation:** AR(1) errors ν and u in the S_blog and S_mass equations of the DGP (`am.dgp_ar`: `ar_errors(n, 0.18, ρ)`, `ar_errors(n, 0.15, ρ)`), ρ ∈ {0.2, 0.5, 0.8}, innovation SD scaled so the stationary error SD stays. On the real residuals this is what Ljung-Box (no flag) and Breusch-Godfrey (p >= .320) address.
- **Persistence of the latent series in the grid's DGP** (`t.dgp_chain`, own-lag coefficients before clipping and inputs): S_gov AR(1) 0.6 in every cell; S_blog own lag 0.3 (base), and with AR(1) errors the implied own-lag sum 0.3 + ρ - 0.3ρ: 0.44, 0.65, 0.86 at ρ = 0.2, 0.5, 0.8; S_mass no own lag (base 0), with AR(1) errors ρ: 0.2, 0.5, 0.8.
- **Real series, AR(7) with a constant and the six dummies, sum of the own-lag coefficients:** S_gov 0.379, S_blog 0.376, S_mass 0.381.
- **No real series is more persistent than the most persistent latent process the grid simulated in its layer** (S_gov 0.6; S_blog up to 0.86; S_mass up to 0.8). Limit of the comparison: the grid stored no persistence of its simulated observed series, and estimation noise in a deconvolution series lowers its measured persistence, so the real observed sums are set against latent values.

## Correction to the persistence comparison; like-for-like simulation fixed before it runs (2026-11-05)
**Correction to point 3 of the record above.** «No real series is more persistent than the most persistent latent process the grid simulated in its layer» is not shown. The observed persistence of the real series (own-lag sums 0.379, 0.376, 0.381) is below the latent persistence the grid simulated in each layer's covering cells. Because estimation noise attenuates observed persistence, this does not establish that the latent persistence of the real series lies within the grid's range. In the base cells the latent persistence of S_mass is 0; only the AR cells reach 0.381.

**Like-for-like, descriptive, post hoc, no decision; fixed before running.** The observed series are simulated exactly as the grid builds them (`_chain_dummies_mc.scenario_series`: document noise, sentiment draws or model-error pools, deconvolution, primary mapping A; the real inputs `_chain_amend_mc.real_inputs`, T = 274), and for each replication and layer the own-lag sum of an AR(7) with a constant and the primary's six dummies (`_chain_dummies_mc.primary_exog(274)`) is computed by the same function as for the real series (`chain_ty.own_lag_sums`).
- **Cells:** configurations `N0` (no effect) and `P` (A1 0.35, B2 0.20, G 0.25), form L1, scenarios `base`, `ar02`, `ar05`, `ar08`, `model_cv` (out-of-fold lower bound) and `model_check` (check lower bound): 12 grid cells.
- **Replications and seeds:** 200 per cell, the grid's seeds 9000-9199.
- **Reported:** per cell and layer the median, 5th and 95th percentiles of the own-lag sum, next to the real values (S_gov 0.379, S_blog 0.376, S_mass 0.381).

## Like-for-like persistence, run once (2026-11-05). Descriptive, post hoc, no decision
**Run.** `venv/bin/python tests/_persistence_mc.py run`, code `8572311` (clean), 2026-11-05 20:09:35-20:10:14; 12 cells x 200 replications, seeds 9000-9199. Output `logs/estimation_mc/persistence_observed.json` (not in git), SHA-256 `cf7aea40fe2f76408b87043d1c7c96d47d21e3f1608374e4a8921750a753256a`.

**Own-lag sum of an AR(7) with the primary's dummies, observed series, median [5th, 95th percentile]:**

| cell | S_gov | S_blog | S_mass |
|---|---|---|---|
| N0 base | .399 [.215, .570] | .244 [.039, .405] | .083 [-.195, .285] |
| N0 AR 0.2 | .399 [.215, .570] | .378 [.205, .508] | .181 [-.072, .350] |
| N0 AR 0.5 | .399 [.215, .570] | .572 [.449, .672] | .365 [.155, .507] |
| N0 AR 0.8 | .399 [.215, .570] | .782 [.698, .849] | .618 [.457, .728] |
| N0 out-of-fold lower | .115 [-.167, .335] | .040 [-.221, .289] | .004 [-.287, .237] |
| N0 check lower | .157 [-.106, .378] | .154 [-.101, .347] | .050 [-.249, .291] |
| P base | .399 [.215, .570] | .392 [.187, .525] | .168 [-.062, .360] |
| P AR 0.2 | .399 [.215, .570] | .460 [.283, .583] | .250 [.017, .423] |
| P AR 0.5 | .399 [.215, .570] | .593 [.466, .695] | .411 [.214, .545] |
| P AR 0.8 | .399 [.215, .570] | .776 [.675, .847] | .639 [.478, .729] |
| P out-of-fold lower | .115 [-.167, .335] | .122 [-.149, .373] | .037 [-.260, .274] |
| P check lower | .157 [-.106, .378] | .294 [.067, .459] | .102 [-.174, .348] |
| **real** | **.379** | **.376** | **.381** |

**Reading, descriptive only.**
- S_gov (.379) lies inside the 5-95 % band of the base and AR cells and above the 95th percentile of both model-error lower bounds (.335 out-of-fold; .378 check, by .001).
- S_blog (.376) lies inside the band of the base, AR 0.2 and check cells and above the 95th percentile of the out-of-fold cells (.289 N0, .373 P).
- **S_mass (.381) lies above the 95th percentile of the base cells (.285 N0, .360 P) and of both lower bounds (.237-.348); it is inside the band only in the AR cells (P from ρ = 0.2, N0 from ρ = 0.5).**
- The grid did not simulate model error together with AR errors, so no cell combines the observed persistence of the real S_mass with the measured model error. Size held in the AR cells (at most .058); whether it holds in that combination is not measured.

## Audit item 6 (channels entering mid-window), fixed before it runs (2026-11-05). Class (ii), after the primary test
**As recorded (`a09bfe6`, item 6):** «Measured on document counts only, by layer and channel» - mass-layer channels with first and last day: @atamekenbusiness 2026-02-05 to 2026-08-31 (11,291 documents); @ForbesKaz 2026-04-28 to 2026-08-31 (174); @ulysmediatg 2026-07-24 to 2026-08-31 (5,333); @tv24kz_rus / @tv24kz_kaz 2026-05-10 / 05-14 to 2026-05-26 (74 / 101); @qazaqstantv 2026-08-29 (1); @manualanomics 2025-12-01 to 2026-05-25 (159). «These 7 hold 17,133 of 211,742 mass documents (8.1 %). In the blogger and government layers every channel starts by 2025-12-04 and ends after 2026-08-26. Variants: fixed panel (mass without these 7); step dummies at the three substantial entries. Bai-Perron on the real series, diagnostic only. **Reaction:** a detected break changes nothing in the primary; it is reported, and if it coincides with a listed entry date it is named as such.» Neither variant was simulated in the grid.

**Fixed now, where the record leaves it open:**
- **Source of the dates:** the table of `a09bfe6` item 6 (first and last day of each channel's documents in v5). The fixed panel is checked against it: the documents removed must number 17,133.
- **Fixed panel:** the deconvolution series built, with the production functions, on all documents except mass documents of the seven channels; government and blogger unchanged; S_gov carried as in the build. The documents are assembled exactly as the build of `335f6be` (same inputs, scores from the pinned checkout); the full-set series must reproduce `deconvolution.parquet` exactly, or nothing is computed. Then the primary test (`run_chain`, dummies, CBB) on it.
- **«The three substantial entries»:** the record does not name them. **Fixed: the three channels that enter after the window starts and stay to its end** (a step rather than a pulse): @atamekenbusiness 2026-02-05, @ForbesKaz 2026-04-28, @ulysmediatg 2026-07-24. @tv24kz_* leave on 2026-05-26 and @qazaqstantv has one document; the dummy is a step, so a channel that leaves is not a step.
- **Step-dummy variant:** the primary series and regression with three step dummies added to the six day-of-week dummies, each 1 from its entry date on; the primary statistic, Holm-4 decisions and C7 signs (`path_details`).
- **Both variants: not size-controlled** (never simulated); reported next to the primary; by item 14 they do not count toward fragility.
- **Bai-Perron, diagnostic only:** each of the three primary deconvolution series (S_gov, S_blog, S_mass), breaks in the mean (constant only, no regressors), the series as built; trimming 0.15 (minimum segment ⌊0.15 * 274⌋ = 41 days); at most 5 breaks; global minimisation of the sum of squared residuals by dynamic programming (Bai and Perron 2003); **number of breaks by BIC** (Yao 1988; penalty (2m + 1) * ln T / T on ln(SSR/T)), the criterion that admits more breaks than LWZ, so the reaction is more likely to be triggered. A break is dated by the first day of the new regime.
- **«Coincides with a listed entry date»:** the first day of a new regime lies within 7 days (the lag range) of a listed entry date after the window start: 2026-02-05, 2026-04-28, 2026-05-10, 2026-05-14, 2026-07-24, 2026-08-29. The reaction is «named as such»; nothing else changes.

## Audit item 6 run once (2026-11-05). Class (ii)
**Run.** `venv/bin/python scripts/channel_entry.py --series-dir logs/series_v1 --scores ~/Projects/diss/cv_pinned/data/filtered/all_documents_v5_sentiment_v1.parquet --out logs/chain_v1/channel_entry.json`, code `8d0df7e` (clean), 2026-11-05 20:16:50-20:16:55, exit 0; integrity manifest 9 of 9. The full-set series reproduced `deconvolution.parquet` exactly; the fixed panel removed 17,133 documents, as recorded. Output `logs/chain_v1/channel_entry.json` (not in git), SHA-256 `76fe755eaf658aae2d13e543aa8737ce75a4eddd853c04915c72818e83107a45`.

**Variants (item 14, «Variants»): both not size-controlled; neither counts toward fragility.**

| variant | Holm-4 outcome | P1 / P2 / D / chain p | C7_P1, C7_P2 | signs | as the primary |
|---|---|---|---|---|---|
| fixed panel (mass without the seven channels; 267 rows; no empty day) | nothing | .1626 / .4988 / .5702 / .4988 | 0.171097, -0.144186 | +, - | yes |
| step dummies at 2026-02-05, 04-28, 07-24 (31 regressors) | nothing | .3228 / .5396 / .2834 / .5396 | 0.128479, -0.176373 | +, - | yes |

**Bai-Perron, diagnostic only** (breaks in the mean, minimum segment 41 days, at most 5, BIC):

| series | breaks by BIC | first day of the new regime | within 7 days of a listed entry date |
|---|---|---|---|
| S_gov | 1 | 2026-05-12 | **yes: 2026-05-10 and 2026-05-14** |
| S_blog | 1 | 2026-04-20 | no (2026-04-28 is 8 days later) |
| S_mass | 0 | - | - |

**Reaction:** the S_gov break is **named as coinciding with the listed entry dates 2026-05-10 and 2026-05-14** (@tv24kz_rus and @tv24kz_kaz). As recorded, nothing else changes. Stated as fact, without a reading: the listed channels are mass-layer channels, and the break is in the government series, whose channels all start by 2025-12-04; the coincidence is one of dates.

## Persistence in item 14; item 6 entries; the S_gov break (2026-11-05). After the primary test
**a. Seeds of the persistence simulation.** Fixed before running: 9000-9199. These are the first 200 of the grid's seeds (the grid runs 9000-9999, `SEED0` = 9000, 1,000 replications per cell), not a separate set; with 200 replications per cell the distributions differ from a 1,000-seed run only by Monte Carlo error.

**Item 14, appended correction: scope of the size result (persistence).** Size is a property of the null cells, so the comparison is given for `N0` first, on the observed scale (own-lag sum of an AR(7) with the primary's dummies; 200 replications per cell): the real S_mass (.381) lies above the 95th percentile of the base cells (.285) and of both model-error lower bounds (out-of-fold .237, check .291), and inside the simulated range only in the AR-error cells, which carry no model error; the real S_blog (.376) lies inside the base cells (95th percentile .405) but above both lower bounds (out-of-fold .289, check .347); the real S_gov (.379) lies inside the base cells (.570) but above both lower bounds (out-of-fold .335, check .378). **Model error combined with autocorrelated errors was not simulated, so under measured error the size result does not formally cover series as persistent as the real ones, in all three layers, S_mass most clearly.** The same holds for the power cells behind the gate (`P`, out-of-fold and check): they are less persistent than the real series under measured error, and how that changes power is not measured. No residual autocorrelation was detected on the real residuals (Ljung-Box raised no flag; Breusch-Godfrey p >= .320), which is consistent with the seven own lags absorbing this persistence; non-rejection does not show that it is absent. **Dissertation item, class (iii), not run now:** size and power in cells that combine model error with autocorrelated errors.

**b. Item 6, «the three substantial entries».** The record names no channels or dates for them: `a09bfe6` item 6 says only «step dummies at the three substantial entries», next to its table of first and last days (source: document counts in v5). The rule «entries that remain to the end of the window» (2026-02-05, 2026-04-28, 2026-07-24) and the exclusion of the tv24 entries (2026-05-10, 2026-05-14; both leave on 2026-05-26) were fixed in `8d0df7e` before the run (20:16:50).

**c. The S_gov break at 2026-05-12.** Named as the reaction requires: within 7 days of the listed entry dates 2026-05-10 and 2026-05-14. **The entering channels (@tv24kz_rus, @tv24kz_kaz) belong to the mass layer, so their entry does not change which documents form S_gov; the coincidence is in the calendar only.**

## Audit items 4 and 8: variants fixed before they run (2026-11-05). Class (ii)
**Item 4, as recorded (`a09bfe6`):** «(ii) variants: day of week plus official holidays of Kazakhstan; plus event dummies. The list of events (National Bank base-rate decisions, other official announcements) is taken from primary sources and committed before any series exists». The amendment, final (`707ecac`): «Variants. They inherit the dummies.» The event list is `docs/EVENT_LIST_2026-11-02.json` as final (inclusion rule: decision 4 of 2026-11-03; the three §E events stay out, as recorded). **Fixed now:**
- **Two nested variants, as the record words them:** 4a = the primary (six day-of-week dummies) plus a holiday dummy; 4b = 4a plus event dummies.
- **Holiday dummy:** 1 on each official holiday and each transferred day off in the window, from the event list: 2025-12-16; 2026-01-01, 01-02, 01-07, 03-08, 03-09, 03-21, 03-22, 03-23, 03-24, 03-25, 05-01, 05-07, 05-09, 05-11, 05-27, 07-06 (17 days; Constitution Day is not a holiday in 2026). One column; same day only, because a holiday is a calendar state of that day.
- **Event dummies, one column per category:** National Bank base-rate decisions by announcement date (2026-01-23, 03-06, 04-24, 06-05, 07-24; the 2025-11-28 announcement lies before the window and its effective date is not a news event) and inflation releases of the Bureau of National Statistics (2025-12-01, 2026-01-05, 02-02, 03-02, 04-01, 05-04, 06-01, 07-01, 08-03). **Window: the day of the announcement and the next day** (`Event(first, last)` of `sentiment_estimate`, inclusive), because the series are daily by local day and discussion of a release published during the day continues into the next; a longer window would overlap the lag structure of the test.
- **Columns without a regression row are dropped and listed:** the regression rows start on the eighth day (2025-12-08), so the 2025-12-01 release (window 12-01-12-02) enters no row and is dropped from the inflation column, not the column itself.
- Statistic, Z and decisions as the primary (`chain_tests`, Holm-4, C7 signs from `path_details`); no CBB. **Not size-controlled** (never simulated); reported next to the primary; does not count toward fragility (item 14).

**Item 8, as recorded (`a09bfe6`):** «Channels: @zakonkz 32.1 % and @qumash_kz 26.9 % of the mass layer, then @Zanamiviehali 9.4 %, @tengri_live 6.0 %. **The composition moves:** @zakonkz falls from 44.2 % in December to 21.4 % in August. ... (ii) variants: equal channel weights; S demeaned within channel ...; leave-one-out of @zakonkz and of @qumash_kz.» **The layer the record names is the mass layer.** Measured now (document counts, v5): @zakonkz 67,880 documents, all in the mass layer (32.06 % of 211,742; 0 in blogger and government); @qumash_kz 56,966, all in the mass layer (26.90 %; 0 elsewhere). So removing each channel's mass-layer documents removes all of its documents. **Fixed now:**
- **Two variants:** without @zakonkz; without @qumash_kz. Each rebuilt from the inputs of the `335f6be` build with the production functions (`deconvolution_series`, `carry_forward`), then the primary test (`run_chain`, dummies, CBB).
- **Check first:** the rebuild on all documents must reproduce `deconvolution.parquet` exactly, or nothing is computed; the documents removed must equal the counts above.
- **Not size-controlled** (never simulated); reported next to the primary; does not count toward fragility.

## Audit items 4 and 8 run once (2026-11-05). Class (ii)
**Run.** `venv/bin/python scripts/class2_variants.py --series-dir logs/series_v1 --scores ~/Projects/diss/cv_pinned/data/filtered/all_documents_v5_sentiment_v1.parquet --out logs/chain_v1/class2_variants.json`, code `2379805` (clean), 2026-11-05 20:34:10-20:34:15, exit 0; integrity manifest 9 of 9. The rebuild on all documents reproduced `deconvolution.parquet` exactly; the documents removed equal the recorded counts. Dropped as recorded: the inflation release of 2025-12-01 (no regression row). Output `logs/chain_v1/class2_variants.json` (not in git), SHA-256 `c55c109067923ad652ae2890b0456f3411daef34745a3e404b4dd6710a3a70d9`.

**Variants (item 14, «Variants»): all not size-controlled; none counts toward fragility.**

| variant | regressors / rows | Holm-4 outcome | P1 / P2 / D / chain p | C7_P1, C7_P2 | signs | as the primary |
|---|---|---|---|---|---|---|
| 4a: holidays | 29 / 267 | nothing | .1702 / .8252 / .4666 / .8252 | 0.147641, -0.032185 | +, - | yes |
| 4b: holidays, base-rate and inflation events | 31 / 267 | nothing | .1494 / .8402 / .4422 / .8402 | 0.133728, -0.097487 | +, - | yes |
| 8: without @zakonkz (67,880 removed) | 28 / 267 | nothing | .0732 / .6734 / .3272 / .6734 | 0.184110, -0.216716 | +, - | yes |
| 8: without @qumash_kz (56,966 removed) | 28 / 267 | nothing | .1750 / .5794 / .2574 / .5794 | 0.169383, -0.333911 | +, - | yes |

No empty day in either leave-one-out series.

## Item 6 entries table; class (ii) checklist; audit item 16 fixed before it is computed (2026-11-06)
**1. Item 6: the entry table of `a09bfe6` (source: first and last day of each mass-layer channel's documents in v5), next to the step rule fixed in `8d0df7e`.**

| first day | last day | channel | documents | step dummy |
|---|---|---|---|---|
| 2025-12-01 | 2026-05-25 | @manualanomics | 159 | no: present from the window start, leaves |
| 2026-02-05 | 2026-08-31 | @atamekenbusiness | 11,291 | **yes** (enters, stays to the end) |
| 2026-04-28 | 2026-08-31 | @ForbesKaz | 174 | **yes** (enters, stays to the end) |
| 2026-05-10 | 2026-05-26 | @tv24kz_rus | 74 | no: enters, leaves on 2026-05-26 |
| 2026-05-14 | 2026-05-26 | @tv24kz_kaz | 101 | no: enters, leaves on 2026-05-26 |
| 2026-07-24 | 2026-08-31 | @ulysmediatg | 5,333 | **yes** (enters, stays to the end) |
| 2026-08-29 | 2026-08-29 | @qazaqstantv | 1 | no: one document |

The rule «the three channels that enter after the window starts and stay to its end» excludes the two tv24 entries (2026-05-10, 2026-05-14), which left on 2026-05-26; it was fixed before the run.

**2. Class (ii) checklist, no runs.** Closed until the disagreement review ends (2026-11-10): `~/Projects/mac_logs/seeds_e484b7b/seed_scores.npz` and `~/Projects/mac_logs/folds_e484b7b/fold_scores.npz`.

| requirement | record | status | inputs | run time |
|---|---|---|---|---|
| item 3: ADF/KPSS, reaction «a Toda-Yamamoto variant» | `a09bfe6`; `85a6abc`, `c19e853` | done: `stationarity.json` `7445fb57...`; `chain_ty.json` `52cf583a...` | series | seconds |
| item 4: «official holidays ... plus event dummies» | `a09bfe6`; `2379805` | done: `class2_variants.json` `c55c1090...` | series, event list | seconds |
| item 5: lead placebo, reverse directions | `a09bfe6`; item i `164d529` | done: `chain_test.json` `21006f44...` | series | seconds |
| item 5: «the same test on the off-topic series» | `a09bfe6`; decision 2 of 2026-11-03; `54b8554` | done: `chain_test.json` (`offtopic`); calibrations `offtopic_calibration.json` `f4d9bc6c...`, `offtopic_calibration_applied.json` `375c859a...` | series | seconds |
| item 6: fixed panel, step dummies, Bai-Perron | `a09bfe6`; `8d0df7e` | done: `channel_entry.json` `76fe755e...` | v5, relevance v1, scores (pinned checkout) | seconds |
| item 8: equal weights, channel FE | `a09bfe6`; `7add5c7`, `89c9431` | done: `chain_test_variants.json` `2155150e...` | series | seconds |
| item 8: leave-one-out of @zakonkz and @qumash_kz | `a09bfe6`; `2379805` | done: `class2_variants.json` `c55c1090...` | v5, relevance v1, scores | seconds |
| item 9: a - b floor | `a09bfe6`; `1c8f519` | done: `chain_test_variants.json` | series | seconds |
| item 10: «sentiment error does not depend on p», a statement | `a09bfe6` | for the article; not a run | - | - |
| item 12: C7 tests | `a09bfe6`; `707ecac` | done: `chain_addon.json` `82d4ed4a...` | series | seconds |
| item 13: TOST at 0.20 with the false-pass table | `707ecac`; `4824bca` | done: `chain_test.json`; table in item 14 | series, grid | seconds |
| item 16: «Not coded: Krippendorff's α, AC1 for sentiment» | `a09bfe6` | **not done** (point 3 below) | frozen agreement labels only | seconds |
| subset variants (`ru_only`, `gov_three_bodies`, `no_coordinated`, `no_charity`, `host:*`), `hard_threshold` | `59ffeda`, `bfd3947` | done: `chain_test_variants.json` | series | seconds |
| `weekly` series | `249ed16`; `59ffeda`: «The recorded chain test is not defined for it» | built (`weekly.parquet` `681138b6...`); no test recorded, so none to run | - | - |
| α series, robustness: «`logs/series_v1_alpha` is the robustness variant» | `6649ac8`, `40dd993`, `59ffeda` | **not done** | α file from relevance v1 (`sentiment_series.py alpha`), build with `--relevance` α and the pinned scores, chain test | minutes |
| robustness by sentiment model: «The chain test is also run on scores from `mbert_ft` and `e5_lr`» (`--robustness`) | `f3b9c66` | **not done; code not written** (`sentiment_final.py --robustness`, tests first; the `e5_lr` v5 scoring path untested) | training labels and the CV setup of `e484b7b`; v5 | recorded estimates: `mbert_ft` final ~ 8 min, scoring ~ 1.25 h; `e5_lr` minutes; series and chain seconds |
| label «robust»: same sign of C7 in all size-controlled variants and significance in >= 2 of 3 models | `27a0c2e` point 7 | **not done**: needs the robustness models | the two robustness runs | seconds once they exist |
| seed variants: «Corpus scoring and the chain test on the seeds are class (ii), after the primary test» | `bfd3947` | **not done** | seed models `~/Projects/mac_logs/seeds_e484b7b/seed20261102`, `seed20261103` (not `seed_scores.npz`); v5; a scoring path for a seed model | ~ 28 min scoring per seed on MPS (the final model took 1,673 s); series and chain seconds |
| Breusch-Godfrey calibration | - | **no record** of a Breusch-Godfrey calibration; Breusch-Godfrey is descriptive (decision 8; `7add5c7`) | - | - |
| fold-model robustness | author, 2026-11-05 (`2e3a4d3` item 11) | a dissertation item, not class (ii) | fold models (`fold_scores.npz` stays closed) | - |

**3. Audit item 16, fixed before it is computed.** Recorded: «**Item 16. Partly, (ii).** Coded: κ, linear κ, AC1 for relevance only. Not coded: Krippendorff's α, AC1 for sentiment.» (`a09bfe6`). The agreement statistics (`5ef9665`, point 7): «sentiment κ and linear-weighted κ on documents both annotators labelled economic ... Unweighted on the sample ... 95 % percentile bootstrap: documents resampled, subsets recomputed, undefined resamples counted and excluded; B = 2000, seed **20261025**.» Recorded result: sentiment κ 0.594 [0.472, 0.701], n = 168 (`20d913a`). **Fixed now:**
- **Population:** the 168 documents of the recorded population (deadline prefix of 300) that both annotators labelled economic; labels -1, 0, +1; frozen author labels and the imported second-annotator labels, as `agreement_v13.run_compute` assembles them. Labels only; no model score is read; aggregates only.
- **Krippendorff's α, nominal metric,** two coders, no missing values: the counterpart of the recorded unweighted κ (it differs only by pooled marginals and the small-sample factor). An ordinal or interval α is not computed now.
- **Gwet's AC1, unweighted,** the code's `gwet_ac1`, categories -1, 0, +1.
- **Interval:** the recorded method, the same resamples as the recorded κ interval (resampling the 300, the both-economic subset recomputed, undefined counted and excluded, B = 2000, seed 20261025).
- **Check first:** the same code must reproduce the recorded sentiment κ and its interval exactly from `logs/agreement_v13/agreement_kappa.json`, or nothing is computed.

## Audit item 16 computed once (2026-11-06). Class (ii); labels only
**Run.** `venv/bin/python scripts/agreement_item16.py --out logs/agreement_v13/agreement_item16.json`, code `096bd61` (clean), 2026-11-06 11:39, exit 0. The recorded sentiment κ and its interval were reproduced exactly from the same population and resamples. No model score was read. Output `logs/agreement_v13/agreement_item16.json` (not in git), SHA-256 `b556a8c4d214a4f440e2bac32ea8b99f253b333c9d8c8015dd3ec14700b597ec`.

| sentiment, both economic (n = 168 of 300) | estimate | 95 % percentile bootstrap (B = 2000, seed 20261025) | undefined resamples |
|---|---|---|---|
| Cohen's κ, unweighted (recorded, reproduced) | 0.594 | [0.472, 0.701] | - |
| Krippendorff's α, nominal | 0.595 | [0.471, 0.701] | 0 |
| Gwet's AC1 | 0.698 | [0.610, 0.783] | 0 |

Descriptive; no rule uses them.

## Item 16 ordinal α; item 6 by size; weekly (2026-11-06)
**1. Item 16, Krippendorff's α with the ordinal metric: added after the nominal value (0.595) was seen.** Descriptive, next to the recorded linear-weighted κ 0.640. Sentiment is ordinal (-1, 0, +1). Metric: δ²(c, k) = (Σ_{g=c..k} n_g - (n_c + n_k)/2)² over the pooled category counts (Krippendorff's ordinal metric); two coders, no missing values; the same population (168 of 300) and the same resamples (B = 2000, seed 20261025). The nominal value stays the one fixed before computing. Code `scripts/agreement_item16.py --ordinal` (test K4: equal to a coincidence-matrix computation; with two categories equal to the nominal α).

**2. Item 6, the seven channels by documents:** @atamekenbusiness 11,291 (step); @ulysmediatg 5,333 (step); @ForbesKaz 174 (step); @manualanomics 159; @tv24kz_kaz 101; @tv24kz_rus 74; @qazaqstantv 1. The four channels without a step total 335; **none has more documents than @ForbesKaz**, so reading «substantial» by size gives the same three channels as reading it by persistence.

**3. Weekly series: built, not tested.** No test was pre-registered for it (`59ffeda`: «The recorded chain test is not defined for it»); none is defined.

## Item 16 ordinal α read; article results map; records for the open class (ii) steps; the α series fixed (2026-11-06)
**Item 16, ordinal α (added after the nominal value was seen; descriptive).** Run `venv/bin/python scripts/agreement_item16.py --ordinal --out logs/agreement_v13/agreement_item16_ordinal.json`, code `5782719` (clean); output SHA-256 `2fc2af9632e72a7d80586ebacfbb18d1772db6ca8cf2139171ed3ce53eea0dd4`. The nominal α (0.595 [0.471, 0.701]) reproduced. **Ordinal α 0.711 [0.610, 0.793]**, next to the recorded linear-weighted κ 0.640 [0.527, 0.735]; n = 168, the same resamples, 0 undefined.

**4. Article results map** (read only; `paper/` not edited). The manuscript sections hold headings only; no result is stated yet.

| what the article states | supplying output | step that produces it |
|---|---|---|
| `00_front.md` «[RESULT PENDING: abstract, written after the results exist]» | all outputs below | the paper build, after the word on the results |
| `06_results.md` «[RESULT PENDING: measurement quality, blind diagnostics, chain tests and the descriptive comparison ...]» | measurement quality: `agreement_kappa.json` (`20d913a`), `agreement_item16.json` `b556a8c4...`, `agreement_item16_ordinal.json` `2fc2af96...`, `agreement_model_check.json` `e8e7c47d...`, `_2.json` `84514d7b...`; chain tests: `chain_test.json` `21006f44...`, `chain_addon.json` `82d4ed4a...`, `chain_test_variants.json` `2155150e...`, `chain_ty.json` `52cf583a...`, `channel_entry.json` `76fe755e...`, `class2_variants.json` `c55c1090...`, `stationarity.json` `7445fb57...`; blind diagnostics: the item 7 diagnostics; **descriptive comparison: not computed** (5a) | the comparison: a new descriptive computation; the rest exists |
| `06_results.md` «[RESULT PENDING: discussion of the results, including limitations]» | item 14 text and its corrections; deviation table | the paper build |
| `06_results.md` «[RESULT PENDING: conclusion]» | as above | the paper build |
| S11 `estimation_mc/granger_procedures.json`: §4 «Granger tests with an omitted common driver» (Table III) | original `logs/estimation_mc/granger_procedures.json`, SHA-256 equal to the manifest (`91f5ed28...`); the tracked copy differs only by CRLF line endings | **update**: re-import the copies on the LF checkout (paper build; open item of 2026-10-30) |
| S11 `blogtest.json`: §4 «Choice of the blogger test» | original equal to the manifest (`e5367b4f...`) | **update**, as above |
| S11 `noise_grid.json`, `dilution.json`, `correction_point.json`, `correction_boot.json`: Appendix «Simulation details: ... noise, dilution and SIMEX» | originals equal to the manifest (`e5e52bcd...`, `01679001...`, `4661af98...`, `2e112f4c...`) | **update**, as above |
| S11 `estimand_boot.json`: §4 «Power of the government-blogger comparison» | original equal to the manifest (`5872c1fc...`) | **update**, as above |
| F2: 73 of 80 facts stale (the test label shows `collection.wave3_channels`, `collection.wave3_reached_start`, both 26) | **no value or display differs**; only the recorded source SHA-256 (line endings on the Mac) | **update**: rebuild `paper/facts.json` on the LF checkout, or hash sources with normalised line endings (open item of 2026-10-30) |
| G7: `paper/figures/chain.pdf`, `chain.png` - Fig. 1, the chain diagram, no numbers | `scripts/paper_figures.py build` | **update**: rebuild on the Mac |

No listed analysis is outside the approved outline (`paper/outline.md`: §4 keeps Granger, the comparison's power and the blogger test; noise, dilution and SIMEX move to the appendix), so no row reads «remove».

**5a. The descriptive comparison** (`docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md`, `8677fe7`, 2026-10-19): «**The comparison of effect sizes (C7_gov against C7_blog) is reported descriptively only.** Point estimate, CI and MDD80, the MDD on the true scale with the conversion stated (rule of 2026-10-14). The current grid figures are in the memo: OLS 0.92 proportional, 0.77 for a government advantage and 0.69 for a blogger advantage (linear); SIMEX 0.85-1.08. They are recomputed on the final series construction and the final relevance classifier.» **Not computed:** the production report holds C7 of P1 and P2, not the C7 of S_gov in the S_mass equation against C7 of S_blog, and the MDD80 has not been recomputed on the final construction.

**5b. Statements that depend on the disagreement review** (37 sentiment disagreements, due 2026-11-10; author's choice of 2026-10-29, `e674662`): the review's causes (as for wave 2) and **codebook v1.4** («v1.3 plus the open list ... and the clarifications from the review ... recorded with its commit when the primary annotator opens it»), so the appendix «Codebook version history» and any sentence on the outcome of the κ < 0.6 rule. Not dependent: «The final training labels of the manifest ... are not changed»; «The article names the instrument of the training labels (v1.3 ...) and of this agreement estimate (v1.3)»; «No new agreement estimate is part of this option.» Also blinding (`88666fd` record): «No per-document score is shown to the author until the disagreement review is done (by 2026-11-10)», so no per-document example with a model score before then.

**6. Records for the open class (ii) steps.**
- **Model robustness (`f3b9c66`):** «The chain test is also run on scores from `mbert_ft` and `e5_lr`. The main result stays on `xlmr_ft` ... reported as robustness only.» Final versions: `final` on all CV documents with the settings of each model's OOF file (`oof_<model>.json`, CV at `e484b7b`), «`--robustness` ... writes to `models/sentiment_v1/robustness/<model>/`», `score --robustness` writes `..._sentiment_v1_<model>.parquet`. **Size grid: none needed** - «**No own size grids.** ... Here only S changes. The grid reads days, layers, v1 p and `keyword_pass` ... it reads no sentiment scores ... A rerun for either model would have identical inputs and seeds, so it would reproduce `chain_v1.json`.» The `e5_lr` v5 scoring path «has not been run on real data; it gets its own test before the run».
- **The «robust» label (`27a0c2e` point 7):** «the label «robust» requires both the same sign of C7 in all size-controlled variants and significance in at least 2 of the 3 sentiment models. The 3 models share labels, so this does not cover label error.» **No record says what it states when the primary outcome is `nothing`**; the rule requires significance, which the primary does not have.
- **Seed variants (`bfd3947`):** «The final XLM-R is retrained with each [seed 20261102, 20261103] ... Corpus scoring and the chain test on the seeds are class (ii), after the primary test.» «A different outcome of point 7 under Holm-4, or a different sign of C7, in any seed variant makes the result «fragile» under «variants disagree».» Item 14: «Seeds ... were not size-tested, and do not change the primary model.» Scored: all v5 documents with each seed model (`~/Projects/mac_logs/seeds_e484b7b/seed<seed>/xlmr_ft/`); tested: the primary chain test on each seed's deconvolution series.
- **Machine time, estimates:** `mbert_ft` final ~ 8 min, v5 scoring ~ 1.25 h (recorded); `e5_lr` final and scoring minutes (recorded); each seed: v5 scoring ~ 28 min on MPS (the final model's 1,673 s); each series build ~ 5 s and chain test ~ 2 s.

**7. The α series, fixed before it is built.** Records: «`logs/series_v1_alpha` is the robustness variant, as in `6649ac8`» (`40dd993`); «α | ... every series above on p′ (`logs/series_v1_alpha`) | on the α deconvolution series, as robustness; size from the added cells (c) and (d)» (`59ffeda`). **Fixed now:** the α relevance file from relevance v1 with the `6649ac8` values (`sentiment_series.py alpha`), written to `logs/series_v1_alpha_input/` rather than `data/filtered/` so no data folder is touched; the build from the same v5, coordinated flags and pinned scores into `logs/series_v1_alpha`; first a rebuild without α into a scratch folder must reproduce `deconvolution.parquet` exactly; then the primary chain test on the α deconvolution series, without `--variants` (as recorded in `docs/REBUILD.md`). Status as recorded: robustness, size from the added cells (c) and (d) of the v1 grid (without the dummies); not among the size-controlled variants of «variants disagree».

## The α series run once (2026-11-06). Robustness
**Correction to 5b above:** the blinding sentence «No per-document score is shown to the author until the disagreement review is done (by 2026-11-10) ...» was recorded in `7b01b89`, not `88666fd`.

**Check.** A rebuild without α (`sentiment_series.py build --scores <pinned scores> --out-dir <scratch>`) gave `deconvolution.parquet` byte-identical to the build of `335f6be` (SHA-256 `026899b1...`), values equal.

**First attempt, 12:00:00, nothing computed:** `sentiment_series.py alpha --out logs/series_v1_alpha_input/...` stopped with `FileNotFoundError`, because the command does not create its output folder; the build and the chain test after it in the same command line stopped on the missing input. No file was written (checked: neither folder nor `chain_test_alpha.json` existed). The folder was created and the three steps run once, at `98508ef` (clean), 12:00:12-12:00:19, each exit 0:
- α relevance file `logs/series_v1_alpha_input/all_documents_v5_scored_v1_alpha.parquet` (key `relevance_v1_alpha`, the `6649ac8` values; thresholds by layer government 0.1759, blogger 0.1451, mass 0.2413), SHA-256 `3620cc970e76cf8b9a8476c354e520944eb503d3fd68793e8656a98f7cd7e362`;
- series `logs/series_v1_alpha` (22 series, 283,093 documents; the α deconvolution series has no empty or carried day, not degenerate, testable): `deconvolution.parquet` `d0221bf6682490a5605726fd8a3746a3ffbc16852055369d0c2698d62f0b9ccb`, `series_summary.json` `1ee15cb523a894e2d62b9a3d97afe4fde37b85848586e1d9e21e28fbe7eb4b43`;
- chain test `logs/chain_v1/chain_test_alpha.json`, SHA-256 `89e2232cb9269657c64e6ddfc07234ef5de5a32d996172eda8a303f92922e5fd`, 267 rows, 28 regressors.

| variant | status (record) | Holm-4 outcome | P1 / P2 / D / chain p | C7_P1, C7_P2 | signs | as the primary |
|---|---|---|---|---|---|---|
| α deconvolution series | robustness; size from the added cells (c) and (d) of the v1 grid, without dummies; not in «variants disagree» | nothing | .1628 / .6700 / .2768 / .6700 | 0.192795, -0.152906 | +, - | yes |

Lead placebo and off-topic on the α series: no downgrade (off-topic P1 p .594, P2 p .784).

## Model robustness and seed variants: code and jobs, before they run (2026-11-06). Class (ii)
**No size grid is required** (`f3b9c66`: «No own size grids ... Here only S changes»; seeds: «not a size-controlled test: no grid was run on them», `bfd3947`). So the code was written test-first and committed (`71cd423`): `sentiment_final.py` `final --robustness` (only `mbert_ft` and `e5_lr`, refused for the selected model; writes `models/sentiment_v1/robustness/<model>/`, the final record carries `robustness: true`), `--oof-dir`, `--final-dir`, and for `score` `--parts-dir`, `--e5-store`. The `e5_lr` v5 scoring path has its test (F8: every v5 unit, document or Russian half, gets its vector; a missing Russian half is refused before scoring), and the pinned e5 store covers all 283,093 v5 scoring units (0 missing; same machine).

**Where they run.** From the main tree, whose CV modules are unchanged since `e484b7b` (`changed_since` empty), with the pinned OOF files (`~/Projects/diss/cv_pinned/logs/sentiment_v1`), the pinned e5 store, and the seed models of `~/Projects/mac_logs/seeds_e484b7b/seed<seed>/xlmr_ft/` (same format as the final model). **Score files go to `logs/scores_robustness/` and `logs/scores_seeds/`, not to `data/filtered/`** (the record's default), so no data folder is written; each job has its own score-parts folder. `seed_scores.npz` and `fold_scores.npz` are not read.

**Jobs, one command each, run by the author, one at a time:**

| job | steps | outputs | machine time (estimate) |
|---|---|---|---|
| `mbert_ft` | final `--robustness` (MPS); score; series build; primary chain test (no variants) | `models/sentiment_v1/robustness/mbert_ft/`; `logs/scores_robustness/all_documents_v5_sentiment_v1_mbert_ft.parquet`; `logs/series_v1_mbert_ft/`; `logs/chain_v1/chain_test_mbert_ft.json` | ~ 8 min + ~ 1.25 h (recorded) + seconds |
| `e5_lr` | as above, with the pinned e5 store | `.../robustness/e5_lr/`; `..._sentiment_v1_e5_lr.parquet`; `logs/series_v1_e5_lr/`; `chain_test_e5_lr.json` | minutes (recorded) |
| seed 20261102 | score with the seed model; series build; primary chain test | `logs/scores_seeds/all_documents_v5_sentiment_seed20261102.parquet`; `logs/series_v1_seed20261102/`; `chain_test_seed20261102.json` | ~ 28 min |
| seed 20261103 | as above | `...seed20261103...` | ~ 28 min |

Each command prints counts and the Holm-4 outcome only; no per-document score. After the runs: the «variants disagree» check over the seed variants (item 14), and the «robust» label by `27a0c2e` point 7, read from the outputs.

## Model robustness and seed variants read (2026-11-06). Class (ii)
**Runs** (at `615a5b2`, each exit 0, outputs written and verified; logs `~/Projects/mac_logs/robust_mbert_ft_615a5b2` 12:12:33-12:48:31 on battery, `robust_e5_lr_615a5b2` 13:12:12-13:13:49 on AC, `seed_score_20261102_615a5b2` 13:16:00-13:41:38 on AC, `seed_score_20261103_615a5b2` 14:31:47-14:57:36 on battery).

**1. Integrity.** Series written to `logs/series_v1_mbert_ft`, `.../series_v1_e5_lr`, `.../series_v1_seed20261102`, `.../series_v1_seed20261103`. `logs/series_v1/deconvolution.parquet` (`026899b1...`), `logs/series_v1/main.parquet` (`8dda9ac3...`) and `logs/chain_v1/chain_test.json` (`21006f44...`) are byte-identical to their copies in `~/Projects/diss/primary_44aa616.tar`; nothing restored.

**2. Inputs.** All four builds and chain tests ran at `615a5b2` (clean); `sentiment_series.py`, `sentiment_chain.py`, `parquet_io.py` and `config.py` are unchanged since `460081e`. Same v5 (`a726e96d...`), relevance v1 (`447a71c0...`, one threshold 0.1861), coordinated flags (`ff826f8a...`), window 2025-12-01 to 2026-08-31, 267 rows; only the scores differ: `mbert_ft` `e10cfa4d...`, `e5_lr` `7c46da40...`, seed 20261102 `00e223c3...`, seed 20261103 `a020f66f...` (283,093 rows each).
- **Seeds:** each scored with its own final model (`final.json` of `seed<seed>/xlmr_ft`, final SHA-256 `fc544c64...`, `b84656bd...`), with its own temperature (0.9775, 1.1871; the final model has 1.0762) and the class-weight adjustment with the weights of the same training labels (1.2788, 0.6142, 1.6951), as for the final model; `bfd3947`: «The final XLM-R is retrained with each, same data and settings».
- **`e5_lr`:** the embeddings were not computed in this run. They came from the cached store `~/Projects/diss/cv_pinned/models/embeddings_v5/v5_e5-small_b.parquet`, SHA-256 `72f6f3e8...`, recorded when it was built on the Mac at `44db1e2` (2026-10-31 20:12): encoder `intfloat/multilingual-e5-small` at revision `614241f6...`, prefix «query: », long-text variant b, at most 512 tokens, the Russian half of parallel posts, float16, normalised, dimension 384. The `e5_lr` CV (`oof_e5_lr.json`, 2026-10-31 21:54, `e484b7b`) read the same file at the same path, so the configuration is the CV's exactly. Scoring 283,093 units is a lookup plus a logistic regression, hence 85 s.

**3. Reading, item 14 «Variants» and the recorded rules.** Rules: item 14, «A different outcome under Holm-4 or a different sign of C7 in a size-controlled variant, or in a seed variant, makes the claim fragile, and the variant is named. Seeds do not count toward «2 of 3 sentiment models», were not size-tested, and do not change the primary model.» `bfd3947`: «A different outcome of point 7 under Holm-4, or a different sign of C7, in any seed variant makes the result «fragile» under «variants disagree».» `27a0c2e` point 7: «the label «robust» requires both the same sign of C7 in all size-controlled variants and significance in at least 2 of the 3 sentiment models.»

| run (decision series) | Holm-4 | P1 / P2 / D / chain p | C7_P1 (SE, t) | C7_P2 (SE, t) | sign conflict P1, P2 | leads P1 / P2 / D p | off-topic P1 / P2 p |
|---|---|---|---|---|---|---|---|
| primary `xlmr_ft` | nothing | .1704 / .6162 / .2444 / .6162 | +0.174 (0.086, +2.02) | -0.181 (0.558, -0.32) | no, yes | .0192* / .1572 / .3624 | .9048 / .5338 |
| `mbert_ft` (robustness model) | nothing | .4562 / .4064 / .3678 / .4562 | +0.133 (0.072, +1.85) | -0.262 (0.653, -0.40) | no, yes | .0722 / .1350 / .9534 | .2544 / .0942 |
| `e5_lr` (robustness model) | nothing | .1656 / .7800 / .1560 / .7800 | +0.085 (0.073, +1.17) | -0.169 (0.271, -0.62) | no, no | .6272 / .0406* / .5392 | .4588 / .9818 |
| seed 20261102 | nothing | .0386 (unadjusted rejection) / .5520 / .4400 / .5520 | +0.180 (0.096, +1.88) | -0.002 (0.615, -0.00) | no, yes | .2002 / .0942 / .1070 | .5826 / .4016 |
| seed 20261103 | nothing | .2384 / .2878 / .4136 / .2878 | +0.106 (0.087, +1.22) | -0.191 (0.481, -0.40) | no, yes | .2360 / .3836 / .3402 | .4382 / .6022 |

\* the lead is rejected; no downgrade in any run, because no main test is positive under Holm-4.
- **Fragility from the seeds: none.** Both seed variants have the primary's Holm-4 outcome (`nothing`) and the primary's C7 signs (+, -). The rule compares the **decision series** only: item 14 applies «to Holm-4 decisions on the deconvolution series», and the production check (`variants_disagree`) compares the decision series' outcome and C7. The report series (p-weighted, no decision) is not compared; in seed 20261103 its C7_P2 is +0.165 against -0.191 in the decision series, the same pattern as the primary (report +0.161, decision -0.181). The claim stays fragile through `ru_only` (sign of C7_P2), as recorded; the seeds add no disagreeing variant.
- **Seed 20261102** rejects P1 unadjusted (p .0386); under Holm-4 the smallest p is tested at 0.05/4 = .0125, so P1 is not rejected and the outcome is `nothing`, unchanged. Item 14: seeds «do not count toward «2 of 3 sentiment models», were not size-tested, and do not change the primary model».
- **The «robust» label is not given.** Its rule needs significance in at least 2 of the 3 sentiment models; no model (`xlmr_ft`, `mbert_ft`, `e5_lr`) rejects under Holm-4, and the C7 sign is not the same in all size-controlled variants (`ru_only`). No record says what the label states when the primary outcome is `nothing`; applied mechanically, it is withheld.

## The government-blogger comparison, fixed before it is computed (2026-11-06). Descriptive only
**As recorded** (`8677fe7`, design record): «**The comparison of effect sizes (C7_gov against C7_blog) is reported descriptively only.** Point estimate, CI and MDD80, the MDD on the true scale with the conversion stated (rule of 2026-10-14). ... They are recomputed on the final series construction and the final relevance classifier.» Earlier in the same record: «MDD80 = (z₀.₉₇₅ + z₀.₈) x the median SE of the difference (HC3 for OLS ...)» - the median over simulated replications.

**Fixed now:**
- **Quantities:** in the S_mass equation of the primary regression (constant, lags 1-7 of the three series, six day-of-week dummies, 267 rows), C7_gov = the sum of the S_gov lag coefficients (the direct path D) and C7_blog = the sum of the S_blog lag coefficients (path 2); the difference C7_gov - C7_blog; the primary deconvolution series of `335f6be`.
- **Covariance:** HC3 of that equation, as `path_details`; the SE of the difference from the full covariance of the two sums; **95 % CI normal** (the record's «HC3 for OLS»).
- **Check first:** C7_blog and its SE must equal the stored C7_P2 and its SE in `chain_test.json` exactly, or nothing is written.
- **MDD80 and its true-scale conversion are not computed in this step:** both are defined on simulated replications, and the grid with dummies stored no SE of this difference. That needs a simulation on the final construction (scope stated in the report); not run without the word.
- Descriptive only; no decision, no test, outside every family (`8677fe7`: «Outside every family, descriptive only: ... the comparison of effect sizes»).

## The government-blogger comparison computed once (2026-11-06). Descriptive only
**Run.** `venv/bin/python scripts/chain_comparison.py --series-dir logs/series_v1 --chain logs/chain_v1/chain_test.json --out logs/chain_v1/chain_comparison.json`, code `85c0e4b` (clean), exit 0; C7_blog and its SE reproduced the stored C7_P2 exactly. Output `logs/chain_v1/chain_comparison.json` (not in git), SHA-256 `f6e8cd5fa2fabfdd86832e1da3f882416e36854d2b3b0aa7ba5e59a5fac27f1e`.

| S_mass equation, primary regression (267 rows) | estimate | HC3 SE |
|---|---|---|
| C7_gov (sum of the S_gov lags, path D) | 0.213 | 0.242 |
| C7_blog (sum of the S_blog lags, path 2) | -0.181 | 0.558 |
| covariance of the two sums | -0.063 | - |
| **difference C7_gov - C7_blog** | **0.394** | **0.705**; 95 % normal CI [-0.987, 1.776] |

Outside every family; no decision. **MDD80 and its true-scale conversion: not computed** (they are defined on simulated replications). Scope for the decision, not run: the grid's construction with the primary's dummies (`_chain_dummies_mc`), T = 274, cells `N0`, `P`, `M`, `N2` (true differences G - B2 of 0, +0.05, -0.20, +0.25) x forms L1 (or all four) x base and both lower bounds, 1,000 replications with the grid's seeds; per cell the median SE of the difference (MDD80 = 2.80 x median SE, observed scale) and the median estimated difference against the true one (the conversion); about 12,000-48,000 replications at 0.02-0.04 s, ~ 5-30 minutes.

## Sign of C7 across scorings; the comparison's MDD80 fixed before it runs (2026-11-06). Descriptive; no rule changed
**1. The sign of C7_P2 carries no information across the five sentiment scorings** (`xlmr_ft`, `mbert_ft`, `e5_lr`, two seeds). Its |t| is at most 0.62; in seed 20261102 C7_P2 is -0.002 (t -0.00), so its sign agreement with the primary holds by a margin of zero; in the primary and in seed 20261103 the sign of C7_P2 differs between the decision and the report series. **Both the `ru_only` fragility flag and the absence of fragility in the seeds rest on the sign of an estimate indistinguishable from zero.** The five scorings share the documents and the series construction, so their agreement on the sign of C7_P1 (positive in all five, t 1.17-2.02) shows that the point estimate does not depend on the sentiment model, not that an effect exists: none rejects under Holm-4, and none rejects P1 under the C7 tests (primary Holm-adjusted p .132; the other four have |t| < 1.96).

**2. The comparison's MDD80, as recorded.** `docs/SENTIMENT_MODEL_DESIGN_2026-10-11.md` (estimand grid, 2026-10-13): «**Minimum detectable difference at 80 % power:** MDD80 = (z₀.₉₇₅ + z₀.₈) x the median SE of the difference (HC3 for OLS ...)»; cells «same shape for both layers x totals (0.25, 0.25) and (0.25, 0.05) - power»; «**Any MDD reported in the dissertation must be on the true scale** (2026-10-14)»; `8677fe7`: «They are recomputed on the final series construction and the final relevance classifier.» **Fixed now:**
- **Test:** the one computed on the real data (`chain_comparison.comparison`): C7_gov - C7_blog in the S_mass equation, full HC3 covariance, two-sided 5 % (normal).
- **Machinery:** the grid's construction with the primary's dummies (`_chain_dummies_mc.scenario_series`, real inputs, T = 274, mapping A), as the effect sweep behind the recorded MDE of item 14 (`_chain_amend_mc`: one effect varied, the others fixed; MDE by linear interpolation, `am.mde`).
- **True difference varied as the record states:** the government total fixed at G = 0.25 (the grid's G) and the blogger total varied, B2 ∈ {0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40} with A1 = 0.35, F = 0; so G - B2 ∈ {+0.25, +0.20, +0.15, +0.10, +0.05, 0, -0.05, -0.15}. The record's two cells (0.25, 0.25) and (0.25, 0.05) are among them.
- **Points:** four forms (L1, L5, U, G) x base and both lower bounds (out-of-fold, check) x 8 values = 96 cells; 1,000 replications per point; the grid's seeds 9000-9999.
- **Reported per form and bound:** observed-scale MDD80 = 2.8016 x the median SE of the difference (the record's definition), at the null point (G = B2 = 0.25) and its range over the points; true-scale MDD80 = the smallest true difference with rejection rate >= 0.80 by linear interpolation, separately for a government advantage (G - B2 > 0) and a blogger advantage (G - B2 < 0), or «not reached» with the largest rate; the rate at the null point (the comparison's size) and the median estimated difference at each point.
- Run as the author's command if it takes more than a few minutes.

**The two C7 are per unit of differently scaled regressors** (SD of S_gov 0.138, of S_blog 0.0777), so their difference does not compare influence per standard deviation. No standardised comparison is added after the fact.

## Article results map, updated (2026-11-06). Read only; `paper/` not edited
Supersedes the sources column of the map of `98508ef`; rows unchanged otherwise.

| article placeholder or check | sources (file, SHA-256 prefix) | status |
|---|---|---|
| results: measurement quality | `agreement_kappa.json` `a2748f59...`; `agreement_item16.json` `b556a8c4...`; `agreement_item16_ordinal.json` `2fc2af96...`; `agreement_model_check.json` `e8e7c47d...`; `agreement_model_check_2.json` `84514d7b...` | computed |
| results: blind diagnostics | the item 7 diagnostics (records of 2026-11-01/02) | computed |
| results: chain tests (primary, add-on, variants) | `chain_test.json` `21006f44...`; `chain_addon.json` `82d4ed4a...`; `chain_test_variants.json` `2155150e...`; `chain_ty.json` `52cf583a...`; `stationarity.json` `7445fb57...`; `channel_entry.json` `76fe755e...`; `class2_variants.json` `c55c1090...`; `chain_test_alpha.json` `89e2232c...` | computed |
| results: robustness models and seeds | `chain_test_mbert_ft.json` `1814c65c...`; `chain_test_e5_lr.json` `54b5120f...`; `chain_test_seed20261102.json` `4a99541d...`; `chain_test_seed20261103.json` `76bfa7a3...` | computed |
| results: descriptive comparison, estimate and CI | `chain_comparison.json` `f6e8cd5f...` | computed |
| results: descriptive comparison, MDD80 | `logs/estimation_mc/comparison_mdd.json` | **open: run pending (code `a648037`)** |
| abstract, discussion, conclusion | all of the above; item 14 and its corrections; deviation table | **open: text, paper build** |
| S11 x7, F2, G7 | originals equal to the manifest; facts unchanged in value; Fig. 1 a diagram | **open: update on the LF checkout, paper build** |
| statements tied to the disagreement review | - | **open until 2026-11-10** |

## The comparison's MDD80, read (run at `10e6807`, 2026-11-06). Descriptive; outside every family; no rule changed
**Run.** Author's command at `10e680741c4e33838278460f834316338869e101`: four parts exit 0, merge exit 0, 16:00:20-16:09:47, on battery power; log `~/Projects/mac_logs/comparison_mdd_10e6807`. `logs/estimation_mc/comparison_mdd.json` (SHA-256 `4a64c721acfeaa8acec114852a7b6f7b43d6ae581b82561929907b2bf6b512fe`): `run_identity` commit `10e6807`, `code_clean` true; 96 cells x 1,000 replications, seeds 9000-9999; G 0.25, A1 0.35, B2 ∈ {0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40} (true difference G - B2 from +0.25 to -0.15). Spec as fixed in `a648037`.

**1. Results.** At the null point (G = B2 = 0.25): the rejection rate (the comparison's size), the median SE of the difference, the observed-scale MDD80 = 2.8016 x that SE (its range over the eight points), and the median estimated difference. True scale: the smallest true difference with rejection rate >= 0.80, per side, or «not reached» with the largest rate in the sweep (government side up to +0.25, blogger side up to -0.15).

| bound, form | size at 0 | median SE at 0 | MDD80 observed at 0 (range) | true, government advantage | true, blogger advantage | median estimated difference at 0 |
|---|---|---|---|---|---|---|
| base, L1 | .036 | 0.190 | 0.533 (0.530-0.547) | not reached; .120 at +0.25 | not reached; .113 at -0.15 | -0.041 |
| base, L5 | .041 | 0.159 | 0.446 (0.442-0.454) | not reached; .205 at +0.25 | not reached; .188 at -0.15 | -0.043 |
| base, U | .043 | 0.166 | 0.465 (0.459-0.471) | not reached; .152 at +0.25 | not reached; .184 at -0.15 | -0.058 |
| base, G | .039 | 0.179 | 0.503 (0.501-0.512) | not reached; .133 at +0.25 | not reached; .135 at -0.15 | -0.048 |
| model_cv, L1 | .042 | 0.272 | 0.763 (0.746-0.769) | not reached; .044 at +0.10 | not reached; .056 at -0.05 | -0.064 |
| model_cv, L5 | .052 | 0.255 | 0.716 (0.707-0.724) | not reached; .052 at +0.05 | not reached; .095 at -0.15 | -0.090 |
| model_cv, U | .057 | 0.258 | 0.722 (0.716-0.730) | not reached; .048 at +0.25 | not reached; .076 at -0.15 | -0.083 |
| model_cv, G | .055 | 0.262 | 0.733 (0.729-0.751) | not reached; .049 at +0.05 | not reached; .072 at -0.15 | -0.075 |
| model_check, L1 | .044 | 0.257 | 0.719 (0.701-0.745) | not reached; .056 at +0.05 | not reached; .102 at -0.15 | -0.087 |
| model_check, L5 | .058 | 0.232 | 0.650 (0.635-0.665) | not reached; .083 at +0.25 | not reached; .150 at -0.15 | -0.117 |
| model_check, U | .061 | 0.236 | 0.660 (0.654-0.672) | not reached; .054 at +0.25 | not reached; .146 at -0.15 | -0.111 |
| model_check, G | .068 | 0.247 | 0.692 (0.683-0.702) | not reached; .049 at +0.25 | not reached; .119 at -0.15 | -0.103 |

- **True-scale MDD80: not reached in any of the 12 form-bound rows**, on either side; the largest rate anywhere is .205 (base L5, government advantage +0.25).
- **Size at a true difference of zero: .036-.068.** Only model_check G (.068) is more than two Monte Carlo SEs (~ .007 at 1,000 replications) above .05; no rule attaches to it.
- **The estimated difference is shifted toward a blogger advantage:** at a true difference of zero its median is -0.041 to -0.117 in every row. Under both lower bounds the rate at a true government advantage of +0.25 is therefore at or below the size (e.g. model_cv L1 .027, model_check G .049), so the government side's largest rate is not monotone in the true difference there.

**2. Against the real SE (post hoc, labelled; author, 2026-11-06).** The MDD implied by the real-data SE of the difference under the normal approximation: (1.96 + 0.84) x 0.705, exactly 2.8016 x 0.70485 = **1.975**. The simulated median SE at the null point is 0.159-0.272, so the real SE is 2.6-4.4 times larger (base 3.7-4.4, lower bounds 2.6-3.0), and the simulated observed-scale MDD80 (0.45-0.76) is a fraction of 1.975. **As for SE(C7_P2), the simulation understates the difference detectable on these data.** The real estimate (0.394, 95 % CI [-0.987, 1.776], `chain_comparison.json` `f6e8cd5f...`) lies below both. Nothing about the comparison changes: it stays descriptive and outside every family.

**3. Article results map:** the row «results: descriptive comparison, MDD80» of the map of 2026-11-06 is now **computed** - `logs/estimation_mc/comparison_mdd.json` `4a64c721...` (true scale: not reached; observed scale and the real-SE figure as above, the latter labelled post hoc). Open rows unchanged: abstract, discussion, conclusion (text, paper build); S11 x7, F2, G7 (update on the LF checkout, paper build); statements tied to the disagreement review (until 2026-11-10).

## Exploratory block E1-E3, fixed before any run (2026-11-06). EXPLORATORY; outside every family; no rule changed
**Status.** Decided after the primary result (`e10289c`) and after the class (ii) results were read, so the block is **exploratory (post hoc)**: labelled so here, in every output file and in the article. No result of it changes the primary's item 7 decision, any recorded statement, or any class (ii) reading; nothing in it is called confirmatory. Plan only: no code, no run in this record.

**1. Window and holdout.** 2025-12-01...2026-08-31 local days (Astana, UTC+5), T = 274, the primary's window. Nothing dated 2026-09-01 or later is opened, so the replication window (2026-09-01...2026-12-31) stays a clean holdout for any pattern found here. The inputs are the files of the series build `335f6be` (v5 spans exactly 2025-12-01...2026-08-31, 283,093 rows, checked on `local_day` only); the 53 raw files of `docs/AMENDMENT_POST_WINDOW_FILES_2026-11-01.json` are not opened; the run stops if any loaded row is dated outside the window. Events of `EVENT_LIST` dated after 2026-08-31 are not used.

**2. Common test (the primary specification, unchanged).** For a direction X -> Y: the equation of Y on a constant, lags 1-7 of all three series of the block (order S_mass, S_gov, S_blog as in `sentiment_chain.lagged`), and the six day-of-week dummies of `calendar_exog` (the step of 2026-09-01 is outside the window and does not enter); OLS, HC3; statistic max|t| over the 7 lags of X; p = share of max|z| >= max|t|, z ~ N(0, corr of the HC3 block), the primary's draws (`Z_SEED` 20261029, `N_Z` 5,000); rows t = 7...273 (267). **Lead placebo** of X -> Y: `lead_design`/`lead_tests` as recorded (item 5, `a09bfe6`; D, 2026-11-01): the same equation plus leads 1-7 of X, rows t = 7...266, max|t| over the leads, p the same way. The functions of `scripts/sentiment_chain.py` are called, not copied; that file and `sentiment_series.py` are not changed (freeze guard).

**3. The six directions.**

| direction | equation (Y) | block tested (X) | name in the primary | E1 main test | E1 lead placebo |
|---|---|---|---|---|---|
| gov -> blog | S_blog | S_gov lags | P1 | stored | stored (`lead_P1`) |
| gov -> mass | S_mass | S_gov lags | D | stored | stored (`lead_D`) |
| blog -> mass | S_mass | S_blog lags | P2 | stored | stored (`lead_P2`) |
| blog -> gov | S_gov | S_blog lags | reverse, descriptive | stored (`reverse.blog_to_gov`) | **computed** |
| mass -> blog | S_blog | S_mass lags | reverse, descriptive | stored (`reverse.mass_to_blog`) | **computed** |
| mass -> gov | S_gov | S_mass lags | - | **computed** | **computed** |

**Correction to the plan as stated:** `chain_test.json` holds lead placebos only for P1, P2 and D; the two reverse directions were run without one. E1 therefore computes one main test (mass -> gov) and three placebos (blog -> gov, mass -> blog, mass -> gov).

**4. Reporting rule (both blocks).** Every one of the six directions and every one of the six placebos is reported; none is dropped, none selected afterwards. Per direction: max|t|, unadjusted p, Holm-adjusted p and the Holm decision at α = .05, side by side. **Holm within each block over its six main tests; the six placebos form their own Holm family in the same block.** A direction rejected by Holm whose placebo rejects at unadjusted .05 (the primary's level for placebos) carries the recorded wording «association not separable from common shocks». No C7, sign or lag-of-maximum reading is reported; no direction is interpreted as an effect. E1's Holm over six does not replace the primary's Holm-4: P1, D and P2 keep their recorded decisions.

**5. E1 «Who leads, who follows» (sentiment).** Series: `logs/series_v1/deconvolution.parquet` (SHA-256 `026899b1...`), S_gov as built (carried days included, as in the primary). Stored values from `logs/chain_v1/chain_test.json` (`21006f44...`), block `deconvolution`, with dummies. **Reuse guard:** the code first recomputes the five stored main tests and the three stored placebos from the same file and must reproduce the stored max|t| and p exactly; otherwise it stops and writes nothing. Size: the five stored directions have the primary's size results (P1, D, P2 from the grid; the reverse directions were never simulated); mass -> gov and the three new placebos are not size-controlled; stated so beside each row.

**6. E2 «Who reacts first» (attention).**
- **Documents:** as the series build, by `channel_entry.load_docs` (v5, relevance v1 `p_on_topic`, the pinned sentiment scores, coordinated flags; the same files as `335f6be`), posts and comments together.
- **Panel:** the fixed panel of item 6 (`8d0df7e`, `channel_entry.fixed_panel_mask`): all documents except the mass-layer documents of the seven entering channels; the run stops unless exactly 17,133 documents are removed.
- **Series:** for layer L ∈ {government, blogger, mass} and local day t, Σp(L, t) = sum of `p_on_topic` over the panel's documents of L on t (`sentiment_series.layer_series` with weights p); **V_L(t) = ln(1 + Σp(L, t))**. A layer-day without documents has Σp = 0 and V = 0: a real zero, no carry-forward. **Reproduction guard:** with the panel mask off, Σp must equal `S_<layer>_sum_w` of `logs/series_v1/main.parquet` (`8dda9ac3...`) exactly for all three layers; otherwise it stops.
- **Tests:** §2 with V_gov, V_blog, V_mass in place of S_gov, S_blog, S_mass; all six directions and all six placebos computed; §4.
- **Size: none.** V was never simulated and no size simulation is run for it; every E2 row is labelled «not size-controlled».

**7. E3 event study (descriptive figure only).**
- **Events inside the window**, three categories, one panel each:
  - base-rate decisions, day = the announcement date: 2026-01-23, 03-06, 04-24, 06-05, 07-24 (5; the 2025-11-28 announcement is before the window);
  - inflation releases of the Bureau of National Statistics: 2025-12-01, 2026-01-05, 02-02, 03-02, 04-01, 05-04, 06-01, 07-01, 08-03 (9);
  - official holidays, consecutive listed dates as one event dated at its first day, transferred days off not events: 2025-12-16, 2026-01-01, 01-07, 03-08, 03-21, 05-01, 05-07, 05-09, 05-27, 07-06 (10).
- **Plotted:** per category, layer and event day k = -7...+7, the mean over events of V_L (§6, fixed panel) and of S_L (`deconvolution.parquet`), with the series' mean over the window as a reference line.
- **Rules:** days outside the window are not used, so edge events contribute fewer days; the count per cell is shown. Overlapping event windows are kept, nothing deduplicated. Carried S_gov days are left out of the S_gov means, with their count. Raw means, not adjusted for the day of week or anything else. No test, no interval, no statement of an effect.

**8. Outputs and code.** `logs/exploratory/exploratory_e1_e3.json` (label «exploratory (post hoc)», run identity, input hashes, reuse and reproduction guards, the two tables of §4 per block, E3 plotted values; sanity counts: documents in, removed by the panel, rows per regression and per placebo, non-finite values, empty layer-days of V per layer, events per category, n per E3 cell) and `logs/exploratory/event_study.png`. Code `scripts/exploratory_leadlag.py`, tests `tests/test_exploratory_leadlag.py`, written test-first with negative controls (mutants at least: a swapped direction index, mask off, carry-forward on V, a row dated 2026-09-01, Holm order, a stored-value mismatch that must stop). Run once by the author's command after the code commit; never rerun.

**9. Time.** Code and tests: one working step, then the suite gate before the code commit (both modes; the full suite at `460081e` took 5 min 35 s in pytest, script mode about the same). Run: a few minutes on one core, dominated by loading the documents for E2 (as item 6); E1 and E3 take seconds. One command, output under `logs/exploratory/`.

**10. Article results map:** new row «exploratory (post hoc): lead-lag in sentiment (E1), attention (E2), event study (E3)», **open: code and run pending**; in the article under its own exploratory heading, after every pre-registered result.

## Exploratory block E1-E3: six additions, fixed before any code (2026-11-06). EXPLORATORY
Approved with these additions. They supersede the record above (`bd12574`) where they differ; the rest stands.

**1. Common-shock wording.** Attached only to a direction that itself rejects (unadjusted p < .05) and whose placebo rejects (unadjusted p < .05); this replaces «Holm rejection» in §4 above. Both unadjusted p, the direction's and its placebo's, are reported for every direction.

**2. Placebo and reverse direction overlap.** The lead placebo of X -> Y asks whether Y precedes X, as the direction Y -> X does. The two overlap and are not independent evidence; they are never counted as two confirmations.

**3. Layer composition.**
- **Known before code** (v5, counts by layer and source only): government 26,977 and blogger 44,374 documents are all posts (`telegram_post`); mass 211,742 are all comments (`telegram_comment`). v5 has no parent column.
- **Parent link:** from the raw comment files, columns `id`, `parent_post_id`, `channel` only; the parent's layer from the raw `*_posts` files (`actor_type`) and `*_news_posts` files (news channels, `news_source`), columns `id`, `channel`, `actor_type` only. No text, no `user_hash`, no date column is read. A raw row is used only when it matches a v5 document or the parent of one, so nothing dated after 2026-08-31 enters.
- **Counts per layer:** comments under a government post, under a blogger post, under a news-channel post; comments with an empty `parent_post_id`; comments whose parent is not found; and whether the parent link exists for all comments. The government and blogger layers hold no comments, so their count is 0 by construction (stated, not assumed: counted).
- **E2:** V_mass excludes comments whose parent post is government or blogger, as comments under a post from another layer. News channels are not an analysis layer, so comments under their posts stay. Comments without a found parent stay, since their layer is unknown. All removed and kept counts are reported.
- **Entering or leaving channels in the government and blogger layers:** first and last `local_day` per channel in v5. A channel enters or leaves mid-window if its first day is after 2025-12-07 or its last day before 2026-08-24, that is more than 7 days inside an edge (fixed now; `a09bfe6` item 6 reported every such channel starting by 2025-12-04 and ending after 2026-08-26). Any such channel's documents of that layer leave V's panel, as the fixed-panel rule does for mass; reported. The mass panel stays as in item 6 (17,133 removed).
- **Order of guards:** Σp reproduces `main.parquet` with no mask and no exclusion; then the panel (17,133 removed, plus any government or blogger channel); then the parent exclusion.
- **Article results map:** new row «data description: layer composition (posts, comments by parent layer, parent link)», open until the run.

**4. Stationarity of V.** ADF and KPSS on V_gov, V_blog and V_mass, descriptive, with `sentiment_estimate.stationarity` and the mapping of `scripts/stationarity_check.py`: any verdict other than «stationary» triggers. If triggered, E2 also reports the Toda-Yamamoto version next to the main one: 8 lags of all three V, max|t| over lags 1-7 of X, the same draws, dummies and HC3, all six directions, Holm over six within it, labelled not size-controlled. Placebos are not repeated in it. With 7 lags its code must reproduce the main E2 tests exactly, or the run stops.

**5. E3.**
- **Panels:** base-rate decisions and inflation releases (economic events), each in its own panel. Holidays are a separate panel, a calendar control, never pooled with economic events.
- **Two versions per panel:** raw means; and weekday-adjusted means, where each day's value is its deviation from that layer's mean over the window for the same weekday (carried S_gov days excluded from both the cell and the weekday mean).
- **Overlaps:** every pair of events, of any category, whose ±7-day windows overlap (dates at most 14 days apart) is listed with its categories.
- n per cell kept; no tests, no intervals.

**6. Reading rule.**
- A direction is a **«candidate pattern»** only if its Holm-adjusted p within its block is below .05 and its placebo does not reject (unadjusted p >= .05). Everything else is **«no pattern»**. The common-shock wording of addition 1 is shown beside the label where it applies.
- Holm-adjusted p is the step-down value: sorted p_(i) x (m - i + 1), running maximum, capped at 1.
- **Holdout commitment:** every candidate pattern will be tested on 2026-09-01...2026-12-31 with the same specification, in the dissertation.
- **In the article,** candidate patterns are hypotheses, not findings.

## Exploratory block E1-E3 read (2026-11-07). EXPLORATORY; outside every family
**Accepted by the author:** no candidate pattern in E1 or E2, the Toda-Yamamoto version on V included; the Holm values checked.

**Run.** Once, at `08cb828`, 2026-11-06 23:25:31-23:25:37, exit 0, `run_identity` clean; log `~/Projects/mac_logs/exploratory_08cb828/job.log`. A first attempt at 23:25:26 did not start (`timeout` is not available on macOS); nothing was computed or written. Guards passed: integrity manifest (9 files); the deconvolution input equals that of `chain_test.json`; the five stored main tests and three stored placebos reproduced exactly; Σp equals `main.parquet`; the fixed panel removed exactly 17,133 documents; the Toda-Yamamoto code with 7 lags reproduced E2 exactly.

**Outputs** (outside git, like the other logs):

| file | SHA-256 |
|---|---|
| `logs/exploratory/exploratory_e1_e3.json` | `20619fd8d11b513cefc2d032740dda877cf193ad4c10bb9e36756453fe827730` |
| `logs/exploratory/event_study_raw.png` | `8c63d4b90e5eb66b715af9e01089b61f786d2806dbd1877d9778440190d661de` |
| `logs/exploratory/event_study_weekday_adjusted.png` | `49574787efb32cbe26b5caaf10a8d2f3aff25e4a8ff12b001a9f1d22d438f32d` |

The single figure `event_study.png` named in `bd12574` was replaced by these two in addition 5 (`01cfbdf`).

**E1, sentiment S** (labels by the recorded rule, addition 6; * computed in this run, the rest stored in `chain_test.json`):

| direction | p | Holm p | placebo p | Holm p placebo | label |
|---|---|---|---|---|---|
| gov -> blog (P1) | .1704 | .8520 | .0192 | .1152 | no pattern |
| gov -> mass (D) | .2444 | .9160 | .3624 | 1.000 | no pattern |
| blog -> mass (P2) | .6162 | 1.000 | .1572 | .7860 | no pattern |
| blog -> gov | .0272 | .1632 | .3718* | 1.000 | no pattern |
| mass -> blog | .2290 | .9160 | .5798* | 1.000 | no pattern |
| mass -> gov* | .6982 | 1.000 | .1602* | .7860 | no pattern |

- The common-shock wording (addition 1) attaches to no direction: gov -> blog has a placebo rejection (.0192) without a main rejection; blog -> gov the reverse.
- **Blogger -> government:** the unadjusted p .0272 does not survive Holm over six (.1632) and has no placebo support (placebo p .3718). It is «no pattern» and is not a candidate for the holdout.

**E2, attention V** (not size-controlled):

| direction | p | Holm p | placebo p | Holm p placebo | label |
|---|---|---|---|---|---|
| gov -> blog | .4742 | 1.000 | .1784 | .7136 | no pattern |
| gov -> mass | .8574 | 1.000 | .3528 | .7136 | no pattern |
| blog -> mass | .3590 | 1.000 | .0290 | .1740 | no pattern |
| blog -> gov | .6784 | 1.000 | .0674 | .3370 | no pattern |
| mass -> blog | .3404 | 1.000 | .6828 | .7136 | no pattern |
| mass -> gov | .8468 | 1.000 | .1970 | .7136 | no pattern |

**ADF/KPSS of V** (n = 274; `sentiment_estimate.stationarity`, the mapping of `stationarity_check.py`):

| series | ADF stat (p), lags | KPSS stat (p) | verdict |
|---|---|---|---|
| V_gov | -4.105 (.001), 13 | 0.170 (>= .10, table bound) | stationary |
| V_blog | -2.700 (.074), 13 | 0.440 (.060) | inconclusive |
| V_mass | -2.541 (.106), 13 | 0.963 (<= .01, table bound) | unit_root |

The reaction is triggered. **Toda-Yamamoto** (8 lags, lags 1-7 tested, Holm over six): p .464-.804 (gov -> blog .640, gov -> mass .798, blog -> mass .463, blog -> gov .670, mass -> blog .587, mass -> gov .804), Holm p 1.000 for all six; no pattern.

**Layer composition** (data description):

| layer | documents | posts | comments | comments under another layer's post |
|---|---|---|---|---|
| government | 26,977 | 26,977 | 0 | 0 |
| blogger | 44,374 | 44,374 | 0 | 0 |
| mass | 211,742 | 0 | 211,742 | 72,387 (blogger 72,211, government 176) |

- The parent link exists for all 211,742 comments: no empty `parent_post_id`, none not found, no conflicting duplicates. The other 139,355 comments are under news-channel posts.
- No government (7) or blogger (18) channel enters or leaves mid-window.
- The V panel: 17,133 removed by item 6, 55,254 more by the parent rule, 210,706 kept. All 17,133 item 6 documents are themselves under blogger or government posts (72,387 - 55,254 = 17,133). No layer has an empty day of V.

**E3** (description; no tests, no intervals):
- Events: base rate 5, inflation 9, holidays 10. n is 5, 10 and 10 in every cell; inflation 8 at k < 0 (the 2025-12-01 release opens the window) and 9 at k >= 0. No carried S_gov day, so none was excluded.
- 23 event pairs lie at most 14 days apart. They cluster around 1-9 May (holidays with the 05-04 inflation release and the 04-24 rate decision) and in early January and early March; the list is in the JSON.
- In the raw means for base-rate decisions, V dips at k = -6, -5, +1, +2. These are weekends: the decisions are announced on Fridays. The weekday-adjusted means do not show these dips. On holidays, V of every layer falls on day 0.

**Key-naming caveat.** In `exploratory_e1_e3.json` the keys of `E2.stationarity.series` and `E2.empty_layer_days` are named `S_gov`, `S_blog`, `S_mass`; they hold V_gov, V_blog, V_mass. The E3 keys are named `V_*` and `S_*` correctly.

## The seven channels of item 6: layers and «entry» (2026-11-07). Post hoc check; correction
Computed once by `scripts/exploratory_descriptives.py` at `3cc9056` (2026-11-07 15:14:21-15:14:23, `run_identity` clean): `logs/exploratory/descriptives.json`, SHA-256 `44692165d6b2e1b92a01d418f3c60af4ca16c3196c8d29424f954cc8be7fafa6`. v5 local days; raw comment files read by `channel` and `date` only, window days only.

| channel | layer of its posts (posts in v5) | posts, first-last day | comments in v5, first-last day | first raw comment day | comments removed by item 6 |
|---|---|---|---|---|---|
| @atamekenbusiness | blogger (3,940) | 2025-12-01 - 2026-08-31 | 2026-02-05 - 2026-08-31 | 2026-02-05 | 11,291 |
| @ForbesKaz | blogger (625) | 2025-12-01 - 2026-08-31 | 2026-04-28 - 2026-08-31 | 2026-04-28 | 174 |
| @ulysmediatg | blogger (4,687) | 2025-12-01 - 2026-08-31 | 2026-07-24 - 2026-08-31 | 2026-07-24 | 5,333 |
| @tv24kz_rus | government (6,115) | 2025-12-01 - 2026-08-31 | 2026-05-10 - 2026-05-26 | 2026-05-10 | 74 |
| @tv24kz_kaz | government (6,518) | 2025-12-01 - 2026-08-31 | 2026-05-14 - 2026-05-26 | 2026-05-13 | 101 |
| @qazaqstantv | government (6,634) | 2025-12-01 - 2026-08-31 | 2026-08-29 - 2026-08-29 | 2026-08-29 | 1 |
| @manualanomics | blogger (221) | 2025-12-01 - 2026-08-28 | 2025-12-01 - 2026-05-25 | 2025-12-01 | 159 |

- **What «entry» meant in item 6.** `a09bfe6` measured «on document counts only, by layer and channel» in the mass layer, so «entry» is the first day of a channel's comments (mass-layer documents) in v5, not of its posts. Every one of the seven posts from 2025-12-01. They are not mass channels: four are blogger and three government channels whose comment sections appear mid-window (@manualanomics: comments end on 2026-05-25).
- The 17,133 removed documents are their comments: 16,957 under blogger posts and 176 under government posts. The 176 are all the government-parent comments in v5.
- Whether a start reflects comments being opened or the collection is not settled by these data. The raw files start on the same day, except @tv24kz_kaz: raw 2026-05-13, v5 2026-05-14 (not investigated).
- The fixed-panel operation is unaffected: it removed exactly these comments.
- **Correction of «mass channels» in item 6.** The phrases «mass-layer channels» (`a09bfe6`, quoted at the item 6 record) and «the mass-layer documents of the seven entering channels» are read as «the comments (mass-layer documents) of the seven channels». The channels themselves are blogger or government channels.
- **The S_gov break (`851da1a`, c): the stated reason is wrong.** «The entering channels (@tv24kz_rus, @tv24kz_kaz) belong to the mass layer» is false: both post in the government layer, as does @qazaqstantv.
- **Government posts per day, 2026-05-01...05-31** (v5):

| day | @tv24kz_rus | @tv24kz_kaz | @qazaqstantv | all government posts |
|---|---|---|---|---|
| 05-01 | 17 | 22 | 8 | 52 |
| 05-02 | 13 | 17 | 12 | 44 |
| 05-03 | 15 | 15 | 7 | 46 |
| 05-04 | 31 | 21 | 31 | 133 |
| 05-05 | 28 | 28 | 23 | 128 |
| 05-06 | 27 | 24 | 29 | 123 |
| 05-07 | 17 | 23 | 20 | 63 |
| 05-08 | 28 | 32 | 22 | 105 |
| 05-09 | 22 | 23 | 25 | 91 |
| 05-10 | 15 | 16 | 14 | 50 |
| 05-11 | 16 | 19 | 15 | 62 |
| 05-12 | 23 | 18 | 24 | 107 |
| 05-13 | 21 | 27 | 25 | 94 |
| 05-14 | 34 | 36 | 39 | 177 |
| 05-15 | 27 | 25 | 24 | 145 |
| 05-16 | 20 | 26 | 19 | 85 |
| 05-17 | 15 | 19 | 9 | 51 |
| 05-18 | 25 | 24 | 27 | 101 |
| 05-19 | 23 | 28 | 33 | 185 |
| 05-20 | 37 | 36 | 33 | 157 |
| 05-21 | 31 | 25 | 23 | 117 |
| 05-22 | 27 | 25 | 19 | 99 |
| 05-23 | 15 | 16 | 15 | 54 |
| 05-24 | 15 | 14 | 10 | 41 |
| 05-25 | 19 | 21 | 26 | 81 |
| 05-26 | 30 | 25 | 26 | 155 |
| 05-27 | 19 | 20 | 23 | 78 |
| 05-28 | 26 | 23 | 41 | 169 |
| 05-29 | 15 | 18 | 28 | 102 |
| 05-30 | 12 | 14 | 17 | 46 |
| 05-31 | 14 | 13 | 11 | 42 |

- **Did the set of S_gov documents change around 05-10 and 05-14?** No. The three channels post on every day of May (at least 12, 13 and 7 posts a day). The channels whose posts form S_gov are the same before and after 05-10 and 05-14. What starts on those days is the two channels' comments, which are mass-layer documents, and comments never enter S_gov.
- **Corrected sentence** (replaces the reason in `851da1a` c; the conclusion stands): «@tv24kz_rus and @tv24kz_kaz are government-layer channels whose comments (mass layer) begin on 2026-05-10 and 2026-05-14. Their posts, which enter S_gov, run through the whole window and every day of May, so the comment start does not change which channels form S_gov; the coincidence is in the calendar only.»
- Descriptive, no claim about the break: in May the three channels supply 2,048 of 2,983 government posts (68.7 %).

## Same-day reactions: a limitation of the daily design (2026-11-07). Descriptive, post hoc, no test
Delay of a comment from its parent post (same output `descriptives.json`), over all v5 comments. «Same day» means the same Astana day with a delay >= 0; «within 24 h» means a delay from 0 to 24 hours.

| parent layer | comments | same Astana day | within 24 h | median delay (h) |
|---|---|---|---|---|
| blogger | 72,211 | 79.3 % | 91.2 % | 1.43 |
| news channel | 139,355 | 87.4 % | 95.0 % | 0.56 |
| government (for completeness) | 176 | 90.3 % | 98.3 % | 0.37 |

- No comment precedes its parent; no comment lacks a parent.
- **Limitation:** the daily design with lags 1-7 cannot see same-day reactions. Most comments come within hours of the post they answer. This is timing within a thread, not between the layers' daily sentiment; it says nothing about the lead-lag tests.
- **Dissertation item: intraday timing.** Recorded as a limitation and a dissertation item, not as a result.

## Decision of 2026-11-06: scope of the article
The article reports T = 274 (2025-12-01...2026-08-31). The replication (2026-09-01...2026-12-31) and any expansion of the data go to the dissertation.

## Follow-ups to the reading of 2026-11-07 (2026-11-07)
**1. The 68.7 %.** The three government channels are @tv24kz_rus, @tv24kz_kaz and @qazaqstantv. Their government posts in 2026-05-01...05-31 number 2,048 of 2,983 government posts (68.7 %), from `descriptives.json` (`44692165...`), `government_posts_may`. The per-channel table is in the record «The seven channels of item 6» above.

**2. Within 24 hours, with denominators** (quoted from `descriptives.json`, `comment_timing`; nothing recomputed):

| parent layer | denominator | same Astana day | within 24 h |
|---|---|---|---|
| blogger | 72,211 | 57,242 (79.3 %) | 65,823 (91.2 %) |
| news channel | 139,355 | 121,787 (87.4 %) | 132,389 (95.0 %) |

- Comments without a usable parent time are counted outside the denominators: an empty `parent_post_id` as `no_parent_id`, a parent not found among the raw posts as `parent_not_found`. Both counts are 0, so every v5 comment has a parent time.
- A negative delay stays in the denominator and in neither share; there are 0.

**3. @tv24kz_kaz, first comment.** Looked up once on 2026-11-07, read-only: raw columns `id`, `channel`, `date`; v5 columns `source_id`, `date`, `local_day`. No code committed.
- The first raw comment in the window is id 114823, timestamp `2026-05-13T16:19:59+00:00` (UTC), which is 21:19:59 Astana time on 2026-05-13. It is **not in v5**.
- The first comment of the channel in v5 is id 114842, `2026-05-14T06:06:29+00:00` (UTC), `local_day` 2026-05-14.
- **The Astana-day rule does not explain the difference.** The raw comment falls on 2026-05-13 in Astana time as well, and it is absent from v5 rather than redated. **Recorded as unexplained.**
- For scale, not investigated: 11 of the channel's 112 raw comments on window days are absent from v5 (101 present).

**4. Not part of this release.**

## Sentiment disagreement review, agreement check v1.3: causes (2026-11-07; read back 2026-11-08)

The author assigned the causes item by item on 2026-11-07; each case carries a note with the reasoning and a certainty mark. The author wrote the codebook; this is not independent adjudication. Labels are unchanged.

**Checks.** `scripts/agreement_review_causes.py`, code `d1730b6` (test first, with negative controls); `apply` run on 2026-11-08 at 00:07:32 +05:00, clean, exit 0.
1. The review `.md` is outside git (`coder2_returns/` is git-ignored), so there is no git diff. Instead, with the 37 `cause:` lines emptied and the 37 `note (certainty: ...)` lines removed, the file equals the recorded base `0228d426...` (2026-11-01, point 5) byte for byte. The only other difference is the final line break, lost after the last note line; the author ruled that this is not a change of content.
2. Every case has exactly one cause from the header's list. The header's list equals the five causes of the wave-2 review.
3. The causes were read back into the CSV column `cause_owner`:
   - the CSV without `cause_owner` equals its recorded base `acba14c2...`;
   - items and groups match the `.md` in order, and every other column is unchanged;
   - read back from disk, the CSV and the `.md` agree on all 37.

**Files.** Both are git-ignored, beside the import, and not added to git (2026-11-07).

| file | SHA-256 |
|---|---|
| `agreement_v13_sentiment_disagreement_review_2026-10-29.md` (filled) | `6a54a4df0504dc532fdfe16d1a54f1408bc254b3b4f7b8273c1b39d2dc1de642` |
| `agreement_v13_sentiment_disagreement_review_2026-10-29.csv` (after `apply`) | `b38d0e5832e7d335914e8613c284df63dd73bbbdd17a94af5c04d14376ad8a8b` |

**Counts.** Output `logs/agreement_v13/disagreement_review_causes.json`, SHA-256 `04a4b021f60daab34090b42cb3f37afe3caa53515bd0ab326de6e40aa4e2301d`; aggregates only.

| cause | primary annotator 0, second -1 | author +1, second 0 | primary annotator 0, second +1 | author -1, second 0 | total |
|---|---:|---:|---:|---:|---:|
| ambiguous rule | 2 | 9 | 2 | 1 | 14 |
| rule gap | 0 | 0 | 0 | 0 | 0 |
| second annotator's error | 11 | 1 | 6 | 4 | 22 |
| author's error | 0 | 0 | 0 | 0 | 0 |
| genuinely ambiguous text | 1 | 0 | 0 | 0 | 1 |
| total | 14 | 10 | 8 | 5 | 37 |

**npz (2026-11-07).** No action. Neither `seed_scores.npz` nor `fold_scores.npz` is needed for the article; both stay closed until a recorded analysis needs them. Noted, not resolved: the class (ii) checklist closes both «until the disagreement review ends (2026-11-10)», while the fold-model robustness line says `fold_scores.npz` «stays closed» with no date.

## Corrections from the article check: the definition of `holm_chain` and the Toda-Yamamoto range on V (2026-11-10). Wording only
**`holm_chain`.** Two lines define it wrongly:
- line 5953 (`460081e`, item 14 wording): «The chain's gate is the rate of `holm_chain` (Holm over P1 and P2, gating the chain)»;
- line 6051 (`5597e91`, «Gates per form, T = 274»): «the chain `holm_chain` (Holm over P1 and P2)».

The definition is that of line 5391 (`a49d866`): `holm2(p_chain, D_p)` with `p_chain = max(P1_p, P2_p)`, that is Holm over {chain, D}: the smaller of p_chain and D_p against 0.025, then the larger against 0.05; `holm_chain` is the result for p_chain. No Holm is applied across P1 and P2; `chain` is `P1 and P2`, without adjustment. The code computes exactly this (`tests/_chain_amend_mc.py`: `row["holm_chain"], row["holm_direct"] = holm2(row["p_chain"], row["D_p"])`). Both lines stand as written and are read with this definition; no gate, value or decision changes.

**Toda-Yamamoto on V.** Line 6719 (`cdf89f0`, «Exploratory block E1-E3 read») gives «p .464-.804» while the same line gives blog -> mass .463. The output `logs/exploratory/exploratory_e1_e3.json` (SHA-256 `20619fd8d11b513cefc2d032740dda877cf193ad4c10bb9e36756453fe827730`), field `E2/toda_yamamoto/rows`, gives p 0.4634 for `blog_to_mass` and 0.804 for `mass_to_gov`: the range is **p .463-.804** at three decimals. Holm p 1.000 for all six and «no pattern» are unchanged.
