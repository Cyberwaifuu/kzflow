# Codebook reconciliation before v1.3 (2026-10-19)

Read-only check before the kappa disagreement review (request, 2026-10-19). No label, no codebook text and no glossary entry was changed. Until v1.3 is decided, codebook v1.2.3 is followed wherever a convention conflicts with it (hybrids stay «нет», as in the glossary).

Sources:
- codebook v1.2.3: `docs/annotation_guidelines.md`, committed in `9ea514f` at 2026-10-17 02:22:12 Astana (2026-10-16T21:22:12Z);
- conventions: `docs/labelling_conventions_wave2.md` (`17e93fe`), 32 conventions with local Astana dates;
- labels: the wave-2 working file (filters) or the frozen snapshot (kappa), as stated per item.

## B1. Foreign or global economy (§3.8)

v1.2.3 wording (§3.8, v1.2): «Документ об экономике других стран или о мировых рынках, в котором **не названа связь с Казахстаном**, -> `off_topic`».
- It conditions `off_topic` on a document about another country or global markets *in which no link to Kazakhstan is named*. It does not say what to do when the text names no country. Convention #2 fills that gap.
- **Draft v1.3 clarification** (for the decision):
  - English: «off_topic only if the text is explicitly about another country or the global economy without Kazakhstan; if no country is named, Kazakhstan is assumed».
  - Russian, for §3.8: «`off_topic` — только если текст явно об экономике другой страны или о мировой экономике без Казахстана. Если страна не названа, подразумевается Казахстан.»

## B2. Digests (§3.10; the rule stays as recorded unless the author decides otherwise)

- Fixed markers on the wave-2 working file (Python `re`, case-insensitive):
  - «подборк-», «что вы могли пропустить», «дайджест-»;
  - or three or more lines that start with the same bullet or emoji (the leading run of non-letter, non-digit characters).
- Hits: **128** documents (markers 7; bullet rule 127), of which **53** are labelled on-topic.
- Of the 53, only **4** are news round-ups. The rest are single stories formatted as lists.

| item | economic items | label | under §3.10 |
|---|---|---|---|
| W2-0196 | 4 one-line (budget, ТЭЦ-2 construction, fuel quality, refinery) | 0 / other | consistent |
| W2-0324 | 2 (no money for repairs, with content; 70,000 canteen jobs) | -1 / other | consistent |
| W2-0880 | 2 one-line (Tax Code norm; Armenian railways) | 0 / taxes, other | consistent |
| **W2-1311** | in Kazakhstan: «3 млн рабочих мест» and «структура посевных площадей»; US tariffs, world tourism and Volvo are foreign economy without Kazakhstan (§3.8) | 0 / other | **exactly one one-line economic item under v1.2.3**, unless agriculture (convention #5, not in v1.2.3) makes the sown-area item economic |

## B3. The codebook rules on four documents (working labels; all consistent)

| item | label | v1.2.3 reading |
|---|---|---|
| W2-0364 | -1 / other / 2 | Money for construction is named («Денег таких нет»): other. Rhetorical pessimism -> -1 (§3.4). No country is named, as for W2-0191. |
| W2-0196 | 0 / other / 2 | A digest with four one-line economic items -> topics by them, all `other` (budget; ТЭЦ-2 construction §4; fuel quality without price §4; refining §4). A report without evaluation -> 0. |
| W2-0324 | -1 / other / 2 | A digest with two economic items (one with content) -> topic. The channel states harm («Жөндеуге ақша жоқ!», «70 мың адам жұмыссыз қалуы мүмкін») -> -1 (§2.1, named harm). |

## B4. Conventions against v1.2.3

All conventions dated 15-16 Oct were decided **before** the v1.2.3 commit. #27 (superseded 18 Oct) and the 17 Oct part of #32 come **after** it.

| # | convention | v1.2.3 | where; note |
|---|---|---|---|
| 1 | only visible text | contains | §2.1 «Только видимый текст»; §3.5 short text |
| 2 | no country named -> Kazakhstan assumed | lacks (gap) | §3.8 covers only documents about another country or global markets; draft v1.3 in B1 |
| 3 | diplomacy | contains, with gaps | §3.10 diplomacy row; not in v1.2.3: the name of a body (Eurasian Economic Council) does not count |
| 4 | politics without economic content -> off_topic | partly | officials' appointments in §3.10 (staff row); politics as such only through the general §3.5 |
| 5 | agriculture with an economic dimension -> other | lacks | - |
| 6 | transport: money must be the subject | contains; **possible conflict** | §3.10 transport row. «Refund procedures -> off_topic» meets the rule «деньги -> other»: W2-0402 (ticket refunds, off_topic) |
| 7 | infrastructure or technology as an event without money -> off_topic | contains | §3.10 transport and technology rows |
| 8 | crime with budget or social money -> other | contains | §3.10 crime row; sentiment by §2.1 |
| 9 | corporate news of Kazakhstani companies -> other | partly | company leadership in §3.10 (staff row); boards, results and deals not explicit |
| 10 | labour | partly | pay -> wages (§4) and officials' appointments (§3.10) are contained; rights or conditions without money -> other and the labour market -> other are not |
| 11 | financial-literacy posts -> other | lacks | - |
| 12 | digests: >= 1 economic item -> topic | **contradicts** | §3.10: one economic item in one line -> off_topic. The author keeps §3.10. |
| 13 | prices in general -> inflation; a named good -> its topic | contains | §4 inflation, fuel, tariffs |
| 14 | fuel without prices -> other | contains | §4 fuel (v1.2.3) |
| 15 | heating -> tariffs; water supply without tariffs -> other | heating: contains (§4, v1.2). Water: **contradicts** | §4 tariffs (v1.2.3): a complaint or request about a utility service (e.g. bad water) -> tariffs. W2-0350: drinking-water complaints labelled other |
| 16 | «our taxes» as money spent -> other | partly | taxes themselves -> taxes in §4; the «our taxes» case is not covered |
| 17 | several topics | contains | §4 multi-label |
| 18 | government reports | contains, except one point that **contradicts** | §3.6 (v1.2.3). «Jobs as one figure among project data -> 0» contradicts §3.6 «N рабочих мест» -> +1. W2-0332: 134 jobs labelled 0 |
| 19 | agreement takes the sign of what is agreed with; bare agreement -> off_topic | partly | §3.5 short text without a visible subject |
| 20 | indirect criticism -> -1 | contains; the convention is narrower | §2.1 (v1.2.3) is symmetric: approval of a measure -> +1. The convention records only -1, so +1 may have been missed; see the filter |
| 21 | two explicit opposite evaluations -> confidence 1, sign by the stronger | **contradicts** §6 | §6 (v1.2.3): 2 = another annotator could reasonably decide otherwise; 1 = a guess. «Sign by the stronger» agrees with §3.1, but §3.1 gives 0 when both are equally strong |
| 22 | the channel's own announcements: stated benefit or harm sets the sign | contains in principle | §2.1 named benefit or harm; digest-like framing not explicit |
| 23 | quotes of private persons, executives or foreigners do not set sentiment | contains | §3.3 |
| 24 | wishes without discontent -> 0 | lacks | follows from §2.1, not written |
| 25 | analytical correction without evaluation -> 0 | lacks | follows from §2.1, not written |
| 26 | emoji: header markers are formatting; reaction emoji count | partly | §2.1 lists reaction emoji as markers; the formatting exclusion is not written |
| 27 | OFFICIAL_QUOTE tag (superseded) | the codebook still contains it | §3.3 still describes the tag. Superseded by option (a) (2026-10-18) and by the coder-2 instruction; v1.3 must update §3.3. Decided after v1.2.3 |
| 28 | quotations marked by «деген/дейді» without quotation marks -> no | lacks | §5.2 names only quotations in quotation marks |
| 29 | proper nouns, institution names, abbreviations -> no | contains | §5.2; abbreviations of institutions and schools not explicit |
| 30 | words a Kazakh newspaper would write -> no | contains | §5.2, variant B |
| 31 | Russian words with an everyday Kazakh equivalent -> yes | contains | §5.2 |
| 32 | author-coined hybrids -> yes, even in quotation marks | partly; **contradicts the glossary** | §5.2 gives a Russian stem with a Kazakh ending («качествасы») -> yes, and W2-0753 «колбасшы» = yes agrees with it. The reverse direction and «even in quotation marks» contradict the glossary entry «жемқоризм -> нет» (`4192f7b`, 2026-10-17 02:28 Astana, after v1.2.3; in the second annotator's package). W2-0098 = no follows the glossary. Decided after v1.2.3 (17 Oct) |

| status | conventions | n |
|---|---|---:|
| contains | 1, 7, 8, 13, 14, 17, 23, 30, 31 | 9 |
| contains with gaps or partly | 3, 4, 9, 10, 16, 19, 20, 22, 26, 29 | 10 |
| lacks | 2, 5, 11, 24, 25, 28 | 6 |
| contradicts | 12 (§3.10), 15 (§4), 18 (§3.6), 21 (§6), 32 (glossary) | 5 |
| possible conflict | 6 (§3.10, refunds) | 1 |
| superseded but still in the codebook | 27 (§3.3) | 1 |

Missing conventions go into v1.3 only after the decision.

**One-pass filters** (wave-2 working labels; Python `re`, case-insensitive):
- **#20:** on-topic documents with sentiment 0 that contain an approval marker (поддерживаю, правильно, молодцы, давно пора, қолдаймын, дұрыс).
  - The markers occur in 58 documents, 23 of them on-topic.
  - **6 candidates:** W2-0255, W2-0330, W2-0664, W2-0713, W2-0797, W2-1183.
  - Several are marker false positives: «дұрыс» meaning «properly» or «it is better to», and «молодцы» inside a businessman's quote.
- **#21:** all documents with confidence 1. **5 candidates:** W2-0005, W2-0007, W2-0008, W2-0038, W2-0070.

## Recheck list (one list; no queue until the v1.3 decisions are recorded)

`data/annotation/wave2/recheck/v1.3_affected_list.csv`: 19 documents, with the columns `doc_id`, `source`, `check`, `kappa_document`.
- The sources: #15 (1), #18 (1), #32 (2), the #20 filter (6), the #21 filter (5), the §3.10 digest / #5 (1), #2 / §3.8 (2) and #6 (1).
- 3 of the 19 are kappa documents. As pre-registered, a kappa document is never relabelled toward the second annotator.
- The list has no `priority` and `rules` columns, so the interface cannot open it as an order file. Each document is rechecked once, after v1.3.

## C. Disagreement review (file outside git)

`data/annotation/wave2/coder2_returns/kappa_disagreement_review_2026-10-19.csv` (git-ignored), from the frozen snapshot against the import.
- It holds every kappa document where the two annotators disagree on relevance, or on sentiment when both labelled it on-topic.
- Columns:
  - the text;
  - both labels and both confidences;
  - both annotators' notes;
  - the convention involved (suggested from B, for the author to confirm) and whether it was in v1.2.3;
  - an empty column `cause_owner` (rule gap / ambiguous rule / author's error / second annotator's error / genuinely ambiguous text);
  - an empty column `coder2_reasons` for the second annotator, kept separate from the author's.
- Counts: relevance - author off_topic and second annotator on-topic **15**; author on-topic and second annotator off_topic **2**. Sentiment, both on-topic: **6**.
- No label was changed.
