# Codebook v1.3 draft: tree check and calibration plan (2026-10-19)

**Status.** Codebook v1.3 (`docs/annotation_guidelines.md`) was approved by the author on 2026-10-19 with three fixes to the draft:
- «отличный результат» kept in the closed +1 list;
- §4 `inflation`: a named good without its own topic (food, medicines);
- the agriculture line of the exclusions box.

No label was changed.

## 1. The tree against every codebook rule on relevance

The tree is §0 of the draft: four questions and a box of exclusions.

| rule | content | tree path | agrees |
|---|---|---|---|
| §2.1 | only the visible text | the tree reads the visible text | yes |
| §3.5 | not economic -> `off_topic`; short text without a visible subject | step 1 «no» | yes |
| §3.7 | complaint only about an outlet's error -> `off_topic`; correction with economic content -> topic | step 3: the subject is the error, not the economic object | yes |
| §3.8 (+ v1.3) | explicitly another country or the world economy without Kazakhstan -> `off_topic`; no country named -> Kazakhstan | step 2 | yes |
| §3.9 | advertising by the general rules | the tree as is | yes |
| §3.10 transport | event -> `off_topic`; economic dimension or passengers' money -> `other` | step 4 exception; step 1 | yes |
| §3.10 crime | private fraud, sums of unnamed source, crime statistics -> `off_topic`; budget or state funds -> `other` | step 4 exception | yes |
| §3.10 fines, fees, private money | individual fine, existing fine explained, alimony, family-money policy -> `off_topic`; fee set by the authorities, change of fines as policy -> `other` | step 4 exception; step 1 | yes |
| §3.10 staff; companies and banks | officials' appointments -> `off_topic`; company leadership and corporate news -> `other` | step 4; step 1 (business) | yes |
| §3.10 politics | without economic content -> `off_topic` | step 4 | yes |
| §3.10 diplomacy | stock phrase, list of areas, body or forum name -> `off_topic`; concrete economics -> `other` | step 3 | yes |
| §3.10 digests and calendars | one one-line economic item -> `off_topic`; two or more, or an item with content -> topic | step 3 | yes |
| §3.10 technology, education, science | without money, export or jobs -> `off_topic`; grants from state funds -> `other` | step 4; step 1 | yes |
| §3.10 agriculture | agronomy or weather as an event -> `off_topic`; production, areas, subsidies -> `other` | step 4; step 1 (industries and production) | yes |
| §3.10 labour; financial literacy | conditions or safety without money -> `other`; advice to borrowers -> `other` | step 1 | yes |
| §4 `tariffs` | utility complaints and outage complaints -> `tariffs`; outages in an emergency chronicle -> `off_topic`; water-supply construction without tariffs -> `other` | step 1; step 4 | yes, **after fix A** |
| §4 `other` (generation, grids, station construction) | -> `other` | step 1 | yes, **after fix A** |
| §4 `fuel` | quality, production, volumes without price -> `other` | step 1 (industries and production) | yes, **after fix B** |
| §4 `pensions`, `taxes`, `policy_rate`, `inflation`, `wages`, `currency` | topic rows | step 1 | yes |
| §2.1 agreement | bare agreement without an economic object -> `off_topic` | step 1 | yes |
| known limitation: fraud stories | accusatory framing -> `off_topic`, economic-activity framing -> `other` | step 4 / step 1 | yes; the asymmetry stays a recorded limitation |

**Fixes made in the draft because of this check:**
- **A.** The infrastructure exclusion said «infrastructure ... without money -> `off_topic`». That contradicted §4: water-supply construction without tariffs -> `other` (#15), and station construction -> `other` (v1.2). The exclusion now covers roads, buildings and transport objects; utility and energy infrastructure is an economic object (§4).
- **B.** Step 1 lists «business, markets, **industries and production**». Without it, fuel quality or production without a price, and agricultural production, would fail step 1 although §4 and §3.10 make them `other`.
- **C.** Step 3 names «calendar of events» with digests, and «money mentioned in passing» as not a subject. Both are needed for two of the 17 disagreements (section 2).

## 2. The tree against the 17 relevance disagreements

The per-document table is outside git, in `data/annotation/wave2/coder2_returns/kappa_disagreement_tree_check_2026-10-19.md`, because it names kappa documents.
- 16 of 17 decided outcomes are reproduced. The decided outcome is the primary annotator's label, or the corrected one where the cause is «my error» or «rule gap».
- 1 is not settled by the tree. The primary annotator coded it «genuinely ambiguous text»: at step 2 it is not visible whether another country's economy is meant.
- 2 of the 16 rely on wording added in fix C. 2 rely on step-1 recognition, which the primary annotator coded as genuinely ambiguous.

## 3. Tests the draft affects (fixed 2026-10-19)

`tests/test_coder2_package.py` read the **working** codebook and pinned v1.2.3. With the draft, 4 checks failed (117 passed):
- the version and PDF name;
- §3.10-§3.12 with the OFFICIAL_QUOTE tag;
- the 2026-10-16 decisions;
- the codebook version in the HTML config.

The kappa package was built from v1.2.3 (manifest `guidelines_md_sha256`). The 4 checks now read `docs/annotation_guidelines.md` at git 9ea514f, whose SHA-256 (c87b5482…) equals the manifest's; for the HTML config the package codebook is substituted for `GUIDELINES_MD`. The file: 121 PASS, 0 FAIL. Negative controls: the working v1.3 file in place of the package codebook -> the same 4 checks fail; the codebook blob at 04a2e0c, or a wrong recorded hash -> refused. A version line with a suffix («1.3 (черновик)») stopped `coder2_package.codebook_version` with a ValueError, so the codebook states its status on a separate line.

## 4. The next calibration (plan only; nothing built)

- **Purpose.** Calibrate the next annotator (or the second annotator again) on v1.3 before the new agreement sample, which the author will request with new documents enriched for likely on-topic texts.
- **Items.** **Constructed** boundary pairs, not corpus texts: for each boundary, one text on each side that differs only in the deciding feature.

| boundary | pairs | the deciding feature |
|---|---:|---|
| crime with money | 3 | budget or state funds named / sum of unnamed source / fraud between private persons |
| diplomatic protocol | 3 | concrete trade or investment figures, signed agreement / stock phrase / only the body's or forum's name |
| foreign economy | 3 | explicitly another country without Kazakhstan / no country named -> Kazakhstan / another country with a named Kazakhstan link |
| one-line digests and calendars | 3 | one one-line economic item / two one-line items / one item with content |
| technology without money | 3 | without money, export or jobs / with investment or export / with jobs linked to residents |
| officials' speech | 3 | official's evaluation only -> 0 / author's own evaluation -> its sign / author agrees with the official -> the author's sign |

- 18 pairs, 36 items.
- Each answer gives the label and the tree path (step and rule). The author records the answers before anything is sent.
- **Checks before sending:**
  - every constructed text is checked against the new agreement sample and the 100 kappa texts, whole and by clauses of three words or more (casefold, ё = е); the count must be 0;
  - no W2 or K2 id appears in the package;
  - the tool shows the tree on its first screen.
- **Timing.** Built after v1.3 is approved and committed, and only on the author's request.
