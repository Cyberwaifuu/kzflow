# Labelling conventions, wave 2: from the labelling chat (W2-0107...W2-0753)
Dates: local Astana. Source: decisions made while labelling; not yet checked against codebook v1.2.3.

## Relevance (on-topic / off_topic)
1. Only the visible text counts. No parent post, no reconstructed context; if no economic object is visible -> off_topic. (W2-0122, W2-0272, W2-0279; 15-16 Oct)
2. Country not named in a comment -> Kazakhstan assumed; off_topic by the foreign-economy rule only if the text is explicitly about another country or the global economy. (W2-0364; contrast W2-0289, W2-0305, W2-0352; 16 Oct)
3. Diplomacy: meetings, calls, visits -> off_topic unless concrete economics is named (trade figure, signed supply/investment agreement, sum, named project). A list of cooperation areas ("trade-economic cooperation") and the name of a body ("Eurasian Economic Council") do not count. (W2-0186, W2-0308, W2-0357, W2-0389; on-topic contrast W2-0351; 15-16 Oct)
4. Politics without economic content (Constitution, referendum, parliament, elections, criticism of power, appointments of officials) -> off_topic; if economic measures or an explicit economic evaluation are named -> topic of those. (W2-0188, W2-0190, W2-0194, W2-0200, W2-0366, W2-0391; on-topic contrast W2-0269; 15-16 Oct)
5. Agriculture with an economic dimension (production, areas, harvest, profitability, subsidies, export) -> other; agronomy or weather as an event -> off_topic. (W2-0130; 15 Oct)
6. Transport: money must be the subject (ticket prices, tariffs, purchases, carrier losses) -> economic; refund procedures, booking rules, launch or cancellation of routes -> off_topic. (W2-0191 on-topic; W2-0394, W2-0402 off_topic - W2-0402 by the annotator's decision; 16 Oct)
7. Infrastructure or technology as an event without money -> off_topic. (W2-0387; 16 Oct)
8. Crime chronicle naming budget or social money (theft, benefit fraud, damage to the state with a sum) -> other; dry investigation/court report -> 0; author's outrage -> -1. (W2-0288; 16 Oct)
9. Corporate news of Kazakhstani companies and banks (appointments, boards, results, deals) -> other. (W2-0290, W2-0334, W2-0347; 16 Oct)
10. Labour: pay mentioned -> wages; rights, conditions or unions without money -> other; hiring, employment, unemployment -> other (labour market); appointments of officials as politics -> off_topic. (W2-0189, W2-0202, W2-0344; 15-16 Oct)
11. Financial-literacy posts (advice, borrower/depositor rights) -> other, sentiment 0 unless the author evaluates the situation. (W2-0330; 16 Oct)
12. DIGESTS - CONFLICT WITH v1.2.3 §3.10: here I applied "at least one economic item -> not off_topic; topics from the economic items". §3.10 reportedly says one economic item in one line -> off_topic. (W2-0196 - four items; W2-0324 - two items; 15-16 Oct)

## Topic
13. Prices in general (no named good) -> inflation; named good -> its topic (pump fuel -> fuel; utilities -> tariffs). (W2-0358; 16 Oct)
14. Fuel without prices (production, refineries, fuel quality, who receives the revenue) -> other. (W2-0196, W2-0412; 15-16 Oct)
15. Heating and heating-season preparation -> tariffs, by rule (a). Water supply without tariffs -> other. (W2-0320, W2-0338, W2-0350; 16 Oct)
16. "Our taxes" as money spent by the authorities -> other; taxes themselves (rates, new taxes, burden, inspections) -> taxes. (W2-0283, W2-0379; 16 Oct)
17. Several topics allowed when the interface permits (e.g. special tax regime + budget autonomy -> taxes, other). (W2-0304, W2-0407; 16 Oct)

## Sentiment
18. Government reports: figures and descriptions of a favourable state ("stable", "without failures", "ready", "high quality") -> 0; evaluative words ("successfully", "record") or a stated benefit for people/economy, including a concluding statement of consequence ("strengthens the industry's potential", "will provide", "will give jobs") -> +1. Jobs created listed as one figure among project data -> 0. (W2-0107, W2-0130, W2-0302, W2-0332, W2-0338; 15-16 Oct)
19. Agreement takes the sign of what is agreed with; bare agreement with no economic object in the text -> off_topic. (W2-0112; 15 Oct)
20. Indirect criticism: objecting to an action of the authorities or defending people from it ("people are not to blame", "it is our money") -> -1; merely reporting the action -> 0. (W2-0122, W2-0364; 15-16 Oct)
21. Support for an economic actor vs criticism of the authorities: sign by the explicit evaluative word; if both are explicit -> confidence 1, sign by the stronger. (W2-0299, W2-0343, W2-0355; 16 Oct)
22. Announcements of the channel's own programme, material or event: the thesis is the channel's evaluation - stated benefit -> +1, stated harm -> -1, topic only -> 0. Digest-like announcements with the channel's own harm/benefit framing take that sign. (W2-0184, W2-0192, W2-0324, W2-0404; 15-16 Oct)
23. Quotes of private persons, company executives or foreign persons do not set sentiment (general rule §3.3). (W2-0275, W2-0290, W2-0347; 16 Oct)
24. Wishes without discontent ("it would be good if...") -> 0; with an explicit current harm -> -1. (W2-0407; 16 Oct)
25. Analytical correction without evaluation ("the dollar weakens, not the tenge strengthens") -> 0; debunking with a negative evaluation -> -1. (W2-0370; 16 Oct)
26. Emoji: header markers in news posts (🔥 📌 ⚡ 🗣 📱) are formatting, not evaluation; reaction emoji in comments (👍 ❤️ 😂 🤬 👎) count with the text. (W2-0269, W2-0293; 16 Oct)
27. SUPERSEDED: officials' quoted evaluations under the blind interface were to be tagged OFFICIAL_QUOTE:±1 in notes (W2-0117, W2-0350, W2-0351). Replaced by option (a): the sentiment field is the author's own evaluation; the tag was not applied.

## Code-switching (variant B)
28. Quotations marked by «деген/дейді» without quotation marks are quotations -> no. (W2-0173; 15 Oct)
29. Proper nouns, institution names, abbreviations of institutions, school abbreviations -> no (Күнделік, СОР/СОЧ, АФМ). (W2-0333, W2-0379; 16 Oct)
30. Words a Kazakh newspaper would write -> no (инфляция, кооператив, инвестиция, дипломатия, пирамида, зауыт, суицид). (W2-0112, W2-0273, W2-0299, W2-0355, W2-0362; 15–16 Oct)
31. Russian words with an everyday Kazakh equivalent inside Kazakh sentences -> yes (налог, строгий, тоже самое, наконец-то, еще, ужасный, просто, е мое, ПВО); a Kazakh word inside a Russian sentence -> yes (жақсы). (W2-0283, W2-0286, W2-0320, W2-0342, W2-0372; 16 Oct)
32. Hybrid words coined by the author, stem and affix from different languages in either direction -> yes, even in quotation marks; quotation marks exclude only citations and titles (колбасшы; жемқоризм -> recheck W2-0098). (W2-0373, W2-0753; 16–17 Oct)