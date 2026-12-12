# Citations in the ICML 2027 draft

Checked 2026-12-13. `latex/references.bib` was generated from the records named below (Crossref, arXiv API, DataCite, and OpenAlex for two abstracts), fetched with a generic client name and no contact details. Nothing was typed from memory.

Reading level is what has been read for the use the draft makes of the work. "NHB row N" means the entry and its reading level come from `research/paper/v2/references.md` row N, which records the full history. Rows marked **check** need the authors' attention before submission.

| Key | Identifier | Reading level | Used for |
|---|---|---|---|
| strachan2026gpt4o | doi 10.1016/j.chb.2026.108992; arXiv 2410.22309 | read in full (arXiv version), NHB row 1 | VLMs against human norms, RMET |
| refoua2026crossethnic | doi 10.1038/s41598-026-39292-y | NHB row 2 | VLMs against human norms, RMET |
| nelson2025evaluating | doi 10.1038/s41746-025-01985-5 | read in full, NHB row 3 | VLMs on posed expressions |
| schyns2022degrees | doi 10.1016/j.tics.2022.09.003 | read in full, NHB row 4 | Three degrees of equivalence |
| zheng2024selectors | arXiv 2309.03882 | read in full, NHB row 5. **check**: venue (ICLR 2024) is from the arXiv comment | Option-ID bias |
| pezeshkpour2023order | arXiv 2308.11483 | read in full, NHB row 6 | Option-order sensitivity |
| goyal2017vqa2 | doi 10.1109/CVPR.2017.670; arXiv 1612.00837 | abstract (arXiv API, 2026-12-13); venue and pages from Crossref | Models that ignore the image |
| chen2024mmstar | arXiv 2403.20330 | abstract (arXiv API, 2026-12-13). Cited as arXiv; **check**: NeurIPS 2024 per the literature recheck, not confirmed here | Items answerable without the image |
| geirhos2020beyond | arXiv 2006.16736 | read in full, NHB row 15; venue from the arXiv comment | Error consistency |
| jack2012facial | doi 10.1073/pnas.1200155109 | partial, NHB row 18 (supports use as a reverse-correlation source with random AUs) | Reverse correlation |
| jack2014dynamic | doi 10.1016/j.cub.2013.11.064 | partial (main text), NHB row 42 | Reverse correlation with a face grammar |
| snoek2023testing | doi 10.1126/sciadv.abq8421 | read in full, NHB row 19 | Human data; AU theory models tested on random-AU data |
| snoek2022data | doi 10.21942/uva.21261885.v1 (DataCite) | data downloaded and inspected, NHB row 25 | Human data deposit |
| liu2022facial | doi 10.1016/j.cub.2021.10.035 | partial (STAR Methods for Experiment II), NHB row 60 | Second human sample |
| hallmen2026parsed | arXiv 2610.08162 | read in full (main paper), NHB row 12 | Readout choice can reverse conclusions |
| zhao2027robustness | doi 10.1016/j.patcog.2026.115177 | abstract (OpenAlex, 2026-12-13); full text not obtained. **check**: read the full text | Closest prior work; composite faces, congruency effects opposite to people's |
| geirhos2020shortcut | doi 10.1038/s42256-020-00257-z; arXiv 2004.07780 | abstract (arXiv API, 2026-12-13) | Shortcut learning |
| sclar2024quantifying | arXiv 2310.11324 | abstract (arXiv API, 2026-12-13); venue from the arXiv comment | Prompt-format sensitivity |
| raji2021everything | arXiv 2111.15366 | abstract (arXiv API, 2026-12-13); venue from the arXiv comment | Construct validity of benchmarks |
| wallach2025position | arXiv 2502.00561 | abstract (arXiv API, 2026-12-13); venue from the arXiv comment | Evaluation as measurement |
| bean2025measuring | arXiv 2511.04703 | abstract (arXiv API, 2026-12-13); venue from the arXiv comment | Construct validity of LLM benchmarks |
| golan2020controversial | doi 10.1073/pnas.1912334117; arXiv 1911.09288 | abstract (arXiv API, 2026-12-13) | Synthesised stimuli test models more severely than natural images |
| bowers2023deep | doi 10.1017/S0140525X22002813 | abstract (Crossref, 2026-12-13) | Behavioural prediction does not establish shared features |
| han2023system | arXiv 2302.06677 | read in full, NHB row 16 | Responses may not identify a system |
| daube2021grounding | doi 10.1016/j.patter.2021.100348 | abstract (OpenAlex, 2026-12-13). **check**: read the full text, since it is the nearest precedent | DNNs against human reverse-correlation features, face identity |
| karren2002review | doi 10.1177/109442802237115 | abstract level, NHB row 66 | Policy capturing |
| weller2026whose | arXiv 2605.25256 | read in full, NHB row 62. Workshop acceptance not checked against the listing, so cited as arXiv | Regression-weight comparison of LLMs with organisations |
| huynh2026facr | arXiv 2606.15779 | read in full, NHB row 20 | AU interventions inside an affective model |
| chang2024libreface | arXiv 2308.10713 | read in full, NHB row 27. **check**: venue (WACV 2024) is from the arXiv comment | AU detector |
| robins1986new | doi 10.1016/0270-0255(86)90088-6 | **check**: snippet only, NHB row 56 (full text not obtained); cited, as in the NHB draft, as the origin of G-computation | G-computation |
| gilbert2021facshuman | doi 10.3758/s13428-021-01559-9 | read in full, NHB row 29 | Renderer |
| oreilly2016eu | doi 10.3758/s13428-015-0601-4 | read in full, NHB row 14 | EU-Emotion stimuli and norms |
| barrett2019emotional | doi 10.1177/1529100619832930 | partial, NHB row 24 (Executive Summary and conclusions) | Inferring felt states from faces |

## Removed from the draft on 2026-12-13

- Tong et al., Cambrian-1 (arXiv 2406.16860). Its abstract does not state the claim it was cited for (answers without the image); the two remaining citations carry it.
- Hammond, Hursch and Todd (1964). Bibliographic level only (NHB row 65), so not cited here. Policy capturing is cited through Karren and Barringer.

## Not yet cited, worth reading

From `LIT_RECHECK_2026-12-13.md`, unverified: the concurrent ICLR 2027 submission on emotion interpretability in multimodal models (OpenReview id vTja4GffC0); Zhan et al. 2019; Tian, Song and Liu 2025; Li et al., NaturalBench.
