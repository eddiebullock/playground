# Citations in the ICML 2027 draft

Checked 2026-12-13. The 24 rows after barrett2019emotional were added later the same day, for the revision (EmoNet-Face, also added to the bibliography, is not cited): a research agent confirmed each record on a primary source (publisher, DOI resolver, PMLR, ACL Anthology, CVF, OpenReview or arXiv), and three were spot-checked again. `latex/references.bib` was generated from the records named below (Crossref, arXiv API, DataCite, and OpenAlex for two abstracts), fetched with a generic client name and no contact details. Nothing was typed from memory.

**Rechecked 2026-12-22** by a citation-verification agent against primary sources (DOI resolvers, Crossref, CVF, ACM, OpenReview, arXiv, publisher pages); its corrections are applied in the draft and noted in the rows below, and six references were added (end of the table).

Reading level is what has been read for the use the draft makes of the work. "NHB row N" means the entry and its reading level come from `research/paper/v2/references.md` row N, which records the full history. Rows marked **check** need the authors' attention before submission.

| Key | Identifier | Reading level | Used for |
|---|---|---|---|
| strachan2026gpt4o | doi 10.1016/j.chb.2026.108992; arXiv 2410.22309 | read in full (arXiv version), NHB row 1 | VLMs against human norms, RMET |
| refoua2026crossethnic | doi 10.1038/s41598-026-39292-y | NHB row 2 | VLMs against human norms, RMET |
| nelson2025evaluating | doi 10.1038/s41746-025-01985-5 | read in full, NHB row 3 | VLMs on posed expressions |
| schyns2022degrees | doi 10.1016/j.tics.2022.09.003 | read in full, NHB row 4 | Three degrees of equivalence |
| zheng2024selectors | arXiv 2309.03882 | read in full, NHB row 5. Venue confirmed 2026-12-22: ICLR 2024 spotlight (OpenReview shr9PXz7T0) | Option-ID bias |
| pezeshkpour2023order | arXiv 2308.11483 | read in full, NHB row 6 | Option-order sensitivity |
| goyal2017vqa2 | doi 10.1109/CVPR.2017.670; arXiv 1612.00837 | abstract (arXiv API, 2026-12-13); venue and pages from Crossref | Models that ignore the image |
| chen2024mmstar | doi 10.52202/079017-0850; arXiv 2403.20330 | abstract (arXiv API, 2026-12-13). Venue confirmed 2026-12-22: NeurIPS 2024, vol. 37, pp. 27056-27087; the entry is now @inproceedings | Items answerable without the image |
| geirhos2020beyond | arXiv 2006.16736 | read in full, NHB row 15; venue from the arXiv comment | Error consistency |
| jack2012facial | doi 10.1073/pnas.1200155109 | partial, NHB row 18 (supports use as a reverse-correlation source with random AUs) | Reverse correlation |
| jack2014dynamic | doi 10.1016/j.cub.2013.11.064 | partial (main text), NHB row 42 | Reverse correlation with a face grammar |
| snoek2023testing | doi 10.1126/sciadv.abq8421 | read in full, NHB row 19 | Human data; AU theory models tested on random-AU data |
| snoek2022data | doi 10.21942/uva.21261885.v1 (DataCite) | data downloaded and inspected, NHB row 25 | Human data deposit |
| liu2022facial | doi 10.1016/j.cub.2021.10.035 | partial (STAR Methods for Experiment II), NHB row 60 | Second human sample |
| hallmen2026parsed | arXiv 2610.08162 | read in full (main paper), NHB row 12 | Readout choice can reverse conclusions |
| zhao2027robustness | doi 10.1016/j.patcog.2026.115177 | abstract (OpenAlex, 2026-12-13); full text still not obtained on 2026-12-22 (Crossref lists it as open access, CC BY-NC-ND); the abstract supports each claim the draft makes. **check**: read the full text | Closest prior work; composite faces, congruency effects opposite to people's |
| geirhos2020shortcut | doi 10.1038/s42256-020-00257-z; arXiv 2004.07780 | abstract (arXiv API, 2026-12-13) | Shortcut learning |
| sclar2024quantifying | arXiv 2310.11324 | abstract (arXiv API, 2026-12-13); venue from the arXiv comment | Prompt-format sensitivity |
| raji2021everything | arXiv 2111.15366 | abstract (arXiv API, 2026-12-13); venue from the arXiv comment | Construct validity of benchmarks |
| wallach2025position | arXiv 2502.00561 | abstract (arXiv API, 2026-12-13); venue from the arXiv comment | Evaluation as measurement |
| bean2025measuring | arXiv 2511.04703 | abstract (arXiv API, 2026-12-13); venue from the arXiv comment | Construct validity of LLM benchmarks |
| golan2020controversial | doi 10.1073/pnas.1912334117; arXiv 1911.09288 | abstract (arXiv API, 2026-12-13) | Synthesised stimuli test models more severely than natural images |
| bowers2023deep | doi 10.1017/S0140525X22002813 | abstract (Crossref, 2026-12-13) | Behavioural prediction does not establish shared features |
| han2023system | arXiv 2302.06677 | read in full, NHB row 16 | Responses may not identify a system |
| daube2021grounding | doi 10.1016/j.patter.2021.100348 | checked 2026-12-22 against the paper: the draft now says the networks' linear read-outs were fitted to human similarity ratings of random faces and their reverse-correlation features compared with the humans', for familiar-face identity | DNNs against human reverse-correlation features, face identity |
| karren2002review | doi 10.1177/109442802237115 | abstract level, NHB row 66 | Policy capturing |
| weller2026whose | arXiv 2605.25256 | read in full, NHB row 62. Workshop acceptance not checked against the listing, so cited as arXiv | Regression-weight comparison of LLMs with organisations |
| huynh2026facr | arXiv 2606.15779 | read in full, NHB row 20 | AU interventions inside an affective model |
| chang2024libreface | arXiv 2308.10713 | read in full, NHB row 27. Venue and pages confirmed 2026-12-22 on CVF: WACV 2024, pp. 8205-8215 | AU detector |
| robins1986new | doi 10.1016/0270-0255(86)90088-6 | record verified 2026-12-22 (Mathematical Modelling 7(9-12):1393-1512); full text not obtained; cited, as in the NHB draft, as the origin of G-computation | G-computation |
| gilbert2021facshuman | doi 10.3758/s13428-021-01559-9 | read in full, NHB row 29 | Renderer |
| oreilly2016eu | doi 10.3758/s13428-015-0601-4 | read in full, NHB row 14 | EU-Emotion stimuli and norms |
| barrett2019emotional | doi 10.1177/1529100619832930 | partial, NHB row 24 (Executive Summary and conclusions) | Inferring felt states from faces |
| liu2024mmbench | doi 10.1007/978-3-031-72658-3_13 | record verified on a primary source; Section 4.3 confirmed to describe CircularEval as circularly shifting the choices | Rotating options through every position |
| balakrishnan2020causal | doi 10.1007/978-3-030-58523-5_32 | record verified on a primary source; description corrected 2026-12-22 after a re-read (chosen attributes varied, others left constant, human annotations correct for generator errors) | Causal benchmarking of face analysis with synthesised faces |
| hursch1964some | doi 10.1037/h0041729 | record verified on a primary source; cited for the lens model | Lens model |
| tucker1964suggested | doi 10.1037/h0047061 | record verified on a primary source; verified via secondary sources on 2026-12-22. The sentence now says the correlation between two systems' responses across stimuli (Appendix H.1) | Lens model equation |
| karelaia2008determinants | doi 10.1037/0033-2909.134.3.404 | record verified on a primary source; a published correction exists (doi 10.1037/a0013550), not read. No number from it is quoted | Lens model meta-analysis |
| murray2011classification | doi 10.1167/11.5.2 | record verified on a primary source; cited for the method | Classification images (reverse correlation) |
| gosselin2001bubbles | doi 10.1016/S0042-6989(01)00097-9 | record verified on a primary source; cited for the method | Bubbles (reverse correlation) |
| rajalingham2018largescale | doi 10.1523/JNEUROSCI.0388-18.2018 | record verified on a primary source; cited for the method | Image-level behavioural comparison |
| fel2022harmonizing | doi 10.52202/068431-0685 | record verified on a primary source (NeurIPS byline: Rodriguez Rodriguez) | Aligning strategies with people's |
| sucholutsky2025getting | TMLR 2025, openreview Hiq7lUh4Yn | record verified on a primary source | Representational alignment |
| tsangko2025reading | doi 10.1109/ACCESS.2025.3636968; arXiv 2506.19079 | read in full (arXiv v1), NHB row 23. Four-author published byline confirmed 2026-12-22; the draft no longer attributes "confounded" to the authors | Teeth visibility and VLM accuracy; teeth visibility varies with category |
| lian2024gpt4v | doi 10.1016/j.inffus.2024.102367 | record verified on a primary source; cited as an answer-scored benchmark | Emotion benchmarks |
| lian2025affectgpt | PMLR 267 | record verified on a primary source; cited as an answer-scored benchmark | Emotion benchmarks |
| wang2024answer | doi 10.18653/v1/2024.findings-acl.441 | record verified on a primary source; the claim is the title's | First-token probabilities against text answers |
| tong2024eyes | doi 10.1109/CVPR52733.2024.00914 | record verified on a primary source; the claim is the abstract's | Visual shortcomings of multimodal LLMs |
| yu2012perception | doi 10.1016/j.cag.2011.12.002 | record verified on a primary source; cited for the face grammar platform | Generative face grammar |
| belsley1980regression | doi 10.1002/0471725153 | record verified on a primary source; cited for the method | Collinearity diagnostics |
| bhattacharyya2025evaluating | doi 10.18653/v1/2025.findings-naacl.97; arXiv 2502.05660 | read in full (arXiv v1), NHB row 8; published record verified | Coded study |
| zhao2026emotion | arXiv 2608.17102 | read in full (arXiv v1), NHB row 9; abstract page rechecked 2026-12-13 | Coded study |
| xing2026emotion | arXiv 2609.34742 | read in full (arXiv v1), NHB row 10; a withdrawn ICLR 2027 submission per OpenReview, so cited as arXiv | Coded study |
| agarwal2026vision | doi 10.1007/978-3-032-37020-4_9; arXiv 2604.15280 | read in full (arXiv v2), NHB row 11; ECCV 2026 record verified | Coded study |
| zhang2026interpreting | PMLR 306; arXiv 2605.21980 | read in full (arXiv v2), NHB row 13; ICML 2026 record verified | Coded study |
| jia2026face | doi 10.1145/3767308.3838643; arXiv 2611.30288 | abstract (arXiv page, 2026-12-13); pages 16784-16791 and publisher (ACM) added 2026-12-22; Appendix I now describes its conditions as degrading facial detail or structure, or removing the visual stream | Degrading the face; body and scene compensate |
| schafer2026used | arXiv 2612.01612 | abstract (arXiv page, 2026-12-13); verified again 2026-12-22 | Altering an input shows it is used, not that it is read |
| qwen2025qwen3vl | arXiv 2511.21631 | record verified 2026-12-22 (arXiv; covers the 8B and 32B dense models); cited by first author and others | Model report |
| gemma2026gemma4 | arXiv 2607.02770 | record verified 2026-12-22 (arXiv; author form as the model cards ask; covers E4B and 31B) | Model report |
| clark2026molmo2 | arXiv 2601.10611 | record verified 2026-12-22 (arXiv v4 author list; the report names Molmo2-O-7B) | Model report |
| hu2025openface3 | doi 10.1109/FG61629.2025.11099277; arXiv 2506.02891 | record verified 2026-12-22 (Crossref) | Second AU detector |
| holm1979simple | Scand. J. Stat. 6:65-70 (no DOI) | record verified 2026-12-22 (OpenAlex); issue number and JSTOR URL not confirmed (automated access blocked) | Holm correction |
| westfall1993resampling | ISBN 978-0-471-55761-6 | record verified 2026-12-22 (Wiley product page; Open Library) | Step-down correction for the stimulus edits |
| petersen2012diagnosing | doi 10.1177/0962280210386207 | record fetched from Crossref 2026-12-25 (Statistical Methods in Medical Research 21(1):31-54, print February 2012; online 2010); abstract level; cited for the positivity assumption, a standard use | Positivity (overlap) as the condition Proposition 1 formalises |
| cinelli2020making | doi 10.1111/rssb.12348 | record fetched from Crossref 2026-12-25 (JRSS-B 82(1):39-67, print February 2020; online 2019); abstract level; cited for omitted-variable bias, a standard use | Omitted-variable bias, the principle Proposition 3 formalises |
| agrawal2024pixtral | arXiv 2410.07073 | record verified 2026-12-25 (arXiv API; title and first author; the abstract names Pixtral-12B and its Apache 2.0 release) | Model report for the A10 panel model |
| wang2025internvl35 | arXiv 2508.18265 | record verified 2026-12-25 (arXiv API; title and first author of 75) | Model report for the A10 panel model |
| steiger1980tests | doi 10.1037/0033-2909.87.2.245 | record fetched from Crossref 2026-12-25 (Psychological Bulletin 87(2):245-251, March 1980); bibliographic level; cited for Williams's t for two dependent correlations that share a variable, a standard use | Paired test of two cross-model correlations (E22, E24) |

## Removed from the draft on 2026-12-13

- Tong et al., Cambrian-1 (arXiv 2406.16860). Its abstract does not state the claim it was cited for (answers without the image); the two remaining citations carry it.
- Hammond, Hursch and Todd (1964). Bibliographic level only (NHB row 65), so not cited here. Policy capturing is cited through Karren and Barringer.

## Not yet cited, worth reading

From `LIT_RECHECK_2026-12-13.md`, unverified: the concurrent ICLR 2027 submission on emotion interpretability in multimodal models (OpenReview id vTja4GffC0); Zhan et al. 2019; Tian, Song and Liu 2025; Li et al., NaturalBench.

**Added 2026-12-25** for the restructured draft (`latex/main_v3.tex`), each checked on a primary record that day:

| Key | Identifier | Reading level | Used for |
|---|---|---|---|
| adebayo2022posthoc | ICLR 2022 (iclr.cc poster 6565); arXiv 2212.04629 | abstract and summary of findings (ICLR page, arXiv) | Planting a known spurious signal to test an explanation method |
| debruine2017london | doi 10.6084/m9.figshare.5047666.v1 (DataCite: issued 2017, CC BY 4.0; the unversioned DOI resolves to a 2021 version) | dataset record and licence; consent statement as quoted in DECISIONS (E25) | E25's photographs |
| wei2026magicface | doi 10.1109/TMM.2026.3739864 (Crossref: IEEE Transactions on Multimedia, 2026); arXiv 2501.02260 | abstract, code and model card (E25's definition) | E25's editor |
| brendel2019approximating | ICLR 2019; arXiv 1904.00760 (arXiv API record: authors, title, ICLR 2019 comment) | abstract (arXiv) | Local-patch features suffice for ImageNet: why a tile-shuffled system stays accurate (E44) |
| geirhos2018generalisation | NeurIPS 2018 (vol. 31); arXiv 1808.08750 (arXiv API record) | abstract (arXiv) | Networks are less robust than people to image degradations (twelve types), so a restricted input lowers a network's accuracy (E44) |
| baker2018deep | doi 10.1371/journal.pcbi.1006613 (Crossref: PLOS Computational Biology 14(12), e1006613, 2018) | title and record only (Crossref; no abstract in the record) | Cited only for its title's claim, that deep convolutional networks do not classify by global object shape (E44's tile system) |
| malhotra2020hiding | doi 10.1016/j.visres.2020.04.013 (Vision Research 174, 57-68, 2020; Bristol repository record) | abstract (repository and search summary) | Networks trained with a planted diagnostic feature (down to a single pixel) rely on it rather than on shape: planted features, but not a test of metrics against people |
| jang2024improved | doi 10.1038/s41467-024-45679-0 (Nature Communications 15, 2024) | abstract (search summary of the Nature and PMC pages) | Blur-trained networks are more shape-sensitive and correspond better with human perception: an example of a human-likeness claim (related work) |
| tuli2021convolutional | CogSci 2021; arXiv 2105.07197 (arXiv API record: authors, title) | abstract (arXiv) | Uses error consistency to argue that vision transformers' errors match people's more closely than CNNs': a published strategy-like claim from error consistency (related work) |
| naseer2021intriguing | NeurIPS 2021 (spotlight); arXiv 2105.10497 (arXiv API record: authors, title) | abstract (arXiv) | Vision transformers are robust to patch permutations: why the tile restriction is weak for some networks (E44 flags) |
| hermann2020origins | NeurIPS 2020 (oral); arXiv 1911.09071 (arXiv API record: authors, title) | abstract (search summary of the NeurIPS and arXiv pages) | Texture bias depends mainly on data augmentation (related work; E41's training confound) |
