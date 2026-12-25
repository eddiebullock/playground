# Literature recheck for the ICML version (2026-12-13)

**Status: a research agent's report, recorded as it gave it. The main session has not yet verified these entries.** Each entry is checked against its source before it is cited, and nothing is cited unread (GOALS rule 5). The agent states that it opened every entry not marked otherwise. Where it saw only metadata or an abstract, that is said in the entry. A cited entry moves to `research/paper/icml2027/references.bib` with the date it was checked.

**Coverage, as reported.**
- About 45 queries across web search, the arXiv API (including date-limited sweeps from 15 October to 13 December 2026), Crossref, Semantic Scholar and three OpenReview searches of ICLR 2027 submissions.
- PMC, PubMed, ScienceDirect, Science and the CVF site blocked automated fetches. For those the agent used Crossref or Semantic Scholar records.

## Verdict on the novelty of contribution 3 (cue alignment under randomisation)

The claim holds as worded. No paper, preprint or ICLR 2027 submission was found that compares a VLM's responses to named facial cues with cue effects estimated from human observers under randomised presentation. Two qualifiers carry it:

- **"VLM".** With "deep network" in its place, the claim is false for face identity: Daube et al. (2021) compared DNN features with human reverse-correlation features on randomly generated 3D faces.
- **"Named facial cues".** Snoek et al. (2023) tested AU-based models, which are not image-computable, against human random-AU data.

**Suggested wording:** "no study comparing a VLM's responses to named facial action units with AU effects estimated from human observers under randomised AU presentation; the nearest precedents compare DNNs with human reverse-correlation features for face identity (Daube et al., 2021) or AU-based models with random-AU human data (Snoek et al., 2023)."

**Contribution 4 is more exposed.** See Zhao et al. below, and Strachan et al. in section C.

## A. Novelty

### Models compared with randomised human cue effects

- **Daube, Xu, Zhan, Webb, Ince, Garrod and Schyns, 2021.** *Patterns* 2:100348, doi 10.1016/j.patter.2021.100348.
  - Five DNNs predicted human similarity ratings of random 3D faces. Reverse correlation showed that the better DNNs share human shape and texture features.
  - The closest precedent in method, but for identity rather than AUs, and for DNNs rather than VLMs.
- **Snoek, Jack, Schyns, Garrod et al., 2023.** *Science Advances* 9:eabq8421, doi 10.1126/sciadv.abq8421.
  - AU-based theory models predict Western and East Asian categorisations of generative-face-grammar animations. No image-computable model is tested.
  - Abstract read via Semantic Scholar. The human-side precedent.
- **Schyns, Snoek and Daube, 2022.** *Trends in Cognitive Sciences* 26:1090-1102, doi 10.1016/j.tics.2022.09.003. Degrees of brain-DNN equivalence: the same outputs, then the same features, then the same computations. This frames contributions 2 and 3.
- **Zhan, Garrod, van Rijsbergen and Schyns, 2019.** *Nature Human Behaviour* 3:817-826, doi 10.1038/s41562-019-0625-3. Human reverse correlation of face identity, with no DNN.
- **Tian, Song and Liu, 2025.** *Cognition* 254:106008, doi 10.1016/j.cognition.2024.106008. Reverse correlation on a face-identity CNN, with no human AU comparison.
- **Zhou, Yang, Meng and Zhou, 2022.** *Science Advances* 8:eabj4383, doi 10.1126/sciadv.abj4383. Expression units in VGG-Face show human-like confusions. No AUs.
- **Gaya-Morey et al., 2024.** arXiv 2401.11835. Heatmaps from 12 FER networks compared with face regions defined by Ekman and Friesen (IoU about .27). The regions are prescribed, not measured from human observers.
- **Azari et al., 2026, "Chehre".** arXiv 2606.21657. Video-language models compared with human label distributions on synthetic faces. No cue effects.
- **Xu, Garrod, Scholte, Ince and Schyns, 2018.** CVPR Workshops. Bubbles applied to a ResNet trained on generated identities. Listing only: the CVF site returned 403.

### Generative face grammar, or Snoek or Liu stimuli or data, used with DNNs or VLMs

None found beyond the identity work above.

### Face-dependence controls

No face-swap control was found. Partial probes:

- **MIME,** arXiv 2611.30288. Degrades the face in steps; see section C.
- **Saim et al., 2025,** arXiv 2509.19595. Face-masked images; model attention concentrates on the face.
- **Popescu, Florea and Florea, 2025.** *Electronics* 14:3311. People pasted onto unrelated backgrounds changed VLM predictions in 93% of cases. This swaps the context, not the face.

MME-Emotion, EmoBench-M and FERBench were read in full. None has a blind, swapped or masked-face condition, which supports the audit of eight papers. Do not claim more broadly that VLM-emotion work never probes face reliance.

### AU interventions

None on off-the-shelf VLMs with a human comparison.
- **FACR** (Huynh et al., arXiv 2606.15779) and **CausalAffect** (Hu et al., arXiv 2512.00456) intervene on AUs inside their own models' latent space, with no human data.
- **DSPO** (arXiv 2609.36775) masks image regions only as a training signal.

### Cite and contrast

- **Zhao, Sun, Li, Liu, Ma, Fu and Wang, "Robustness of multimodal large language models in facial expression recognition: A human-comparative study".** *Pattern Recognition* 183:115177 (March 2027 issue; Crossref record created 24 October 2026), doi 10.1016/j.patcog.2026.115177.
  - Compares MLLMs with humans on composite faces and on restricted facial information. MLLMs were more accurate on incongruent than on congruent composites, the reverse of humans.
  - Seen as Crossref metadata and a search-result abstract; the full text was blocked. A related preprint, chinaxiv 202604.00200, lists facial action units among its keywords.
  - Direct prior work for contribution 4.
- **Concurrent ICLR 2027 submission, "Emotion Interpretability in Multimodal Models: Disentangling Behavioral, Representational, and Interventional Evidence".** openreview.net/forum?id=vTja4GffC0.
  - 240 acted face clips and Qwen VLMs, including Qwen3-VL-32B. It compares transcripts with single frames and tests activation steering.
  - No AUs and no human cue effects. The setting overlaps; check it.

## B. Evaluation-validity context

- **Goyal et al., 2017,** arXiv 1612.00837. Complementary image pairs defeat language priors; the ancestor of swap controls.
- **Chen et al., MMStar, NeurIPS 2024,** arXiv 2403.20330. Many items can be answered without the image.
- **Tong et al., Cambrian-1, NeurIPS 2024,** arXiv 2406.16860. How much benchmarks depend on vision; CV-Bench.
- **Li et al., NaturalBench, NeurIPS 2024,** arXiv 2410.14669. Paired items stop blind solutions.
- **Buch et al., CVPR 2022,** arXiv 2206.01720. A single-frame probe solves many video benchmarks.
- **Liu et al., TempCompass,** arXiv 2403.00476. Conflicting videos expose weak temporal perception.
- **Zheng et al., ICLR 2024,** arXiv 2309.03882. Bias towards option IDs; justifies rotating answer positions.
- **Pezeshkpour and Hruschka, 2023,** arXiv 2308.11483. Option-order sensitivity.
- **Sclar et al., ICLR 2024,** arXiv 2310.11324. Prompt-format sensitivity; justifies a fixed prompt.
- **Hallmen et al., 2026,** arXiv 2610.08162. How answers are read out (parsed text against the probability of "yes") reverses conclusions about VLMs on facial emotion.
- **Bean et al., NeurIPS 2025 Datasets and Benchmarks,** arXiv 2511.04703. Construct validity of LLM benchmarks.
- **Wallach et al., ICML 2025 position paper,** arXiv 2502.00561. Evaluation as social-science measurement.
- **Raji et al., NeurIPS 2021 Datasets and Benchmarks,** arXiv 2111.15366. The limits of construct claims made from benchmarks.
- **Geirhos et al., 2020, *Nature Machine Intelligence*,** arXiv 2004.07780. Shortcut learning.
- **Geirhos, Meding and Wichmann, NeurIPS 2020,** arXiv 2006.16736. Error consistency.
- **Geirhos et al., NeurIPS 2021,** arXiv 2106.07411. The model-against-human benchmark.
- **Geirhos et al., ICLR 2019,** arXiv 1811.12231. Cue-conflict stimuli.
- **Golan, Raju and Kriegeskorte, PNAS 2020,** arXiv 1911.09288. Natural stimuli separate models poorly; supports contribution 2.
- **Bowers et al., *Behavioral and Brain Sciences* 46 (2023),** doi 10.1017/S0140525X22002813. Predicting behaviour does not establish mechanism.
- **Subramanian et al., NeurIPS 2023,** arXiv 2309.13190. DNN spatial-frequency channels are wider than human ones; a precedent for the spatial-frequency edits.
- **Barrett et al., 2019, *Psychological Science in the Public Interest* 20:1-68,** doi 10.1177/1529100619832930. The validity of inferring emotion from facial movements.
- **Affective benchmarks.** None of these estimates face dependence.
  - GPT-4V with Emotion, arXiv 2312.04293.
  - EmoBench-M, arXiv 2502.04424.
  - MME-Emotion, arXiv 2508.09210.
  - FERBench, arXiv 2511.00389.
  - EmotionHallucer, arXiv 2505.11405.
  - Bhattacharyya and Wang, NAACL 2025 Findings, arXiv 2502.05660.

## C. November and December 2026

- **Pandey, Baktashmotlagh, Portmann, Dolnicar and Layeghy,** arXiv 2611.36984 (27 November).
  - Zero-shot Qwen3-VL-8B and Gemma 4 12B on DFEW and MAFW.
  - 61.69% of Qwen3-VL's errors match a minority annotator vote, against 43.13% when shuffled.
  - The same model families as this study.
- **Li et al., PsyPhys-Bench,** arXiv 2612.13820 (8 December). 31 VLMs recognise emotion well above chance, but their physiological estimates do not track contact sensors (r at most .17).
- **Jia et al., MIME,** arXiv 2611.30288 (23 November; ACM MM 2026). Degrades the face in steps for seven MLLMs. The closest face-reliance probe; cite it next to contribution 1.
- **Jack, Zhou, Yu, Wang, Yan and Schyns, "Toward psychologically grounded validation of social robotics".** *Science Robotics* 11:eaeg9199 (2 December), doi 10.1126/scirobotics.aeg9199.
  - "Minimum Viable Validation", from the Glasgow lab whose data are used here.
  - Abstract read via Crossref.
- **Schaefer et al., "Used Is Not READ",** arXiv 2612.01612 (1 December). "Altering or removing an input shows only that it is used, not that it is read." This is the step from contribution 1 to contribution 2, made for driving VLMs.
- **Yazdani, Gipp and Wahle,** arXiv 2612.02145 (1 December). Swapping in a random image leaves multimodal named-entity recognition unchanged: a swap control in another domain.
- **Strachan et al., "GPT-4o reads the mind in the eyes".** *Computers in Human Behavior* 181:108992 (August 2026), arXiv 2410.22309. The Reading the Mind in the Eyes test with inversion. Reviewers will expect it.
- **Lower relevance.**
  - AffToM, arXiv 2611.02725.
  - Yuan, Zeng and Shan, arXiv 2611.08138.
- **Excluded as unverified.** Murray and Boynton, VSS 2024 (the page returned 404).
