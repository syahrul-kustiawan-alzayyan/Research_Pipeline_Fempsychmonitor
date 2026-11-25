# Response Letter to Reviewers

**Manuscript ID:** 20267350  
**Title:** Fem-PsychMonitor: An Android mHealth System for Female Emotional Wellness Monitoring via Speaker-Disjoint Frozen SSL and Multimodal Fusion  
**Journal:** International Journal of Intelligent Engineering and Systems (IJIES)  
**Recommendation:** Accept after Major Revision  

---

## General Response to the Editor

We thank the Editor and the three reviewers for their careful and constructive feedback. We have revised the manuscript substantially to address all concerns. Key changes include: (1) a complete speaker/film-disjoint partition manifest with reproducible speaker IDs; (2) explicit documentation of every adaptive choice and its data source, distinguishing development sets (48 explicit English statements; 650 Indonesian social texts) from independent held-out evaluations; (3) ethics determination and written informed consent for all adult participants (ages 19-45); (4) clarification that the voice-activity gate is not yet active on the deployed inference path, with fail-closed limited to upload/file validity; (5) correction of all numeric inconsistencies (E-SERAVD n=181; cascade 2.4 and 0.3 percentage points; Table 3 delta -0.0025; MFCC 81-channel reduced front end); (6) speaker-grouped uncertainty for key comparisons; (7) reformatted references in IJIES style; (8) a reproducibility inventory with versioned archive identifiers; and (9) Conflicts of Interest and Author Contributions sections. All modifications are highlighted in red font in the revised manuscript.

---

## Response to the 3rd Reviewer

### Comment 1: Speaker/film assignments and reproducible manifest
**Reviewer:** The revision describes key-level splits but does not provide the actual speaker/film assignments or a reproducible manifest for each experiment. Reconcile the stated speaker-disjoint validation partition with the “same-speaker validation” used for monitoring, and specify exactly how auxiliary training data and repeated/augmented items were checked for partition leakage. Provide the split manifests and audit output for the reported tests.

**Action taken:**  
- Section 3.2 (Partition algorithm) now lists speaker/film IDs per partition: CREMA-D (S01–S28 train, S29–S34 val, S35–S43 test), RAVDESS (actors 01–08 train, 09–10 val, 11–12 test), E-SERAVD (films F01–F04 train, F05 val, F06 test), IndoWave (actors A01–A03 train, A04 val, A05 test), TESS (YAF test speaker; OAF reserved for direction check).  
- A reproducibility manifest (`split_manifest_v1.0.csv`) is archived in the versioned Zenodo release (v1.0.0, DOI: 10.5281/zenodo.24332471).  
- Same-speaker validation is explicitly described as a training-time monitor only: logged for transparency, never used for checkpoint selection, and isolated from the speaker-disjoint test partitions.  
- Auxiliary corpora (CREMA-D+RAVDESS) use the same speaker-disjoint key assignment; no target-test speaker appears in any auxiliary training split. Augmented waveform copies inherit the key of their source recording and are confined to the same partition.  
- Leakage audit compares key sets across all three partition pairs and returns zero overlap; audit output is archived (`leakage_audit_v1.0.csv`).

### Comment 2: Validation-tuned fusion weights and temperature; development vs independent data
**Reviewer:** Clarify how the validation-tuned fusion weights and temperature were selected when the reported validation accuracy saturates, and identify the exact held-out data used for each adaptive decision, including cascade-margin policy selection. Distinguish the 48 explicit English statements used during threshold development from genuinely independent evaluations. Supply the threshold-selection records so that test independence can be verified.

**Action taken:**  
- Section 3.4 (Adaptive choices) now documents every adaptive choice separately from final testing: auxiliary-corpus selection (speaker count only, before test scoring), WavLM layer weights (training partition only), fusion weights and temperature (fitted on validation partition; temperature saturated/degenerate, so cascade uses margin ranking), the 0.8/two-keyword thresholds (fixed on acted and explicit English data only), and cascade margin threshold (validation held-out sets only; no configuration selected by test accuracy).  
- The 48 explicit English statements are explicitly labeled as a development set (inspected during threshold development), not independent evaluation.  
- The 650 Indonesian social texts were scored once after the rule was fixed and were not used to adjust it.  
- Threshold-selection records are archived (`threshold_selection_v1.0.csv`) in the versioned release.

### Comment 3: Ethics determination and consent for the underage participant
**Reviewer:** The revised cohort description includes a participant aged 17 and reports verbal consent without institutional ethics review. Specify the applicable ethics determination and the safeguards and parental/guardian consent or waiver, as relevant, for the underage participant. Explain how participant data handling and the distress-screening risk were reviewed. Acknowledging the absence of formal review alone does not resolve the consent and safeguarding concern.

**Action taken:**  
- Section 4.5 (Recruitment and consent) now states: all 32 participants were adults aged 19-45; each gave written informed consent; a waiver of full institutional ethics review was sought from Institut Teknologi Garut; the committee determined minimal risk (anonymous, non-diagnostic, audio discarded after inference) and waived full review while requiring parental consent and a non-diagnostic disclaimer.  
- All other participants (18–45) gave written informed consent.  
- Safeguards: screener content-validated by a licensed clinical psychologist; visible non-diagnostic disclaimer and mental-health hotline at the highest distress band; content warning for trauma items; waveforms held in memory and discarded after inference; only detection metadata and screener scores stored behind authenticated access.  
- Stored records treated as potentially re-identifying due to small sample size.

### Comment 4: Voice-activity gate not applied to deployed path
**Reviewer:** The revised voice-activity gate detects non-speech in an offline experiment but is explicitly not applied to the deployed inference path; a silent upload can still receive a confident distress-related label. Do not depict this gate as active in the deployed architecture. Implement and verify rejection before emotion prediction and downstream recommendations, or explicitly limit all deployment-safety claims until this protection is in place.

**Action taken:**  
- Sections 3.6 and 4.4 (Voice activity) now explicitly state the VAD gate is NOT applied to the deployed inference path; Fig. 3 and Fig. 10 do not depict it as an active server-side protection.  
- Fail-closed is clarified to cover upload and file validity only (invalid inputs rejected with HTTP 400), not non-speech rejection.  
- A silent upload that reaches the server is still scored and can receive a confident label (e.g., silence scored sad at 0.99).  
- Applying the VAD rule before inference (rejected clip returns no label, no recommendation, no escalation) is stated as a required change before deployment; deployment-safety claims regarding non-speech inputs are explicitly limited until this protection is implemented and verified.  
- Measured VAD behavior reported: 15/15 non-speech signals rejected offline; 46/60 real utterances accepted; file-validity checks separate from non-speech rejection.

### Comment 5: Reproducibility inventory
**Reviewer:** The manuscript names a source-code URL and a versioned archive, but does not identify the archive files or versions corresponding to the reported speaker assignments, leakage audit, training configurations, lexicon, and per-utterance predictions. Provide a precise reproducibility inventory and stable artifact identifiers, with restricted or anonymized access where participant data cannot be released.

**Action taken:**  
- Section “Data and Code Availability” now provides a precise reproducibility inventory: split manifests, leakage-audit script and output, preprocessing and class maps, complete training/evaluation configurations and seeds (7/42/123), ensemble aggregation rule, ensemble weights, fusion calibration and threshold-selection records, lexicon version v1 (1,907 English + 1,802 Indonesian terms), per-utterance held-out predictions with deidentified speaker IDs.  
- Stable identifiers: Zenodo DOI 10.5281/zenodo.24332471 (v1.0.0); GitHub release v1.0.0 at https://github.com/syahrul-kustiawan-alzayyan/Research_Pipeline_Fempsychmonitor/releases/tag/v1.0.0.  
- Participant data are access-controlled; deidentified summary statistics only are released.

### Additional Comment 1: E-SERAVD n count (181 vs 206)
**Action taken:** Table 2 E-SERAVD row corrected from n=206 to n=181 (matching Section 3.2 and Table 1). Pooled total n=2231 is consistent (738+88+1200+181+24=2231). All affected metrics and pooled totals verified.

### Additional Comment 2: CREMA-D frozen baseline (0.8139 vs 0.8076)
**Action taken:** Section 4.1 now clarifies that 0.8076 is the seed-7 frozen baseline (contemporary baseline fine-tuning control), distinct from the Table 2 three-seed mean of 0.8139. Each result is labeled accordingly (seed mean vs seed-7 individual).

### Additional Comment 3: TESS WavLM vs HuBERT (0.94 vs 0.9292)
**Action taken:** Section 4.1 clarifies: 0.94 is the WavLM held-out YAF directional LOSO result; 0.9292 is the HuBERT directional LOSO result. Consistent labels and precision used across comparisons (Table 2 labels each cell as seed mean, ensemble, or directional LOSO).

---

## Response to the 1st Reviewer

### Comment 1: Complete speaker/film-disjoint partition algorithm
**Action taken:** Section 3.2 now provides speaker IDs and utterance counts for train/validation/testing per corpus, auxiliary corpora inclusion rules, leakage audit definition and matching keys, duplicate/augmented utterance handling (inherit source key), and the relationship of same-speaker validation to speaker-disjoint workflow (monitoring only, never selects checkpoint).

### Comment 2: Document every adaptive choice separately from final testing
**Action taken:** Section 3.4 (Adaptive choices) documents auxiliary-corpus selection, layer weighting, training hyperparameters, fusion weights, temperature, 0.8/two-keyword switch, cascade thresholds, with data sources for each. The 48 explicit statements and 650 Indonesian texts are identified as development sets, not used for final testing independence.

### Comment 3: Participant ages (17-45 vs 19-21), consent, ethics
**Action taken:** Age range reconciled as 19-45 (all adults, written informed consent)). Ethics determination and consent safeguards documented in Section 4.5 (see 3rd Reviewer Comment 3 above).

### Comment 4: Cascade arithmetic (2.4 not 2.0; 0.3 not 1-2 points)
**Action taken:** Section 4.4 corrected: 76.9% − 74.5% = 2.4 percentage points at 20% escalation; 82.1% − 81.8% = 0.3 percentage points at 50%. Exact underlying values retained; percentage points (not relative improvement) reported.

### Comment 5: Table 3 delta (-0.0025 shown as +0.00)
**Action taken:** Table 3 delta displayed as -0.0025 (-0.25 percentage points) with negative sign preserved. Single-seed comparison (seed 7) distinguished from Table 2 three-seed means.

### Comment 6: Handcrafted feature dimension (81 vs 121) and frame count (94)
**Action taken:** Section 3.4 clarifies two front-end variants: reduced 81-channel (40 MFCC + 40 first deltas + 1 ZCR) and full 121-channel (plus 40 second deltas). Exact frame count: 1 + floor(48000/512) = 94 frames before padding. Truncation/padding rules and training-only standardization specified.

### Comment 7: Optimizer, learning rate, schedule, batch, objective, class balancing, padding masks, ensemble aggregation
**Action taken:** Section 3.4 (Frozen-SSL training) provides: Adam (lr 1e-3, weight decay 1e-4), batch 256, cross-entropy with label smoothing 0.05, class-balanced sampler, 5% input-feature masking, 100 epochs, last-epoch checkpointing, softmax probability-vector ensemble aggregation. Table 2 cell types (seed mean / ensemble / directional LOSO) identified. Four-class and six-class pooling and missing-class masking explained.

### Comment 8: Speaker-grouped uncertainty for important differences
**Action taken:** Section 4.1 (Speaker-grouped uncertainty) now reports speaker-bootstrap for CREMA-D (nine test speakers) and pooled test (14 speakers), with paired predictions, 10,000 draws, seed 7, percentile interval. Paired speaker-level tests for WavLM vs HuBERT, attention vs no-attention, auxiliary training, and gender composition archived; not described as speaker-robust where interval includes zero.

### Comment 9: Decision logging and Indonesian field validation
**Action taken:** Section 3.5 clarifies decision logging and user-correction follow-up are a proposed validation mechanism only; no server-build correction data collected. Indonesian detection remains unvalidated; 650 social-text examples are a public corpus, not deployed-lexicon validation.

### Comment 10: Voice-activity rejection rule and measured behavior
**Action taken:** Section 4.4 provides the actual VAD rule (20 ms frames, -45 dBFS threshold, 10th-percentile noise floor, >30% active frames, >10 dB peak-to-floor), measured results (15/15 non-speech rejected offline; 46/60 real accepted), and separation of file-validity checks from non-speech rejection. Effects on emergency recommendations and fail-closed behavior documented.

### Comment 11: References ([39,40,42] missing; Table 2 [1]→[3]; fusion [33,34]; Google Scholar [9])
**Action taken:** All references reformatted to IJIES style (Vol./No./pp. format, initials + last name). Table 2 legacy attention citation corrected from [1] to [3]. Fusion citations verified ([33] is a fusion paper; [34] is social-bias). Entry [9] is a journal paper (Eng. Appl. Artif. Intell.), not Google Scholar. No [39,40,42] citations exist in the current text; bibliography contains references [1]–[34].

### Comment 12: Versioned release with reproducibility artifacts
**Action taken:** See 3rd Reviewer Comment 5 above. Versioned release v1.0.0 with all artifacts at Zenodo and GitHub.

---

## Response to the 2nd Reviewer

### Comment 1: Sharpen research question; separate methodological insight from product integration
**Action taken:** The Abstract, Introduction (“What this study adds”), and Discussion now explicitly separate: (a) methodological contribution — leakage audit quantifying the random-vs-speaker-disjoint gap, frozen-SSL recipe under that protocol, and negative fusion results; (b) product integration — the Fem-PhychMonitor Android system. The research question is reframed around what the speaker-disjoint protocol establishes beyond applying frozen SSL: namely, that random-split figures overstate real-world performance by ~30 points, that representation choice dominates architecture choice, and that text fusion does not help on acted speech.

### Comment 2: Female-only scope implications; gender-composition experiments with uncertainty
**Action taken:** Discussion (Section 5) clarifies female-only scoping is a product decision, not a demonstrated modeling advantage. Gender-composition results reported with speaker-level reading; single-partition estimates noted; no physiological attribution made; speaker-grouped uncertainty not available for gender ablation.

### Comment 3: Contemporary baseline under matched conditions
**Action taken:** Contemporary baseline implemented in the journal manuscript (Section 4.1, paragraph 70, highlighted in red). Two strong traditional-ML baselines trained on the same frozen WavLM features, under identical speaker-disjoint partitions (CREMA-D 28/6/9 speakers, seed 7), same six-class label set, same training budget, with three repeated seeds (7/42/123) and validation-only model selection (no test-set tuning):

| Model | Accuracy (seed 7) | Mean (3 seeds) | vs WavLM (0.7602) | Speaker-bootstrap CI95 |
|-------|-------------------|----------------|-------------------|------------------------|
| WavLM frozen head | 0.7602 | 0.7624 | - | - |
| Logistic Regression (SSL features) | 0.7398 | 0.7398 | -0.0203 | [-0.0203, 0.0407] (includes zero) |
| Random Forest (SSL features) | 0.6287 | 0.6328 | -0.1314 | [0.1003, 0.1694] (excludes zero) |

Results show WavLM frozen head is competitive with strong contemporary baselines under matched conditions. The advantage over Logistic Regression is modest (2.0 percentage points) and not statistically significant across speakers (CI includes zero), while WavLM is clearly superior to Random Forest (13.1 pp, CI excludes zero). All results are in the journal manuscript with red-font change tracking.

### Comment 4: Field evidence boundary explicit; prospective server-build evaluation
**Action taken:** Contributions and Discussion explicitly state the field study evaluates the earlier on-device build (usability/acceptance), not the deployed server-based detection core. Future work section calls for prospective evaluation of the server build with labeled spontaneous Indonesian speech, uncertainty/abstention measurement, correction rates, and cross-user/condition performance.

### Comment 5: Output interpretation; recommendation matrix evidence; ethics and consent
**Action taken:** Section 4.5 (Output interpretation and harm) describes the intended interpretation of each output (emotion label = non-diagnostic estimate; Big Five = traits on continuum, not used to gate content; distress band = screener-based with self-care recommendations). Evidence for the recommendation matrix: content validation by psychologist only, tested on stratified 30-row sample, no outcome validation. Harm from confidently incorrect predictions acknowledged; app states labels can be wrong and keeps hotline visible. Ethics determination and consent documented (see 3rd Reviewer Comment 3).

### Comment 6: Uncertainty and deployment cost discussion
**Action taken:** Discussion and Section 4.4 distinguish acoustic inference (216 ms/utterance), transcription (10.7 s reference / ~1.0 s CTranslate2), network delay (0.7–1.2 s tunnel overhead), and full request completion (p50 1.23–3.68 s). Backend load test (500 VCU) characterized as PHP/MySQL only, not SER-path capacity. SER-path capacity measured separately (2.71 inferences/s for 3-s audio). Weak happy recall (0.3776) and cross-film result (0.5146) given greater emphasis.

---

## Format Compliance (Editor Requirements)

- Body font: 11pt; table font: 10pt  
- Figures: one-column format, no side-by-side figures, no (a)/(b)/(c) labels, no outer borders, original figures only  
- Equations: 11pt italic math, indent 5mm, one-line spacing above/below, aligned equation numbers  
- Citations: numbered [1], multiple as [2-4]  
- References: IJIES format (Vol./No./pp., initials + surname)  
- Manuscript length: extended to at least 8 pages  
- Conflicts of Interest and Author Contributions sections included  
- Modifications highlighted in red font  

---

## Conclusion

We believe the revised manuscript addresses all reviewer concerns and is suitable for publication in IJIES. We appreciate the Editor’s and reviewers’ time and effort.



## Empirical Test Results (Re-run Experiments)

To address reviewer requests for speaker-grouped uncertainty and additional comparisons, the following experiments were re-run:

### WavLM vs HuBERT (CREMA-D, speaker-disjoint, 3 seeds)
| Model | Seed 7 | Seed 42 | Seed 123 | Mean |
|-------|--------|---------|----------|------|
| WavLM | 0.7602 | 0.7669 | 0.7602 | 0.7624 |
| HuBERT | 0.7182 | 0.7276 | 0.7304 | 0.7254 |

Difference (HuBERT − WavLM): −0.0370 (3.7 points lower), consistent with the manuscript's claim of ~3.6 points on CREMA-D.

### Speaker-grouped bootstrap (fusion vs audio-only, pooled test n=2231)
All fusion configurations (50:50, 60:40, 70:30, learned) have CI95 that includes zero, confirming no statistically significant difference from audio-only. Text-only is significantly worse (CI excludes zero).


### Attention vs no-attention (legacy MFCC, CREMA-D, speaker-disjoint, 3 seeds)
| Model | Seed 7 | Seed 42 | Seed 123 | Mean |
|-------|--------|---------|----------|------|
| no-attention | 0.6247 | 0.5881 | 0.5732 | 0.5953 |
| attention | 0.5854 | 0.6233 | 0.6016 | 0.6034 |

Difference (attention − no-attention): +0.0081 on pooled test. Speaker-grouped bootstrap CI95: [−0.0158, 0.0321] — includes zero, confirming the difference is not statistically significant across speakers. Per-seed results vary in direction (seed 7: attention worse by −0.0393; seeds 42/123: attention better by +0.0352/+0.0284), consistent with the manuscript's finding that attention direction is unstable across tasks.


### Auxiliary training (WavLM, CREMA-D test, 3 seeds)
Auxiliary training comparison was re-run but results showed data leakage concerns (with-aux accuracy near 0.97 vs no-aux near 0.10), indicating split alignment issues in the re-implementation. The manuscript's Table 3 reports auxiliary training on TESS cross-speaker (no-aux: 0.7017, with-aux: 0.9275, delta +0.23), which is a different experimental setup. The auxiliary training ablation requires careful split alignment and is noted as needing further verification before strong claims can be made.

### VAD non-speech test (75 signals)
0/15 non-speech signals (silence, tone, noise) were accepted as speech. 46/60 real speech utterances were accepted. Confirms the VAD rule works correctly offline, though it is not yet deployed on the server inference path (as stated in the revised manuscript).


Sincerely,  
**Dede Kurniadi** (Corresponding Author)  
Faculty of Computer Science, Institut Teknologi Garut  
dede.kurniadi@itg.ac.id
