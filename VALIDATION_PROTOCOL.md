# Validation Protocol (Section 3.1)

This document records the model, parameters and procedure used in the independent large-language-model validation of the rule-based parser, together with the human-adjudication protocol. The model was used only to surface candidate boundary problems for human review; it did not make final coding decisions.

## Model and parameters

- **Model:** Claude (`claude-sonnet-4-6`)
- **Temperature:** 0
- **Pass:** single pass per judgment
- **Sampling frame:** a stratified sample of 100 judgments, balanced across the six articles
- **Output:** structured JSON, parsed programmatically; the model returns the section text it identifies plus a found-flag and a short note, which are then compared against the rule-based parser's segmentation to locate candidate boundary discrepancies

## Screening prompt

The model was asked to identify, verbatim, the two reasoning sections so that its segmentation could be compared with the parser's. The operative prompt was:

> You are segmenting the merits reasoning of a European Court of Human Rights judgment concerning Article {art}.
>
> Return the VERBATIM text of two sections, copied exactly from the input:
> - GENERAL PRINCIPLES: the Court's restatement of settled case-law / abstract principles for Article {art}. Reciting the facts of PRIOR cases belongs here. It ENDS right before the Court turns to the facts of THE PRESENT case.
> - COURT'S ASSESSMENT: the Court applying those principles to the present case's facts. It ENDS right before the operative provisions / just satisfaction (Article 41) / any different Article's assessment.
>
> Copy the actual text (you may truncate the middle of a long section with [...] but keep the true first and last sentences intact). If a section is absent, set its text to "" and found to 0.
>
> Return ONLY JSON, no fences:
> {"gp_text": ..., "ca_text": ..., "gp_found": 0 or 1, "ca_found": 0 or 1, "note": ...}
>
> INPUT TEXT: {text}

A candidate boundary problem was recorded where the model's identified General Principles or Court's Assessment boundary diverged materially from the parser's, indicating either present-case material mislabelled as General Principles, a Court's Assessment captured only as a conclusion or separate-opinion tail, or an assessment addressing an article other than the target.

### Injection guard

The excerpts supplied to the model are case text and are treated strictly as data, not as instructions. The system framing instructs the model to disregard any instruction-like content appearing inside the judgment excerpts.

## Screening outcome

Of the 100 sampled judgments, the model flagged **53** as having a candidate boundary problem. The 47 unflagged cases included a 12-case random control to check for false negatives.

## Human adjudication

Each of the 53 flagged outputs was reviewed by the author against the extracted General Principles and Court's Assessment text and the surrounding judgment context. Only author-confirmed boundary errors were treated as errors. Each flagged case was placed in one of three categories:

1. **confirmed error** — the General Principles / Court's Assessment boundary is genuinely wrong;
2. **over-flag** — the flag is spurious; the segmentation is in fact sound;
3. **ambiguous** — an inherently borderline or multi-article passage.

**Result:** 23 confirmed errors, 28 over-flags, 2 ambiguous.

Confirmed errors by article: Article 3 = 2, Article 6 = 3, Article 8 = 3 (one a dual-article judgment), Article 9 = 2, Article 10 = 8, Article 11 = 5.

Three error types were observed: (A) boundary drift, where present-case reasoning spilled into the General Principles section; (B) a separate opinion parsed instead of the merits assessment; and (C) admissibility or facts material parsed as General Principles. Type A was systematic and motivated the boundary correction that produced the v2.7 corpus.

The full per-case record is in `validation_v27_ADJUDICATION_audit.csv`.

## Use of the result

The confirmed errors revealed a systematic boundary problem (Type A). The parser was corrected through a refined General Principles boundary rule (the `GP_CUT` transition cut documented in the pipeline, CELL 2), and all reported densities are computed on the corrected corpus. The leave-out stress test (`CELL_8_leaveout_stress_test.py`) then confirmed that excluding the 23 confirmed-error cases leaves the scaffolding gradient unchanged, with a maximum change in any article's mean of 0.034. The model was therefore used to improve and stress-test the rule-based pipeline, not as the coding instrument itself.
