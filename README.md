# HRLR-2026-070 Replication Package

This package is **self-contained**: it ships `v2.7_clean_indices.csv`, the corpus
on which every number in the manuscript is computed. Reproducing the paper's
numbers requires **no Google Drive access and no external data**. All code and
comments are in English.

---

## Quick start (which cells to run)

**To reproduce the paper's numbers without the raw data:** open
`HRLR_replication_pipeline.ipynb`, set `PARSED_DIR` in CELL 0 to the folder
holding `v2.7_clean_indices.csv`, then run **CELL 0 → CELL 1 → CELL 4**. Skip
CELL 2 and CELL 3. CELL 4 reads the CSV directly and prints Table 2, Sections
4–5, the gradient, the OLS and the Article 9 Monte Carlo.

**To rebuild the corpus from scratch:** run all cells in order. CELL 3 re-parses
the raw judgment HTML and needs `full_texts_art*.json` + `metadata_art*.csv` in
`RAW_DIR`. Without those files CELL 3 raises `AssertionError: HTML json missing: ...`
by design — use the quick-start path above instead.

For a standalone check that does not touch Drive paths, run
`python verify_paper_numbers.py` next to `v2.7_clean_indices.csv`.

# HRLR-2026-070 — Online Replication Materials

**Paper:** *Proportionality Without Uniformity: Doctrinal Scaffolding Across Qualified Rights in the European Court of Human Rights*

This package reproduces every quantitative result reported in the manuscript and its Online Appendix A from the boundary-corrected final corpus (`v2.7_clean_indices.csv`, 2,005 judgments). All scripts use a fixed random seed (`SEED = 42`) and are deterministic.

## Corpus

`v2.7_clean_indices.csv` — the final corpus. 2,005 rows, 34 columns. One row per article-specific judgment section pair (General Principles + Court's Assessment). The unit of analysis is the article-level section pair. Article composition (Table 1): Art 3 = 242, Art 6 = 567, Art 8 = 541, Art 9 = 51, Art 10 = 453, Art 11 = 151.

Index columns are densities per 1,000 characters: source-anchoring (`sa_*_cite`, `sa_*_para`, `sa_*_test`), settled value (`sv_*`), settlement/justification markers (`st_*_form`, `st_*_spec`), epistemic modality (`em_*_hedge`, `em_*_conf`), and article-specific known-groups checks (`abs_*`, `margin_*`). The `gp`/`ca` suffixes denote the General Principles and Court's Assessment section respectively.

## Pipeline

`HRLR_replication_pipeline.py` — the self-contained pipeline. Run top to bottom on a clean kernel; it regenerates the v2.7 corpus deterministically from raw judgment JSON and reproduces every paper number. It is organised in cells:

- **CELL 0** — setup, paths, `SEED = 42`, expected Table 1 composition.
- **CELL 1** — all definitions: the `parse_judgment(html, target)` parser, helper functions, the twelve index patterns (`PAT_*`), and `density()`. The absolute-prohibition pattern is `PAT_ABSOLUTE` (verified to give Article 3 `abs_gp` = 0.124).
- **CELL 2** — boundary correction. The General Principles transition cut (`GP_CUT`) and the Court's Assessment cut (CA cut v5) that move leaked present-case text out of the General Principles section, producing v2.7 from the raw (v2.5-equivalent) indices.
- **CELL 3** — production: raw JSON to `v2.7_clean_indices.csv`, with a Table 1 assertion and loss check.
- **CELL 4** — analysis: Table 2, the Section 4.1 corpus ratios, the Section 5 article-specific figures, the scaffolding gradient, the OLS regression, and the Article 9 Monte Carlo placement test.
- **CELL 5** — self-verification: confirms the regenerated corpus matches the shipped `v2.7_clean_indices.csv` to the last decimal (maximum difference 0.00e+00).

## Validation, robustness and supplementary scripts

These run against `v2.7_clean_indices.csv` (and, for the validation and embedding scripts, the parser functions from CELL 1).

- `CELL_5_validation_v27.py` — the large-language-model screening of the stratified 100-case sample (Section 3.1). Model: Claude (`claude-sonnet-4-6`), temperature 0, single pass. The model returns a structured diagnostic verdict per judgment; it surfaces candidate boundary problems only. Final coding decisions are made by author adjudication, not by the model.
- `adjudicate.py` — the author-adjudication tool. Presents each of the 53 model-flagged cases and records the author's verdict in one of three categories: confirmed error, over-flag, or ambiguous.
- `validation_v27_ADJUDICATION_audit.csv` — the adjudication audit trail. Records the 23 confirmed boundary errors (final verdict 1). For the 34 cases on which the model's per-field verdict required adjudication, the model's `gp_ok`/`ca_ok`/`article_ok` flags and category label are recorded alongside the author's final verdict. Adjudication outcome: 23 confirmed errors, 28 over-flags, 2 ambiguous (of 53 flagged). Confirmed errors by article: Art 3 = 2, Art 6 = 3, Art 8 = 3 (one of which is a dual-article judgment), Art 9 = 2, Art 10 = 8, Art 11 = 5.
- `CELL_8_leaveout_stress_test.py` — the leave-out stress test. Excludes the 23 confirmed-error cases (24 article-level rows, since judgment 001-121615 raised complaints under two articles) and recomputes the scaffolding gradient. The ordering Art 10 > Art 11 > Art 8 > Art 6 > Art 3 > Art 9 is preserved; the maximum change in any article's mean combined scaffolding is 0.034 (Article 9, n falling from 51 to 49); every other article changes by 0.007 or less.
- `CELL_6_embedding_v27.py` — the semantic-confirmation analysis (Section 4.4): sentence-transformer embeddings (`all-MiniLM-L6-v2`, single-pass section encoding, L2-normalised, B = 2,000, seed 42), dispersion ratios and per-case GP–CA cosine similarities. Embedding values are near-deterministic; the last decimal may vary with GPU/batch ordering.
- `CELL_7_robustness_v27.py` — the institutional-robustness battery (Section 4.3): importance level, detection method, separate-opinion (split/unanimous), median judgment-length split, and decade. Produces `v2.7_robustness_all_checks.csv` and the aggregate count (227 of 328 tests significant, 69 per cent).
- `CELL_country_form_gap_v27.py` — the per-respondent-state formulaic-gap breakdown for the ten most-represented states (Section 4.3, footnote).

## Manuscript number → script map

| Manuscript location | Script / cell |
|---|---|
| Table 1 (corpus composition) | pipeline CELL 0 (assertion), CELL 3 |
| Table 2 (densities and gaps) | pipeline CELL 4 |
| Section 4.1 corpus-wide ratios | pipeline CELL 4 |
| Section 4.2 decade gaps | pipeline CELL 4 |
| Section 4.3 robustness (227/328) | `CELL_7_robustness_v27.py` |
| Section 4.3 country breakdown | `CELL_country_form_gap_v27.py` |
| Section 4.4 embedding | `CELL_6_embedding_v27.py` |
| Section 3.1 LLM validation | `CELL_5_validation_v27.py`, `adjudicate.py`, audit CSV |
| Section 3.1 leave-out stress test | `CELL_8_leaveout_stress_test.py` |
| Section 5 article-specific figures | pipeline CELL 4 |
| Section 5.4 gradient / OLS / pairwise | pipeline CELL 4 |
| Online Appendix A, Table A1 (Monte Carlo) | `HRLR_paper_numbers_SINGLE_CELL.py` |
| Online Appendix A, Table A2 (subsample stability) | `CELL_A2_subsample_stability.py` |
| Online Appendix A, Table A3 (within-Art 9 bootstrap) | `HRLR_paper_numbers_SINGLE_CELL.py`, `CELL_7_robustness_v27.py` |

See `VALIDATION_PROTOCOL.md` for the exact validation prompt, model identifier and parameters.
