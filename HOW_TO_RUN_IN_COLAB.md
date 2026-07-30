# How to run the replication package in Google Colab

If you hit `SyntaxError: invalid syntax` on a line that starts with
`============`, it means a cell was pasted so that its first line lost its
leading `#`. Use the ready-made notebook instead of copy-pasting, and the
error cannot happen.

## Easiest path — use the notebook

1. Upload **`HRLR_replication_pipeline.ipynb`** to Google Drive and open it in
   Colab (or in Colab: File > Upload notebook).
2. Place `v2.7_clean_indices.csv` where the script expects it, or edit the
   `PARSED_DIR` path at the top of the first cell.
3. Run the cells top to bottom. They are already split correctly, so nothing
   can be mis-pasted.

## If you copy `.py` files into Colab cells by hand

Each file is one logical unit. When you paste, **select the whole file** —
including the very first `#` line — into a single cell. Do not start the
selection in the middle of the `# ===...` banner.

- `HRLR_replication_pipeline.py` is split into blocks marked `# CELL 0` …
  `# CELL 5`. The Colab-friendly copy `HRLR_replication_pipeline_colab.py`
  adds a `# %%` marker before each block: in Jupyter/VS Code this splits into
  cells automatically, and in Colab you can paste each `# %%` block as its own
  cell. Always include the `# CELL N` banner line (with its `#`) at the top of
  each pasted cell.

## A note on `!pip` and `%` lines

`CELL_5_validation_v27.py` and `CELL_6_embedding_v27.py` originally began with
Colab "magic" lines such as `!pip install anthropic -q`. Those lines only work
inside a Colab/Jupyter cell, not under plain `python file.py`, so they are now
commented out with a reminder. In Colab, remove the leading `#` from that one
line before running the cell.

## Order of execution

1. `HRLR_replication_pipeline.ipynb` (or `.py`) — rebuilds `v2.7_clean_indices.csv`
   and reproduces Table 2, Sections 4–5, the gradient/OLS, and the Article 9
   Monte Carlo. Its final cell self-verifies against the shipped CSV.
2. `verify_paper_numbers.py` — independent check: prints every paper number
   next to the value produced from the CSV. Run as a normal script:
   `python verify_paper_numbers.py` (needs `pandas`, `numpy`, `statsmodels`).
3. `CELL_7_robustness_v27.py`, `CELL_8_leaveout_stress_test.py`,
   `CELL_country_form_gap_v27.py` — robustness, leave-out stress test, country
   breakdown. (Country needs the `respondent` column in `metadata_art*.csv`.)
4. `CELL_5_validation_v27.py`, `adjudicate.py`, `CELL_6_embedding_v27.py` —
   the validation pipeline and embedding analysis. These need the raw judgment
   JSON / API key / GPU and the parser from the main pipeline's CELL 1–2.
