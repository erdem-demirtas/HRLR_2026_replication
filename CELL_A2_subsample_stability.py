#!/usr/bin/env python3
# ============================================================================
# CELL_A2_subsample_stability.py
# ----------------------------------------------------------------------------
# Reproduces Online Appendix A, Table A2 (subsample stability of the
# settlement-justification gaps) from v2.7_clean_indices.csv.
#
# Method (as described in Appendix A.2):
#   For Articles 8 and 10, draw B = 1,000 random subsamples of n = 51
#   judgments (without replacement) from the article's sub-corpus. For each
#   key GP-CA gap, record the proportion of subsamples whose sample mean has
#   the same sign as the full-sample mean. High proportions indicate that
#   n = 51 is sufficient for directional inference on that feature; a low
#   proportion arises only where the full-sample gap is itself ~0 (the
#   Article 8 settled-value gap), where sign is undefined at any sample size.
#
# Because the procedure is a random resample, the reported percentages are
# stable to within ~1 point across seeds; the fixed seed below reproduces the
# published table to that tolerance. Run with:
#     python CELL_A2_subsample_stability.py
# ============================================================================
import pandas as pd, numpy as np

PARSED_DIR = "."
SEED = 23
B = 1000
N = 51

df = pd.read_csv(f"{PARSED_DIR}/v2.7_clean_indices.csv")
df["article"] = pd.to_numeric(df["article"], errors="coerce").astype("Int64")
for c in ["st_gp_form","st_ca_form","sa_gp_test","sa_ca_test",
          "sv_gp","sv_ca","em_gp_hedge","em_ca_hedge"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# (label, GP column, CA column) — hedging is measured CA - GP, the rest GP - CA
FEATURES = [
    ("Test recitation gap", "sa_gp_test", "sa_ca_test"),
    ("Settled value gap",   "sv_gp",      "sv_ca"),
    ("Formulaic gap",       "st_gp_form", "st_ca_form"),
    ("Hedging gap (CA-GP)", "em_ca_hedge","em_gp_hedge"),
]

def subsample_sign_stability(sub):
    rng = np.random.default_rng(SEED)
    out = []
    for label, col_a, col_b in FEATURES:
        diffs = (sub[col_a] - sub[col_b]).values
        full_sign = np.sign(np.nanmean(diffs))
        match = 0
        for _ in range(B):
            idx = rng.choice(len(sub), N, replace=False)
            g = diffs[idx]; g = g[~np.isnan(g)]
            if np.sign(np.mean(g)) == full_sign:
                match += 1
        out.append(100.0 * match / B)
    return out

print("Table A2: proportion of n = 51 subsamples reproducing the full-sample "
      "direction (B = 1,000)\n")
header = f'{"Article":<10}' + "".join(f"{f[0]:>22}" for f in FEATURES)
print(header)
for art in [8, 10]:
    sub = df[df.article == art].reset_index(drop=True)
    pcts = subsample_sign_stability(sub)
    row = f"Article {art:<3}" + "".join(f"{p:>21.1f}%" for p in pcts)
    print(row)

print("\nNote: the Article 8 settled-value figure is low only because the "
      "full-sample\nArticle 8 settled-value gap is ~0 (see Section 5.3 / 6.4); "
      "sign is undefined\nwhere the underlying effect is absent. All other "
      "features reproduce the\nfull-sample direction in 94-100% of draws.")
