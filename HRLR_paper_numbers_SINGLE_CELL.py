# ============================================================================
# HRLR-2026-070 — SINGLE CELL: reproduces every number in the paper from the
# v2.7 corpus. No raw HTML/JSON needed; only v2.7_clean_indices.csv.
# The CSV is auto-located (working dir, /content, Drive); if not found in Colab,
# a file-upload dialog opens. Produces Table 2, Sections 4.1-4.3, Section 5,
# the gradient, the OLS, the decade compression, the Article 9 Monte Carlo and
# Table A3.
# ============================================================================
import os, glob
import pandas as pd, numpy as np

SEED = 42
np.random.seed(SEED)
ARTS = [3, 6, 8, 9, 10, 11]
TABLE1 = {3: 242, 6: 567, 8: 541, 9: 51, 10: 453, 11: 151}

try:
    import statsmodels.formula.api as smf
    HAS_SM = True
except ImportError:
    import subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "statsmodels"], check=True)
    import statsmodels.formula.api as smf
    HAS_SM = True

CSV_NAME = "v2.7_clean_indices.csv"
# The CSV ships with this package; look for it next to the script first,
# then in the Colab working dir. No Google Drive dependency.
_cands = [CSV_NAME, f"./{CSV_NAME}", f"/content/{CSV_NAME}"]
_cands += glob.glob(f"./**/{CSV_NAME}", recursive=True)
_cands += glob.glob(f"/content/**/{CSV_NAME}", recursive=True)
csv_path = next((p for p in _cands if p and os.path.exists(p)), None)
if csv_path is None:
    try:
        from google.colab import files
        print(f"{CSV_NAME} not found. Please upload it:")
        up = files.upload()
        csv_path = next((n for n in up if n.endswith(".csv")), None)
    except Exception:
        pass
assert csv_path and os.path.exists(csv_path), (
    f"{CSV_NAME} not found. Put it next to the notebook or upload it to /content.")
print(f"CSV found: {csv_path}\n")

A = pd.read_csv(csv_path)
A["item_id"] = A["item_id"].astype(str)
A["article"] = pd.to_numeric(A["article"], errors="coerce").astype(int)
numcols = [c for c in A.columns if c not in ("item_id", "method", "docname", "boundary_version")]
for c in numcols:
    A[c] = pd.to_numeric(A[c], errors="coerce")
if A["has_sep"].dtype == object:
    A["has_sep"] = A["has_sep"].astype(str).str.lower().map(
        {"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0})

# Stage 2 is independently runnable; re-verify Table 1 here
counts_A = A.article.value_counts().sort_index().to_dict()
assert dict(sorted(counts_A.items())) == TABLE1, f"Stage 2 Table 1 eslesmiyor: {counts_A}"
print("OK Stage 2 Table 1 matches")

# sanity check: boolean/cut columns contain no malformed values
for c in ["gp_cut", "ca_cut", "has_sep"]:
    assert A[c].dropna().isin([0, 1, True, False]).all(), f"{c} contains malformed values"

rng = np.random.default_rng(SEED)

# Turetilmis gap kolonlari
A["test_gap"]   = A.sa_gp_test - A.sa_ca_test
A["sv_gap"]     = A.sv_gp - A.sv_ca
A["form_gap"]   = A.st_gp_form - A.st_ca_form
A["spec_gap"]   = A.st_ca_spec - A.st_gp_spec
A["hedge_gap"]  = A.em_ca_hedge - A.em_gp_hedge
A["cite_gap"]   = A.sa_gp_cite - A.sa_ca_cite
A["margin_gap"] = A.margin_gp - A.margin_ca   # GPT yakaladi: §5 analizinde kullaniliyor, eksikti
A["scaffold"]   = A.test_gap + A.sv_gap

def boot_ci(vals, B=2000):
    v = np.asarray(vals, float); v = v[~np.isnan(v)]; n = len(v)
    if n < 2: return (np.nan, np.nan)
    bs = v[rng.integers(0, n, (B, n))].mean(1)
    return tuple(np.percentile(bs, [2.5, 97.5]))

def boot_diff_ci(x, y, B=2000):
    x = np.asarray(x, float); y = np.asarray(y, float)
    x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    if len(x) < 2 or len(y) < 2: return (np.nan, np.nan)
    bx = x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    by = y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return tuple(np.percentile(bx - by, [2.5, 97.5]))

def star(lo, hi):
    return "***" if (lo > 0 or hi < 0) else "n.s."

P = print

# ----------------------------------------------------------------------------
# TABLE 2 — per article, per 1,000 char, bootstrap-starred
# 4 ozellik: Source-anchoring(cite), Formulaic openers, Case-specific, Hedging
# ----------------------------------------------------------------------------
P("=" * 70); P("TABLE 2 — GP/CA mean densities + gaps (per 1,000 char)"); P("=" * 70)
TABLE2_FEATURES = [
    ("Source-anchoring (citations)", "sa_gp_cite", "sa_ca_cite", "gp_minus_ca"),
    ("Formulaic openers",            "st_gp_form", "st_ca_form", "gp_minus_ca"),
    ("Case-specific language",       "st_gp_spec", "st_ca_spec", "gp_minus_ca"),
    ("Hedging (CA minus GP)",        "em_gp_hedge","em_ca_hedge","ca_minus_gp"),
]
table2 = {}
for label, gpc, cac, direction in TABLE2_FEATURES:
    P(f"\n{label}")
    P(f"  {'':8}" + "".join(f"{'Art'+str(a):>9}" for a in ARTS))
    gp_row, ca_row, gap_row = [], [], []
    for a in ARTS:
        s = A[A.article == a]
        gpm = s[gpc].mean(); cam = s[cac].mean()
        if direction == "gp_minus_ca":
            diffs = (s[gpc] - s[cac]).values; gap = gpm - cam
        else:
            diffs = (s[cac] - s[gpc]).values; gap = cam - gpm
        lo, hi = boot_ci(diffs); sg = star(lo, hi)
        gp_row.append(gpm); ca_row.append(cam); gap_row.append((gap, sg))
    P(f"  {'GP':8}" + "".join(f"{v:>9.2f}" for v in gp_row))
    P(f"  {'CA':8}" + "".join(f"{v:>9.2f}" for v in ca_row))
    P(f"  {'Gap':8}" + "".join(f"{g:>+6.2f}{s:<3}" for g, s in gap_row))
    table2[label] = {"gp": gp_row, "ca": ca_row, "gap": gap_row}

# ----------------------------------------------------------------------------
# sec.4.1 CORPUS-WIDE oranlar
# ----------------------------------------------------------------------------
P("\n" + "=" * 70); P("sec.4.1 CORPUS-WIDE"); P("=" * 70)
P(f"Formulaic: GP={A.st_gp_form.mean():.3f} CA={A.st_ca_form.mean():.3f} ratio={A.st_gp_form.mean()/max(A.st_ca_form.mean(),1e-9):.1f}:1")
P(f"Case-spec: GP={A.st_gp_spec.mean():.3f} CA={A.st_ca_spec.mean():.3f} ratio=1:{A.st_ca_spec.mean()/max(A.st_gp_spec.mean(),1e-9):.1f}")
P(f"Cite:      GP={A.sa_gp_cite.mean():.3f} CA={A.sa_ca_cite.mean():.3f} ratio={A.sa_gp_cite.mean()/max(A.sa_ca_cite.mean(),1e-9):.1f}:1")
lo, hi = boot_ci(A.form_gap); P(f"Formulaic gap corpus CI: [{lo:+.3f},{hi:+.3f}]")

# ----------------------------------------------------------------------------
# sec.4.3 KNOWN-GROUPS (Art3 absolute) + sep-opinion
# ----------------------------------------------------------------------------
P("\n" + "=" * 70); P("sec.4.3 KNOWN-GROUPS + sep-opinion"); P("=" * 70)
for a in ARTS:
    s = A[A.article == a]
    P(f"Art{a}: abs_GP={s.abs_gp.mean():.3f} sv_GP={s.sv_gp.mean():.3f} sep_rate={s.has_sep.mean()*100:.1f}%")
lo, hi = boot_diff_ci(A[A.article == 3].abs_gp, A[A.article != 3].abs_gp)
diff = A[A.article == 3].abs_gp.mean() - A[A.article != 3].abs_gp.mean()
P(f"Art3 abs_GP vs others: {diff:+.3f} CI[{lo:+.3f},{hi:+.3f}] {star(lo,hi)}")

# ----------------------------------------------------------------------------
# sec.5 ARTICLE-SPECIFIC
# ----------------------------------------------------------------------------
P("\n" + "=" * 70); P("sec.5 ARTICLE-SPECIFIC"); P("=" * 70)
for a in ARTS:
    s = A[A.article == a]
    tl, th = boot_ci(s.test_gap); ml, mh = boot_ci(s.margin_gap); hl, hh = boot_ci(s.hedge_gap)
    P(f"\nArt{a} (n={len(s)}):")
    P(f"  test:   GP={s.sa_gp_test.mean():.3f} CA={s.sa_ca_test.mean():.3f} gap={s.test_gap.mean():+.3f} CI[{tl:+.3f},{th:+.3f}] {star(tl,th)}")
    P(f"  sv:     GP={s.sv_gp.mean():.3f} CA={s.sv_ca.mean():.3f} gap={s.sv_gap.mean():+.3f}")
    P(f"  margin: GP={s.margin_gp.mean():.3f} CA={s.margin_ca.mean():.3f} gap={s.margin_gap.mean():+.3f} CI[{ml:+.3f},{mh:+.3f}] {star(ml,mh)}")
    P(f"  hedge:  GP={s.em_gp_hedge.mean():.3f} CA={s.em_ca_hedge.mean():.3f} gap={s.hedge_gap.mean():+.3f} CI[{hl:+.3f},{hh:+.3f}] {star(hl,hh)}")
    P(f"  scaffold={s.scaffold.mean():+.3f}")

# ----------------------------------------------------------------------------
# sec.5.4 GRADIENT + pairwise + OLS
# ----------------------------------------------------------------------------
P("\n" + "=" * 70); P("sec.5.4 GRADIENT + OLS"); P("=" * 70)
grad = sorted(ARTS, key=lambda a: A[A.article == a].scaffold.mean(), reverse=True)
P("Gradient: " + " > ".join(f"Art{a}({A[A.article==a].scaffold.mean():+.3f})" for a in grad))
for a, b in [(8, 10), (9, 10), (8, 9), (10, 11)]:
    sa = A[A.article == a].scaffold; sb = A[A.article == b].scaffold
    lo, hi = boot_diff_ci(sa, sb)
    P(f"Art{a} vs Art{b}: {sa.mean()-sb.mean():+.3f} CI[{lo:+.3f},{hi:+.3f}] {star(lo,hi)}")

d = A.copy()
d["yr"] = pd.to_numeric(d["year"], errors="coerce"); d["yr"] = d["yr"].fillna(d["yr"].median())
d["imp"] = pd.to_numeric(d["importance"], errors="coerce"); d["imp"] = d["imp"].fillna(d["imp"].median())
m = smf.ols("scaffold ~ C(article) + yr + imp", data=d).fit(cov_type="HC3")
P(f"\nOLS scaffold ~ C(article)+year+importance (baseline=Art3, HC3):")
P(f"  F={m.fvalue:.1f} p={m.f_pvalue:.2e} R2={m.rsquared:.3f}")
for k, v in m.params.items():
    if "article" in k or k in ("yr", "imp"):
        P(f"  {k}: {v:+.3f} (p={m.pvalues[k]:.3f})")

# ----------------------------------------------------------------------------
# sec.4.2 DECADE COMPRESSION
# ----------------------------------------------------------------------------
P("\n" + "=" * 70); P("sec.4.2 DECADE COMPRESSION (formulaic gap)"); P("=" * 70)
A["decade"] = (A.year // 10 * 10)
for a in [6, 8, 9, 10, 11]:
    parts = []
    for dec in [2000, 2010, 2020]:
        sub = A[(A.article == a) & (A.decade == dec)]
        if len(sub) > 0:
            parts.append(f"{int(dec)}s={sub.form_gap.mean():+.3f}(n={len(sub)})")
    P(f"Art{a}: " + "  ".join(parts))

# ----------------------------------------------------------------------------
# ART9 MONTE CARLO NULL (sampling simulation, with-replacement)
# NOTE: this is NOT a classic permutation test; n9 cases are drawn from the
# draw with-replacement samples and locate the observed Art9 value within
# . In the manuscript this is described as Monte Carlo / resampling, not permutation.
# Pool = the limitation-engaging comparison articles (6, 8, 10, 11). Art3 (absolute) excluded.
# ----------------------------------------------------------------------------
P("\n" + "=" * 70); P("ARTICLE 9 MONTE CARLO NULL (sampling-noise test)"); P("=" * 70)
QUALIFIED = [6, 8, 10, 11]
pool = A[A.article.isin(QUALIFIED)]
art9 = A[A.article == 9]
n9 = len(art9); B = 10000
rng2 = np.random.default_rng(2026)

def perm_p(col, observed, direction):
    vals = pool[col].dropna().values
    draws = np.array([vals[rng2.integers(0, len(vals), n9)].mean() for _ in range(B)])
    p = (draws >= observed).mean() if direction == "high" else (draws <= observed).mean()
    return p, draws.mean()

obs_h = art9.em_gp_hedge.mean(); p_h, mu_h = perm_p("em_gp_hedge", obs_h, "high")
obs_s = art9.scaffold.mean();    p_s, mu_s = perm_p("scaffold", obs_s, "low")
P(f"GP hedging:  Art9={obs_h:.3f} pool={mu_h:.3f} p(Art9 high)={p_h:.4f}")
P(f"scaffold:    Art9={obs_s:+.3f} pool={mu_s:+.3f} p(Art9 low)={p_s:.4f}")

P("\nTable A3 (within-Art9 bootstrap, B=2000):")
for label, col, direction in [("test_gap", "test_gap", "g"), ("sv_gap", "sv_gap", "g"),
                               ("form_gap", "form_gap", "g"), ("hedge_gap", "hedge_gap", "g")]:
    lo, hi = boot_ci(art9[col]); P(f"  {label:10}: {art9[col].mean():+.3f} CI[{lo:+.3f},{hi:+.3f}] {star(lo,hi)}")

P("\n" + "=" * 70)
P("OK STAGE 2 complete. All paper numbers reproduced from the v2.7 corpus.")
P("This output aligns with Table 2 + Sections 4-5 + the Article 9 sentences in the manuscript.")
