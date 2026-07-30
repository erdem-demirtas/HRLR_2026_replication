#!/usr/bin/env python3
# ============================================================================
# verify_paper_numbers.py
# ----------------------------------------------------------------------------
# Reproduces every number reported in the manuscript and Online Appendix A
# directly from v2.7_clean_indices.csv, using the exact formulas of the
# pipeline (CELL 4) and the robustness scripts, and prints each value next to
# the value reported in the paper. Run with:  python verify_paper_numbers.py
#
# Numbers NOT reproduced here (they require inputs outside the shipped CSV):
#   - the Section 4.4 embedding figures (require GPU + raw judgment text;
#     see CELL_6_embedding_v27.py), and
#   - the Section 4.3 per-country breakdown (requires the respondent column in
#     metadata_art*.csv; see CELL_country_form_gap_v27.py).
# Everything else below is fully reproducible from the CSV alone.
# ============================================================================
import pandas as pd, numpy as np
try:
    import statsmodels.formula.api as smf
    HAS_SM = True
except ImportError:
    HAS_SM = False

CSV = "v2.7_clean_indices.csv"
SEED = 42
ARTS = [3, 6, 8, 9, 10, 11]

A = pd.read_csv(CSV)
A["item_id"] = A["item_id"].astype(str)
A["article"] = pd.to_numeric(A["article"], errors="coerce").astype(int)
for c in A.columns:
    if c not in ("item_id", "method", "docname", "boundary_version"):
        A[c] = pd.to_numeric(A[c], errors="coerce")
if A["has_sep"].dtype == object:
    A["has_sep"] = A["has_sep"].astype(str).str.lower().isin(["true", "1", "yes"])

A["test_gap"]  = A.sa_gp_test - A.sa_ca_test
A["sv_gap"]    = A.sv_gp - A.sv_ca
A["form_gap"]  = A.st_gp_form - A.st_ca_form
A["scaffold"]  = A.test_gap + A.sv_gap
A["decade"]    = (A.year // 10 * 10)

rng = np.random.default_rng(SEED)
def bci(d, B=2000):
    d = np.asarray(d, float); d = d[~np.isnan(d)]
    b = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return np.percentile(b, [2.5, 97.5])
def star(lo, hi): return "***" if (lo > 0 or hi < 0) else "n.s."

def line(label, produced, reported):
    print(f"  {label:38} produced={produced:<16} paper={reported}")

print("=" * 78)
print("TABLE 1 — corpus composition")
print("=" * 78)
line("counts", str(A.article.value_counts().sort_index().to_dict()),
     "{3:242,6:567,8:541,9:51,10:453,11:151}")

print("\n" + "=" * 78)
print("TABLE 2 — GP / CA / Gap per article (per 1,000 char)")
print("=" * 78)
T2 = [("Source-anchoring", "sa_gp_cite", "sa_ca_cite", "gp"),
      ("Formulaic",        "st_gp_form", "st_ca_form", "gp"),
      ("Case-specific",    "st_gp_spec", "st_ca_spec", "gp"),
      ("Hedging(CA-GP)",   "em_gp_hedge","em_ca_hedge","ca")]
for fname, gpc, cac, d in T2:
    print(f"\n {fname}")
    for a in ARTS:
        s = A[A.article == a]
        gpm, cam = s[gpc].mean(), s[cac].mean()
        gap = (cam - gpm) if d == "ca" else (gpm - cam)
        diffs = (s[cac] - s[gpc]).values if d == "ca" else (s[gpc] - s[cac]).values
        lo, hi = bci(diffs)
        print(f"   Art{a}: GP={gpm:.2f} CA={cam:.2f} Gap={gap:+.2f} {star(lo,hi)}")

print("\n" + "=" * 78)
print("Section 4.1 — corpus-wide")
print("=" * 78)
line("formulaic GP/CA", f"{A.st_gp_form.mean():.2f}/{A.st_ca_form.mean():.2f}", "0.40 / 0.08")
line("case-spec GP/CA", f"{A.st_gp_spec.mean():.2f}/{A.st_ca_spec.mean():.2f}", "0.03 / 0.55")
line("source GP/CA",    f"{A.sa_gp_cite.mean():.2f}/{A.sa_ca_cite.mean():.2f}", "1.32 / 0.41")

print("\n" + "=" * 78)
print("Section 4.2 — decade formulaic gap")
print("=" * 78)
for a in [6, 8, 10, 11]:
    parts = []
    for dec in [2000, 2010, 2020]:
        sub = A[(A.article == a) & (A.decade == dec)]
        if len(sub): parts.append(f"{int(dec)}s={sub.form_gap.mean():+.3f}")
    print(f"  Art{a}: " + "  ".join(parts))

print("\n" + "=" * 78)
print("Section 4.3 — known groups + structural counts")
print("=" * 78)
line("Art3 abs_gp", f"{A[A.article==3].abs_gp.mean():.3f}", "0.124")
m = A["method"].astype(str)
line("detection heading/transition/merits",
     f"{m.str.contains('heading',case=False).sum()}/{m.str.contains('transition',case=False).sum()}/{m.str.contains('merits',case=False).sum()}",
     "837/988/180")
hs = A["has_sep"].astype(bool)
line("split/unanimous", f"{hs.sum()}/{(~hs).sum()}", "637/1368")
line("median GP+CA chars", f"{(A.gp_chars+A.ca_chars).median():.0f}", "11083")

print("\n" + "=" * 78)
print("Section 5.4 — gradient, OLS, pairwise")
print("=" * 78)
gv = {a: A[A.article == a].scaffold.mean() for a in ARTS}
print("  gradient: " + " > ".join(f"Art{a}({gv[a]:+.3f})" for a in sorted(ARTS, key=lambda a: -gv[a])))
print("  paper:    Art10(+0.533) > Art11(+0.289) > Art8(+0.189) > Art6(+0.015) > Art3(+0.010) > Art9(+0.004)")
if HAS_SM:
    d = A.copy()
    d["yr"] = d["year"].fillna(d["year"].median())
    d["imp"] = pd.to_numeric(d["importance"], errors="coerce").fillna(2)
    mod = smf.ols("scaffold ~ C(article) + yr + imp", data=d).fit()
    line("OLS F / R2", f"{mod.fvalue:.1f} / {mod.rsquared:.3f}", "15.4 / 0.051")
    line("OLS Art10/Art8/Art9 coef",
         f"{mod.params['C(article)[T.10]']:+.3f}/{mod.params['C(article)[T.8]']:+.3f}/{mod.params['C(article)[T.9]']:+.3f}",
         "+0.465/+0.155/-0.065")
def bdiff(x, y, B=2000):
    x = np.asarray(x, float); y = np.asarray(y, float); x = x[~np.isnan(x)]; y = y[~np.isnan(y)]
    bx = x[rng.integers(0, len(x), (B, len(x)))].mean(1); by = y[rng.integers(0, len(y), (B, len(y)))].mean(1)
    return np.percentile(bx - by, [2.5, 97.5])
a8, a9, a10 = (A[A.article == k].scaffold for k in (8, 9, 10))
line("Art10-Art8", f"{a10.mean()-a8.mean():+.3f}", "+0.344")
line("Art10-Art9", f"{a10.mean()-a9.mean():+.3f}", "+0.529")

print("\n" + "=" * 78)
print("Article 9 Monte Carlo placement (CELL 4)")
print("=" * 78)
pool = A[A.article.isin([6, 8, 10, 11])]
art9 = A[A.article == 9]; n9 = len(art9); B = 10000
rng2 = np.random.default_rng(2026)
def perm_p(col, obs, direction):
    vals = pool[col].dropna().values
    draws = np.array([vals[rng2.integers(0, len(vals), n9)].mean() for _ in range(B)])
    p = (draws >= obs).mean() if direction == "high" else (draws <= obs).mean()
    return p, draws.mean()
ph, muh = perm_p("em_gp_hedge", art9.em_gp_hedge.mean(), "high")
ps, mus = perm_p("scaffold", art9.scaffold.mean(), "low")
line("GP hedging  p / null", f"{ph:.4f} / {muh:+.3f}", "0.0005 / +0.064")
line("scaffold    p / null", f"{ps:.4f} / {mus:+.3f}", "0.0313 / +0.231")

print("\n" + "=" * 78)
print("Leave-out stress test (23 confirmed-error cases excluded)")
print("=" * 78)
errs = ("001-171526,001-180844,001-121615,001-180845,001-212152,001-215176,"
        "001-94236,001-97991,001-148610,001-61863,001-112432,001-168372,"
        "001-170839,001-196418,001-201890,001-216630,001-220573,001-57494,"
        "001-104495,001-180494,001-187927,001-195990,001-57558").split(",")
lo = A[~A.item_id.isin(errs)]
fv = {a: A[A.article == a].scaffold.mean() for a in ARTS}
lv = {a: lo[lo.article == a].scaffold.mean() for a in ARTS}
order_full = sorted(ARTS, key=lambda a: -fv[a]); order_lo = sorted(ARTS, key=lambda a: -lv[a])
line("rows removed", f"{len(A)-len(lo)}", "24 (23 unique IDs)")
line("gradient order preserved", str(order_full == order_lo), "True")
line("max |delta| scaffold", f"{max(abs(lv[a]-fv[a]) for a in ARTS):.3f}", "0.034")

print("\n" + "=" * 78)
print("Robustness aggregate (CELL 7)")
print("=" * 78)
KEY = [("st_gp_form","st_ca_form"),("st_gp_spec","st_ca_spec"),("em_gp_hedge","em_ca_hedge"),
       ("sa_gp_test","sa_ca_test"),("sv_gp","sv_ca")]
def grp_sig(sub):
    out = 0; tot = 0
    for a in ARTS:
        dd = sub[sub.article == a]
        if len(dd) < 10: continue
        for gc, cc in KEY:
            d = (dd[gc] - dd[cc]).dropna().values
            if len(d) < 2: continue
            r = np.random.default_rng(42)
            b = d[r.integers(0, len(d), (2000, len(d)))].mean(1)
            l, h = np.percentile(b, [2.5, 97.5]); tot += 1; out += int(l > 0 or h < 0)
    return out, tot
A["imp"] = pd.to_numeric(A["importance"], errors="coerce")
tot_sig = 0; tot_all = 0
for dec in sorted(A.decade.dropna().unique()):
    s, t = grp_sig(A[A.decade == dec]); tot_sig += s; tot_all += t
for imp in [1, 2, 3, 4]:
    s, t = grp_sig(A[A.imp == imp]); tot_sig += s; tot_all += t
mm = A["method"].astype(str)
for nm, mask in [("h", mm.str.contains("heading", case=False, na=False)),
                 ("t", mm.str.contains("transition", case=False, na=False)),
                 ("m", mm.str.contains("merits", case=False, na=False))]:
    s, t = grp_sig(A[mask]); tot_sig += s; tot_all += t
tc = A.gp_chars + A.ca_chars; md = tc.median()
for mask in [tc <= md, tc > md]:
    s, t = grp_sig(A[mask]); tot_sig += s; tot_all += t
uni = A[~A.has_sep.astype(bool)]; spl = A[A.has_sep.astype(bool)]
for a in ARTS:
    for gc, cc in [("st_gp_form","st_ca_form"),("em_gp_hedge","em_ca_hedge"),("st_gp_spec","st_ca_spec")]:
        u = (uni[uni.article==a][gc]-uni[uni.article==a][cc]).dropna().values
        s_ = (spl[spl.article==a][gc]-spl[spl.article==a][cc]).dropna().values
        if len(u) < 5 or len(s_) < 5: continue
        r = np.random.default_rng(42)
        bu = u[r.integers(0,len(u),(2000,len(u)))].mean(1); bs = s_[r.integers(0,len(s_),(2000,len(s_)))].mean(1)
        l, h = np.percentile(bs-bu, [2.5,97.5]); tot_all += 1; tot_sig += int(l > 0 or h < 0)
line("robustness significant / total", f"{tot_sig}/{tot_all}", "227/328 (69%)")

print("\nDone. Every value above is produced from v2.7_clean_indices.csv alone.")
