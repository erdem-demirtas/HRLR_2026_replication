import pandas as pd, numpy as np
PARSED_DIR = "."
RAW_DIR = "raw"  # raw HTML/metadata; not shipped, set to your own folder if needed

df = pd.read_csv(f"{PARSED_DIR}/v2.7_clean_indices.csv")
df["item_id"] = df["item_id"].astype(str)
df["article"] = pd.to_numeric(df["article"], errors="coerce").astype(int)
df["form_gap"] = df.st_gp_form - df.st_ca_form

meta_all = []
for a in [3, 6, 8, 9, 10, 11]:
    m = pd.read_csv(f"{RAW_DIR}/metadata_art{a}.csv")
    m["itemid"] = m["itemid"].astype(str)
    assert "respondent" in m.columns, f"respondent column missing in metadata_art{a}.csv"
    meta_all.append(m[["itemid", "respondent"]])
meta = pd.concat(meta_all, ignore_index=True)
meta["respondent"] = meta["respondent"].astype(str).str.strip()
meta = meta.drop_duplicates("itemid", keep="first")
df = df.merge(meta, left_on="item_id", right_on="itemid", how="left")

print("respondent match:", df.respondent.notna().sum(), "/", len(df))
assert df.respondent.notna().sum() == len(df), "Bazi judgmentlar respondent ile matchdi"
print("\nRespondent sampleleri (format checku):")
print(df.respondent.value_counts().head(20).to_dict())

rng = np.random.default_rng(42)
def boot_ci(v, B=2000):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) < 2: return (np.nan, np.nan)
    return tuple(np.percentile(v[rng.integers(0, len(v), (B, len(v)))].mean(1), [2.5, 97.5]))

print("\n=== v2.7 TOP 10 respondent (form_gap) ===")
top10 = df.respondent.value_counts().head(10)
rows = []
for iso, n in top10.items():
    sub = df[df.respondent == iso]
    g = sub.form_gap.mean()
    lo, hi = boot_ci(sub.form_gap.values)
    sig = "***" if lo > 0 else "n.s."
    rows.append({"respondent": iso, "n": len(sub), "form_gap": round(g,3),
                 "ci_low": round(lo,3), "ci_high": round(hi,3), "sig": sig})
    print(f"  {iso:8}: n={len(sub):4} form_gap={g:+.3f} CI[{lo:+.3f},{hi:+.3f}] {sig}")

cdf = pd.DataFrame(rows)
cdf.to_csv(f"{PARSED_DIR}/v2.7_country_form_gap_top10.csv", index=False)
lo_row = cdf.loc[cdf.form_gap.idxmin()]; hi_row = cdf.loc[cdf.form_gap.idxmax()]
print(f"\n  Aralik: {lo_row.form_gap:+.3f} ({lo_row.respondent}) to {hi_row.form_gap:+.3f} ({hi_row.respondent})")

# Metindeki eski liste ile karsilastir
eski = {"RUS","TUR","UKR","POL","ROU","HRV","DEU","AZE","AUT","HUN"}
yeni = set(top10.index)
print(f"\n  Eski top10 ile ayni mi: {eski == yeni}")
if eski != yeni:
    print(f"  Listeden CIKAN: {eski - yeni}")
    print(f"  Listeye GIREN: {yeni - eski}")