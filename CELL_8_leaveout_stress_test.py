import pandas as pd, numpy as np

PARSED_DIR = "."
df = pd.read_csv(f"{PARSED_DIR}/v2.7_clean_indices.csv")

df["item_id"] = df["item_id"].astype(str).str.strip()
df["article"] = pd.to_numeric(df["article"], errors="coerce")

for c in ["sa_gp_test", "sa_ca_test", "sv_gp", "sv_ca"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df["scaffold"] = (df.sa_gp_test - df.sa_ca_test) + (df.sv_gp - df.sv_ca)

errors = "001-171526,001-180844,001-121615,001-180845,001-212152,001-215176,001-94236,001-97991,001-148610,001-61863,001-112432,001-168372,001-170839,001-196418,001-201890,001-216630,001-220573,001-57494,001-104495,001-180494,001-187927,001-195990,001-57558".split(",")

present_errors = set(df["item_id"]).intersection(errors)
missing_errors = sorted(set(errors) - present_errors)

df_full = df.copy()
df_leaveout = df[~df.item_id.isin(errors)].copy()

print(f"Tam corpus: {len(df_full)} | Leave-out: {len(df_leaveout)} | Cikarilan satir: {len(df_full)-len(df_leaveout)}")
print(f"Hata listesi: {len(errors)} | Korpusta bulunan unique error ID: {len(present_errors)}")
if missing_errors:
    print("Korpusta bulunmayan error ID:", missing_errors)

print("\n=== GRADIENT KARSILASTIRMA ===")
print(f"{'Art':>4} {'N full':>7} {'N LO':>7} {'FULL':>10} {'LEAVE-OUT':>12} {'Δ':>8}")

ARTS = [10, 11, 8, 6, 3, 9]
full_vals, lo_vals = {}, {}

for art in ARTS:
    f = df_full[df_full.article == art]["scaffold"].dropna()
    l = df_leaveout[df_leaveout.article == art]["scaffold"].dropna()

    f_mean = f.mean()
    l_mean = l.mean()

    full_vals[art] = f_mean
    lo_vals[art] = l_mean

    print(f"{art:>4} {len(f):>7} {len(l):>7} {f_mean:>+10.3f} {l_mean:>+12.3f} {l_mean-f_mean:>+8.3f}")

print("\n=== SIRALAMA korundu mu? ===")
full_order = sorted(ARTS, key=lambda a: -full_vals[a])
lo_order = sorted(ARTS, key=lambda a: -lo_vals[a])

print(f"FULL sira:      {full_order}")
print(f"LEAVE-OUT sira: {lo_order}")
print(f"AYNI MI: {'EVET' if full_order == lo_order else 'HAYIR - DEGISTI!'}")
print(f"\nMax |Δ|: {max(abs(lo_vals[a] - full_vals[a]) for a in ARTS):.3f}")