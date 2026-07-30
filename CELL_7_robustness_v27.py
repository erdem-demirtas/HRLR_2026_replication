import pandas as pd, numpy as np
PARSED_DIR = "."
df = pd.read_csv(f"{PARSED_DIR}/v2.7_clean_indices.csv")
df["article"] = pd.to_numeric(df["article"], errors="coerce").astype(int)
df["imp"] = pd.to_numeric(df["importance"], errors="coerce")
df["year"] = pd.to_numeric(df["year"], errors="coerce")
df["decade"] = (df["year"] // 10 * 10)
df["has_sep_bin"] = df["has_sep"].astype(str).str.strip().str.lower().isin(["true","1","yes"])
for c in ["st_gp_form","st_ca_form","st_gp_spec","st_ca_spec","em_gp_hedge","em_ca_hedge","sa_gp_test","sa_ca_test","sv_gp","sv_ca","gp_chars","ca_chars"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

KEY_FEATURES = [("Formulaic","st_gp_form","st_ca_form"),("Case-specif.","st_gp_spec","st_ca_spec"),
    ("Hedging","em_gp_hedge","em_ca_hedge"),("Test recit.","sa_gp_test","sa_ca_test"),("Settled val.","sv_gp","sv_ca")]
ARTS6 = [3,6,8,9,10,11]

def boot_test(diffs, B=2000, seed=42):
    rng = np.random.default_rng(seed); v = np.asarray(diffs, float); v = v[~np.isnan(v)]
    if len(v) < 2: return None
    bs = v[rng.integers(0,len(v),(B,len(v)))].mean(1); lo,hi = np.percentile(bs,[2.5,97.5])
    return {"mean_gap":float(v.mean()),"ci_low":float(lo),"ci_high":float(hi),"sig":bool(lo>0 or hi<0)}

def run_group(subset, gtype, gname):
    rows = []
    for art in ARTS6:
        dfx = subset[subset.article == art]
        if len(dfx) < 10: continue
        for feature, gc, cc in KEY_FEATURES:
            out = boot_test(dfx[gc].values - dfx[cc].values)
            if out is None: continue
            rows.append({"group_type":gtype,"group":gname,"article":art,"feature":feature,"n":len(dfx),**out})
    return rows

all_rows = []
print("="*60); print("TUM ROBUSTNESS TOPLAMI v2.7"); print("="*60)

decades = sorted(df["decade"].dropna().unique())
print("Decades in v2.7:", decades)
for dec in decades:
    all_rows.extend(run_group(df[df.decade == dec], "decade", int(dec)))
for imp in [1,2,3,4]:
    all_rows.extend(run_group(df[df.imp == imp], "importance", f"Imp{imp}"))
method_s = df["method"].astype(str)
detect_groups = {"heading":method_s.str.contains("heading",case=False,na=False),
    "transition":method_s.str.contains("transition",case=False,na=False),
    "merits":method_s.str.contains("merits",case=False,na=False)}
print("\nDetection sizes:", {k:int(v.sum()) for k,v in detect_groups.items()})
assert sum(int(m.sum()) for m in detect_groups.values()) == len(df), "Detection groups != corpus"
for name, mask in detect_groups.items():
    all_rows.extend(run_group(df[mask], "detection", name))
total_chars = df["gp_chars"]+df["ca_chars"]; med = total_chars.median()
all_rows.extend(run_group(df[total_chars <= med], "length", "short"))
all_rows.extend(run_group(df[total_chars > med], "length", "long"))

uni = df[~df.has_sep_bin]; spl = df[df.has_sep_bin]
SPLIT_FEATURES = [("Formulaic","st_gp_form","st_ca_form"),("Hedging","em_gp_hedge","em_ca_hedge"),("Case-specif.","st_gp_spec","st_ca_spec")]
def split_test(art, feature, gc, cc, B=2000, seed=42):
    rng = np.random.default_rng(seed)
    u = (uni[uni.article==art][gc]-uni[uni.article==art][cc]).dropna().values
    s = (spl[spl.article==art][gc]-spl[spl.article==art][cc]).dropna().values
    if len(u)<5 or len(s)<5: return None
    bu = u[rng.integers(0,len(u),(B,len(u)))].mean(1); bs = s[rng.integers(0,len(s),(B,len(s)))].mean(1)
    lo,hi = np.percentile(bs-bu,[2.5,97.5])
    return {"group_type":"split_unanimous","group":"split_minus_unanimous","article":art,"feature":feature,
            "n":len(u)+len(s),"mean_gap":float(s.mean()-u.mean()),"ci_low":float(lo),"ci_high":float(hi),"sig":bool(lo>0 or hi<0)}
for art in ARTS6:
    for feature, gc, cc in SPLIT_FEATURES:
        out = split_test(art, feature, gc, cc)
        if out is not None: all_rows.append(out)

rob = pd.DataFrame(all_rows)
summary = rob.groupby("group_type").agg(sig=("sig","sum"), total=("sig","size")).reset_index()
summary["rate"] = (summary["sig"]/summary["total"]*100).round(0)
print("\nBREAKDOWN:"); print(summary.to_string(index=False))
total_sig = int(rob["sig"].sum()); total_tot = len(rob)
print(f"\nGENEL TOPLAM: {total_sig}/{total_tot} = {total_sig/total_tot*100:.0f}%  (eski: 265/365 = 73%)")
print("\nNon-sig by article:"); print(rob[~rob.sig].groupby("article").size().sort_values(ascending=False).to_string())
print("\nNon-sig by feature:"); print(rob[~rob.sig].groupby("feature").size().sort_values(ascending=False).to_string())
print("\nNon-sig by group_type:"); print(rob[~rob.sig].groupby("group_type").size().sort_values(ascending=False).to_string())
rob.to_csv(f"{PARSED_DIR}/v2.7_robustness_all_checks.csv", index=False)
print(f"\nKaydedildi: v2.7_robustness_all_checks.csv ({total_tot} test)")