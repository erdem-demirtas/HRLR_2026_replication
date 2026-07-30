# ============================================================================
# SEMANTIC CONFIRMATION — v2.7 recomputation (Section 4.4)
# AYNI method (all-MiniLM-L6-v2, single-pass section encoding, L2-normalize,
# B=2000, seed=42) + the CORRECTED v2.7 GP/CA texts.
# Chunked'e GECMIYORUZ: orijinal semantic confirmation ile method tutarliligi.
#
# PREREQUISITE: parse_judgment + cut_gp_transition + cut_ca_v5 + get_html loaded
#           (pipeline CELL 1 + CELL 2). v2.7_clean_indices.csv present.
# GPU onerilir (Runtime > Change runtime type > T4 GPU).
# ============================================================================
# !pip install sentence-transformers -q   # Colab: remove the leading "#" before running
import pandas as pd, numpy as np, json
from sentence_transformers import SentenceTransformer

PARSED_DIR = "."
ARTS = [3, 6, 8, 9, 10, 11]
B = 2000
np.random.seed(42)

for need in ["parse_judgment", "cut_gp_transition", "cut_ca_v5", "get_html"]:
    assert need in globals(), f"{need} not loaded — run pipeline CELL 1 + CELL 2 first"

df = pd.read_csv(f"{PARSED_DIR}/v2.7_clean_indices.csv")
df["item_id"] = df["item_id"].astype(str)
df["article"] = pd.to_numeric(df["article"], errors="coerce").astype(int)

# v2.7 GP/CA texts (identical logic to the pipeline)
def v27_sections(iid, art):
    html = get_html(iid, art)
    if html is None: return None
    pr = parse_judgment(html, art)
    if not pr or not pr.get("ca"): return None
    gp0 = pr.get("gp","") or ""; ca0 = pr.get("ca","") or ""
    gp1, moved, _, _, _ = cut_gp_transition(gp0)
    ca1, _, _, _, _ = cut_ca_v5(ca0)
    ca_final = (moved + "\n\n" + ca1) if moved else ca1
    return gp1, ca_final

# ---- LENGTH CHECK: does the regenerated text match the final CSV exactly? ----
print("Length check (do the v2.7 texts match the final CSV?)...")
length_checks = []
for _, r in df.iterrows():
    sec = v27_sections(r["item_id"], int(r["article"]))
    if sec is None:
        length_checks.append({"item_id":r["item_id"],"article":int(r["article"]),
            "status":"missing","gp_len_new":np.nan,"ca_len_new":np.nan,
            "gp_chars_csv":r.get("gp_chars",np.nan),"ca_chars_csv":r.get("ca_chars",np.nan)})
        continue
    gp, ca = sec
    length_checks.append({"item_id":r["item_id"],"article":int(r["article"]),"status":"ok",
        "gp_len_new":len(gp),"ca_len_new":len(ca),
        "gp_chars_csv":r.get("gp_chars",np.nan),"ca_chars_csv":r.get("ca_chars",np.nan)})
lc = pd.DataFrame(length_checks)
lc["gp_diff"] = lc["gp_len_new"] - lc["gp_chars_csv"]
lc["ca_diff"] = lc["ca_len_new"] - lc["ca_chars_csv"]
print(f"  max |gp_diff|: {lc['gp_diff'].abs().max()}")
print(f"  max |ca_diff|: {lc['ca_diff'].abs().max()}")
print(f"  missing: {(lc.status=='missing').sum()}")
lc.to_csv(f"{PARSED_DIR}/v2.7_bert_length_check.csv", index=False)
assert lc["gp_diff"].fillna(0).abs().max() == 0, "GP uzunluklari v2.7 CSV ile UYUSMUYOR"
assert lc["ca_diff"].fillna(0).abs().max() == 0, "CA uzunluklari v2.7 CSV ile UYUSMUYOR"
print("  OK length check gecti — embedding final v2.7 corpus uzerinden")

# ---- Note 2: kisa judgmentlari LOGLA (sessizce atma) ----
bert_texts, skipped = [], []
for _, r in df.iterrows():
    sec = v27_sections(r["item_id"], int(r["article"]))
    if sec is None:
        skipped.append({"item_id":r["item_id"],"article":int(r["article"]),"reason":"missing_sections"}); continue
    gp, ca = sec
    if len(gp) < 50 or len(ca) < 50:
        skipped.append({"item_id":r["item_id"],"article":int(r["article"]),"reason":"short_section",
            "gp_len":len(gp),"ca_len":len(ca)}); continue
    bert_texts.append({"item_id":r["item_id"],"article":int(r["article"]),
        "gp":gp,"ca":ca,"gp_len":len(gp),"ca_len":len(ca)})
skipped_df = pd.DataFrame(skipped)
skipped_df.to_csv(f"{PARSED_DIR}/v2.7_bert_skipped_cases.csv", index=False)
print(f"\nKullanilan: {len(bert_texts)} / {len(df)} | skipnan: {len(skipped_df)}")
if len(skipped_df): print("  skipma nedenleri:", skipped_df.reason.value_counts().to_dict())

print("\nLoading model...")
model = SentenceTransformer('all-MiniLM-L6-v2')
print(f"Model max_seq_length: {model.max_seq_length}  (long sections may be truncated — same as the original method)")

print("Encoding GP (single-pass)..."); gp_emb = model.encode([t['gp'] for t in bert_texts], show_progress_bar=True, batch_size=64, normalize_embeddings=True)
print("Encoding CA (single-pass)..."); ca_emb = model.encode([t['ca'] for t in bert_texts], show_progress_bar=True, batch_size=64, normalize_embeddings=True)
b_articles = np.array([t['article'] for t in bert_texts])

def cosine_dispersion(emb):
    c = emb.mean(axis=0); c = c / np.linalg.norm(c)
    return float(np.mean(1 - emb @ c))

print("\n" + "="*70); print("SEMANTIC DISPERSION: GP vs CA (v2.7)"); print("="*70)
print(f"   {'Art':<8}{'GP Disp':>10}{'CA Disp':>10}{'Ratio':>8}")
disp_results = []
for art in ARTS:
    mask = b_articles == art
    if mask.sum() < 10: continue
    gd = cosine_dispersion(gp_emb[mask]); cd = cosine_dispersion(ca_emb[mask])
    ratio = cd/gd if gd>0 else 0
    print(f"   Art.{art:<4}{gd:>10.4f}{cd:>10.4f}{ratio:>7.2f}x")
    disp_results.append({'article':art,'gp_disp':round(gd,4),'ca_disp':round(cd,4),'ratio':round(ratio,2)})

print("\n" + "="*70); print("BOOTSTRAP: Dispersion Difference (CA - GP)"); print("="*70)
for art in ARTS:
    mask = b_articles == art
    if mask.sum() < 10: continue
    ge=gp_emb[mask]; ce=ca_emb[mask]; n=mask.sum()
    obs = cosine_dispersion(ce)-cosine_dispersion(ge); bd=[]
    for _ in range(B):
        idx=np.random.choice(n,size=n,replace=True)
        bd.append(cosine_dispersion(ce[idx])-cosine_dispersion(ge[idx]))
    lo,hi=np.percentile(bd,2.5),np.percentile(bd,97.5)
    sig="***" if (lo>0 or hi<0) else "n.s."
    print(f"   Art.{art:<4} n={n:<5} Diff={obs:+.4f} [{lo:+.4f},{hi:+.4f}] {sig}")

print("\n" + "="*70); print("PER-CASE GP-CA COSINE SIMILARITY (v2.7)"); print("="*70)
pcs = np.sum(gp_emb*ca_emb, axis=1)
print(f"   {'Art':<8}{'Mean':>8}{'Std':>8}")
for art in ARTS:
    mask=b_articles==art
    if mask.sum()<10: continue
    s=pcs[mask]
    print(f"   Art.{art:<4}{s.mean():>8.4f}{s.std():>8.4f}")

print("\n" + "="*70); print("METINLE KARSILASTIRMA (eski v2.5 -> yeni v2.7)"); print("="*70)
print("fn75 dispersion ratios (eski): Art3 1.12, Art6 1.11, Art8 1.09, Art9 1.26, Art10 1.15, Art11 1.12")
print("Art9 GP/CA disp (eski): 0.255 / 0.322 | per-case cosine (eski): Art10 0.554 low, Art6 0.590 high")

# ---- Note 5: case-level cosine CSV ----
case_cos = pd.DataFrame({"item_id":[t["item_id"] for t in bert_texts],"article":b_articles,
    "gp_ca_cosine":pcs,"gp_len":[t["gp_len"] for t in bert_texts],"ca_len":[t["ca_len"] for t in bert_texts]})
case_cos.to_csv(f"{PARSED_DIR}/v2.7_embedding_case_cosine.csv", index=False)

# ---- Note 3: method metadata ----
bert_save = {'dispersion':disp_results,
 'per_case_similarity':{int(art):{'mean':round(float(pcs[b_articles==art].mean()),4),'std':round(float(pcs[b_articles==art].std()),4)} for art in ARTS if (b_articles==art).sum()>=10},
 'method':{'model':'all-MiniLM-L6-v2','corpus':f'v2.7 n={len(bert_texts)}',
   'embedding_mode':'single_pass_section_encoding',
   'note':'same method as original semantic confirmation; long sections may be truncated by model max_seq_length',
   'model_max_seq_length':int(model.max_seq_length)}}
with open(f"{PARSED_DIR}/v2.7_bert_results.json",'w') as f: json.dump(bert_save,f,indent=2,default=float)
print(f"\nKaydedildi: v2.7_bert_results.json + v2.7_embedding_case_cosine.csv + length_check + skipped")