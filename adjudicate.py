# ============================================================================
# ADJUDICATION TOOL (author runs this in Colab)
# Presents each of the 53 LLM-flagged cases and records the AUTHOR's verdict
# in one of three categories. The model only flagged; the author adjudicates.
#
#   1 = confirmed_error : the GP/CA boundary really is wrong (a genuine error)
#   2 = over_flag       : the flag is spurious; the segmentation is actually fine
#   3 = ambiguous       : inherently ambiguous multi-article / borderline passage
#
# Progress is saved after every decision, so you can stop and resume.
# At the end it prints the counts that go into the manuscript (n confirmed /
# n over-flag / n ambiguous) and writes the completed adjudication CSV.
# ============================================================================
import pandas as pd, os
from IPython.display import clear_output

PARSED_DIR = "."
SRC   = f"{PARSED_DIR}/validation_v27_ADJUDIKASYON.csv"
OUT   = f"{PARSED_DIR}/validation_v27_ADJUDIKASYON_DONE.csv"

# Resume from OUT if it exists, else start from the template
df = pd.read_csv(OUT if os.path.exists(OUT) else SRC, dtype=str)
if "judgment" not in df.columns: df["judgment"] = ""
if "not"   not in df.columns: df["not"]   = ""
df["judgment"] = df["judgment"].fillna("")
df["not"]   = df["not"].fillna("")

LABELS = {"1": "confirmed_error", "2": "over_flag", "3": "ambiguous"}

def show(i, r):
    print("="*78)
    print(f"CASE {i+1}/{len(df)}   item_id={r['item_id']}   Article {r['article']}")
    print(f"HUDOC: {r['hudoc']}")
    print("-"*78)
    print(f"LLM flag reason: {r['llm_reason']}")
    print(f"LLM scores: gp_ok={r['llm_gp_ok']}  ca_ok={r['llm_ca_ok']}  article_ok={r['llm_article_ok']}")
    print("-"*78)
    print("GP section — last 400 chars (does it spill into the present case?):")
    print(f"  ...{r['GP_SON_400']}")
    print()
    print("CA section — first 400 chars (does it start mid-principle?):")
    print(f"  {r['CA_BAS_400']}...")
    print("="*78)
    print("Open the HUDOC link if the snippets are not enough to decide.")
    print("Verdict:  1=confirmed_error   2=over_flag   3=ambiguous   s=skip   q=quit&save")

for i, r in df.iterrows():
    if str(r["judgment"]).strip():        # already decided (resume)
        continue
    while True:
        clear_output(wait=True)
        show(i, r)
        ans = input("Your verdict [1/2/3/s/q]: ").strip().lower()
        if ans == "q":
            df.to_csv(OUT, index=False); print("Saved. Re-run to resume."); raise SystemExit
        if ans == "s":
            break
        if ans in LABELS:
            note = input("Optional note (Enter to skip): ").strip()
            df.at[i, "judgment"] = LABELS[ans]
            df.at[i, "not"]   = note
            df.to_csv(OUT, index=False)   # save after every decision
            break
        print("Please type 1, 2, 3, s, or q.")

# -------- Final tally --------
clear_output(wait=True)
done = df[df["judgment"].str.strip() != ""]
counts = done["judgment"].value_counts().to_dict()
print("ADJUDICATION COMPLETE")
print("="*50)
print(f"Total flagged cases:     {len(df)}")
print(f"Adjudicated:             {len(done)}")
print(f"  confirmed_error:       {counts.get('confirmed_error', 0)}")
print(f"  over_flag:             {counts.get('over_flag', 0)}")
print(f"  ambiguous:             {counts.get('ambiguous', 0)}")
print("="*50)
print(f"Saved to: {OUT}")
print("\nThese three numbers are what the manuscript and response letter should report.")
print("Per-article breakdown of confirmed errors (for the leave-out stress test):")
print(done[done.judgment=="confirmed_error"]["article"].value_counts().sort_index().to_dict())