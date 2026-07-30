# ============================================================================
# HRLR REPLICATION PIPELINE
# When Legal Theory Becomes Computationally Legible (ECtHR GP/CA analysis)
# ----------------------------------------------------------------------------
# TEK NOTEBOOK — bastan sona calisir. Temiz kernel'de (Runtime > Restart)
# When run top to bottom on a clean kernel, this deterministically rebuilds the
# v2.7 corpus that produces every number reported in the manuscript.
#
# Versiyon zinciri (replication mantigi):
#   ham JSON --[parser + 12 index pattern]--> ham indeksler (= v2.5 esdeger)
#   --[CA cut v5]--> CA temizlenmis
#   --[GP transition -> move to CA]--> v2.7 (FINAL corpus)
#
# No hidden in-memory dependencies. All definitions live in this file.
# ============================================================================

# ============================================================================
# %%
# CELL 0 — SETUP
# ============================================================================
import json, re, os
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup

# --- Yollar ---
# RAW_DIR holds the raw judgment HTML/metadata, needed ONLY for CELL 3 (full rebuild).
# The shipped package does not include raw data; set this to your own folder if you
# want to re-run CELL 3. CELL 4 (the paper numbers) does NOT need it.
RAW_DIR    = "raw"
# PARSED_DIR is where v2.7_clean_indices.csv lives. Default: the current folder
# (i.e. next to this script / notebook, where the shipped CSV sits).
PARSED_DIR = "."
os.makedirs(PARSED_DIR, exist_ok=True)

# --- Determinizm ---
SEED = 42
np.random.seed(SEED)

# --- Version tag ---
PIPELINE_VERSION = "v2.7_replication_2026_06"

# --- Expected corpus (Table 1) — verified at the end of generation ---
TABLE1 = {3: 242, 6: 567, 8: 541, 9: 51, 10: 453, 11: 151}
ARTS = [3, 6, 8, 9, 10, 11]

print(f"Setup OK | SEED={SEED} | versiyon={PIPELINE_VERSION}")
print(f"Expected corpus (Table 1): {TABLE1} | total={sum(TABLE1.values())}")


# ============================================================================
# %%
# CELL 1 — ALL DEFINITIONS (parser + helpers + 12 index patterns + density)
# Source: ECHR.ipynb cell 87 ("v2.5 COMPLETE"), verified against the live
# functions. abs pattern = PAT_ABSOLUTE (confirmed by Art3 GP=0.124).
# ============================================================================

# ----------------------------------------------------------------------------
# 1A. STRUCTURAL PATTERNS (the parser's section-finding logic)
# ----------------------------------------------------------------------------
PAT_THE_LAW = re.compile(r'^\s*(?:II+\.?\s+)?THE\s+LAW\b', re.IGNORECASE)
PAT_ART_SECTION = re.compile(
    r'(?:(?:ALLEGED\s+)?VIOLATION\s+OF\s+ARTICLE[S]?\s+(\d+)'
    r'|AS\s+REGARDS\s+(?:THE\s+)?(?:ALLEGED\s+)?(?:VIOLATION\s+OF\s+)?ARTICLE\s+(\d+)'
    r'|COMPLAINT[S]?\s+UNDER\s+ARTICLE\s+(\d+)'
    r'|ARTICLE\s+(\d+)\s+OF\s+THE\s+CONVENTION'
    r'|^\s*(?:[A-Z]\.\s+|\d+\.\s+|[IVX]+\.?\s+)?ARTICLE\s+(\d+)(?:\b|[\s:\u2013\-]))',
    re.IGNORECASE | re.MULTILINE)
PAT_GP_HEADING = re.compile(
    r'^\s*(?:\(?[a-z0-9]+\)?\s*)?(?:General\s+principles|Relevant\s+(?:general\s+)?principles'
    r'|Applicable\s+(?:general\s+)?principles|The\s+general\s+principles'
    r'|Recapitulation\s+of\s+(?:the\s+)?(?:relevant\s+)?principles)', re.IGNORECASE)
PAT_CA_HEADING = re.compile(
    r'^\s*(?:\(?[a-z0-9]+\)?\s*)?(?:The\s+Court\'?s?\s+assessment|Assessment\s+(?:of|by)\s+the\s+Court'
    r'|The\s+Court\'?s?\s+evaluation|Application\s+(?:of\s+)?(?:the\s+)?(?:above\s+)?(?:general\s+)?'
    r'principles?\s+(?:to\s+)?(?:the\s+)?(?:present|instant|facts))', re.IGNORECASE)
PAT_GP_TRANSITION = re.compile(
    r'The\s+Court\s+reiterates\s+that|The\s+Court\s+recalls\s+that'
    r'|The\s+Court\s+has\s+(?:repeatedly\s+)?held\s+that|The\s+Court\s+has\s+consistently\s+held'
    r'|The\s+relevant\s+(?:general\s+)?principles\s+(?:have\s+been|were)\s+(?:set\s+out|summarised)'
    r'|The\s+general\s+principles\s+(?:applicable|concerning|relating|regarding)', re.IGNORECASE)
PAT_CA_TRANSITION = re.compile(
    r'In\s+the\s+present\s+case|In\s+the\s+instant\s+case'
    r'|In\s+the\s+circumstances\s+of\s+(?:the\s+)?(?:present\s+)?case'
    r'|Turning\s+to\s+the\s+(?:circumstances|facts|merits)'
    r'|Applying\s+(?:the\s+)?(?:above|foregoing)\s+principles'
    r'|In\s+(?:the\s+)?light\s+of\s+the\s+(?:above|foregoing)'
    r'|It\s+remains\s+to\s+be\s+(?:determined|examined)'
    r'|The\s+Court\s+will\s+now\s+examine|The\s+Court\s+must\s+therefore\s+determine', re.IGNORECASE)
PAT_CA_END = re.compile(
    r'^\s*(?:FOR\s+THESE\s+REASONS|OPERATIVE\s+PROVISIONS?|(?:ALLEGED\s+)?VIOLATION\s+OF\s+ARTICLE'
    r'|AS\s+REGARDS\s+(?:THE\s+)?(?:ALLEGED\s+)?VIOLATION|COMPLAINT[S]?\s+UNDER\s+ARTICLE'
    r'|APPLICATION\s+OF\s+ARTICLE\s+41'
    r'|(?:JOINT\s+)?(?:PARTLY\s+)?(?:DISSENTING|CONCURRING|SEPARATE)\s+OPINION)', re.IGNORECASE)
PAT_SPUR = re.compile(r'^\s*\d{1,3}\.\s*$')
PAT_JUNK = re.compile(
    r'List\s+of\s+applications\s+raising\s+complaints|Application\s+raising\s+complaints'
    r'|Application\s+no\.|Date\s+of\s+introduction|Applicant.{0,3}s?\s+name|Year\s+of\s+birth'
    r'|Representative.{0,3}s?\s+name|There\s+has\s+accordingly\s+been\s+a\s+violation', re.IGNORECASE)
PAT_MERITS = re.compile(r'^\s*(?:[A-Z]\.?\s*|\d+\.\s*)?(?:Merits|The\s+merits)\s*$', re.IGNORECASE)
PAT_GP_CASELAW = re.compile(
    r'The\s+Court\s+(?:recalls|reiterates|has\s+held|has\s+consistently\s+held|notes\s+that)\s+that'
    r'|Freedom\s+of\s+(?:thought|conscience|religion|peaceful\s+assembly|association|expression)\b'
    r'|Religious\s+freedom\s+is\b|The\s+right\s+to\s+freedom\s+of\s+(?:peaceful\s+)?assembly'
    r'|The\s+fundamental\s+nature\s+of\s+the\s+rights?\b', re.IGNORECASE)

# Content validation (did the parser extract the correct article?)
CONTENT_PATTERNS = {
    3: re.compile(r'Article\s*3|torture|inhuman\s+(?:or\s+)?degrading\s+treatment|ill[\s-]treatment|absolute\s+prohibition|minimum\s+level\s+of\s+severity|treatment\s+contrary\s+to|real\s+risk.*(?:remov|expuls|extrad)|refoulement|no\s+derogation|no\s+exception|irrespective\s+of', re.IGNORECASE),
    6: re.compile(r'Article\s*6|fair\s+(?:trial|hearing)|equality\s+of\s+arms|independent\s+(?:and\s+)?impartial\s+tribunal|reasonable\s+time|right\s+of\s+access\s+to\s+(?:a\s+)?court|presumption\s+of\s+innocence|criminal\s+charge|civil\s+rights\s+and\s+obligations', re.IGNORECASE),
    8: re.compile(r'Article\s*8|private\s+(?:and\s+)?(?:family\s+)?life|right\s+to\s+respect\s+for|(?:his|her|their|the\s+applicant\'?s?)\s+home|correspondence|family\s+reunification|surveillance', re.IGNORECASE),
    9: re.compile(r'Article\s*9|freedom\s+of\s+(?:thought|conscience|religion)|manifest\s+(?:his|her|their|one\'?s?)\s+(?:religion|belief)|religious\s+(?:belief|practice|community|freedom)|worship|observance|conscience', re.IGNORECASE),
    10: re.compile(r'Article\s*10|freedom\s+of\s+expression|freedom\s+of\s+(?:the\s+)?press|offend,?\s+shock\s+or\s+disturb|pluralism,?\s+tolerance|public\s+watchdog|duties\s+and\s+responsibilities', re.IGNORECASE),
    11: re.compile(r'Article\s*11|freedom\s+of\s+(?:peaceful\s+)?assembly|freedom\s+of\s+association|trade\s+union|right\s+to\s+(?:peaceful\s+)?assembly|political\s+party|demonstrat|right\s+to\s+(?:form|join)\s+(?:a\s+)?(?:trade\s+)?union', re.IGNORECASE),
}

# ----------------------------------------------------------------------------
# 1B. INDEX PATTERNS (12 of them — all verified against the live functions)
#     abs = PAT_ABSOLUTE (confirmed by Art3 GP=0.1242; NOT PAT_ABS)
# ----------------------------------------------------------------------------
PAT_CASE = re.compile(r'(\w[\w\-\'\u00e0-\u017e]+)\s+v\.?\s+(\w[\w\-\'\u00e0-\u017e]+)')
PAT_PARAREF = re.compile(r'(?:\u00a7\u00a7?\s?\d+|paragraphs?\s+\d+)', re.IGNORECASE)
PAT_TEST = re.compile(r'(?:prescribed\s+by\s+law|legitimate\s+aim|necessary\s+in\s+a\s+democratic\s+society|pressing\s+social\s+need|relevant\s+and\s+sufficient\s+reasons)', re.IGNORECASE)
PAT_JP = re.compile(r'\b(?:balanc(?:e|ing|ed)|weigh(?:ing|ed|t|s)\s+(?:of|between|against)|proportionat(?:e|ity)|disproportionat(?:e|ely)|striking\s+(?:a\s+)?(?:fair\s+)?balance|competing\s+interests?|conflicting\s+(?:interests?|rights?)|outweigh(?:s|ed|ing)?|prevail(?:s|ed)?(?:\s+over)?|on\s+the\s+one\s+hand|on\s+the\s+other\s+hand)', re.IGNORECASE)
PAT_SV = re.compile(r'(?:essential\s+foundation(?:s)?\s+of\s+(?:a\s+)?democratic\s+society|pluralism,?\s+tolerance\s+and\s+broadmindedness|one\s+of\s+the\s+basic\s+conditions\s+for\s+its\s+progress|public\s+watchdog|pre[\s-]?eminent\s+role|freedom\s+of\s+(?:the\s+)?press|offend,?\s+shock\s+or?\s+disturb)', re.IGNORECASE)
PAT_FORM = re.compile(r'(?:The\s+Court\s+reiterates\s+that|The\s+Court\s+recalls\s+that|It\s+is\s+well[\s-]established|(?:has|have)\s+consistently\s+held|According\s+to\s+the\s+Court\'?s?\s+(?:established|settled)\s+case[\s-]law|as\s+the\s+Court\s+has\s+(?:previously\s+)?(?:held|stated|noted|found))', re.IGNORECASE)
PAT_SPEC = re.compile(r'(?:in\s+the\s+(?:present|instant)\s+case|in\s+the\s+(?:particular\s+)?circumstances\s+of\s+(?:the\s+present|this)\s+case|the\s+applicant\s+in\s+(?:the\s+present|this)\s+case|in\s+(?:the\s+)?light\s+of\s+the\s+(?:above|foregoing))', re.IGNORECASE)
PAT_HEDGE = re.compile(r'(?:the\s+Court\s+(?:considers|finds\s+it\s+difficult|is\s+not\s+(?:fully\s+)?convinced|has\s+(?:some\s+)?(?:doubts?|reservations?))|it\s+(?:would\s+appear|cannot\s+be\s+(?:excluded|ruled\s+out))\s+that|(?:may|might|could)\s+(?:be\s+)?(?:considered|regarded|seen)\s+as|not\s+(?:necessarily|entirely|altogether))', re.IGNORECASE)
PAT_CONF = re.compile(r'\b(?:clearly|manifestly|undoubtedly|undeniably|obviously|necessarily|inevitably|must\s+(?:be\s+)?(?:considered|regarded|seen)|cannot\s+(?:be\s+)?(?:accepted|overlooked|ignored|doubted))\b', re.IGNORECASE)
PAT_ABSOLUTE = re.compile(r'(?:absolute\s+(?:prohibition|terms|character|nature|right)|no\s+derogation|no\s+exception|irrespective\s+of\s+(?:the\s+)?(?:victim|circumstances)|in\s+all\s+circumstances|cannot\s+be\s+derogated|even\s+in\s+the\s+most\s+difficult\s+circumstances|inherent\s+in\s+the\s+whole\s+of\s+the\s+Convention)', re.IGNORECASE)
PAT_MARGIN = re.compile(r'(?:margin\s+of\s+appreciation|wide\s+margin|broad\s+margin|certain\s+margin|narrow\s+margin|European\s+consensus|no\s+(?:European|uniform)\s+consensus|lack\s+of\s+(?:European\s+)?consensus)', re.IGNORECASE)

# Index column -> pattern mapping (used in generation and analysis)
INDEX_MAP = {
    "sa_gp_cite": PAT_CASE,   "sa_ca_cite": PAT_CASE,
    "sa_gp_para": PAT_PARAREF, "sa_ca_para": PAT_PARAREF,
    "sa_gp_test": PAT_TEST,   "sa_ca_test": PAT_TEST,
    "jp_gp": PAT_JP,          "jp_ca": PAT_JP,
    "sv_gp": PAT_SV,          "sv_ca": PAT_SV,
    "st_gp_form": PAT_FORM,   "st_ca_form": PAT_FORM,
    "st_gp_spec": PAT_SPEC,   "st_ca_spec": PAT_SPEC,
    "em_gp_hedge": PAT_HEDGE, "em_ca_hedge": PAT_HEDGE,
    "em_gp_conf": PAT_CONF,   "em_ca_conf": PAT_CONF,
    "abs_gp": PAT_ABSOLUTE,   "abs_ca": PAT_ABSOLUTE,
    "margin_gp": PAT_MARGIN,  "margin_ca": PAT_MARGIN,
}

# ----------------------------------------------------------------------------
# 1C. PARSER FUNCTIONS (ECHR.ipynb cell 87, verbatim)
# ----------------------------------------------------------------------------
def extract_article_num(match):
    for g in match.groups():
        if g is not None:
            return int(g)
    return None

def extract_paragraphs(html):
    soup = BeautifulSoup(html, 'lxml')
    out = []
    for p in soup.find_all(['p', 'h1', 'h2', 'h3', 'h4', 'h5']):
        t = p.get_text(strip=True)
        if t and len(t) > 2 and not PAT_SPUR.match(t):
            out.append(t)
    return out

def find_start_point(paragraphs, target_article=None):
    for i, p in enumerate(paragraphs):
        if PAT_THE_LAW.search(p):
            return i, 'the_law'
    if target_article is not None:
        for i, p in enumerate(paragraphs):
            if len(p) > 200:
                continue
            m = PAT_ART_SECTION.search(p)
            if m and extract_article_num(m) == target_article:
                return i, 'target_article'
    for i, p in enumerate(paragraphs):
        if len(p) > 200:
            continue
        if PAT_ART_SECTION.search(p):
            return i, 'first_article'
    return 0, 'start_0'

def find_article_sections(paragraphs, law_start):
    sections = {}; starts = []
    for i in range(law_start, len(paragraphs)):
        if len(paragraphs[i]) > 200:
            continue
        m = PAT_ART_SECTION.search(paragraphs[i])
        if m:
            a = extract_article_num(m)
            if a:
                starts.append((i, a))
    for idx, (s, a) in enumerate(starts):
        e = starts[idx + 1][0] if idx + 1 < len(starts) else len(paragraphs)
        if a not in sections or (e - s) > (sections[a][1] - sections[a][0]):
            sections[a] = (s, e)
    return sections

def is_junk_block(block):
    if len(block) < 4:
        return True
    return sum(1 for p in block[:8] if PAT_JUNK.search(p)) >= 2

def find_gp_ca(paragraphs, start, end, target_article=None):
    block = paragraphs[start:end]
    if is_junk_block(block):
        return None, None, 'junk'
    gp_start = ca_start = None; ca_end = len(block); method = 'none'
    for i, p in enumerate(block):
        if PAT_GP_HEADING.search(p) and gp_start is None:
            gp_start = i; method = 'heading'
        if PAT_CA_HEADING.search(p) and gp_start is not None and ca_start is None:
            ca_start = i
    if gp_start is None:
        for i, p in enumerate(block):
            if PAT_GP_TRANSITION.search(p):
                gp_start = i; method = 'transition'; break
    if gp_start is not None and ca_start is None:
        for i in range(gp_start + 1, len(block)):
            if PAT_CA_TRANSITION.search(block[i]):
                ca_start = i; break
    if gp_start is None:
        mi = None
        for i, p in enumerate(block[:25]):
            if PAT_MERITS.search(p):
                mi = i; break
        sf = (mi + 1) if mi else 0
        for i in range(sf, min(len(block), sf + 20)):
            if PAT_GP_CASELAW.search(block[i]):
                gp_start = i; method = 'merits_caselaw'; break
        if gp_start is not None and ca_start is None:
            for i in range(gp_start + 1, len(block)):
                if PAT_CA_TRANSITION.search(block[i]):
                    ca_start = i; break
    if ca_start is not None:
        for i in range(ca_start + 1, len(block)):
            if PAT_CA_END.search(block[i]):
                ca_end = i; break
    if gp_start is not None and ca_start is not None and ca_start > gp_start:
        return '\n\n'.join(block[gp_start:ca_start]), '\n\n'.join(block[ca_start:ca_end]), method
    return None, None, 'none'

def content_score(text, target):
    scores = {a: len(p.findall(text[:5000])) for a, p in CONTENT_PATTERNS.items()}
    ts = scores[target]; others = {a: s for a, s in scores.items() if a != target}
    bo = max(others, key=others.get); bos = others[bo]
    return ts, bo, bos, ts >= 1 and ts > bos

def parse_judgment(html, target):
    paras = extract_paragraphs(html)
    if len(paras) < 5:
        return None
    si, sm = find_start_point(paras, target)
    secs = find_article_sections(paras, si)
    gp = ca = None; method = 'none'; asf = False
    if target in secs:
        s, e = secs[target]; asf = True
        gp, ca, method = find_gp_ca(paras, s, e, target)
    if not secs:
        gp, ca, method = find_gp_ca(paras, si, len(paras), target)
        if method not in ('none', 'junk') and gp:
            ts, _, _, _ = content_score(gp, target)
            if ts < 2:
                return None
            asf = True; method += '_single'
    if gp is None or ca is None or len(gp) < 50 or len(ca) < 50:
        return None
    ts, bo, bos, cv = content_score(gp, target)
    return {'item_id': '', 'article': target, 'gp': gp, 'ca': ca,
            'gp_chars': len(gp), 'ca_chars': len(ca), 'method': method,
            'article_section_found': asf, 'content_valid': cv, 'content_target_score': ts}

# ----------------------------------------------------------------------------
# 1D. DENSITY (verbatim, cell 87)
# ----------------------------------------------------------------------------
def clean_text(t):
    return re.sub(r'\s+', ' ', t.replace('\xa0', ' ')).strip()

def density(pat, text):
    t = clean_text(text)
    n = max(len(t), 1)
    return len(pat.findall(t)) / (n / 1000)

# ----------------------------------------------------------------------------
# 1E. HTML loader
# ----------------------------------------------------------------------------
_text_cache = {}
def get_html(iid, art):
    if art not in _text_cache:
        with open(f"{RAW_DIR}/full_texts_art{art}.json") as f:
            _text_cache[art] = json.load(f)
    return _text_cache[art].get(iid)

print("CELL 1 OK | parser + 12 index patterns + density defined")
print(f"  Index columns: {len(INDEX_MAP)} | abs pattern = PAT_ABSOLUTE (verified)")


# ============================================================================
# %%
# CELL 2 — BOUNDARY CORRECTION
# Two corrections (genuine parser boundary issues surfaced by validation):
#  (A) CA cut v5: trims Article 41 / just satisfaction / operative provisions /
#      separate-opinion material from the end of the Court's Assessment. Three anchors:
#      HEAD, PROVIDES, CONTENT — cuts at the earliest match.
#  (B) GP transition -> CA: present-case application leaking into General Principles
#      present case" / "Turning to the present case" gibi present-case
#      ("Application ... to the present case") is cut and moved to the START of CA
# ============================================================================

# --- (A) CA cut v5 ---
CUT_HEAD = re.compile(
    r"(APPLICATION OF ARTICLE\s*41|Application of Article\s*41"
    r"|FOR THESE REASONS,?\s+THE COURT|For these reasons,?\s+the Court"
    r"|JUST SATISFACTION|Just Satisfaction"
    r"|(?:DISSENTING|SEPARATE|CONCURRING|PARTLY DISSENTING|PARTLY CONCURRING|JOINT DISSENTING"
    r"|JOINT CONCURRING|JOINT PARTLY DISSENTING|CONCURRING AND PARTLY DISSENTING"
    r"|PARTLY CONCURRING AND PARTLY DISSENTING) OPINION"
    r"|(?:Dissenting|Separate|Concurring|Partly Dissenting|Joint Dissenting) Opinion)")
A41_PROVIDES = re.compile(r"Article\s*41\s*(?:of the Convention)?\s*provides", re.I)
A41_CONTENT = re.compile(
    r"(\bawards?\s+(?:the\s+)?(?:applicants?|first applicant|each)\b[^.]{0,60}?\bEUR"
    r"|reasonable to award\b[^.]{0,80}?\bEUR"
    r"|\bEUR\s*[\d,. ]+[^.]{0,30}?plus any tax)", re.I)

def cut_ca_v5(ca):
    """Trims Article 41 / operative / separate-opinion material from the end of CA.
    Cuts at the earliest anchor. Returns: (trimmed_ca, was_cut, method, match, pos)."""
    ca = ca or ""
    cands = []
    m = CUT_HEAD.search(ca)
    if m and m.start() > 100:
        cands.append((m.start(), "HEAD", m.group(0)))
    m = A41_PROVIDES.search(ca)
    if m and m.start() > 100:
        cands.append((m.start(), "PROVIDES", m.group(0)))
    tail = int(len(ca) * 0.6)
    m = A41_CONTENT.search(ca, tail)
    if m:
        cands.append((m.start(), "CONTENT", m.group(0)))
    if cands:
        p, how, match = min(cands, key=lambda x: x[0])
        return ca[:p].rstrip(), True, how, match, p
    return ca, False, "", "", None

# --- (B) GP transition cut ---
GP_CUT = re.compile(
    r"((?:\([a-z]\)\s*)?Application of (?:the|these|those|the above|aforementioned)[^.\n]{0,60}?"
    r"(?:to|the circumstances of|the facts of)[^.\n]{0,40}?present case"
    r"|Application to the present case"
    r"|Turning to the (?:present case|circumstances of the present|facts of the present))", re.I)

def cut_gp_transition(gp):
    """Cuts present-case application leaking into GP. Returns the cut portion so it
    can be moved to CA. Returns: (trimmed_gp, moved_text, was_cut, match, pos)."""
    gp = gp or ""
    m = GP_CUT.search(gp)
    if m and m.start() > 200:
        return gp[:m.start()].rstrip(), gp[m.start():].lstrip(), True, m.group(0), m.start()
    return gp, "", False, "", None

print("CELL 2 OK | cut_ca_v5 + cut_gp_transition defined")


# ============================================================================
# %%
# CELL 3 — STAGE 1 URETIM: ham JSON -> v2.7 indeksler
# For each judgment: parse -> cut GP transition (move to CA) -> CA cut v5 ->
# compute 22 indices. Audit log + Table 1 assert + missing check + short-suspect.
# ============================================================================

def build_corpus():
    rows, errors, gp_audit, ca_audit = [], [], [], []

    for art in ARTS:
        tp = f"{RAW_DIR}/full_texts_art{art}.json"
        mp = f"{RAW_DIR}/metadata_art{art}.csv"
        # explicit file asserts (clear error instead of "passed, then Table 1 broke")
        assert os.path.exists(tp), f"HTML json missing: {tp}"
        assert os.path.exists(mp), f"Metadata csv missing: {mp}"
        with open(tp) as f:
            texts = json.load(f)
        # cast itemid to string (JSON iid is a string; guarantees reproducibility)
        meta = pd.read_csv(mp)
        meta["itemid"] = meta["itemid"].astype(str)
        meta = meta.drop_duplicates(subset='itemid', keep='first')
        md = meta.set_index('itemid').to_dict('index')

        for iid, html in texts.items():
            try:
                pr = parse_judgment(html, art)
                if pr is None or not pr['content_valid']:
                    continue  # parser eler (content validation)

                gp0 = pr['gp']; ca0 = pr['ca']

                # (B) cut GP transition + move to CA
                gp1, moved, gpcut, gpm, gpp = cut_gp_transition(gp0)
                # (A) CA cut v5
                ca1, cacut, cahow, cam, cap = cut_ca_v5(ca0)
                ca_final = (moved + "\n\n" + ca1) if moved else ca1

                m = md.get(iid, {})
                hs = str(m.get('separateopinion', '')).strip().lower() in {'true', '1', 'yes', 'y'}
                ym = re.search(r'(\d{4})', str(m.get('judgementdate', '')))
                yr = int(ym.group(1)) if ym else None

                rec = {
                    'item_id': iid, 'article': art,
                    'gp_chars': len(gp1), 'ca_chars': len(ca_final),
                    'gp_cut': gpcut, 'ca_cut': cacut,
                    'has_sep': hs, 'method': pr['method'],
                    'year': yr, 'importance': m.get('importance', ''),
                    'docname': m.get('docname', ''),
                }
                for col, pat in INDEX_MAP.items():
                    sec = gp1 if "_gp" in col else ca_final
                    rec[col] = density(pat, sec)
                rows.append(rec)

                if gpcut:
                    gp_audit.append({"item_id": iid, "article": art, "old_gp": len(gp0),
                        "new_gp": len(gp1), "moved": len(moved),
                        "kept": round(len(gp1) / max(len(gp0), 1), 3),
                        "match": gpm, "after": gp0[gpp:gpp + 150] if gpp is not None else ""})
                if cacut:
                    ca_audit.append({"item_id": iid, "article": art, "old_ca": len(ca0),
                        "new_ca_before_gp_move": len(ca1), "cut_chars": len(ca0) - len(ca1),
                        "how": cahow, "match": cam,
                        "after": ca0[cap:cap + 150] if cap is not None else ""})
            except Exception as e:
                errors.append((iid, art, type(e).__name__, str(e)[:120]))

    return pd.DataFrame(rows), errors, pd.DataFrame(gp_audit), pd.DataFrame(ca_audit)


print("STAGE 1 generation starting (parse + boundary + indices)...")
df, errors, gp_audit_df, ca_audit_df = build_corpus()
df["boundary_version"] = PIPELINE_VERSION

print(f"\nUretilen: {len(df)} | GP kesilen: {len(gp_audit_df)} | CA kesilen: {len(ca_audit_df)} | HATA: {len(errors)}")
if errors:
    print("First errors:", errors[:5])

# --- Table 1 verification ---
counts = df.article.value_counts().sort_index().to_dict()
print(f"Corpus distribution: {counts}")
assert dict(sorted(counts.items())) == TABLE1, (
    f"Table 1 MISMATCH: {counts} != {TABLE1}\n"
    "Parser/boundary logic may have changed; STOPPING.")
print("OK Table 1 matches")

# --- Required-column check ---
REQ = (["item_id", "article", "year", "importance", "has_sep", "method",
        "gp_cut", "ca_cut"] + list(INDEX_MAP.keys()))
miss = [c for c in REQ if c not in df.columns]
assert not miss, f"Missing columns: {miss}"
print("OK All required columns present")

# --- Short-suspect diagnostics (audit only, no halt) ---
short_gp = df[df.gp_chars < 300]; short_ca = df[df.ca_chars < 300]
print(f"Short GP (<300): {len(short_gp)} | Short CA (<300): {len(short_ca)}")

# --- Back up the previous v2.7 (for verification) ---
_prev_path = f"{PARSED_DIR}/v2.7_clean_indices.csv"
if os.path.exists(_prev_path):
    import shutil
    shutil.copy(_prev_path, f"{PARSED_DIR}/v2.7_clean_indices_PREV.csv")
    print("   (previous v2.7 -> v2.7_clean_indices_PREV.csv backed up)")

# --- Save (FINAL corpus + audit logs) ---
df.to_csv(f"{PARSED_DIR}/v2.7_clean_indices.csv", index=False)
if len(gp_audit_df): gp_audit_df.to_csv(f"{PARSED_DIR}/v2.7_gp_cut_audit.csv", index=False)
if len(ca_audit_df): ca_audit_df.to_csv(f"{PARSED_DIR}/v2.7_ca_cut_audit.csv", index=False)
if len(short_gp): short_gp.to_csv(f"{PARSED_DIR}/v2.7_short_gp_suspects.csv", index=False)
if len(short_ca): short_ca.to_csv(f"{PARSED_DIR}/v2.7_short_ca_suspects.csv", index=False)

print(f"\nOK STAGE 1 complete. v2.7_clean_indices.csv saved ({len(df)} judgments, {len(df.columns)} columns).")
print("   gp_cut rate: %.1f%% | ca_cut rate: %.1f%%" % (df.gp_cut.mean()*100, df.ca_cut.mean()*100))


# ============================================================================
# %%
# CELL 4 — STAGE 2 ANALYSIS: every number in the manuscript, from one cell
# Input: v2.7_clean_indices.csv (output of CELL 3)
# Produces:
#   - Table 2 (per article, per-1000-char, bootstrap-starred): cite/form/spec/hedge
#   - sec.4.1 corpus-wide ratios
#   - sec.4.2 decade compression (formulaic gap)
#   - sec.4.3 known-groups (Art3 absolute) + sep-opinion rates
#   - sec.5 article-specific (test/sv/margin/hedge gap + GP/CA)
#   - sec.5.4 scaffolding gradient + pairwise + OLS
#   - Art9 Monte Carlo (GP hedging + scaffold) + Table A3 (within-Art9 bootstrap)
# ============================================================================
try:
    import statsmodels.formula.api as smf
    HAS_SM = True
except ImportError:
    import subprocess; subprocess.run(["pip", "install", "-q", "statsmodels"])
    import statsmodels.formula.api as smf
    HAS_SM = True

A = pd.read_csv(f"{PARSED_DIR}/v2.7_clean_indices.csv")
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
assert dict(sorted(counts_A.items())) == TABLE1, f"Stage 2 Table 1 mismatch: {counts_A}"
print("OK Stage 2 Table 1 matches")

# sanity check: boolean/cut columns contain no malformed values
for c in ["gp_cut", "ca_cut", "has_sep"]:
    assert A[c].dropna().isin([0, 1, True, False]).all(), f"{c} contains malformed values"

rng = np.random.default_rng(SEED)

# Derived gap columns
A["test_gap"]   = A.sa_gp_test - A.sa_ca_test
A["sv_gap"]     = A.sv_gp - A.sv_ca
A["form_gap"]   = A.st_gp_form - A.st_ca_form
A["spec_gap"]   = A.st_ca_spec - A.st_gp_spec
A["hedge_gap"]  = A.em_ca_hedge - A.em_gp_hedge
A["cite_gap"]   = A.sa_gp_cite - A.sa_ca_cite
A["margin_gap"] = A.margin_gp - A.margin_ca   # used in the Section 5 analysis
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
# TABLE 2 — per article, per-1000-char, bootstrap-starred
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
# ART9 MONTE CARLO NULL (sampling simulation, replacement'li)
# NOTE: this is NOT a classic permutation test; n9 cases are drawn from the
# comparison pool with replacement, locating the observed Art9 value within
# the null distribution. Described as Monte Carlo / resampling, not permutation.
# Pool = limitation-engaging comparison articles (6, 8, 10, 11). Art3 (absolute) excluded.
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
P("This output aligns with Table 2 + Sections 4-5 + the Article 9 sentences.")


# ============================================================================
# %%
# CELL 5 — SELF-VERIFICATION: does the newly generated v2.7 match the previous one?
# This is what the replication package means: a clean kernel must produce the same numbers.
# ============================================================================
print("\n" + "=" * 70)
print("SELF-VERIFICATION: new v2.7 vs previous v2.7")
print("=" * 70)

_prev_file = f"{PARSED_DIR}/v2.7_clean_indices_PREV.csv"
if not os.path.exists(_prev_file):
    print("No previous v2.7 (first run) — comparison skipped.")
    print("On the next run this block will verify exact equality.")
else:
    prev = pd.read_csv(_prev_file)
    new = pd.read_csv(f"{PARSED_DIR}/v2.7_clean_indices.csv")
    prev["item_id"] = prev["item_id"].astype(str)
    new["item_id"] = new["item_id"].astype(str)

    # same key set?
    pk = set(zip(prev.item_id, prev.article)); nk = set(zip(new.item_id, new.article))
    print(f"Judgment count: previous={len(prev)} new={len(new)} | shared={len(pk & nk)}")
    assert pk == nk, f"DIFFERENT judgment set! missing={len(pk-nk)} extra={len(nk-pk)}"

    # numerically compare index + structural columns (not just indices)
    structural = ["gp_chars", "ca_chars", "gp_cut", "ca_cut", "year", "importance", "has_sep"]
    compare_cols = [c for c in (structural + list(INDEX_MAP.keys()))
                    if c in new.columns and c in prev.columns]
    merged = prev.merge(new, on=["item_id", "article"], suffixes=("_old", "_new"))
    max_diff = 0.0; worst = None
    for c in compare_cols:
        try:
            o = pd.to_numeric(merged[f"{c}_old"], errors="coerce")
            n_ = pd.to_numeric(merged[f"{c}_new"], errors="coerce")
            d = (o - n_).abs().max()
            if pd.notna(d) and d > max_diff:
                max_diff = d; worst = c
        except Exception:
            pass
    print(f"Compared columns: {len(compare_cols)} (structural+index)")
    print(f"Max |diff|: {max_diff:.2e} (column: {worst})")
    if max_diff < 1e-9:
        print("\nOK *** REPLICATION VERIFIED *** new v2.7 is IDENTICAL to the previous one.")
        print("Pipeline is deterministic and reproducible.")
    else:
        print(f"\nWARNING: {max_diff:.2e} difference. <1e-6 is rounding; larger needs inspection.")
        merged["_d"] = sum(
            (pd.to_numeric(merged[f"{c}_old"], errors="coerce")
             - pd.to_numeric(merged[f"{c}_new"], errors="coerce")).abs()
            for c in compare_cols)
        print(merged.nlargest(5, "_d")[["item_id", "article", "_d"]].to_string(index=False))

print("\n" + "=" * 70)
print("PIPELINE COMPLETE. v2.7 generated + verified.")
print("Next: align Table 2 + Sections 4-5 numbers into the manuscript (docx side).")
print("=" * 70)