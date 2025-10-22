import streamlit as st
from sentence_transformers import SentenceTransformer, util
import pdfplumber
import docx
import re
import pandas as pd
import numpy as np
from io import BytesIO

# -------------------------
# Config & Constants
# -------------------------
SECTION_ALIASES = {
    "Summary": ["summary", "objective", "profile", "about me", "professional summary"],
    "Education": ["education", "academic", "qualifications", "academics", "educational background", "degrees"],
    "Experience": ["experience", "work experience", "employment history", "professional experience", "career history", "work exp", "jobs", "employment"],
    "Skills": ["skills", "technical skills", "core competencies", "abilities", "expertise", "technologies", "skills & tools"],
    "Projects": ["projects", "project experience", "academic projects", "work projects", "major projects"],
    "Certifications": ["certifications", "courses", "licenses", "trainings", "achievements", "certificates"],
    "Awards": ["awards", "honors", "achievements"]
}

# Prototype sentences to classify paragraphs semantically (used in semantic fallback)
SECTION_PROTOTYPES = {
    "Summary": "A short professional summary or objective describing candidate background and goals.",
    "Education": "Lists degrees, institutions, years, and academic qualifications.",
    "Experience": "Describes job roles, employers, responsibilities, durations, and achievements.",
    "Skills": "Lists technical skills, programming languages, tools and competencies.",
    "Projects": "Describes projects, outcomes, technologies used and contributions.",
    "Certifications": "Lists professional certificates, courses, and training details.",
    "Awards": "Lists awards, honors and notable recognitions."
}

# -------------------------
# Caching model & prototypes
# -------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_name="anass1209/resume-job-matcher-all-MiniLM-L6-v2"):
    model = SentenceTransformer(model_name)
    # Precompute prototype embeddings
    proto_embs = {k: model.encode(v, convert_to_tensor=True) for k, v in SECTION_PROTOTYPES.items()}
    return model, proto_embs

embed_model, prototype_embeddings = load_model()

# -------------------------
# Helpers: file -> text
# -------------------------
def extract_text_from_file(uploaded_file) -> str:
    """Extract text from pdf or docx file-like object."""
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        try:
            with pdfplumber.open(uploaded_file) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
                return "\n".join(pages).strip()
        except Exception:
            # some PDFs may fail with file-like object; try reading bytes
            uploaded_file.seek(0)
            raw = uploaded_file.read()
            with pdfplumber.open(BytesIO(raw)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
                return "\n".join(pages).strip()
    elif name.endswith(".docx"):
        try:
            doc = docx.Document(uploaded_file)
        except Exception:
            uploaded_file.seek(0)
            doc = docx.Document(BytesIO(uploaded_file.read()))
        text = "\n".join([p.text for p in doc.paragraphs])
        return text.strip()
    else:
        return ""

# -------------------------
# Helpers: keywords
# -------------------------
def extract_keywords(text, min_len=3):
    text = (text or "").lower()
    # keep alphanumeric words only (simple)
    words = re.findall(r"\b[a-zA-Z0-9\+\#\.\-]{%d,}\b" % min_len, text)
    stopwords = {
        "and","the","for","with","that","from","this","have","you","are","was","but","not",
        "your","our","all","their","his","her","its","can","will","able","a","an","in","on","of","to","as","by"
    }
    keywords = [w for w in words if w not in stopwords and not w.isdigit()]
    # prefer unique tokens and keep order roughly stable
    seen = set()
    out = []
    for w in keywords:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out

# -------------------------
# Flexible alias-based heading detection
# -------------------------
def alias_based_section_split(text):
    """
    Find headings using SECTION_ALIASES and split the resume into normalized sections.
    Returns dict with standard section keys.
    """
    out = {k: "" for k in SECTION_ALIASES.keys()}
    if not text or not text.strip():
        return out

    # Build regex pattern that matches any alias as a heading (word boundary)
    alias_to_main = {}
    pattern_pieces = []
    for main, aliases in SECTION_ALIASES.items():
        for alias in aliases:
            alias_norm = alias.lower()
            alias_to_main[alias_norm] = main
            # allow optional colon or newline after alias; use lookahead to avoid grabbing mid-sentence
            pattern_pieces.append(r"(?P<%s>\b%s\b)" % (alias_norm.replace(" ", "_"), re.escape(alias_norm)))

    # We'll do a simple heading search: find lines that look like headings by scanning lines
    lines = text.splitlines()
    heading_indices = []
    for i, line in enumerate(lines):
        candidate = line.strip().lower()
        # remove trailing colon and punctuation
        candidate_clean = re.sub(r"[:\-\–\—\s]+$", "", candidate)
        # check if any alias appears as the whole line or starts the line
        for alias_norm, main in alias_to_main.items():
            if alias_norm in candidate_clean.split() or candidate_clean.startswith(alias_norm):
                heading_indices.append((i, alias_norm))
                break

    if not heading_indices:
        # No explicit headings found
        return out

    # Build sections from heading indices
    for idx, (line_idx, alias_norm) in enumerate(heading_indices):
        start = line_idx + 1
        end = heading_indices[idx + 1][0] if idx + 1 < len(heading_indices) else len(lines)
        section_text = "\n".join(lines[start:end]).strip()
        main = alias_to_main.get(alias_norm)
        if main:
            # append with newline if multiple occurrences
            if out[main]:
                out[main] += "\n" + section_text
            else:
                out[main] = section_text
    return out

# -------------------------
# Semantic paragraph classifier fallback
# -------------------------
def semantic_paragraph_classify(text, threshold=0.45):
    """
    Split text into paragraphs, embed each paragraph and assign to closest prototype.
    Returns dict of sections -> aggregated paragraphs.
    threshold is cosine similarity threshold (0-1) for assignment; if below, assigned to Summary.
    """
    out = {k: "" for k in SECTION_PROTOTYPES.keys()}
    # Split into paragraphs heuristically
    # Use blocks separated by 1+ blank lines or long line breaks
    paragraphs = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    if not paragraphs:
        # fallback to whole text into summary
        out["Summary"] = text
        return out

    # encode all paragraphs at once
    para_embs = embed_model.encode(paragraphs, convert_to_tensor=True)
    proto_items = list(prototype_embeddings.items())
    proto_keys = [k for k, _ in proto_items]
    proto_embs = [v for _, v in proto_items]

    # compute cosine matrix: paragraphs x prototypes
    cos_mat = util.pytorch_cos_sim(para_embs, proto_embs).cpu().numpy()  # shape (P, M)
    for i, para in enumerate(paragraphs):
        sim_row = cos_mat[i]
        best_idx = int(np.argmax(sim_row))
        best_sim = float(sim_row[best_idx])
        assigned = proto_keys[best_idx]
        # threshold: if even the best sim is small, treat as Summary
        if best_sim >= threshold:
            if out[assigned]:
                out[assigned] += "\n" + para
            else:
                out[assigned] = para
        else:
            # append to Summary if not confident
            if out["Summary"]:
                out["Summary"] += "\n" + para
            else:
                out["Summary"] = para
    return out

# -------------------------
# Normalize: combine alias-based and semantic fallback
# -------------------------
def extract_sections_flexibly(text, use_semantic_fallback=True):
    """
    First attempt alias-based extraction. If alias-based fails to capture content
    (no headings found or most sections empty), use semantic paragraph classification.
    """
    alias_sections = alias_based_section_split(text)
    # Check how much content captured
    captured_chars = sum(len(v.strip()) for v in alias_sections.values())
    if captured_chars < max(200, len(text) * 0.15) and use_semantic_fallback:
        # fallback to semantic classification
        sem_sections = semantic_paragraph_classify(text)
        # ensure we keep keys consistent (some keys differ between dicts)
        # unify keys: SECTION_ALIASES keys vs SECTION_PROTOTYPES keys
        # We'll create a unified standard list
        unified = {k: "" for k in set(list(SECTION_ALIASES.keys()) + list(SECTION_PROTOTYPES.keys()))}
        # copy sem_sections into unified where possible
        for k, v in sem_sections.items():
            unified[k] = v
        # also try copying alias sections into unified where available
        for k, v in alias_sections.items():
            if v.strip():
                if unified.get(k):
                    unified[k] = v + "\n" + unified[k]
                else:
                    unified[k] = v
        return unified
    else:
        # alias succeeded; ensure all keys from prototype list are present
        unified = {k: "" for k in set(list(SECTION_ALIASES.keys()) + list(SECTION_PROTOTYPES.keys()))}
        for k, v in alias_sections.items():
            unified[k] = v
        return unified

# -------------------------
# Semantic similarity helper (0-100)
# -------------------------
def semantic_similarity_score(a_text, b_text):
    if not a_text or not a_text.strip() or not b_text or not b_text.strip():
        return 0.0
    emb_a = embed_model.encode(a_text, convert_to_tensor=True)
    emb_b = embed_model.encode(b_text, convert_to_tensor=True)
    cosine = util.pytorch_cos_sim(emb_a, emb_b).item()
    # map cosine [-1,1] to [0,100]
    return float(round((cosine + 1) / 2 * 100, 2))

# -------------------------
# Compare one resume to JD
# -------------------------
def evaluate_resume(resume_text, jd_text):
    """
    Returns:
      - sections_df: detailed DataFrame for the resume sections
      - overall_score: combined weighted score
      - insights: list of strings
    """
    sections = extract_sections_flexibly(resume_text, use_semantic_fallback=True)
    jd_keywords = set(extract_keywords(jd_text))
    resume_keywords = set(extract_keywords(resume_text))

    common_overall = resume_keywords & jd_keywords
    missing_overall = jd_keywords - resume_keywords
    keyword_overlap_score = round(len(common_overall) / (len(jd_keywords) or 1) * 100, 2)

    rows = []
    # For each canonical section, compute similarity to JD and keyword overlap with JD
    for section_name, content in sections.items():
        content = (content or "").strip()
        sim = semantic_similarity_score(content, jd_text) if content else 0.0
        sec_keywords = set(extract_keywords(content))
        common = sorted(list(sec_keywords & jd_keywords))
        missing = sorted(list(jd_keywords - sec_keywords))
        # relation label
        if content and sim >= 75:
            relation = "Strong Match"
        elif content and sim >= 50:
            relation = "Moderate Match"
        elif content and sim > 0:
            relation = "Weak Match"
        else:
            relation = "Not Present"

        rows.append({
            "Resume Section": section_name,
            "Section Present": bool(content),
            "Match % (semantic)": sim,
            "Relation": relation,
            "Matched Keywords (section vs JD)": ", ".join(common) if common else "",
            "Missing Keywords (from JD w.r.t this section)": ", ".join(missing) if missing else ""
        })

    df_sections = pd.DataFrame(rows)

    # compute overall score: weighted average of present sections' semantic sim + keyword overlap
    # Weight sections by presence; if none present, overall semantic part = 0
    present_mask = df_sections["Section Present"]
    if present_mask.any():
        semantic_mean = float(df_sections.loc[present_mask, "Match % (semantic)"].mean())
    else:
        semantic_mean = 0.0

    # Weighted overall: 70% semantic average + 30% keyword overlap
    overall_score = round(semantic_mean * 0.7 + keyword_overlap_score * 0.3, 2)

    # Build AI insights
    insights = []
    # top 3 strengths (largest section sim)
    top_sections = df_sections.sort_values("Match % (semantic)", ascending=False).head(3)
    strengths = [f"{row['Resume Section']} ({row['Match % (semantic)']}%)" for _, row in top_sections.iterrows() if row["Section Present"]]
    if strengths:
        insights.append("Strengths: " + ", ".join(strengths))
    else:
        insights.append("Strengths: No clear strong sections detected.")

    # key missing keywords (top 10)
    missing_list = sorted(list(missing_overall))
    if missing_list:
        insights.append("Important JD keywords missing from resume (examples): " + ", ".join(missing_list[:10]))
    else:
        insights.append("Good: No important JD keywords missing from resume.")

    # suggestions per weak sections
    weak_sections = df_sections[df_sections["Match % (semantic)"] < 50]
    if not weak_sections.empty:
        weak_names = weak_sections.loc[weak_sections["Section Present"], "Resume Section"].tolist()
        if weak_names:
            insights.append("Recommendation: Improve details in sections: " + ", ".join(weak_names))
    else:
        insights.append("Recommendation: Resume sections largely align with JD — consider adding quantifiable achievements.")

    return df_sections, overall_score, keyword_overlap_score, sorted(list(common_overall)), sorted(list(missing_overall)), insights

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="AI Resume Batch Screening", layout="wide", page_icon="🤖")
st.title("🤖 AI Resume Batch Screening & Autonomous Evaluation")

st.markdown("""
Upload **one Job Description (JD)** and **one or more resumes**.  
The system will parse each resume (handles different section headings), evaluate section-wise and keyword matches, and produce per-resume detailed tables + an overall ranking.
""")

with st.sidebar:
    st.header("Options")
    use_semantic_checkbox = st.checkbox("Use semantic paragraph fallback (recommended)", value=True)
    # This toggles whether semantic fallback is applied. We already use it in extract_sections_flexibly; provide toggle
    # but to apply it we will pass the flag later. For now, code always uses fallback; we can control by variable.
    # For simplicity here, we rebind extract_sections_flexibly to call with the selected option by wrapping; or pass the flag to evaluate_resume.
    st.write("Model:", "anass1209/resume-job-matcher-all-MiniLM-L6-v2")
    st.write("Note: Embedding encoding happens in-memory; large batches may take time.")

col1, col2 = st.columns([1, 2])
with col1:
    uploaded_jd = st.file_uploader("Upload Job Description (single)", type=["pdf", "docx"], accept_multiple_files=False)
    uploaded_resumes = st.file_uploader("Upload Resumes (multiple allowed)", type=["pdf", "docx"], accept_multiple_files=True)
with col2:
    st.markdown("### Quick tips")
    st.markdown("- You can upload multiple resumes at once (Ctrl / Shift select).")
    st.markdown("- The parser handles different headings like 'Work Exp', 'Professional Background', etc.")
    st.markdown("- Use the semantic fallback to handle resumes without clear headings.")

if uploaded_jd and uploaded_resumes:
    jd_text = extract_text_from_file(uploaded_jd)
    if not jd_text.strip():
        st.error("Failed to extract text from the job description. Please try a different file.")
    else:
        # Process each resume and collect summary
        summary_rows = []
        detailed_results = {}
        progress_bar = st.progress(0)
        total = len(uploaded_resumes)
        for idx, uploaded in enumerate(uploaded_resumes, start=1):
            # Reset file pointer and extract text
            uploaded.seek(0)
            rtext = extract_text_from_file(uploaded)
            if not rtext.strip():
                # skip empty resume
                summary_rows.append({
                    "Filename": uploaded.name,
                    "Overall Score": 0.0,
                    "Keyword Match %": 0.0,
                    "Status": "Failed to extract"
                })
                detailed_results[uploaded.name] = None
            else:
                # If user toggled semantic option, ensure semantic fallback usage.
                # We'll temporarily override extract_sections_flexibly to respect checkbox by giving param
                # Simplest: call evaluation with a patched function that respects flag. For now, evaluate_resume uses fallback True always.
                # To honor toggle, we re-call extract_sections_flexibly inside evaluate_resume by monkey patch - simpler: if use_semantic_checkbox False,
                # we can bypass fallback by pre-processing: if not using semantic, we call alias_based_section_split and then compute rest.
                if use_semantic_checkbox:
                    df_sections, overall_score, keyword_overlap_score, common, missing, insights = evaluate_resume(rtext, jd_text)
                else:
                    # Non-semantic path: create sections with alias only then compute rest similarly
                    alias_sections = alias_based_section_split(rtext)
                    # reuse logic: compute per-section sims using alias_sections content
                    # We'll create a temporary evaluate-like flow:
                    jd_keywords = set(extract_keywords(jd_text))
                    resume_keywords = set(extract_keywords(rtext))
                    common_overall = resume_keywords & jd_keywords
                    missing_overall = jd_keywords - resume_keywords
                    keyword_overlap_score = round(len(common_overall) / (len(jd_keywords) or 1) * 100, 2)
                    rows = []
                    for section_name, content in alias_sections.items():
                        content = (content or "").strip()
                        sim = semantic_similarity_score(content, jd_text) if content else 0.0
                        sec_keywords = set(extract_keywords(content))
                        common = sorted(list(sec_keywords & jd_keywords))
                        missing = sorted(list(jd_keywords - sec_keywords))
                        if content and sim >= 75:
                            relation = "Strong Match"
                        elif content and sim >= 50:
                            relation = "Moderate Match"
                        elif content and sim > 0:
                            relation = "Weak Match"
                        else:
                            relation = "Not Present"
                        rows.append({
                            "Resume Section": section_name,
                            "Section Present": bool(content),
                            "Match % (semantic)": sim,
                            "Relation": relation,
                            "Matched Keywords (section vs JD)": ", ".join(common) if common else "",
                            "Missing Keywords (from JD w.r.t this section)": ", ".join(missing) if missing else ""
                        })
                    df_sections = pd.DataFrame(rows)
                    present_mask = df_sections["Section Present"]
                    semantic_mean = float(df_sections.loc[present_mask, "Match % (semantic)"].mean()) if present_mask.any() else 0.0
                    overall_score = round(semantic_mean * 0.7 + keyword_overlap_score * 0.3, 2)
                    common = sorted(list(common_overall))
                    missing = sorted(list(missing_overall))
                    strengths = [f"{r['Resume Section']} ({r['Match % (semantic)']}%)" for _, r in df_sections.sort_values("Match % (semantic)", ascending=False).head(3).iterrows() if r["Section Present"]]
                    insights = []
                    if strengths:
                        insights.append("Strengths: " + ", ".join(strengths))
                    else:
                        insights.append("Strengths: No clear strong sections detected.")
                    if missing:
                        insights.append("Important JD keywords missing (examples): " + ", ".join(missing[:10]))
                    else:
                        insights.append("Good: No important JD keywords missing from resume.")
                    weak_sections = df_sections[df_sections["Match % (semantic)"] < 50]
                    if not weak_sections.empty:
                        weak_names = weak_sections.loc[weak_sections["Section Present"], "Resume Section"].tolist()
                        if weak_names:
                            insights.append("Recommendation: Improve details in sections: " + ", ".join(weak_names))
                    else:
                        insights.append("Recommendation: Resume sections largely align with JD.")
                summary_rows.append({
                    "Filename": uploaded.name,
                    "Overall Score": overall_score,
                    "Keyword Match %": keyword_overlap_score,
                    "Status": "OK"
                })
                detailed_results[uploaded.name] = {
                    "sections_df": df_sections,
                    "overall_score": overall_score,
                    "keyword_match_score": keyword_overlap_score,
                    "common_keywords": common,
                    "missing_keywords": missing,
                    "insights": insights
                }
            progress_bar.progress(idx / total)

        progress_bar.empty()
        # Summary table across resumes
        st.subheader("Batch Summary — All Resumes")
        df_summary = pd.DataFrame(summary_rows).sort_values("Overall Score", ascending=False).reset_index(drop=True)
        st.dataframe(df_summary, use_container_width=True)

        # Per-resume expanders with detailed table and insights
        for fname, res in detailed_results.items():
            with st.expander(f"Details: {fname} — {res['overall_score'] if res else 'Failed'}%"):
                if res is None:
                    st.error("Failed to extract readable text from this resume.")
                    continue
                st.markdown(f"**Overall Score:** {res['overall_score']}%")
                st.markdown(f"**Keyword Match Score:** {res['keyword_match_score']}%")
                st.markdown("**Matched Keywords (Resume ∩ JD):**")
                if res["common_keywords"]:
                    st.write(", ".join(res["common_keywords"]))
                else:
                    st.write("None")
                st.markdown("**Missing Keywords (from JD):**")
                if res["missing_keywords"]:
                    st.write(", ".join(res["missing_keywords"][:50]))
                else:
                    st.write("None")

                st.markdown("### Section-wise Analysis")
                df_display = res["sections_df"].copy()
                # Sort to show strongest sections first
                df_display = df_display.sort_values("Match % (semantic)", ascending=False).reset_index(drop=True)
                st.dataframe(df_display, use_container_width=True)

                st.markdown("### AI Insights & Recommendations")
                for insight in res["insights"]:
                    st.markdown(f"- {insight}")

        st.success("Batch evaluation complete ✅")

else:
    st.info("Upload a Job Description (single) and one or more Resumes to start screening.")
