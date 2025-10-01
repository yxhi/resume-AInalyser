import streamlit as st
from rag import get_vectorstore, evaluate_candidate, list_candidates
from dotenv import load_dotenv
import os

load_dotenv()
vectorstore = get_vectorstore(rebuild=True)

st.set_page_config(page_title="Resume Screener LLM", layout="wide")
st.title("Resume AInalyser")

st.sidebar.header("Instructions")
st.sidebar.write("""
1. Put resume .txt files in the `data/` folder and run `python build_index.py`.  
2. Add job description text below (or use sample).  
3. Click 'Evaluate' to generate candidate scores and rationale (grounded on retrieved snippets).
""")

#Load vectorstore
try:
    vectordb = get_vectorstore()
except Exception as e:
    st.error("Vector DB not found. Run `python build_index.py` first. Error: " + str(e))
    st.stop()

# Show detected candidates
candidates = list_candidates(vectordb)
if not candidates:
    st.warning("No candidate resumes detected in the index. Ensure `data/*.txt` exist and index was built.")
    st.stop()

st.sidebar.subheader("Candidates found")
for c in candidates:
    st.sidebar.write(c)

#Job description input
st.header("Job Description")
default_jd = ""
jd_text = st.text_area("Paste job description here:", value=open("data/job1.txt").read() if os.path.exists("data/job1.txt") else default_jd, height=200)

uploaded_files = st.sidebar.file_uploader("Upload candidate resumes (.pdf/.txt)", type=["txt", "pdf"], accept_multiple_files=True)
if uploaded_files:
    for uploaded in uploaded_files:
        file_path = os.path.join("data", uploaded.name)
        with open(file_path, "wb") as f:
            f.write(uploaded.getbuffer())
    st.sidebar.success("Uploaded resumes saved. Please rebuild index.")

st.header("Evaluate candidates")
selected = st.multiselect("Select candidates to evaluate", candidates, default=candidates)

if st.button("Evaluate") and jd_text.strip():
    with st.spinner("Retrieving and evaluating..."):
        results = []
        for cand in selected:
            try:
                res = evaluate_candidate(cand, jd_text, vectordb)
                results.append(res)
            except Exception as e:
                results.append({"candidate": cand, "error": str(e)})
                
    # Sort candidates by score
    results = sorted(results, key=lambda r: r.get("score", 0), reverse=True)

    # Highlight the best aligned candidate
    valid_results = [r for r in results if "score" in r]
    if valid_results:
        best = max(valid_results, key=lambda r: r["score"])
        #best = results[0]
        st.success(f"Best Match: {best['candidate']} (Score: {best['score']})")

    # Display results
    for r in results:
        st.subheader(f"{r.get('candidate')}")
        if r.get("error"):
            st.error(r["error"])
            continue
        cols = st.columns([2,3])
        with cols[0]:
            st.metric("Match Score", r.get("score", "N/A"))
            st.write("Top skills:", ", ".join(r.get("top_skills", [])))
            st.write("Summary:", r.get("summary"))
        with cols[1]:
            st.write("Rationale:")
            st.write(r.get("rationale"))
            st.write("Suggested interview questions:")
            for q in r.get("suggested_interview_questions", []):
                st.write("- " + q)
            st.write("---")