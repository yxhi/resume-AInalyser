import os
from typing import List, Dict, Any
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from langchain.chat_models import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
import glob
from langchain.docstore.document import Document

PERSIST_DIR = "./chroma_db"
MODEL_NAME = "gpt-3.5-turbo"
TOP_K = 2  #retrieved chunks to show to LLM

def get_vectorstore(persist_dir=PERSIST_DIR, rebuild=False):
    embeddings = OpenAIEmbeddings()
    if rebuild:
        files = glob.glob(os.path.join("data", "*.txt"))
        documents = []
        for file_path in files:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                documents.append(Document(page_content=content))
        
        # Build new Chroma vectorstore from documents and persist it
        vectordb = Chroma.from_documents(documents, embedding=embeddings, persist_directory=persist_dir)
        vectordb.persist()  # save to disk
    else:
        # Load existing persisted vectorstore
        vectordb = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    
    return vectordb

#Build prompt
EVAL_PROMPT = PromptTemplate(
    input_variables=["job_description", "resume_chunks", "candidate_name"],
    template="""
You are a hiring assistant specialising in technical hiring. Given the Job Description and the retrieved resume snippets for a candidate, provide the following JSON object ONLY (no extra text):

{{
  "candidate": "{candidate_name}",
  "score": <integer 0-100>,
  "top_skills": ["skill1", "skill2", ...],
  "summary": "one-sentence summary of fit",
  "rationale": "2-3 concise sentences referencing the resume snippets",
  "suggested_interview_questions": ["q1", "q2", "q3"]
}}

Instructions for evaluation:
- "score": measure technical fit based on experience relevance, tools, and years of experience; penalize missing core requirements.
- "top_skills": list the most relevant skills explicitly mentioned in the resume snippets.
- "summary": concise, one sentence capturing overall fit.
- "rationale": keep grounded in the resume snippets, reference which snippets and quoting exact phrases where possible.
- "suggested_interview_questions": generate 3 questions to probe gaps or verify expertise in top skills.


Job Description:
{job_description}

Resume snippets (these are verbatim small passages from candidate resume):
{resume_chunks}

"""
)

def evaluate_candidate(candidate_name: str, job_description: str, vectordb, k=TOP_K) -> Dict[str,Any]:
    # Retrieve top-k chunks for the job_description query 
    results = vectordb.similarity_search_with_score(job_description, k=20)
    # filter to snippets from candidate
    candidate_snips = []
    for doc, score in results:
        src = getattr(doc, 'metadata', {}).get('source', '')
        if candidate_name.lower() in src.lower():  # match filename
            # include text and score
            candidate_snips.append((doc.page_content.strip(), score, src))
    
    if len(candidate_snips) < k:
        candidate_snips = [(doc.page_content.strip(), score, getattr(doc, 'metadata', {}).get('source','')) for doc, score in results[:k]]

    # Prepare chunks string
    chunks_text = "\n\n".join([f"Source: {src}\nSnippet: {text}" for text, score, src in candidate_snips[:k]])

    # Call LLM
    llm = ChatOpenAI(model_name=MODEL_NAME, temperature=0.0)
    chain = LLMChain(llm=llm, prompt=EVAL_PROMPT)
    resp = chain.run({
        "job_description": job_description,
        "resume_chunks": chunks_text if chunks_text else "No resume snippets found for candidate.",
        "candidate_name": candidate_name
    })

    # The model to return JSON only
    import json
    try:
        parsed = json.loads(resp)
    except Exception as e:
        parsed = {
            "candidate": candidate_name,
            "score": 0,
            "top_skills": [],
            "summary": "Failed to parse LLM output.",
            "rationale": resp,
            "suggested_interview_questions": []
        }
    # add raw_retrieved for UI inspection (audability)
    parsed["_retrieved_snippets"] = [{"text": t, "source": s} for t,_,s in candidate_snips[:k]]
    return parsed 

#Evaluate all candidates in the vectordb
def list_candidates(vectordb) -> List[str]:
    docs = vectordb._collection.get(ids=None, include=["metadatas","documents"]) 

    if not docs or "metadatas" not in docs or docs["metadatas"] is None:
        return []
    
    candidates = set()
    for meta in docs.get("metadatas", []):
        if not meta:
            continue
        src = meta.get("source","")
        if src:
            name = os.path.splitext(os.path.basename(src))[0]
            candidates.add(name)
    return list(candidates)