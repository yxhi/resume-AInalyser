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
        files = glob.glob(os.path.join("data", "*.txt")) + glob.glob(os.path.join("data", "*.pdf"))
        documents = []
        '''
        for file_path in files:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
                documents.append(Document(page_content=content))
        '''
        for file_path in files:
            # Extract candidate name from filename
            candidate_name = os.path.splitext(os.path.basename(file_path))[0]
            
            if file_path.endswith('.txt'):
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
            else:
                # Handle PDFs
                from langchain.document_loaders import PyPDFLoader
                loader = PyPDFLoader(file_path)
                pdf_docs = loader.load()
                content = "\n".join([doc.page_content for doc in pdf_docs])
            
            documents.append(Document(
                page_content=content,
                metadata={"source": file_path, "candidate": candidate_name}
            ))
        
        # Split documents into chunks with metadata preserved
        from langchain.text_splitter import RecursiveCharacterTextSplitter
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=600, 
            chunk_overlap=100,
            add_start_index=True
        )
        chunks = splitter.split_documents(documents)
        
        # Build new Chroma vectorstore from documents and persist it
        vectordb = Chroma.from_documents(chunks, embedding=embeddings, persist_directory=persist_dir)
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

CRITICAL: You MUST differentiate candidates. Do NOT give similar scores to different candidates.

Instructions for evaluation:
- "score": You MUST compute a numeric score strictly by applying the following formula.
    Do not estimate loosely. 
    measure technical fit based on experience relevance, tools, and years of experience; penalize missing core requirements.
    **Scoring Formula (apply strictly):**
    Start with base score of 50, then:
    - **Experience Match:**
    * +20 points: Experience exceeds required years
    * +10 points: Experience meets required years
    * -20 points: Experience less than required years
    
    - **Technical Skills Match:**
    * +5 points per required technology/tool mentioned (max +25)
    * -5 points per critical missing technology (max -15)
    
    - **Seniority Indicators:**
    * +15 points: Clear evidence of leadership/architecture/system design
    * +10 points: Mentions of mentoring, leading projects
    
    - **Role Relevance:**
    * +10 points: Direct experience in exact role type
    * -10 points: Experience in unrelated domains

    **Final score must be between 0-100. Top candidate should be 80+, weakest below 50.**
    Do not give all candidates the same score.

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
    results = vectordb.similarity_search_with_score(job_description, k=20, filter={"candidate": candidate_name})
    # filter to snippets from candidate
    candidate_snips = []
    for doc, score in results:
        #candidate = doc.metadata.get('candidate', '')
        src = getattr(doc, 'metadata', {}).get('source', '')
        if candidate_name.lower() in src.lower():  # match filename
            # include text and score
            candidate_snips.append((doc.page_content.strip(), score, src))

    #Take top k chunks from this candidate  
    candidate_snips = candidate_snips[:k]
    '''
    if len(candidate_snips) < k:
        candidate_snips = [(doc.page_content.strip(), score, getattr(doc, 'metadata', {}).get('source','')) for doc, score in results[:k]]
    '''
    # Prepare chunks string
    chunks_text = "\n\n".join([f"Source: {src}\nSnippet: {text}" for text, score, src in candidate_snips])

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

    seen = set()
    dedup_snips = []
    for t, _, s in candidate_snips[:k]:
        if t not in seen:
            seen.add(t)
            # keep only top 2-3 lines from snippet
            short_snip = "\n".join(t.splitlines()[:3])
            dedup_snips.append({"text": short_snip, "source": s})

    parsed["_retrieved_snippets"] = dedup_snips

    # add raw_retrieved for UI inspection (audability)
    #parsed["_retrieved_snippets"] = [{"text": t, "source": s} for t,_,s in candidate_snips[:k]]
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