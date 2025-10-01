# Resume AInalyser with LLM
A simple Resume Screening Bot which produces match score.

1) Setup environment and install:

```bash
   python -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
```

2) Add OpenAI key to .env:
   OPENAI_API_KEY=sk-...

3) Add resumes (txt) to data/ and job_desc.txt

4) Build vector index:
```bash
   python build_index.py
```

5) Run the demo:
```bash
   streamlit run app.py
```