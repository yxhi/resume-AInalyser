import os
from langchain.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()

def build_index(data_dir="data", persist_dir="./chroma_db"):
    print("Loading documents from", data_dir)
    loader = DirectoryLoader(data_dir, glob="**/*.txt", loader_cls=TextLoader)
    pdf_loader = DirectoryLoader(data_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)

    docs = loader.load() + pdf_loader.load()
    print(f"Loaded {len(docs)} documents.")
    # split into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    print(f"Split into {len(chunks)} chunks.")
    
    embeddings = OpenAIEmbeddings()
    vectordb = Chroma.from_documents(chunks, embeddings, persist_directory=persist_dir)
    vectordb.persist()
    print("Index built and persisted at", persist_dir)

if __name__ == "__main__":
    build_index()
