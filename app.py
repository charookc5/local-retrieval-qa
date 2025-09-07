# app.py
import os
from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from typing import Optional
import shutil

from langchain.vectorstores import FAISS
from langchain.schema import Document
from langchain.embeddings import HuggingFaceEmbeddings

# --- Config ---
UPLOAD_DIR = "./uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app = FastAPI(title="Local Retrieval QA - Purely Local")
VDB = None  # Global vector DB

# --- Utilities ---
def load_documents(file_path: str):
    """Load a text file into a list of Documents."""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()
    return [Document(page_content=content)]

def chunk_documents(docs, chunk_size=500):
    """Split documents into smaller chunks for embeddings."""
    chunks = []
    for doc in docs:
        text = doc.page_content
        for i in range(0, len(text), chunk_size):
            chunks.append(Document(page_content=text[i:i+chunk_size]))
    return chunks

def build_vectorstore(chunks):
    """Create a FAISS vector store from document chunks."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectordb = FAISS.from_documents(chunks, embedding=embeddings)
    return vectordb

# --- Models ---
class Query(BaseModel):
    question: str
    k: Optional[int] = 3  # Number of top chunks to search

# --- Endpoints ---
@app.post("/ingest/")
async def ingest(file: UploadFile = File(...)):
    save_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    docs = load_documents(save_path)
    chunks = chunk_documents(docs)
    global VDB
    VDB = build_vectorstore(chunks)
    return {"status": "ingested", "documents": len(docs), "chunks": len(chunks)}

@app.post("/ask/")
def ask(q: Query):
    global VDB
    if VDB is None:
        return {"error": "No documents ingested. Call /ingest/ first."}

    # Retrieve top-k relevant chunks
    retriever = VDB.as_retriever(search_kwargs={"k": q.k})
    results = retriever.get_relevant_documents(q.question)

    # Local filtering: extract only lines that contain keywords from the question
    answer_lines = []
    question_words = [w.lower() for w in q.question.split() if len(w) > 2]
    for doc in results:
        for line in doc.page_content.splitlines():
            line_lower = line.lower()
            if any(word in line_lower for word in question_words):
                answer_lines.append(line.strip())

    # Return first match or a fallback message
    answer = answer_lines[0] if answer_lines else "No concise answer found."
    return {"answer": answer}