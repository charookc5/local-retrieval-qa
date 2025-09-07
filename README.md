# Local Retrieval QA - FastAPI + FAISS + HuggingFace

A **fully local question-answering system** that retrieves concise answers from text documents using **FAISS vector search** and **HuggingFace embeddings**. No OpenAI API required.  

---

## Features

- Ingest multiple text documents (`.txt`) locally.
- Split documents into semantic chunks for better retrieval.
- Build a FAISS vector store with HuggingFace embeddings.
- Query the vector store for **concise, relevant answers**.
- Fully offline and free to use.
- Exposed via **FastAPI endpoints**.

---

## Requirements

Python >= 3.9

Install dependencies:
``bash
pip install -r requirements.txt


Usage
1. Run the FastAPI app
uvicorn app:app --reload

The API will run at http://127.0.0.1:8000.

2. Ingest Documents

Endpoint: POST /ingest/
Upload .txt file(s) to build the vector store.

Example using curl:

curl -X POST "http://127.0.0.1:8000/ingest/" -F "file=@your_document.txt"


Response example:

{
  "status": "ingested",
  "documents": 1,
  "chunks": 5
}

3. Ask Questions

Endpoint: POST /ask/

Request body:

{
  "question": "What is A's role?",
  "k": 3
}


Response:

{
  "answer": "Backend developer"
}


k controls how many top chunks are searched.
Only the most relevant snippet is returned.


Project Structure
.
├── app.py                # FastAPI app
├── uploads/              # Directory to store ingested documents
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation

How It Works

1.Document Loading: Reads text files using TextLoader.

2.Chunking: Splits large documents into overlapping chunks with RecursiveCharacterTextSplitter.

3.Vector Embeddings: Uses HuggingFaceEmbeddings to convert chunks into vectors.

4.Vector Store: Stores vectors in FAISS for fast similarity search.

5.Querying: Retrieves top-k relevant chunks, extracts concise lines matching the query., extracts concise lines matching the query.

Advantages

Fully offline – no external APIs required.

Free and fast using local embeddings and FAISS.

Easy to extend for multiple documents.

Works well for knowledge bases, project documentation, or personal notes.