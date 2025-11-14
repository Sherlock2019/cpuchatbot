from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
import requests
import uuid
import os
from typing import Optional
import base64

# -----------------------------
# Ollama model
# -----------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "gemma2:9b"

# -----------------------------
# Init FastAPI
# -----------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Health Check (Sandbox-required)
# -----------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL}


# -----------------------------
# Init Embeddings + Vector DB
# -----------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

chroma_client = chromadb.PersistentClient(path="./rag_db")
collection = chroma_client.get_or_create_collection("rag_docs")


# -----------------------------
# Chat Endpoint
# -----------------------------
class ChatRequest(BaseModel):
    prompt: str

@app.post("/chat")
def chat(req: ChatRequest):
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": req.prompt,
        "stream": False
    })
    return {"response": r.json().get("response", "")}


# -----------------------------
# RAG Upload (CSV from UI)
# -----------------------------
@app.post("/rag/upload")
async def rag_upload(file: UploadFile = File(...)):
    df = pd.read_csv(file.file)
    return index_dataframe(df, source="manual_csv")


# -----------------------------
# RAG Push (Agents send CSVs in base64)
# -----------------------------
class RagPush(BaseModel):
    agent: str
    csv_base64: str

@app.post("/rag/push")
async def rag_push(data: RagPush):
    csv_bytes = base64.b64decode(data.csv_base64)
    df = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    return index_dataframe(df, source=data.agent)


# -----------------------------
# Core Indexing Logic
# -----------------------------
def index_dataframe(df: pd.DataFrame, source: str):
    rows = df.astype(str).apply(lambda r: " | ".join(r), axis=1).tolist()

    for row in rows:
        doc_id = str(uuid.uuid4())
        emb = embedder.encode(row).tolist()

        collection.add(
            ids=[doc_id],
            embeddings=[emb],
            documents=[row],
            metadatas=[{"source": source}]
        )

    chroma_client.persist()

    return {
        "status": "ok",
        "rows_indexed": len(rows),
        "source": source
    }


# -----------------------------
# RAG Query (Core logic)
# -----------------------------
class RAGQuery(BaseModel):
    question: str
    source: Optional[str] = None

@app.post("/rag/query")
def rag_query(q: RAGQuery):
    q_emb = embedder.encode(q.question).tolist()

    if q.source:
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=5,
            where={"source": q.source},
        )
    else:
        results = collection.query(
            query_embeddings=[q_emb],
            n_results=5
        )

    context = "\n".join(results["documents"][0])

    prompt = f"""
Use ONLY the provided context.

Context:
{context}

Question:
{q.question}

Answer:
"""

    r = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    })

    return {
        "context_used": results["documents"][0],
        "metadata": results.get("metadatas"),
        "answer": r.json().get("response", "")
    }


# -----------------------------
# ✅ Sandbox-Compatible /rag
# -----------------------------
class SandboxRAGRequest(BaseModel):
    question: str

@app.post("/rag")
def sandbox_rag(req: SandboxRAGRequest):
    """
    AI Sandbox Test Bench requires POST /rag with:
    { "question": "..." }
    This wraps the RAG engine.
    """
    q = RAGQuery(question=req.question)
    result = rag_query(q)
    return {
        "answer": result["answer"],
        "context": result["context_used"]
    }


# -----------------------------
# ✅ Supervisor Agent Endpoint
# -----------------------------
class SupervisorRequest(BaseModel):
    question: str
    session_id: str = "sandbox"

@app.post("/supervisor/ask")
def supervisor(req: SupervisorRequest):
    """
    Used by the AI Sandbox Supervisor Agent.
    """
    prompt = f"Supervisor task:\n{req.question}"
    r = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": prompt,
        "stream": False
    })
    return {"answer": r.json().get("response", "")}
