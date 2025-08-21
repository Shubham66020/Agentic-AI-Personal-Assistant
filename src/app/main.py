from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from typing import Dict

from src.config import (
    INDEX_NAME,
    OPENAI_MODEL,
    OPENAI_EMBEDDING_MODEL,
    USE_PINECONE,
    TAVILY_API_KEY,
    PINECONE_INDEX,
)
from src.vectorstores.faiss_store import load_faiss_index
from src.vectorstores.pinecone_store import load_pinecone_index
from src.agent.builder import build_agent
from langchain.memory import ConversationSummaryBufferMemory

app = FastAPI(title="Agentic AI Personal Assistant")

# CORS for local UI and simple deployments
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global components loaded on startup
VECTOR_RETRIEVER = None
MEMORIES: Dict[str, ConversationSummaryBufferMemory] = {}


@app.on_event("startup")
def load_vectorstore():
    global VECTOR_RETRIEVER
    try:
        if USE_PINECONE:
            vs = load_pinecone_index(PINECONE_INDEX or INDEX_NAME, embedding_model=OPENAI_EMBEDDING_MODEL)
        else:
            vs = load_faiss_index(INDEX_NAME, embedding_model=OPENAI_EMBEDDING_MODEL)
        VECTOR_RETRIEVER = vs.as_retriever(search_kwargs={"k": 4})
        print("Vector store loaded.")
    except Exception as e:
        print(f"Warning: vector store not loaded yet: {e}")


class IngestRequest(BaseModel):
    source: str
    index_name: str = INDEX_NAME
    use_pinecone: bool = USE_PINECONE


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/v1/health")
def health():
    return {"status": "ok"}


@app.post("/v1/ingest")
def ingest(req: IngestRequest):
    import subprocess
    import sys

    cmd = [
        sys.executable,
        "-m",
        "src.ingest.ingest",
        "--source",
        req.source,
        "--index-name",
        req.index_name,
        "--use-pinecone",
        str(req.use_pinecone).lower(),
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        # Reload vector store after ingestion
        global VECTOR_RETRIEVER
        if req.use_pinecone:
            vs = load_pinecone_index(req.index_name, embedding_model=OPENAI_EMBEDDING_MODEL)
        else:
            vs = load_faiss_index(req.index_name, embedding_model=OPENAI_EMBEDDING_MODEL)
        VECTOR_RETRIEVER = vs.as_retriever(search_kwargs={"k": 4})
        return {"ok": True, "stdout": result.stdout}
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=e.stderr)


@app.post("/v1/chat")
def chat(req: ChatRequest):
    if VECTOR_RETRIEVER is None:
        raise HTTPException(status_code=400, detail="Vector store not loaded. Run ingestion first.")

    memory = MEMORIES.get(req.session_id)
    have_tavily = bool(TAVILY_API_KEY)

    agent, memory = build_agent(
        retriever=VECTOR_RETRIEVER,
        openai_model=OPENAI_MODEL,
        have_tavily=have_tavily,
        memory=memory,
    )
    MEMORIES[req.session_id] = memory

    try:
        response = agent.run(req.message)
        return {"reply": response}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))