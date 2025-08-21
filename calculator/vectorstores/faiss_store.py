import os
from typing import Optional

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

DEFAULT_SAVE_DIR = "data/indexes/faiss"


def build_faiss_from_texts(texts, embedding_model: Optional[str] = None, save_dir: str = DEFAULT_SAVE_DIR, index_name: str = "local_knowledge"):
    os.makedirs(save_dir, exist_ok=True)
    embeddings = OpenAIEmbeddings(model=embedding_model or "text-embedding-3-small")
    vs = FAISS.from_texts(texts, embedding=embeddings)
    vs.save_local(os.path.join(save_dir, index_name))
    return vs


def load_faiss_index(index_name: str, embedding_model: Optional[str] = None, save_dir: str = DEFAULT_SAVE_DIR):
    path = os.path.join(save_dir, index_name)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"FAISS index not found at {path}. Run ingestion first.")
    embeddings = OpenAIEmbeddings(model=embedding_model or "text-embedding-3-small")
    vs = FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
    return vs