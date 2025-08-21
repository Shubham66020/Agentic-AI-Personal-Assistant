from typing import Optional, List
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from pinecone import Pinecone


def ensure_index(pc: Pinecone, index_name: str, dimension: int = 1536, metric: str = "cosine"):
    existing = [idx["name"] for idx in pc.list_indexes().get("indexes", [])]
    if index_name not in existing:
        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric=metric,
            spec={"serverless": {"cloud": "aws", "region": "us-east-1"}},
        )


def build_pinecone_from_texts(texts: List[str], index_name: str, embedding_model: Optional[str] = None, api_key: Optional[str] = None, environment: Optional[str] = None):
    embeddings = OpenAIEmbeddings(model=embedding_model or "text-embedding-3-small")
    pc = Pinecone(api_key=api_key)
    ensure_index(pc, index_name, dimension=1536, metric="cosine")
    vs = PineconeVectorStore.from_texts(texts, embedding=embeddings, index_name=index_name)
    return vs


def load_pinecone_index(index_name: str, embedding_model: Optional[str] = None):
    embeddings = OpenAIEmbeddings(model=embedding_model or "text-embedding-3-small")
    vs = PineconeVectorStore(index_name=index_name, embedding=embeddings)
    return vs