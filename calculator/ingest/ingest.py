import argparse
import glob
import os
from typing import List

from src.config import (
    OPENAI_EMBEDDING_MODEL,
    USE_PINECONE,
    PINECONE_API_KEY,
    PINECONE_ENVIRONMENT,
)
from src.vectorstores.faiss_store import build_faiss_from_texts
from src.vectorstores.pinecone_store import build_pinecone_from_texts


def load_texts_from_source(source: str) -> List[str]:
    if os.path.isdir(source):
        texts = []
        for path in glob.glob(os.path.join(source, "**", "*.*"), recursive=True):
            if any(path.lower().endswith(ext) for ext in [".md", ".txt"]):
                with open(path, "r", encoding="utf-8") as f:
                    texts.append(f.read())
        return texts
    elif os.path.isfile(source):
        with open(source, "r", encoding="utf-8") as f:
            return [f.read()]
    else:
        raise FileNotFoundError(f"Source {source} not found.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, required=True, help="Path to folder or file with docs")
    parser.add_argument("--index-name", type=str, default="local_knowledge")
    parser.add_argument("--use-pinecone", type=str, default=str(USE_PINECONE).lower())
    args = parser.parse_args()

    texts = load_texts_from_source(args.source)
    print(f"Loaded {len(texts)} documents from {args.source}")

    if args.use_pinecone.lower() == "true":
        if not PINECONE_API_KEY:
            raise RuntimeError("PINECONE_API_KEY missing; cannot use Pinecone.")
        print(f"Building Pinecone index: {args.index_name}")
        build_pinecone_from_texts(
            texts,
            index_name=args.index_name,
            embedding_model=OPENAI_EMBEDDING_MODEL,
            api_key=PINECONE_API_KEY,
            environment=PINECONE_ENVIRONMENT,
        )
    else:
        print(f"Building FAISS index: {args.index_name}")
        build_faiss_from_texts(
            texts,
            embedding_model=OPENAI_EMBEDDING_MODEL,
            index_name=args.index_name,
        )

    print("Ingestion complete.")


if __name__ == "__main__":
    main()