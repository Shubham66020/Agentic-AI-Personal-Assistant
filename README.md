# Agentic AI Personal Assistant (LangChain, OpenAI, FAISS, Pinecone, Python)

Built an autonomous agent for multi-step tasks with RAG capabilities, integrating ReAct logic and vector memory using FAISS and Pinecone. This repo includes:
- RAG pipeline (FAISS local, optional Pinecone managed)
- ReAct-style agent with tools (Retriever, Web Search, Calculator)
- FastAPI backend + Streamlit UI
- Dockerized deployment
- GitHub Actions CI
- Step-by-step ingestion and deployment instructions

## Architecture

```
+-----------------+           +------------------+           +--------------------+
|  Streamlit UI   |  <----->  |  FastAPI Backend |  <----->  | Vector Store       |
| (chat frontend) |  HTTP     |  /v1/chat        |  RAG      | FAISS (local)      |
+-----------------+           |  /v1/ingest      |           | or Pinecone (SaaS) |
                              +------------------+           +--------------------+
                                       |
                                       v
                                   LangChain
                                   ReAct Agent
                             (Tools: Retriever, Search, Calc)
```

## Repository Structure

```
.
├── src/
│   ├── app/
│   │   └── main.py               # FastAPI app: /v1/health, /v1/ingest, /v1/chat
│   ├── agent/
│   │   └── builder.py            # ReAct agent + tools (retriever, web search, calculator)
│   ├── ingest/
│   │   └── ingest.py             # CLI ingestion into FAISS or Pinecone
│   ├── vectorstores/
│   │   ├── faiss_store.py        # Build/load local FAISS index
│   │   └── pinecone_store.py     # Build/load Pinecone index
│   └── config.py                 # Environment configuration
├── ui/
│   └── app.py                    # Streamlit chat UI
├── docs/
│   └── sample.md                 # Sample document for ingestion
├── data/
│   └── indexes/
│       └── faiss/                # Generated FAISS index files (gitignored)
├── tests/
│   └── test_health.py            # Minimal health check test
├── .github/
│   └── workflows/
│       └── ci.yml                # GitHub Actions CI
├── .env.example                  # Example environment variables
├── .gitignore                    # Ignores venv, cache, FAISS artifacts, etc.
├── Dockerfile                    # Containerized backend
├── requirements.txt              # Python dependencies
└── README.md
```

Notes:
- data/indexes/faiss is created at runtime after ingestion and is ignored by git.
- Toggle FAISS or Pinecone via USE_PINECONE and run ingestion accordingly.

## Quickstart (Local)

1) Prereqs
- Python 3.11+
- An OpenAI API key
- Optional: Tavily key (web search), Pinecone key (managed vector DB)

2) Setup
```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Fill your .env with keys
```

3) Ingest sample docs into FAISS
```bash
python -m src.ingest.ingest --source docs --index-name local_knowledge --use-pinecone false
```

4) Run backend
```bash
uvicorn src.app.main:app --reload --port 8000
```

5) Run Streamlit UI
```bash
streamlit run ui/app.py
# Backend defaults to http://localhost:8000
```

## Environment Variables

- OPENAI_API_KEY: required
- OPENAI_MODEL: default gpt-4o-mini (or your preferred chat model)
- OPENAI_EMBEDDING_MODEL: default text-embedding-3-small
- USE_PINECONE: "true" or "false"
- INDEX_NAME: local FAISS index name (default: local_knowledge)
- TAVILY_API_KEY: optional (web search tool)
- PINECONE_API_KEY, PINECONE_ENVIRONMENT, PINECONE_INDEX: optional for Pinecone

## API

- POST /v1/ingest
  - body: { "source": "docs", "index_name": "local_knowledge", "use_pinecone": false }
- POST /v1/chat
  - body: { "session_id": "abc123", "message": "What do we know about X?" }
- GET /v1/health

## Deployment

### Docker (local)
```bash
docker build -t agentic-assistant:latest .
docker run -p 8000:8000 --env-file .env agentic-assistant:latest
```

### Render (simple)
- Create a new Web Service from your GitHub repo.
- Runtime: Docker
- Add environment variables from `.env`
- Expose port 8000
- Health check path: `/v1/health`

### Railway / Fly.io / Azure Web App / ECS
- Use Dockerfile and set env vars accordingly.
- For Streamlit UI deploy separately or serve behind same domain with a reverse proxy.

## Interview Talking Points

- ReAct agent chooses among tools (Retriever, Search, Calculator) to solve multi-step tasks.
- RAG split: offline ingestion + runtime retrieval.
- Vector memory: FAISS for local experiments, Pinecone for production scalability.
- Memory: ConversationSummaryBufferMemory to keep context bounded while retaining important info.
- Observability: simple logs now; can plug LangSmith later.
- Scalability: swap FAISS with Pinecone by toggling USE_PINECONE and running the same ingestion pipeline.
- Security: keys in env vars; CORS enabled for UI; rate limiting can be added via middleware.
- Testing & CI: minimal test + GitHub Actions.

## Commands Cheatsheet

```
# Ingest local docs to FAISS:
python -m src.ingest.ingest --source docs --index-name local_knowledge --use-pinecone false

# Ingest to Pinecone:
python -m src.ingest.ingest --source docs --index-name my_index --use-pinecone true

# Start API:
uvicorn src.app.main:app --reload --port 8000

# Start UI:
streamlit run ui/app.py
```

## Roadmap Ideas

- Add LangGraph for more robust control flow and multi-turn planning
- Add file upload in UI and per-user namespaces
- Add Redis for persistent conversation memory across processes
- Add telemetry (LangSmith / OpenTelemetry)