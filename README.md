# RAG Projects

A collection of self-contained GenAI mini-projects built while learning **LangChain**, **RAG**, and **agentic tool calling**.

Each folder is an independent app — most are Streamlit UIs that take an API key in the sidebar and run standalone. They share a single virtual environment and dependency file at the repo root, so there is nothing to install per project.

The rough progression across the repo: simple chatbot → document RAG → conversational RAG → tool-calling agents → cloud-hosted model providers (AWS Bedrock, NVIDIA NIM) → hybrid retrieval.

---

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

Create a `.env` in the repo root for the projects that read keys from the environment:

```
OPENAI_API_KEY=
GROQ_API_KEY=
GOOGLE_API_KEY=
HF_TOKEN=
NVIDIA_API_KEY=
PINECONE_API_KEY=
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=
LANGSMITH_TRACING_V2=
```

Many apps also accept a key typed into the Streamlit sidebar, which takes precedence over `.env`.

**Extra requirements for some projects:**

| Needs | Projects |
|---|---|
| [Ollama](https://ollama.com/) running locally | `SimpleChatbot` (ollama variant), `Local coding Assistant` |
| AWS credentials with Bedrock access (`us-west-2`) | all three `Bedrock*` projects |
| A local MySQL server | `SQL Chat` (MySQL mode only — SQLite mode works out of the box) |

### Running

Streamlit apps:

```bash
uv run streamlit run "RAG Document Q&A/rag_doc_groq_openai.py"
```

Run from inside the project folder when the app loads local files by relative path (`research_papers/`, `us_census/`, `student.db`):

```bash
cd "Nvidia NIM" && uv run streamlit run app.py
```

---

## Projects

### Chatbots

**`SimpleChatbot/`** — The starting point. A Q&A bot built as a plain LCEL chain (`prompt | llm | parser`), with temperature and max-token sliders.
- `app.py` — OpenAI (`gpt-4.1-mini`, `gpt-4o-mini`)
- `ollama_app.py` — the same app against a local `llama3.2` model

---

### RAG

**`RAG Document Q&A/`** — Classic retrieval QA over a fixed corpus of research papers (Attention Is All You Need, an LLM survey). Loads a PDF directory, chunks with `RecursiveCharacterTextSplitter`, embeds with OpenAI, indexes in FAISS, and answers with Groq `llama-4-scout`. Shows retrieved source chunks alongside the answer.

**`RAG Conversation Q&A/`** — Same idea, made multi-turn and user-driven:
- PDFs are **uploaded through the UI** and parsed in memory (no disk writes)
- Embeddings run locally via HuggingFace `BAAI/bge-small-en-v1.5`
- `create_history_aware_retriever` rewrites follow-up questions against chat history, so *"what about the second one?"* retrieves correctly
- Per-session chat history keyed by user, via `RunnableWithMessageHistory`

**`HybridSearchRag/`** — 🚧 *Work in progress.* Exploring hybrid retrieval on Pinecone: dense + sparse embeddings fused through a single retriever. Currently a mostly empty scratch notebook.

---

### Agents & tools

**`Search Engine/`** — A research agent that picks its own tools.
- `app.py` — Wikipedia, DuckDuckGo, PubMed, and PythonREPL. Uses `InMemorySaver` for conversation checkpointing and `SummarizationMiddleware` to keep long threads within the context window; per-username thread isolation.
- `app_with_stream.py` — a lighter Arxiv/Wikipedia/DuckDuckGo variant that streams the agent's intermediate steps to the UI so you can watch it reason.

**`SQL Chat/`** — Ask questions of a database in plain English. Uses `SQLDatabaseToolkit` so the agent can inspect the schema, then write and run its own SQL. Works against the bundled SQLite `student.db` or a MySQL server you point it at.
- `sqlite.py` — one-off script that creates and seeds `student.db`

**`Math GPT-PythonREPLTool/`** — Solves math word problems by writing and executing Python rather than doing arithmetic in-model. Wikipedia is available as a second tool for factual lookups.

**`Youtube and Website Summarization/`** — Paste a YouTube or website URL and get a summary. Pulls transcripts via `YoutubeLoader` or scrapes pages with `UnstructuredURLLoader`, validates the URL, then runs a stuff-documents summarization chain on Groq.

**`Local coding Assistant-CodeLlama and Ollama/`** — A coding helper with a Gradio UI, talking directly to the Ollama HTTP API (no LangChain). Expects a custom `CodeyDude` model — a CodeLlama variant defined by a local Modelfile.

---

### AWS Bedrock

**`AWS Bedrock/`** — Scratch scripts for getting a feel for the Bedrock API surface:
- `claude.py` — text generation through `langchain_aws.ChatBedrock`
- `llama.py` — the same task via raw `boto3.invoke_model`, hand-formatting Llama 3's prompt tokens
- `stability_core.py` — image generation with `stability.stable-image-core`, decoding the base64 response to a PNG

**`BedRock-Document Q&A RAG/`** — Document RAG built entirely on Bedrock: Titan v2 embeddings, FAISS index persisted to disk (`faiss_index/`), and Bedrock-hosted Llama 3 for generation.

**`Bedrock-Lambda-S3-BlogGenerator/`** — 🚧 *Skeleton.* Intended as a Lambda that generates a blog post with Bedrock and writes it to S3. The handler and both helper functions are still unimplemented. `python/` holds the vendored dependency layer.

---

### NVIDIA NIM

**`Nvidia NIM/`** — Document RAG using NVIDIA's hosted inference endpoints for both embeddings and generation, over a corpus of US Census reports.

---

### Not RAG

**`Fastapi Practice/`** — Unrelated to the rest of the repo. FastAPI fundamentals: path and query params, Pydantic request validation, async endpoints, plus notebooks on async basics.

---

## Stack

| | |
|---|---|
| **Orchestration** | LangChain, LangChain Classic (chains), LangGraph (agent checkpointing) |
| **Chat models** | OpenAI, Groq, Google Gemini, NVIDIA NIM, AWS Bedrock, Ollama |
| **Embeddings** | OpenAI, HuggingFace / sentence-transformers, Amazon Titan, NVIDIA |
| **Vector stores** | FAISS (primary), Pinecone (in progress) |
| **UI** | Streamlit, Gradio |
| **Tooling** | uv, python-dotenv, LangSmith tracing |
