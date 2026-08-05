# CLAUDE.md

Guidance for Claude Code when working in this repo. See `README.md` for what each project does.

## What this repo is

A learning portfolio of ~14 independent LangChain/RAG mini-projects. Each top-level folder is its own app;
they share one root virtualenv and one dependency file. Projects are **not** meant to import from each other —
duplication between them (e.g. two copies of `research_papers/`) is intentional, so don't refactor toward
a shared module.

## Dependency management — read this first

The repo uses **uv's project workflow**: `pyproject.toml` + `uv.lock` are the source of truth.

- Add a package with `uv add <pkg>`, remove with `uv remove <pkg>`. Don't hand-edit the dependency list.
- **There is deliberately no `requirements.txt`.** It was deleted because maintaining it alongside
  `pyproject.toml` created two sources of truth that drifted. Do not reintroduce one; if a pinned flat list
  is ever needed for a non-uv consumer, generate it with
  `uv export --no-hashes --no-dev -o requirements.txt` and treat it as a build artifact.
- `uv pip install <pkg>` installs into `.venv` **without** recording it in `pyproject.toml`/`uv.lock`.
  Anything installed that way is invisible to the lockfile and gets silently removed by the next sync.
  This has already caused one outage in this repo (`langchain-aws` and the pinecone packages went missing
  from `pyproject.toml`, so `uv sync` would uninstall them and break all three Bedrock projects).

**`uv run` auto-syncs the environment before running.** That means `uv run streamlit run app.py` will prune
any package not in the lockfile. If the env is known-good but the lock is behind, use `uv run --no-sync`
(or `--frozen`) rather than letting it re-resolve.

## Running the apps

Most are Streamlit:

```bash
uv run streamlit run "RAG Document Q&A/rag_doc_groq_openai.py"
```

**`cd` into the project folder first** when the app loads local files by relative path — otherwise it fails
at load with a confusing empty-corpus or file-not-found error:

| Project | Relative path it expects |
|---|---|
| `RAG Document Q&A`, `BedRock-Document Q&A RAG` | `research_papers/` |
| `Nvidia NIM` | `./us_census` |
| `SQL Chat` | `student.db` |
| `BedRock-Document Q&A RAG` | writes/reads `faiss_index/` |

Non-Streamlit: `Local coding Assistant` is Gradio, `Fastapi Practice` is `fastapi dev main.py`,
`AWS Bedrock/*.py` are plain scripts.

## LangChain version — this is LangChain 1.x, not 0.x

Do not write LangChain 0.x-era code. The idioms actually used here:

- **Agents:** `from langchain.agents import create_agent`. Not `initialize_agent`, not `AgentExecutor`,
  not `AgentType.*`. Agents are LangGraph graphs — invoke with
  `{"messages": [...]}` and a `config={"configurable": {"thread_id": ...}}`.
- **Agent memory:** `from langgraph.checkpoint.memory import InMemorySaver`, passed as `checkpointer=`.
  Not `ConversationBufferMemory`.
- **Legacy chains live in `langchain_classic`:** `create_retrieval_chain`,
  `create_stuff_documents_chain`, `create_history_aware_retriever`. Importing these from `langchain.chains`
  will fail.
- **Everything else is LCEL:** `prompt | llm | parser`.

When touching LangChain APIs, check the installed version (`uv pip show langchain`) rather than relying on
memory — this stack moves fast and the 0.x→1.x break was large.

## Conventions

- **Secrets** live in `.env` at the repo root, loaded with `load_dotenv()`. `.env` is gitignored — never
  commit it or paste key values into code, comments, or commit messages.
- Most apps *also* accept an API key typed into the Streamlit sidebar, which takes precedence over `.env`.
  Keep that pattern for new apps; it's what makes them shareable.
- **Cache expensive work in `st.session_state`** (vector stores, loaded docs) or `@st.cache_resource`
  (agents). Streamlit reruns the whole script on every interaction — rebuilding a FAISS index per keystroke
  is the default failure mode here.
- **Match the existing code style.** It's compact and beginner-idiomatic: no spaces around `=` in kwargs,
  short names, sparse comments. Don't reformat surrounding code, add type hints, or introduce a linter
  unless asked.

## Deliberately incomplete — don't "fix" unprompted

- `Bedrock-Lambda-S3-BlogGenerator/app.py` — handler and both helpers are empty stubs.
- `HybridSearchRag/experiment.ipynb` — mostly empty scratch notebook.
- `Youtube and Website Summarization/rag.py` — empty file.
- `BedRock-Document Q&A RAG/app_copy.py` — a variant kept alongside `app.py` on purpose.

## Git

- Not committed by design: `.env`, `.venv`, `faiss_index/` (regenerable), `.DS_Store`, and the Lambda
  dependency layer `Bedrock-Lambda-S3-BlogGenerator/python/` (65M) plus `python.zip` (30M).
- PDFs are gitignored by default, but the four RAG corpora are explicitly un-ignored so a fresh clone can
  run the apps. If you add a new corpus folder, add a matching `!` negation line to `.gitignore`.
- Work happens directly on `main`; there is no PR workflow here.
