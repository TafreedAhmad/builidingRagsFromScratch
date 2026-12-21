# RAG Lab: Advanced Retrieval-Augmented Generation, Local and Observable

A collection of retrieval-augmented generation (RAG) systems, from a basic retrieval pipeline to self-correcting agents built with LangGraph. Everything runs on **local models** through Ollama or on **free API tiers**, and every run is traced in **LangSmith**.

## Highlights

- **12+ retrieval techniques** built and compared: multi-query, RAG-Fusion, query decomposition, step-back prompting, HyDE, logical and semantic routing, metadata query construction, multi-representation indexing, ColBERT, Corrective RAG and Adaptive RAG
- **Agentic RAG with LangGraph**: question routing, relevance grading, hallucination and answer-quality checks, web-search fallback and bounded retry loops
- **Zero-cost stack**: local Llama models, with free Tavily and Cohere keys for web search and hosted models
- **Observability**: every chain and graph run traced in LangSmith, in a separate project per module
- **Real-world data**: blog posts, Wikipedia articles, and YouTube transcripts with structured metadata

## Modules

| # | Notebook | What it builds | Key techniques |
|---|---|---|---|
| 1 | `ragFromScratch.ipynb` | End-to-end RAG pipeline | Tokenization, embeddings, cosine similarity, chunking, Chroma, LCEL chains |
| 2 | `queryTransformations.ipynb` | Query rewriting for better recall | Multi-query, RAG-Fusion with Reciprocal Rank Fusion, decomposition, step-back, HyDE |
| 3 | `routing.ipynb` | Question routing | Structured output, LLM routing, embedding-based semantic routing |
| 4 | `queryConstruction.ipynb` | Structured search | Natural language to metadata filters over real YouTube data |
| 5 | `multiRepresentationIndexing.ipynb` | Advanced indexing | Summary-based multi-representation index, RAPTOR design, ColBERT late interaction |
| 6 | `langraph_crag.ipynb` | Corrective RAG agent | LangGraph state machine, chunk grading, query rewriting, live web search |
| 7 | `adaptiveRAG.ipynb` | Adaptive RAG agent | Three-way routing, three LLM graders, self-correction with loop limits |

## Architecture: Adaptive RAG agent

```mermaid
flowchart TD
    Q[Question] --> R{Route}
    R -->|chat| F[LLM answer] --> E[End]
    R -->|documents| RET[Retrieve] --> G[Grade chunks]
    R -->|web| W[Web search]
    G -->|none relevant| W
    G -->|some relevant| GEN[Generate]
    W --> GEN
    GEN --> C{Check answer}
    C -->|grounded and useful| E
    C -->|not grounded, retry| GEN
    C -->|doesn't answer| W
```

The agent decides per question whether to use the document index, the web or neither. After answering, it checks whether the answer is supported by its sources and whether it answers the question, and retries or falls back to web search if not. Retries are capped, so it always finishes and flags answers that never passed.

## Design decisions

- **Model-agnostic**: each agent runs on local Ollama models or on Cohere by changing one setting
- **Bounded autonomy**: agent loops have hard limits on retries and web searches, so cost and run time stay predictable
- **Original question preserved**: rewritten queries are used only for search, so the final answer always addresses what the user asked
- **Structured outputs everywhere**: routers and graders return validated schemas instead of free text, which makes branching reliable
- **Isolated tracing**: each module writes to its own LangSmith project for easier debugging and comparison

## Engineering challenges solved

- **Small-model robustness**: parsers that clean numbered lists, blank lines and preambles from generated queries, plus validators that turn malformed filter values into empty ones
- **Reliable indexing**: batched embedding with retries, which stopped the local model server crashing on long documents
- **YouTube metadata pipeline**: `yt-dlp` and `youtube-transcript-api` collect transcripts with views, dates and lengths, and an LLM-built query is translated into Chroma filter syntax
- **ColBERT on Windows**: late-interaction retrieval through `fastembed`, with the MaxSim scoring written out explicitly
- **Windows compatibility**: a fallback that keeps LangGraph working when Windows Application Control blocks a native dependency
- **Rate-limit handling**: client-side rate limiting to stay within free-tier quotas
- **Regional cloud configuration**: LangSmith authentication across regional endpoints

## Tech stack

| Area | Tools |
|---|---|
| Orchestration | LangChain 1.x, LangGraph |
| Models | Ollama (`llama3.2`, `llama3.1:8b`, `nomic-embed-text`), Cohere `command-a-03-2025`, `embed-v4.0` |
| Vector store | Chroma |
| Retrieval | Dense embeddings, Reciprocal Rank Fusion, ColBERT (`fastembed`) |
| Web search | Tavily |
| Data | Web pages, Wikipedia API, `yt-dlp`, `youtube-transcript-api` |
| Observability | LangSmith |
| Language | Python 3.12, Jupyter |

## Getting started

### Requirements
- Python **3.12**
- [Ollama](https://ollama.com/download)
- Free accounts: [LangSmith](https://smith.langchain.com), [Tavily](https://app.tavily.com), and optionally [Cohere](https://dashboard.cohere.com)

### 1. Pull the local models
```bash
ollama pull llama3.2
ollama pull nomic-embed-text
ollama pull llama3.1:8b   # optional, higher quality, needs more memory
```

### 2. Create the environment
Windows (PowerShell):
```powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\python.exe -m pip install -r requirements.txt
```
macOS / Linux:
```bash
python3.12 -m venv .venv312
.venv312/bin/python -m pip install -r requirements.txt
```

### 3. Add your keys
Copy `env.example` to `.env` and fill in your keys. `.env` is listed in `.gitignore` and is never committed.

> **LangSmith region:** set `LANGSMITH_ENDPOINT` to the API address for your account's region.

### 4. Run
Open any notebook with the `.venv312` kernel and run it from top to bottom.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | Install into the notebook's Python with `%pip install ...`, then restart the kernel |
| `connection refused` from Ollama | Open the Ollama app, or quit and reopen it |
| LangSmith `403 Forbidden` | Check the regional endpoint and the key |
| Slow answers | Use `llama3.2:1b`, or switch to Cohere |

## References

Techniques are based on published research (RAG-Fusion, HyDE, step-back prompting, RAPTOR, ColBERT, CRAG, Adaptive-RAG) and LangChain/LangGraph examples. Source papers are linked in each notebook. Sample documents are from Lilian Weng's blog.
