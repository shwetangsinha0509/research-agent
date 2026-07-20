# Research Agent — Agentic RAG with LangGraph

An AI research assistant that answers questions by reasoning over multiple sources — uploaded documents, live web search, or its own knowledge. Built with LangGraph, the agent decides which tool to use based on the question, maintains conversation memory across turns, and explains where its answers come from.

---

## How It Works

The agent runs a **ReAct loop** (Reason → Act → Observe → Reason again) managed by LangGraph:

```
User question
      ↓
Agent thinks — do I need a tool?
      ↓                    ↓
  Use a tool          Answer directly
      ↓
Observe tool result
      ↓
Agent thinks — is this enough?
      ↓                    ↓
  Use another tool    Answer now
```

This loop runs until the agent has enough information to answer confidently. The agent can call tools sequentially — for example, searching the document first, then the web if more context is needed.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent framework | LangGraph — StateGraph, ReAct loop |
| LLM | Groq — llama-3.3-70b-versatile |
| Web search tool | Tavily Search API |
| Document search tool | ChromaDB + Sentence Transformers (RAG) |
| Embeddings | all-MiniLM-L6-v2 — runs locally, no API cost |
| Vector store | ChromaDB — persistent local storage |
| PDF loading | LangChain PyPDFLoader |
| Conversation memory | LangGraph SQLite checkpointer |
| Backend | FastAPI |
| Frontend | Vanilla HTML/JS |

---

## Features

- **Agentic tool routing** — the agent decides between web search, document search, or a direct answer based on the question. No hardcoded routing.
- **Multi-turn memory** — full conversation history is persisted in SQLite via LangGraph's checkpointer. Memory survives server restarts.
- **Optional document upload** — works as a web search agent with no document. Uploading a PDF adds RAG capability without breaking the conversation thread.
- **Sequential tool use** — for questions that need both document context and current web data, the agent calls both tools in sequence before answering.
- **Source attribution** — mentions page numbers when answering from documents, URLs when answering from web search.

---

## Project Structure

```
research_agent/
├── main.py              ← FastAPI app — /upload and /chat endpoints
├── agent/
│   ├── __init__.py
│   ├── graph.py         ← LangGraph state machine (nodes, edges, SQLite memory)
│   └── tools.py         ← web_search and search_document tool definitions
├── rag/
│   ├── __init__.py
│   ├── ingestor.py      ← PDF loading, chunking, ChromaDB storage
│   └── retriever.py     ← semantic chunk retrieval from ChromaDB
├── static/
│   └── index.html       ← chat UI
├── .env.example
└── requirements.txt
```

---

## Agent Decision Logic

The agent uses a system prompt with explicit routing rules and a conditional edge in the LangGraph graph:

```
Question about uploaded document   →  search_document(query)
Question needing recent/current info  →  web_search(query)
General knowledge question         →  direct answer, no tool
Question needing both sources      →  search_document → web_search → answer
```

The `tools_condition` edge in LangGraph checks whether the LLM output contains a tool call request. If yes, it routes to the `ToolNode`. If no, it routes to `END`. After every tool execution, the graph loops back to the agent node so the LLM can decide what to do next.

---

## Architecture Diagram

```
┌─────────────────────────────────────────┐
│             FastAPI Backend             │
│   /upload — ingest PDF into ChromaDB    │
│   /chat   — invoke LangGraph agent      │
└─────────────────┬───────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────┐
│           LangGraph Agent               │
│                                         │
│  START → [agent node] → [tool node]     │
│               ↑               │         │
│               └───────────────┘         │
│          (loops until done)             │
│               │                         │
│              END                        │
└──────┬────────────────┬─────────────────┘
       ▼                ▼
┌─────────────┐  ┌──────────────────────┐
│  web_search │  │   search_document    │
│  (Tavily)   │  │   (ChromaDB RAG)     │
└─────────────┘  └──────────────────────┘
```

---

## Run Locally

**1. Clone the repo**
```bash
git clone https://github.com/shwetangsinha0509/research-agent.git
cd research-agent
```

**2. Create virtual environment**
```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # Mac/Linux
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

**4. Set up environment variables**

Create a `.env` file in the root folder:
```
GROQ_API_KEY=your_groq_key_here
TAVILY_API_KEY=your_tavily_key_here
```

Get your free API keys:
- Groq: [console.groq.com](https://console.groq.com)
- Tavily: [app.tavily.com](https://app.tavily.com)

**5. Run**
```bash
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## Key Concepts Demonstrated

| Concept | Implementation |
|---|---|
| ReAct agent loop | LangGraph StateGraph with agent → tools → agent cycle |
| Tool calling | `@tool` decorated functions bound to LLM via `.bind_tools()` |
| Conditional routing | `tools_condition` edge — routes to tools or END based on LLM output |
| Stateful memory | `SqliteSaver` checkpointer — persists full message history per `thread_id` |
| RAG as a tool | ChromaDB retrieval wrapped as a LangGraph-compatible tool |
| Session continuity | Single `thread_id` maintained across document upload and chat |

---

## Comparison with Project 1

This is Project 2 in my AI/ML engineering portfolio. [Project 1](https://github.com/shwetangsinha0509/rag-doc-qa) was a static RAG pipeline — every question followed the same fixed path through ChromaDB and the LLM.

| | Project 1 | Project 2 |
|---|---|---|
| Architecture | Fixed pipeline | Agentic loop |
| Tools | None | Web search + RAG |
| Memory | None | SQLite — persists across restarts |
| Routing | Always RAG | Agent decides per question |
| Document required | Yes | Optional |
| Framework | LangChain | LangGraph |

---

## Limitations and Future Improvements

- **Single document per session** — the agent searches only the most recently uploaded PDF. Multi-document support would require a collection selector tied to user sessions.
- **No streaming** — the agent completes the full ReAct loop before returning a response. Streaming via LangGraph's `astream_events` would improve perceived latency.
- **Single user assumption** — no authentication. Multiple concurrent users share the same server process. Production would require per-user session isolation.
- **No OCR** — scanned PDFs with image-based text return no content. Integration with Tesseract or a cloud OCR service would address this.
