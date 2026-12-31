# Placement RAG Assistant — OpenRouter + FAISS

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-1.9.8-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-Nemotron-orange)](https://openrouter.ai/)
[![FAISS](https://img.shields.io/badge/FAISS-1.16.1-00599C)](https://github.com/facebookresearch/faiss)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> A Retrieval-Augmented Generation (RAG) chatbot that answers placement, DSA, SQL, resume, and interview questions — **grounded in your own CSV knowledge base first**, with an honest, source-cited fallback to the LLM's general India-placement knowledge when your data is silent.

---

## 📌 Overview

Placement preparation is scattered across DSA sheets, SQL lists, resume tips, and interview advice. This project unifies it into a single, interactive CLI assistant that:

- Retrieves the most relevant chunks from `documents/PlacementInfo.csv` using vector similarity search
- Answers **strictly from your CSV** when the answer exists there
- Falls back to the LLM's general India-placement knowledge when the CSV is silent — **always citing sources** and **explicitly stating it wasn't in the CSV**
- Never hallucinates, never invents facts
- Runs embeddings locally (zero API cost for retrieval), and only calls the LLM for final answer generation

It's built for **students, job-seekers, and interviewers** who want a transparent, auditable, locally-runnable placement assistant.

---

## ✨ Features

- **📄 CSV-first retrieval** — every answer is grounded in `PlacementInfo.csv` by default
- **🛡️ Honest fallback** — when the CSV is silent, the model uses general India placement knowledge, prints sources, and says "not found in CSV"
- **🚫 No hallucination** — strict system prompt forbids inventing facts
- **🧠 Local embeddings** — `sentence-transformers/all-MiniLM-L6-v2` runs on your machine (no API calls for embedding)
- **🗄️ FAISS vector store** — fast similarity search with disk persistence; build once, reuse forever
- **🔍 Top-4 retrieval** — retrieves the 4 most relevant chunks per question (tunable)
- **🤖 OpenRouter LLM** — `nvidia/nemotron-3.5-super-vl:free` via `ChatOpenAI` (swappable to any OpenRouter model)
- **⚡ Cached index** — subsequent runs load the FAISS index instantly
- **💬 Interactive CLI** — type questions until `exit` / `quit` / `q`
- **🎨 Color-coded output** — visually distinct user input, AI responses, and status messages
- **🔒 Secure by default** — API key in `.env`, gitignored; Unicode-safe output (no crashes on ₹, etc.)

---

## 🛠 Tech Stack & Libraries

### Core Framework
| Library | Version | Purpose |
|---|---|---|
| `langchain` | 1.7.1 | Orchestration framework for RAG pipeline |
| `langchain-core` | 1.9.8 | Core abstractions (runnables, prompts, parsers) |
| `langchain-community` | 0.4.2 | `CSVLoader`, `FAISS` vector store |
| `langchain-openai` | 1.8.11 | `ChatOpenAI` wrapper (used against OpenRouter) |
| `langchain-huggingface` | 1.3.0 | `HuggingFaceEmbeddings` wrapper |
| `langchain-text-splitters` | 1.2.0 | `RecursiveCharacterTextSplitter` |

### LLM & Embeddings
| Library | Version | Purpose |
|---|---|---|
| `openai` | 3.77.0 | Underlying OpenAI-compatible client used by `ChatOpenAI` |
| `sentence-transformers` | 6.3.0 | Loads `all-MiniLM-L6-v2` embedding model locally |
| `huggingface_hub` | 2.8.0 | Model download & cache from HuggingFace Hub |
| `transformers` | 5.27.1 | Transformer model loading (dependency of sentence-transformers) |

### Vector Store
| Library | Version | Purpose |
|---|---|---|
| `faiss-cpu` | 1.16.1 | Local FAISS index for similarity search + disk persistence |

### Configuration & Utilities
| Library | Version | Purpose |
|---|---|---|
| `python-dotenv` | 2.5.0 | Loads `OPENROUTER_API_KEY` from `.env` |
| `colorama` | 0.4.6 | Cross-platform colored terminal output (Windows-safe) |
| `tiktoken` | 0.14.0 | Token counting (dependency of langchain-openai) |
| `numpy` | — | Numerical operations (FAISS dependency) |
| `pandas` | — | Data handling (CSVLoader dependency) |

### Standard Library (no install needed)
`os`, `sys` — paths, env access, stdout reconfiguration for Unicode safety.

> 📦 Full dependency list: [`requirement.txt`](requirement.txt)

---

## 📚 Documentation

| Document | Description |
|---|---|
| [USER_GUIDE.md](USER_GUIDE.md) | Detailed line-by-line walkthrough of `app.py` — every import, function, and configuration explained |
| [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md) | Interview-ready project explanation: elevator pitch, architecture, design decisions, challenges, trade-offs, sample Q&A |
| [GITHUB_POST.md](GITHUB_POST.md) | GitHub-ready project announcement (overview, features, quick start, tech stack) |

---

## 📁 Project Structure

```
genai/
├── app.py                  # Main RAG pipeline (interactive Q&A)
├── requirement.txt         # Python dependencies
├── .env                    # Your OpenRouter API key (gitignored)
├── .gitignore              # Excludes secrets, venv, index, local docs
├── documents/
│   └── PlacementInfo.csv   # Placement Q&A knowledge base (~117 rows)
├── vectorstores/           # Auto-created FAISS index (gitignored)
├── rag1/                   # Python virtual environment (gitignored)
└── README.md               # This file
```

---

## 🚀 Quick Start

### 1. Clone & enter

```bash
git clone <your-repo-url>
cd genai
```

### 2. Create & activate a virtual environment

```bash
python -m venv rag1
# Windows
rag1\Scripts\activate
# Linux / macOS
source rag1/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirement.txt
```

### 4. Configure your API key

Create a `.env` file in the project root:

```env
OPENROUTER_API_KEY=sk-or-your_actual_openrouter_key_here
```

> ⚠️ **Security:** `.env` is already in `.gitignore`. Never commit it. Get a free key from [OpenRouter](https://openrouter.ai/keys).

### 5. Add your data

Place `PlacementInfo.csv` inside `documents/`. It must have `question` and `answer` columns. You can edit or expand it anytime — just delete `vectorstores/` and re-run to rebuild the index.

### 6. Run

```bash
python app.py
```

Then type your questions:

```
==================================================
  PLACEMENT AI ASSISTANT
==================================================
Ask anything about placements, DSA, SQL, resumes & interviews.
Type 'exit' to quit.
==================================================
Loading Embedding Model..
Model Loaded.
Loading existing FAISS Database..
Ready!

> You: What is binary search?

==================================================
Searching in your placement data..
==================================================
You asked: What is binary search?
==================================================
Generating response..

>> AI:
==================================================
Binary search finds an element in sorted data by repeatedly dividing the search space into halves.
==================================================

> You: exit
Goodbye!
```

---

## 🧪 Test Questions

Try these to see both behaviors in action:

### ✅ Questions IN the CSV (answered from CSV only)

| Question | Expected Behavior |
|---|---|
| `What is binary search?` | Concise answer sourced from `PlacementInfo.csv` |
| `What is DSA?` | Concise answer sourced from `PlacementInfo.csv` |
| `What is an array?` | Concise answer sourced from `PlacementInfo.csv` |
| `What is SQL?` | Concise answer sourced from `PlacementInfo.csv` |
| `What should I include in my resume?` | Concise answer sourced from `PlacementInfo.csv` |
| `How should I prepare for coding interviews?` | Concise answer sourced from `PlacementInfo.csv` |

### ❓ Questions NOT in the CSV (fallback to general knowledge)

| Question | Expected Behavior |
|---|---|
| `What is the average salary of a software engineer in India?` | Not in CSV → general India placement knowledge + sources + "not found in CSV" note |
| `Which companies visit Tier 3 colleges for placements?` | Not in CSV → general knowledge + explicit "not found in CSV" note |
| `How do I write a cover letter?` | Not in CSV → general placement advice + sources |
| `What is the best laptop for coding?` | Not in CSV → general knowledge, clearly marked as outside CSV |
| `Can I get placed without a degree?` | Not in CSV → honest general answer + "not found in CSV" note |

**How to tell the difference:** CSV-sourced answers are concise and match your `PlacementInfo.csv` rows. Fallback answers cite sources (Glassdoor, AmbitionBox, Naukri, etc.) and explicitly state the info wasn't in the CSV.

---

## ⚙️ How It Works (Step by Step)

1. **Load env** — `load_dotenv()` reads `OPENROUTER_API_KEY` from `.env`
2. **Validate** — raises a clear error if the key is missing
3. **Init LLM** — `ChatOpenAI` connects to OpenRouter with the Nemotron model
4. **Load embeddings** — downloads/caches `all-MiniLM-L6-v2` on first run (runs locally)
5. **Load or build FAISS index** — if `vectorstores/` exists, load it; otherwise read the CSV, chunk it (200 chars, 80 overlap), embed, build FAISS, save to disk
6. **Create retriever** — returns top-4 similar chunks per query
7. **Ask** — `ask_ai(question)` retrieves context, builds a strict CSV-first prompt, invokes the LLM, prints the answer
8. **Loop** — keeps prompting until you type `exit`, `quit`, or `q`

---

## 🎛️ Tuning

Open `app.py` and adjust these knobs:

| Setting | Location | Effect |
|---|---|---|
| `chunk_size=200` | `app.py:51` | Size of each text chunk. Smaller = more precise, larger = more context. |
| `chunk_overlap=80` | `app.py:51` | Overlap between chunks so nothing gets cut at boundaries. |
| `search_kwargs={"k": 4}` | `app.py:78` | Chunks retrieved per question. Raise to 6–8 for broader context. |
| `model="nvidia/nemotron-3.5-super-vl:free"` | `app.py:26` | Swap for any OpenRouter model you have access to. |

---

## 🔄 Rebuilding the Index

After you edit `documents/PlacementInfo.csv`:

```bash
# Windows
rmdir /s /q vectorstores
# Linux / macOS
rm -rf vectorstores

python app.py
```

The app detects the missing index, re-reads the CSV, and builds a fresh FAISS store.

---

## 📐 Architecture

```
User Question
      │
      ▼
┌──────────────────────┐
│ HuggingFace Embeddings│  sentence-transformers/all-MiniLM-L6-v2 (LOCAL)
│ (all-MiniLM-L6-v2)   │  question → 384-dim vector
└──────────────────────┘
      │
      ▼
┌──────────────────────┐
│   FAISS Vector Store │  local index; top-4 similar chunks retrieved
│   (vectorstores/)    │  persisted to disk for instant re-runs
└──────────────────────┘
      │
      ▼
┌──────────────────────┐
│  Context Builder     │  joins retrieved chunks into context string
└──────────────────────┘
      │
      ▼
┌──────────────────────┐
│  Strict Prompt       │  CSV-first + fallback rules + no-hallucination
└──────────────────────┘
      │
      ▼
┌──────────────────────┐
│  LLM (OpenRouter)    │  Nemotron via ChatOpenAI API generates answer
└──────────────────────┘
      │
      ▼
   Answer to User
```

---

## 🔒 Security & GitHub

- `.env` contains your secret key — it's in `.gitignore` and will **never** be pushed
- `vectorstores/`, `rag1/`, `__pycache__/`, `USER_GUIDE.md`, `GITHUB_POST.md`, and `INTERVIEW_GUIDE.md` are also gitignored
- Only commit: `app.py`, `requirement.txt`, `README.md`, `.gitignore`, and `documents/PlacementInfo.csv`
- Before pushing to a public repo, verify `.env` is listed in `.gitignore` and no key is hardcoded anywhere

---

## 🚧 Limitations

1. **CLI only** — no web UI yet (Streamlit is a planned addition)
2. **Local FAISS** — not suitable for millions of documents or concurrent users
3. **Stateless** — each question is independent (no conversation memory)
4. **CSV-only data source** — PDFs, websites, or Notion pages require additional loaders
5. **Local embedding model** — good for privacy, but first run downloads ~80 MB

---

## 🗺️ Roadmap

- [ ] Streamlit web UI
- [ ] Conversation memory across turns
- [ ] Multi-source ingestion (PDFs, websites, Notion)
- [ ] Hybrid search (FAISS semantic + BM25 keyword)
- [ ] Source citations (file + row number per answer)
- [ ] RAGAS evaluation harness
- [ ] `config.yaml` for tunable parameters

---

## 📜 License

MIT © 2026

---

## 🤝 Contributing

PRs welcome. Please keep the CSV-first fallback policy intact and add tests for retrieval changes.

---

*Built with LangChain · OpenRouter · HuggingFace · FAISS · Colorama*