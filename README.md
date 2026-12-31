# Placement RAG Assistant — OpenRouter + FAISS

A Retrieval-Augmented Generation (RAG) app that answers placement-related questions using your own CSV knowledge base (`documents/PlacementInfo.csv`). It searches the CSV first and only falls back to the LLM's general placement knowledge (India-focused) when the answer isn't in your data — always citing sources and never inventing facts.

Built with LangChain, OpenRouter (Nemotron via `ChatOpenAI`), HuggingFace sentence-transformers, and a local FAISS vector store.

---

## What it does

You ask a question about placements, DSA, SQL, resumes, interviews, etc. The app:

1. Embeds your question and searches `PlacementInfo.csv` for the most relevant chunks.
2. If the CSV has the answer, it answers **using only CSV info**.
3. If the CSV doesn't have it, it falls back to general placement knowledge (India context), prints sources, and clearly says *"this was not found in the CSV"*.
4. Never makes things up. Keeps answers simple and practical.

It's interactive — run it and type questions until you type `exit`.

---

## Features

- **CSV-first retrieval** — answers come from your `PlacementInfo.csv` by default.
- **Smart fallback** — when the CSV is silent, the model uses general India placement knowledge and tells you it wasn't in the CSV.
- **Local embeddings** — `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace (runs on your machine, no API calls for embedding).
- **FAISS vector store** — fast similarity search; index is saved to `vectorstores/` so re-runs load instantly.
- **Top-4 retrieval** — pulls the 4 most relevant chunks per question.
- **OpenRouter LLM** — `nvidia/nemotron-3.5-super-vl:free` via `ChatOpenAI` pointing at `https://openrouter.ai/api/v1`.
- **Persistent index** — build once, reuse forever. Delete `vectorstores/` to rebuild after editing the CSV.
- **Interactive CLI** — type questions, get answers, type `exit` to quit.

---

## Project structure

```
genai/
├── app.py                 # Main RAG pipeline (interactive Q&A)
├── requirement.txt        # Python dependencies
├── .env                   # Your OpenRouter API key (never commit this)
├── .gitignore             # Keeps .env, venv, vectorstores out of Git
├── documents/
│   └── PlacementInfo.csv  # Your placement knowledge base
├── vectorstores/          # Auto-created FAISS index (gitignored)
├── rag1/                  # Python virtual environment (gitignored)
├── README.md              # This file
├── USER_GUIDE.md          # Detailed line-by-line walkthrough
└── GITHUB_POST.md         # GitHub-ready project announcement
```

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv rag1
# Windows
rag1\Scripts\activate
# Linux / macOS
source rag1/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirement.txt
```

### 3. Add your OpenRouter API key

Create a `.env` file in the project root:

```
OPENROUTER_API_KEY=sk-or-your_actual_openrouter_key_here
```

> ⚠️ **Security:** Never commit `.env` to GitHub. It's already in `.gitignore`. If you're making the repo public, double-check that `.env` is listed there before your first push.

Your key should start with `sk-or-`. Get one from [OpenRouter](https://openrouter.ai/keys).

### 4. Add your data

Place `PlacementInfo.csv` inside `documents/`. Each row should have a `question` and `answer` column. You can edit or expand it anytime — just delete `vectorstores/` and re-run to rebuild the index.

### 5. Run

```bash
python app.py
```

Then type your questions:

```
Placement AI Assistant - type 'exit' to quit

You: What is binary search?
...
You: How do I prepare for SQL interviews?
...
You: exit
Goodbye!
```

---

## 🧪 Test Questions

Try these to see both behaviors in action:

### ✅ Questions IN the CSV (answered from CSV only)

| Question | Expected Behavior |
|---|---|
| `What is binary search?` | Answered using CSV info only |
| `What is DSA?` | Answered using CSV info only |
| `What is an array?` | Answered using CSV info only |
| `What is SQL?` | Answered using CSV info only |
| `What should I include in my resume?` | Answered using CSV info only |
| `How should I prepare for coding interviews?` | Answered using CSV info only |

### ❓ Questions NOT in the CSV (fallback to general knowledge)

| Question | Expected Behavior |
|---|---|
| `What is the average salary of a software engineer in India?` | Not in CSV → falls back to general India placement knowledge, cites sources, says "not found in CSV" |
| `Which companies visit Tier 3 colleges for placements?` | Not in CSV → general knowledge + explicit "not found in CSV" note |
| `How do I write a cover letter?` | Not in CSV → general placement advice + sources |
| `What is the best laptop for coding?` | Not in CSV → general knowledge, clearly marked as outside CSV |
| `Can I get placed without a degree?` | Not in CSV → honest general answer + "not found in CSV" note |

**How to tell the difference:** If the answer comes from your CSV, it's concise and sourced from `PlacementInfo.csv`. If it's a fallback, the model will explicitly say the info wasn't in the CSV and will list sources from its general knowledge.

---

---

## How it works (step by step)

1. **Load env** — `load_dotenv()` reads `OPENROUTER_API_KEY` from `.env`.
2. **Validate** — raises a clear error if the key is missing.
3. **Init LLM** — `ChatOpenAI` connects to OpenRouter with the Nemotron model.
4. **Load embeddings** — downloads/caches `all-MiniLM-L6-v2` on first run.
5. **Load or build FAISS index** — if `vectorstores/` exists, load it; otherwise read the CSV, chunk it (200 chars, 80 overlap), embed, build FAISS, and save to disk.
6. **Create retriever** — returns top-4 similar chunks per query.
7. **Ask** — `ask_ai(question)` retrieves context, builds a strict CSV-first prompt, invokes the LLM, and prints the answer.
8. **Loop** — keeps prompting until you type `exit`, `quit`, or `q`.

---

## Tuning

Open `app.py` and adjust these knobs:

| Setting | What it does |
|---|---|
| `chunk_size=200` | Size of each text chunk. Smaller = more precise, larger = more context. |
| `chunk_overlap=80` | Overlap between chunks so nothing gets cut at boundaries. |
| `search_kwargs={"k": 4}` | How many chunks to retrieve per question. Raise for broader context. |
| `model="nvidia/nemotron-3.5-super-vl:free"` | Swap for any OpenRouter model you prefer. |

---

## Rebuilding the index

After you edit `PlacementInfo.csv`, delete `vectorstores/` and run `app.py` again. It will detect the missing index, re-read the CSV, and build a fresh FAISS store.

---

## Security & GitHub

- `.env` contains your secret key — it's in `.gitignore` and will not be pushed.
- `vectorstores/`, `rag1/`, and `__pycache__/` are also gitignored.
- Only commit `app.py`, `requirement.txt`, `README.md`, `USER_GUIDE.md`, `GITHUB_POST.md`, and `documents/PlacementInfo.csv`.

---

## License

MIT © 2026

---

*Suggestions, bug reports, and pull requests are welcome. Keep the CSV-first fallback policy intact when contributing.*
