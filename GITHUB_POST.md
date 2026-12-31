# 🚀 Placement RAG Assistant — OpenRouter + FAISS

**Tagline:** Ask anything about placements — answered from your CSV first, with a smart fallback to general India placement knowledge when your data is silent.

---

## 📌 Overview

A Retrieval-Augmented Generation (RAG) pipeline built with LangChain, OpenRouter (Nemotron via `ChatOpenAI`), HuggingFace sentence-transformers, and a local FAISS vector store.

It ingests your `PlacementInfo.csv`, embeds it locally, and answers questions with a strict **"CSV-first, fallback-with-sources"** policy:
- If the answer is in your CSV → answer using CSV info only.
- If it's not → use general placement knowledge (India context), cite sources, and clearly say it wasn't in the CSV.
- Never invent. Keep answers simple and practical.

It's fully interactive — run it and type questions until you type `exit`.

---

## ✨ Features

- 📄 **CSV ingestion** via `CSVLoader` (UTF-8 with BOM support).
- ✂️ **Smart chunking** — `chunk_size=200`, `overlap=80`.
- 🧠 **Local embeddings** — `sentence-transformers/all-MiniLM-L6-v2` via HuggingFace (runs on your machine).
- 🗄️ **FAISS vector store** with disk persistence — build once, reuse forever.
- 🔍 **Top-4 retrieval** per query.
- 🤖 **OpenRouter LLM** — `nvidia/nemotron-3.5-super-vl:free` via `ChatOpenAI`.
- 🛟 **CSV-first fallback** — general India placement knowledge when CSV is silent, with sources and an explicit "not found in CSV" note.
- ⚡ **Cached index** — instant subsequent runs.
- 💬 **Interactive CLI** — type `You: ` questions, type `exit` to quit.

---

## 🛠 Tech Stack

LangChain · langchain-community · langchain-openai · langchain-huggingface · sentence-transformers · faiss-cpu · python-dotenv · OpenRouter (Nemotron)

---

## 📁 Project Layout

```
genai/
├── app.py                 # Main RAG pipeline (interactive Q&A)
├── requirement.txt        # Python dependencies
├── .env                   # Your OpenRouter API key (gitignored — never commit)
├── .gitignore             # Keeps secrets and local artifacts out of Git
├── documents/
│   └── PlacementInfo.csv  # Your placement knowledge base
├── vectorstores/          # Auto-created FAISS index (gitignored)
├── rag1/                  # Python virtual environment (gitignored)
├── README.md              # Full project documentation
├── USER_GUIDE.md          # Detailed line-by-line walkthrough
└── GITHUB_POST.md         # This file
```

---

## ⚙️ Quick Start

```bash
# 1. Clone
git clone <your-repo-url>
cd genai

# 2. Create and activate virtual environment
python -m venv rag1
# Windows:
rag1\Scripts\activate
# Linux / macOS:
source rag1/bin/activate

# 3. Install dependencies
pip install -r requirement.txt

# 4. Add your OpenRouter API key
# Create .env in the project root:
#   OPENROUTER_API_KEY=sk-or-your_key_here

# 5. Add your data
mkdir documents
# place PlacementInfo.csv inside documents/

# 6. Run
python app.py
```

Then type your questions:

```
Placement AI Assistant - type 'exit' to quit

You: What is binary search?
...
You: How should I prepare for SQL interviews?
...
You: exit
Goodbye!
```

---

## 🔑 Environment variables

| Variable | Required | Description |
|---|---|---|
| `OPENROUTER_API_KEY` | Yes | Your OpenRouter API key (starts with `sk-or-`). Get it from [OpenRouter](https://openrouter.ai/keys). |

Store it in `.env` (already gitignored):

```
OPENROUTER_API_KEY=sk-or-your_key_here
```

> ⚠️ Never commit `.env` to a public repository.

---

## 🧪 Usage

Run `python app.py` and start asking:

```
You: What is DSA?
You: What is the difference between DELETE and DROP?
You: How do I prepare for aptitude tests?
You: exit
```

You can also import and reuse `ask_ai` in your own scripts or a Streamlit UI:

```python
from app import ask_ai
answer = ask_ai("What is binary search?")
```

---

## 📊 How retrieval works

1. Your question → embedding → FAISS similarity search (top-4 chunks).
2. Chunks joined into `context`.
3. A strict prompt tells the model:
   - Answer from CSV first if present.
   - Otherwise use general India placement knowledge, cite sources, and state it wasn't in the CSV.
   - Never invent. Keep it simple and practical.
4. Model generates the answer via OpenRouter (Nemotron).

---

## 🧪 Test Questions

**In the CSV (CSV-only answer):**
- `What is binary search?`
- `What is DSA?`
- `What is an array?`
- `What is SQL?`
- `What should I include in my resume?`
- `How should I prepare for coding interviews?`

**Not in the CSV (fallback to general knowledge + sources):**
- `What is the average salary of a software engineer in India?`
- `Which companies visit Tier 3 colleges for placements?`
- `How do I write a cover letter?`
- `What is the best laptop for coding?`
- `Can I get placed without a degree?`

The fallback answers explicitly state the info wasn't in the CSV and cite sources.

---

## 🔄 Rebuilding the index

After updating `documents/PlacementInfo.csv`:

```bash
rm -rf vectorstores   # Windows: rmdir /s /q vectorstores
python app.py
```

The app detects the missing index, re-reads the CSV, and builds a fresh FAISS store.

---

## 🎛️ Tuning

Edit `app.py`:

| Setting | Location | Effect |
|---|---|---|
| `chunk_size=200` | `app.py:51` | Size of each text chunk. |
| `chunk_overlap=80` | `app.py:51` | Overlap between chunks. |
| `search_kwargs={"k": 4}` | `app.py:60` | Chunks retrieved per question. |
| `model="nvidia/nemotron-3.5-super-vl:free"` | `app.py:26` | Swap for any OpenRouter model. |

---

## 🤝 Contributing

PRs welcome. Please keep the CSV-first fallback policy intact and add tests for retrieval changes.

---

## 🔒 Security

- `.env` contains your secret key and is gitignored.
- `vectorstores/`, `rag1/`, and `__pycache__/` are gitignored.
- Double-check `.gitignore` before your first public push.

---

## 📜 License

MIT © 2026

---

*Built with ❤️ using LangChain + OpenRouter + HuggingFace + FAISS*
