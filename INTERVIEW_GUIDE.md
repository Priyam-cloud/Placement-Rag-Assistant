# Interview Project Explanation — Placement RAG Assistant

Use this document to explain your project confidently in an interview. It covers the "what," "why," "how," challenges, trade-offs, and future improvements — everything an interviewer might ask.

---

## 1. Elevator Pitch (30 seconds)

> "I built a Placement RAG Assistant — a Retrieval-Augmented Generation chatbot that answers placement-related questions (DSA, SQL, resumes, interviews) using a student's own CSV knowledge base. It searches the CSV first and only falls back to the LLM's general India-focused placement knowledge when the answer isn't in the data. It's fully interactive: you type questions in a terminal and get sourced, honest answers until you type 'exit'."

---

## 2. What the Project Is

A command-line RAG (Retrieval-Augmented Generation) application. It lets users ask placement questions and get answers grounded in a local CSV file (`documents/PlacementInfo.csv`) containing ~117 Q&A pairs on topics like DSA, SQL, Python, OOP, ML, resumes, and interviews.

Key behavior:
- **CSV-first:** If the answer exists in the CSV, the model answers using only CSV info.
- **Honest fallback:** If the CSV doesn't have it, the model uses general placement knowledge (India context), cites sources, and explicitly says *"this was not found in the CSV."*
- **No hallucination:** The system prompt forbids inventing answers.

---

## 3. Why I Built It (Motivation)

Placement prep is scattered across DSA sheets, SQL lists, resume tips, and interview advice. Students often don't know where to look. I wanted:
- A single place to ask placement questions.
- Answers grounded in *their own* curated data (not random web results).
- Transparency about when the AI is guessing vs. when it's citing the CSV.
- A lightweight, local-first solution (embeddings run locally; only generation calls the LLM API).

---

## 4. Architecture & Data Flow

```
User Question
      │
      ▼
┌─────────────────┐
│  Embedding Model │  sentence-transformers/all-MiniLM-L6-v2 (local)
│  (HuggingFace)   │  converts question → 384-dim vector
└─────────────────┘
      │
      ▼
┌─────────────────┐
│   FAISS Index   │  local vector store; top-4 similar chunks retrieved
│   (vectorstores/│  persisted to disk for instant re-runs
│    persistence) │
└─────────────────┘
      │
      ▼
┌─────────────────┐
│  Context Builder│  joins retrieved chunks into a context string
└─────────────────┘
      │
      ▼
┌─────────────────┐
│  Strict Prompt  │  CSV-first + fallback rules + no-hallucination
└─────────────────┘
      │
      ▼
┌─────────────────┐
│  LLM (OpenRouter│  Nemotron via ChatOpenAI API generates answer
│   Nemotron)     │
└─────────────────┘
      │
      ▼
   Answer to User
```

---

## 5. Step-by-Step Code Walkthrough

### Step 1 — Environment & API Key (`app.py:9-13`)
```python
load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise ValueError("OpenRouter API key is missing..")
```
- `load_dotenv()` reads `.env` into environment variables.
- `os.getenv("OPENROUTER_API_KEY")` fetches the key by name (a common bug is passing the key string itself instead of the variable name).
- Fails fast with a clear error if the key is missing.

### Step 2 — LLM Initialization (`app.py:26`)
```python
llm = ChatOpenAI(
    model="nvidia/nemotron-3.5-super-vl:free",
    openai_api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)
```
- Uses `ChatOpenAI` (not Gemini) because the key is an OpenRouter key.
- `base_url` routes requests through OpenRouter's gateway.
- Model is a free Nemotron variant on OpenRouter. Swappable to any OpenRouter model.

### Step 3 — Embedding Model (`app.py:32-34`)
```python
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
```
- Downloads/caches `all-MiniLM-L6-v2` locally on first run.
- Runs entirely on the user's machine — zero API cost for embedding.
- Produces 384-dimensional vectors per text chunk.

### Step 4 — Paths (`app.py:37-39`)
```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "documents", "PlacementInfo.csv")
DB_PATH = os.path.join(BASE_DIR, "vectorstores")
```
- `BASE_DIR` makes the script work regardless of the working directory.
- `CSV_PATH` is the knowledge base location.
- `DB_PATH` is where FAISS persists its index.

### Step 5 — Load or Build FAISS Index (`app.py:41-57`)
**If `vectorstores/` exists:** load the cached index instantly.
**Else (first run or after CSV change):**
1. `CSVLoader` reads `PlacementInfo.csv` (UTF-8 with BOM support via `utf-8-sig`).
2. `RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=80)` splits answers into overlapping chunks so meaning isn't lost at boundaries.
3. `FAISS.from_documents()` embeds all chunks and builds the index.
4. `save_local(DB_PATH)` writes it to disk.

### Step 6 — Retriever (`app.py:60`)
```python
retriever = vector_db.as_retriever(search_kwargs={"k": 4})
```
- Returns the top-4 most similar chunks for any question.

### Step 7 — `ask_ai(question)` (`app.py:63-89`)
1. Retrieves relevant chunks via `retriever.invoke(question)`.
2. Joins them into `context`.
3. If empty, sets a fallback message so the LLM knows the CSV is silent.
4. Builds a strict prompt:
   - Answer from CSV first if present.
   - If not in CSV: use general India placement knowledge, cite sources, state it wasn't in the CSV.
   - Never invent. Keep it simple and practical.
5. Calls `llm.invoke(prompt)`, prints and returns the answer.

### Step 8 — Interactive Loop (`app.py:91-100`)
```python
if __name__ == "__main__":
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            break
        if not question:
            continue
        ask_ai(question)
```
- Runs only when `app.py` is executed directly.
- Prompts `You: ` repeatedly until `exit`/`quit`/`q`.

---

## 6. Tech Stack

| Component | Choice | Reason |
|---|---|---|
| Framework | LangChain | Modular RAG pipeline (loaders, splitters, vector stores, LLMs). |
| LLM | OpenRouter Nemotron via `ChatOpenAI` | Free model, OpenRouter key compatibility, easy to swap models. |
| Embeddings | `all-MiniLM-L6-v2` (HuggingFace) | Small, fast, runs locally, good semantic search quality. |
| Vector Store | FAISS (CPU) | Fast similarity search, local persistence, no server needed. |
| Data Format | CSV (`question`, `answer`) | Simple, human-editable, no database setup. |
| Config | `.env` + `python-dotenv` | Keeps API keys out of code. |

---

## 7. Key Design Decisions & Trade-offs

### Why FAISS instead of a hosted vector DB (Pinecone, Weaviate)?
- **Local & free:** No cloud account, no API costs for storage/search.
- **Zero infra:** Just a folder on disk. Good for demos and personal tools.
- **Trade-off:** Not suitable for multi-user or massive datasets (millions of docs). For a placement CSV (~117 rows), it's perfect.

### Why chunk at 200 chars with 80 overlap?
- Keeps chunks small enough for precise retrieval.
- Overlap prevents answers from being split mid-sentence across chunks.
- **Trade-off:** Smaller chunks may lose broader context; larger chunks dilute similarity. 200/80 is a starting point — tunable.

### Why `k=4`?
- Balances relevance (top chunks) with prompt size (don't overflow the LLM's context).
- Can be raised to 6–8 for broader context or lowered to 2–3 for tighter focus.

### Why OpenRouter instead of calling Gemini directly?
- The API key provided was an OpenRouter key (`sk-or-...`), not a Google Gemini key.
- OpenRouter lets me swap models (Nemotron, Llama, etc.) without changing code structure — just change the `model` string.

### CSV-first vs. pure LLM
- Pure LLM would hallucinate placement stats, company names, or salary figures.
- CSV-first grounds answers in verified data. Fallback handles gaps honestly.

---

## 8. Challenges Faced & How I Solved Them

| Challenge | Solution |
|---|---|
| **API key error** — `os.getenv()` was passed the key string instead of the variable name, so it returned `None`. | Changed to `os.getenv("OPENROUTER_API_KEY")` and stored the key in `.env`. |
| **Wrong LLM client** — original code used `ChatGoogleGenerativeAI` with an OpenRouter key/model, causing validation errors. | Switched to `ChatOpenAI` with `base_url="https://openrouter.ai/api/v1"`. |
| **Variable name mismatch** — `if` branch defined `vectordb`, `else` branch defined `vector_db`, causing `NameError` when loading an existing index. | Unified to `vector_db` by assigning `vector_db = vectordb` after load. |
| **Interactive input** — needed users to ask multiple questions, not just one hardcoded demo. | Added `if __name__ == "__main__":` loop with `input()` and `exit` handling. |
| **FAISS deserialization warning** — loading pickled indexes requires `allow_dangerous_deserialization=True`. | Added the flag with a note that it's safe for local, self-created indexes. |

---

## 9. Security (Important for Interviews)

- `.env` contains the OpenRouter API key — it is in `.gitignore` and will **never** be committed.
- `.gitignore` also blocks `vectorstores/`, `rag1/`, `__pycache__/`, `USER_GUIDE.md`, and `GITHUB_POST.md`.
- Only committed files: `app.py`, `requirement.txt`, `README.md`, `documents/PlacementInfo.csv`, `.gitignore`.
- Before pushing to a public repo, verify `.env` is listed in `.gitignore` and never contains a real key in any committed file.

---

## 10. Limitations (Be Honest About These)

1. **Single user / CLI only** — no web UI yet (could add Streamlit).
2. **Local FAISS** — doesn't scale to millions of documents or concurrent users.
3. **No conversation memory** — each question is stateless (doesn't remember previous Q&A).
4. **CSV-only data source** — can't ingest PDFs, websites, or Notion pages without adding loaders.
5. **Embedding model is local** — good for privacy, but first run downloads ~80 MB.

---

## 11. Future Improvements (Shows You Think Ahead)

- **Streamlit UI** — replace `input()` with a web interface for non-technical users.
- **Conversation memory** — use LangChain `ConversationBufferMemory` so the bot remembers context across turns.
- **More data sources** — add `PDFLoader`, `WebBaseLoader`, or `UnstructuredFileLoader` for PDFs/websites.
- **Hybrid search** — combine FAISS (semantic) with BM25 (keyword) for better retrieval.
- **Citations** — return source file + row number with each answer.
- **Evaluation** — add RAGAS or manual test set to measure answer accuracy.
- **Config file** — move `chunk_size`, `k`, `model` to a `config.yaml` instead of hardcoding.

---

## 12. How to Run (Demo Steps for Interviewer)

```bash
# 1. Clone repo
git clone <your-repo>
cd genai

# 2. Create venv
python -m venv rag1
rag1\Scripts\activate      # Windows
# source rag1/bin/activate # Mac/Linux

# 3. Install deps
pip install -r requirement.txt

# 4. Add key to .env
echo OPENROUTER_API_KEY=sk-or-your_key > .env

# 5. Add data
# place PlacementInfo.csv in documents/

# 6. Run
python app.py

# 7. Ask questions
You: What is binary search?
You: How do I prepare for SQL interviews?
You: exit
```

---

## 13. Sample Interview Q&A

**Q: What does RAG mean here?**
A: Retrieval-Augmented Generation. We retrieve relevant chunks from the CSV using vector similarity, then feed them as context to the LLM so it answers from data instead of pure memory.

**Q: Why not just fine-tune a model?**
A: Fine-tuning is expensive, hard to update, and opaque. RAG lets me update the CSV instantly (just delete `vectorstores/` and re-run), and I can see exactly which chunks the answer came from.

**Q: What happens if the CSV doesn't have the answer?**
A: The prompt tells the model to use general India placement knowledge, cite sources, and explicitly state the info wasn't in the CSV. It never invents.

**Q: How is the API key protected?**
A: It's in `.env`, which is gitignored. It's never hardcoded in `app.py` or committed.

**Q: What would you change if this had 100,000 documents?**
A: Replace FAISS with a production vector DB (Pinecone, Milvus, pgvector), add hybrid search, and possibly use a reranker.

---

## 14. Files in This Project

| File | Purpose |
|---|---|
| `app.py` | Main RAG pipeline + interactive Q&A loop |
| `requirement.txt` | Python dependencies |
| `.env` | OpenRouter API key (local only, gitignored) |
| `.gitignore` | Excludes secrets, venv, index, docs from Git |
| `documents/PlacementInfo.csv` | Placement Q&A knowledge base |
| `vectorstores/` | Auto-generated FAISS index (gitignored) |
| `README.md` | Project documentation |
| `USER_GUIDE.md` | Line-by-line code walkthrough (gitignored) |
| `GITHUB_POST.md` | Repo announcement (gitignored) |

---

*Good luck with your interview. Keep it conversational, show the code, and be honest about the trade-offs.*
