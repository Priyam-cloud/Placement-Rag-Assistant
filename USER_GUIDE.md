# User Guide — `app.py` Line-by-Line Walkthrough

This guide explains every meaningful part of `app.py` in plain language, so you can understand (and modify) the RAG pipeline without guessing.

---

## 1. Imports (`app.py:1-7`)

```python
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
```

| Import | What it does |
|---|---|
| `os` | Reads environment variables and builds file paths. |
| `load_dotenv` | Loads your `OPENROUTER_API_KEY` from the `.env` file. |
| `CSVLoader` | Reads `PlacementInfo.csv` and turns each row into a LangChain Document. |
| `RecursiveCharacterTextSplitter` | Splits long answers into smaller overlapping chunks (so they fit in the vector store). |
| `HuggingFaceEmbeddings` | Turns text into numerical vectors using `sentence-transformers/all-MiniLM-L6-v2`. Runs locally. |
| `FAISS` | A fast local vector store. Stores embeddings and finds the most similar chunks to a question. |
| `ChatOpenAI` | Talks to OpenRouter's API (Nemotron model) to generate the final answer. |

---

## 2. Environment setup & API key (`app.py:9-13`)

```python
load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OpenRouter API key is missing..")
```

- `load_dotenv()` reads `.env` into the environment.
- `os.getenv("OPENROUTER_API_KEY")` fetches the key by name. **Important:** pass the variable *name* (`OPENROUTER_API_KEY`), not the key string itself.
- If the key is missing, the app stops immediately with a clear error instead of failing later with a confusing API message.

> Your key goes in `.env` like this:
> ```
> OPENROUTER_API_KEY=sk-or-your_key_here
> ```

---

## 3. Initialize the LLM (`app.py:26`)

```python
llm = ChatOpenAI(
    model="nvidia/nemotron-3.5-super-vl:free",
    openai_api_key=api_key,
    base_url="https://openrouter.ai/api/v1"
)
```

- We use `ChatOpenAI` (not Gemini) because the key is an OpenRouter key.
- `base_url` points to OpenRouter's API endpoint.
- The model is `nvidia/nemotron-3.5-super-vl:free` — a free model on OpenRouter.
- You can swap this for any other OpenRouter model by changing the `model` string.

---

## 4. Load the embedding model (`app.py:32-34`)

```python
print("\n Loading Embedding Model..")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print("Model Loaded..")
```

- Downloads `all-MiniLM-L6-v2` from HuggingFace on the first run (cached after that).
- Runs entirely on your machine — no API calls needed for embedding.
- Turns every chunk of text into a 384-dimensional vector.

---

## 5. File paths (`app.py:37-39`)

```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "documents", "PlacementInfo.csv")
DB_PATH = os.path.join(BASE_DIR, "vectorstores")
```

- `BASE_DIR` is the folder containing `app.py` (works no matter where you run the script from).
- `CSV_PATH` points to your knowledge base inside `documents/`.
- `DB_PATH` is where the FAISS index gets saved (`vectorstores/`).

---

## 6. Load or build the FAISS index (`app.py:41-57`)

```python
if os.path.exists(DB_PATH) and os.listdir(DB_PATH):
    print("Loading existing FAISS Database..")
    vectordb = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    vector_db = vectordb
else:
    print("Reading your csv..")
    loader = CSVLoader(file_path=CSV_PATH, encoding="utf-8-sig")
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=80)
    chunks = splitter.split_documents(document)

    print("Creating vector Database..")
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(DB_PATH)
```

**First run:**
1. Reads `PlacementInfo.csv` with `CSVLoader` (UTF-8 with BOM support via `utf-8-sig`).
2. Splits each row into chunks of ~200 characters with 80 characters overlap.
3. Embeds every chunk and builds a FAISS index.
4. Saves the index to `vectorstores/` so you don't rebuild it next time.

**Subsequent runs:**
- Detects `vectorstores/` already exists and loads it instantly with `FAISS.load_local()`.
- `allow_dangerous_deserialization=True` is required by FAISS to load a pickled index from your own disk.

---

## 7. Create the retriever (`app.py:60`)

```python
retriever = vector_db.as_retriever(search_kwargs={"k": 4})
```

- Turns the FAISS index into a retriever.
- `k=4` means: for any question, return the 4 most similar chunks from your CSV.

---

## 8. The RAG function — `ask_ai(question)` (`app.py:63-89`)

```python
def ask_ai(question):
    print("\n Searching in your placement data..")
    results = retriever.invoke(question)
    context = "\n\n".join(doc.page_content for doc in results)

    if not context.strip():
        context = "No relevant information found from your csv file.."

    prompt = f"""
    You are an unfiltered ai assistant, giving an honest placement info feedback..
    Answer the user's question.
    Placement csv information{context}
    User question {question}
    You need to follow some set of rules:
    1. First check whether the csv contains the answer.
    2. If answer is available in csv:
         - Answer using csv information only
    3. If answer is not available in csv
        - Use your own general knowledge related to placements in India.
        - Print Sources as well
        - Clearly mention that this info was not found in csv file
    4. Never invent your response
    5. Give simple , practical answers.."""
    print("\n Generating response..")
    response = llm.invoke(prompt)
    print(response.content)
    return response.content
```

**Step by step:**

| Step | What happens |
|---|---|
| `retriever.invoke(question)` | Searches FAISS for the top-4 chunks most relevant to the question. |
| `"\n\n".join(...)` | Joins the retrieved chunk texts into one `context` string. |
| Empty check | If nothing relevant was found, sets a fallback message so the LLM knows the CSV is silent. |
| Build prompt | A strict instruction set: answer from CSV first; if not found, use general India placement knowledge, cite sources, say it wasn't in the CSV, never invent, keep it simple. |
| `llm.invoke(prompt)` | Sends the prompt to Nemotron via OpenRouter and gets the answer. |
| `print(response.content)` | Displays the answer to you. |
| `return response.content` | Also returns the answer so other code can use it. |

---

## 9. Interactive Q&A loop (`app.py:91-100`)

```python
if __name__ == "__main__":
    print("\n Placement AI Assistant - type 'exit' to quit\n")
    while True:
        question = input("You: ").strip()
        if question.lower() in ("exit", "quit", "q"):
            print("Goodbye!")
            break
        if not question:
            continue
        ask_ai(question)
```

- Runs only when you execute `app.py` directly (not when imported).
- Prints a welcome banner.
- Loops forever asking `You: ` for your question.
- `exit`, `quit`, or `q` ends the program.
- Blank input is ignored and re-prompts.
- Every non-empty question goes through `ask_ai()`.

---

## 10. Running the app

```bash
# Activate venv (Windows)
rag1\Scripts\activate

# Run
python app.py
```

Then type questions like:

```
You: What is binary search?
You: How should I prepare for SQL interviews?
You: What goes in a resume?
You: exit
```

---

## 11. Rebuilding after data changes

If you edit `documents/PlacementInfo.csv`:

1. Delete the `vectorstores/` folder.
2. Re-run `python app.py`.

The app will detect the missing index, re-read the CSV, and build a fresh FAISS store.

---

## 12. Tuning knobs (in `app.py`)

| Line | Setting | Try changing |
|---|---|---|
| 51 | `chunk_size=200` | Larger chunks = more context per chunk, fewer chunks overall. |
| 51 | `chunk_overlap=80` | Keeps context continuous across chunk boundaries. |
| 60 | `search_kwargs={"k": 4}` | Raise to 6–8 for broader retrieval; lower to 2–3 for tighter focus. |
| 26 | `model="..."` | Swap to any OpenRouter model you have access to. |

---

## 13. Security checklist before GitHub

- [ ] `.env` is listed in `.gitignore` (your key never gets committed).
- [ ] `vectorstores/`, `rag1/`, `__pycache__/` are in `.gitignore`.
- [ ] You only commit `app.py`, `requirement.txt`, `README.md`, `USER_GUIDE.md`, `GITHUB_POST.md`, and `documents/PlacementInfo.csv`.

---

## License

MIT © 2026
