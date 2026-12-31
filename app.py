import os
import sys
from dotenv import load_dotenv
from colorama import init, Fore, Style
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI

init(autoreset=True)
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

CYAN = Fore.CYAN
GREEN = Fore.GREEN
YELLOW = Fore.YELLOW
MAGENTA = Fore.MAGENTA
BLUE = Fore.BLUE
WHITE = Fore.WHITE
BRIGHT = Style.BRIGHT
RESET = Style.RESET_ALL

DIVIDER = "=" * 50

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key:
    raise ValueError("OpenRouter API key is missing..")

#General architecture
# Step 1 -> Setting up environment variable
# Step 2 -> Inititalizing model
# Step -3 -> Load embedding model
#Step -4 -> Chunking
#Step-5 -> Create embeddings
#Step -6 -> Embedding into vector DB
# Step -7 -> Fallback system
# Step- 8 -> wrapping up everything in user-defined methods

#Initialise model
llm = ChatOpenAI(model="nvidia/nemotron-3.5-super-vl:free", openai_api_key=api_key, base_url="https://openrouter.ai/api/v1")

# response=llm.invoke("Introduce yourself as an ai assistant")
# print(response.content)

#Load Embeddings
print(f"\n{BRIGHT}{BLUE}{DIVIDER}")
print(f"{BRIGHT}{MAGENTA}  PLACEMENT AI ASSISTANT")
print(f"{BRIGHT}{BLUE}{DIVIDER}{RESET}")
print(f"{BRIGHT}{WHITE}Ask anything about placements, DSA, SQL, resumes & interviews.{RESET}")
print(f"{BRIGHT}{WHITE}Type 'exit' to quit.{RESET}")
print(f"{BRIGHT}{BLUE}{DIVIDER}{RESET}")
print(f"{YELLOW}Loading Embedding Model..{RESET}")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
print(f"{GREEN}Model Loaded.{RESET}")

#Accessing directory of data
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "documents", "PlacementInfo.csv")
DB_PATH = os.path.join(BASE_DIR, "vectorstores")

if os.path.exists(DB_PATH) and os.listdir(DB_PATH):
    print(f"{YELLOW}Loading existing FAISS Database..{RESET}")
    vectordb = FAISS.load_local(DB_PATH, embeddings, allow_dangerous_deserialization=True)
    vector_db = vectordb
else:
    print(f"{YELLOW}Reading your csv..{RESET}")
    loader = CSVLoader(file_path=CSV_PATH, encoding="utf-8-sig")
    document = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=80)
    chunks = splitter.split_documents(document)

    print(f"{YELLOW}Creating vector Database..{RESET}")
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(DB_PATH)

#create retriever
retriever = vector_db.as_retriever(search_kwargs={"k": 4})

print(f"{BRIGHT}{GREEN}Ready!{RESET}\n")

# RAG+ GEMINI FALLBACK
def ask_ai(question):
    print(f"\n{BRIGHT}{CYAN}{DIVIDER}{RESET}")
    print(f"{BRIGHT}{BLUE}Searching in your placement data..{RESET}")
    results = retriever.invoke(question)
    #Combine retrieved content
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
    print(f"{BRIGHT}{WHITE}{DIVIDER}{RESET}")
    print(f"{BRIGHT}{WHITE}You asked: {BRIGHT}{YELLOW}{question}{RESET}")
    print(f"{BRIGHT}{WHITE}{DIVIDER}{RESET}")
    print(f"{BRIGHT}{MAGENTA}Generating response..{RESET}")
    response = llm.invoke(prompt)
    print(f"\n{BRIGHT}{GREEN}>> AI:{RESET}")
    print(f"{BRIGHT}{WHITE}{DIVIDER}{RESET}")
    print(f"{WHITE}{response.content}{RESET}")
    print(f"{BRIGHT}{WHITE}{DIVIDER}{RESET}")
    print(f"{BRIGHT}{CYAN}{DIVIDER}{RESET}")
    return response.content

if __name__ == "__main__":
    while True:
        try:
            question = input(f"{BRIGHT}{MAGENTA}> You:{RESET} ").strip()
        except EOFError:
            print(f"\n{BRIGHT}{YELLOW}Goodbye!{RESET}")
            break
        if question.lower() in ("exit", "quit", "q"):
            print(f"{BRIGHT}{GREEN}Goodbye!{RESET}")
            break
        if not question:
            continue
        ask_ai(question)


    







