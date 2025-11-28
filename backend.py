# backend.py
import os
import shutil
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Depends
from pydantic import BaseModel
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from fastapi.concurrency import run_in_threadpool

load_dotenv()

# ------------------------
# CONFIG
# ------------------------
PERSIST_DIR = "db/chroma_db"
DOCS_DIR = "docs"
SERVICE_API_KEY = os.getenv("SERVICE_API_KEY")  # set this in .env
# Ensure provider keys (voyage/openrouter/etc.) are also in .env as before:
# VOYAGE_API_KEY, OPENROUTER_API_KEY

# ------------------------
# SIMPLE API KEY DEPENDENCY
# ------------------------
def require_api_key(x_api_key: str = Header(...)):
    if SERVICE_API_KEY is None:
        raise HTTPException(status_code=500, detail="Service API key not configured on server.")
    if x_api_key != SERVICE_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return True

# ------------------------
# EMBEDDINGS CLASS (Voyage or whatever you use)
# (kept synchronous because langchain-chroma expects sync)
# ------------------------
class VoyageEmbeddingsAPI(Embeddings):
    API_URL = "https://api.voyageai.com/v1/embeddings"
    MODEL = "voyage-lite-01"

    def __init__(self):
        self.api_key = os.getenv("VOYAGE_API_KEY")
        if not self.api_key:
            raise ValueError("VOYAGE_API_KEY missing in .env")

    def embed_query(self, text: str):
        import requests
        r = requests.post(
            self.API_URL,
            json={"model": self.MODEL, "input": text},
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        data = r.json()
        return data["data"][0]["embedding"]

    def embed_documents(self, texts):
        import requests
        r = requests.post(
            self.API_URL,
            json={"model": self.MODEL, "input": texts},
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        data = r.json()
        return [d["embedding"] for d in data["data"]]

# ------------------------
# LLM loader function (kept sync; we will run it in threadpool)
# Replace with your preferred LLM client if needed
# ------------------------
from langchain_openai import ChatOpenAI

def get_llm():
    api_key = os.getenv("OPENROUTER_API_KEY")  # or GROQ/DEEPSEEK/etc.
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY missing in .env")
    return ChatOpenAI(
        model="meta-llama/llama-3.1-70b-instruct",
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.2
    )

# ------------------------
# Vectorstore utils
# ------------------------
def load_documents(docs_path=DOCS_DIR):
    if not os.path.exists(docs_path):
        raise FileNotFoundError("docs folder missing")
    loader = DirectoryLoader(path=docs_path, glob="*.txt", loader_cls=TextLoader)
    docs = loader.load()
    return docs

def split_docs(documents, chunk_size=800, chunk_overlap=150):
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return splitter.split_documents(documents)

def create_vectorstore():
    docs = load_documents()
    chunks = split_docs(docs)
    embeddings = VoyageEmbeddingsAPI()
    vectorstore = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=PERSIST_DIR)
    return vectorstore

def load_vectorstore():
    embeddings = VoyageEmbeddingsAPI()
    return Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

# ------------------------
# FastAPI app + models
# ------------------------
app = FastAPI(title="RAG Backend (secured)")

class Query(BaseModel):
    query: str

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/reload-db", dependencies=[Depends(require_api_key)])
async def reload_db():
    # run blocking IO in threadpool
    if os.path.exists(PERSIST_DIR):
        shutil.rmtree(PERSIST_DIR)
    await run_in_threadpool(create_vectorstore)
    return {"message": "Vector DB rebuilt successfully"}

@app.post("/ask", dependencies=[Depends(require_api_key)])
async def ask(q: Query):
    # Load DB (sync) but run similarity_search in threadpool
    db = await run_in_threadpool(load_vectorstore)
    # similarity_search is blocking - call in threadpool
    docs = await run_in_threadpool(db.similarity_search, q.query,  k=4)

    if not docs:
        return {"answer": "No context found for this question."}

    context = "\n\n---\n\n".join([f"Source: {d.metadata.get('source')}\n{d.page_content}" for d in docs])

    prompt = f"""Answer using ONLY the context below.
If answer not found, say "I don't know based on the documents."

### CONTEXT:
{context}

### QUESTION:
{q.query}

### ANSWER:
"""

    # LLM call is blocking (langchain ChatOpenAI); run in threadpool
    llm = get_llm()
    llm_result = await run_in_threadpool(llm.invoke, prompt)
    answer_text = getattr(llm_result, "content", None) or str(llm_result)

    return {"answer": answer_text}
