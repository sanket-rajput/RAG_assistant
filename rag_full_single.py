import os
import requests
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
# from langchain_openai import ChatOpenAI   # OpenRouter uses OpenAI-compatible format

# Load .env (must contain OPENROUTER_API_KEY + VOYAGE_API_KEY)
load_dotenv()


# ======================================================
# A) Voyage AI Embeddings (fast, free, stable)
# ======================================================
class VoyageEmbeddingsAPI(Embeddings):
    API_URL = "https://api.voyageai.com/v1/embeddings"
    MODEL = "voyage-lite-02"   # free embedding model

    def __init__(self):
        self.api_key = os.getenv("VOYAGE_API_KEY")
        if not self.api_key:
            raise ValueError("❌ Missing VOYAGE_API_KEY in .env")

    def embed_query(self, text: str):
        response = requests.post(
            self.API_URL,
            json={"model": self.MODEL, "input": text},
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        data = response.json()

        if "data" not in data:
            print("\n❌ Voyage Embedding Error:", data)
            raise ValueError("Embedding failed")

        return data["data"][0]["embedding"]

    def embed_documents(self, texts):
        response = requests.post(
            self.API_URL,
            json={"model": self.MODEL, "input": texts},
            headers={"Authorization": f"Bearer {self.api_key}"}
        )
        data = response.json()

        if "data" not in data:
            print("\n❌ Voyage Embedding Error:", data)
            raise ValueError("Embedding failed")

        return [item["embedding"] for item in data["data"]]


# ======================================================
# B) OpenRouter LLM Loader
# ======================================================
def get_llm():
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("❌ Missing OPENROUTER_API_KEY in .env")

    return ChatOpenAI(
        model="meta-llama/llama-3.1-70b-instruct",
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0.2
    )


# ======================================================
# C) Document loading + splitting + vector store
# ======================================================
PERSIST_DIR = "db/chroma_db"


def load_documents(docs_path="docs"):
    if not os.path.exists(docs_path):
        raise FileNotFoundError("❌ 'docs' folder missing.")

    loader = DirectoryLoader(path=docs_path, glob="*.txt", loader_cls=TextLoader)
    docs = loader.load()

    if not docs:
        raise RuntimeError("❌ No .txt files found in docs folder.")

    print(f"📄 Loaded {len(docs)} raw documents.")
    return docs


def split_docs(documents, chunk_size=800, chunk_overlap=150):
    splitter = CharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)
    print(f"✂️ Created {len(chunks)} chunks.")
    return chunks


def create_vectorstore():
    print("📂 Loading documents...")
    docs = load_documents()

    print("🔪 Splitting documents...")
    chunks = split_docs(docs)

    print("🧠 Creating embeddings + saving to Chroma...")
    embeddings = VoyageEmbeddingsAPI()

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )

    print(f"💾 Chroma DB created at: {PERSIST_DIR}")
    return vectorstore


# ======================================================
# D) Load existing Chroma DB
# ======================================================
def load_vectorstore():
    embeddings = VoyageEmbeddingsAPI()
    return Chroma(
        persist_directory=PERSIST_DIR,
        embedding_function=embeddings
    )


# ======================================================
# E) RAG Query Function
# ======================================================
def answer_query(question, k=4):
    db = load_vectorstore()
    docs = db.similarity_search(question, k=k)

    if not docs:
        return "No context found for this question."

    context = "\n\n---\n\n".join(
        [f"Source: {d.metadata.get('source')}\n{d.page_content}" for d in docs]
    )

    prompt = f"""
Answer using ONLY the context below.
If answer not found, say:
"I don't know based on the documents."

### CONTEXT:
{context}

### QUESTION:
{question}

### ANSWER:
"""

    llm = get_llm()
    response = llm.invoke(prompt)
    return response.content


# ======================================================
# F) MAIN
# ======================================================
if __name__ == "__main__":
    print("\n🚀 FULL RAG PIPELINE (OpenRouter + VoyageAI + Chroma)\n")

    if not os.path.exists(PERSIST_DIR):
        print("📦 No vector DB — creating new one!")
        create_vectorstore()
    else:
        print("✔ Found existing vector DB — using it.")

    print("\n🤖 Testing RAG Query...\n")
    question = "What is InC?"

    print("\n================== ANSWER ==================\n")
    print(answer_query(question))



