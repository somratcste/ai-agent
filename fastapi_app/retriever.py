import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


load_dotenv()

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "gemini-embedding-001"
).strip()
API_KEY = os.getenv("API_KEY", "").strip()

if not API_KEY:
    raise ValueError("Missing required environment variable: API_KEY")

NOTES_PATH = Path(__file__).resolve().parent / "notes.txt"

loader = TextLoader(
    str(NOTES_PATH),
    encoding="utf-8"
)

documents = loader.load()


splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)


embeddings = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL,
    google_api_key=API_KEY
)


vector_store = FAISS.from_documents(
    chunks,
    embeddings
)


retriever = vector_store.as_retriever()