import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

MODEL = os.getenv("MODEL", "").strip()
API_KEY = os.getenv("API_KEY", "").strip()
BASE_URL = os.getenv("BASE_URL", "").strip()

if not MODEL:
    raise ValueError("Missing required environment variable: MODEL")

if not API_KEY:
    raise ValueError("Missing required environment variable: API_KEY")

model = ChatGoogleGenerativeAI(
    model=MODEL,
    google_api_key=API_KEY,
)