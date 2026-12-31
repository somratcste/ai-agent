import os

from dotenv import load_dotenv
from crewai import LLM


load_dotenv()

MODEL = os.getenv("MODEL", "").strip()
BASE_URL = os.getenv("BASE_URL", "").strip()
API_KEY = os.getenv("API_KEY", "").strip()


llm = LLM(
    model=MODEL,
    api_key=API_KEY
)


manager_llm = LLM(
    model=MODEL,
    api_key=API_KEY
)