import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI


load_dotenv()

MODEL = os.getenv("MODEL", "").strip()
API_KEY = os.getenv("API_KEY", "").strip()

model = ChatGoogleGenerativeAI(
    model=MODEL,
    google_api_key=API_KEY,
)