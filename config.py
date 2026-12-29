import os

from dotenv import load_dotenv


load_dotenv()


def get_env(name):

    value = os.getenv(name)

    if value is None or not value.strip():
        raise ValueError(
            f"Missing required environment variable in .env: {name}"
        )

    return value.strip()


MODEL = get_env("MODEL")
BASE_URL = get_env("BASE_URL")
API_KEY = get_env("API_KEY")

MAX_REVISIONS = int(get_env("MAX_REVISIONS"))
MAX_RETRIES = int(get_env("MAX_RETRIES"))
TIMEOUT = int(get_env("TIMEOUT"))