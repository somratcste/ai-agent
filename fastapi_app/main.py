import asyncio
import logging
import os
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException, Request
from tenacity import retry, stop_after_attempt, wait_exponential

from fastapi_app.agent import create_agent_instance
from fastapi_app.model import API_KEY, BASE_URL, MODEL
from fastapi_app.schemas import ChatRequest, ChatResponse


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s"
)

logger = logging.getLogger("ai_agent")


REQUEST_LIMIT = 10
WINDOW_SECONDS = 60
AGENT_TIMEOUT = int(os.getenv("TIMEOUT", "60"))

request_times = defaultdict(deque)
agent_lock = asyncio.Lock()


def check_rate_limit(client_id: str) -> bool:
    now = time.time()

    times = request_times[client_id]

    while times and now - times[0] > WINDOW_SECONDS:
        times.popleft()

    if len(times) >= REQUEST_LIMIT:
        return False

    times.append(now)

    return True


def extract_answer(content) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "".join(parts)

    return str(content)


async def get_agent(app: FastAPI):
    agent_instance = getattr(app.state, "agent", None)
    if agent_instance is not None:
        return agent_instance

    async with agent_lock:
        agent_instance = getattr(app.state, "agent", None)
        if agent_instance is None:
            agent_instance = await create_agent_instance()
            app.state.agent = agent_instance
        return agent_instance


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(
        multiplier=1,
        min=1,
        max=4
    )
)
async def run_agent(agent_instance, message: str):
    return await agent_instance.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": message
                }
            ]
        }
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("application_starting model=%s", MODEL)

    app.state.agent = await create_agent_instance()

    yield

    logger.info("application_shutting_down")


app = FastAPI(
    title="AI Agent API",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
async def health():
    return {
        "status": "ok"
    }


@app.get("/ready")
async def ready():
    if not MODEL or not API_KEY or not BASE_URL:
        return {
            "status": "not_ready"
        }

    if getattr(app.state, "agent", None) is None:
        return {
            "status": "not_ready"
        }

    try:
        async with httpx.AsyncClient() as http_client:
            response = await http_client.get(
                f"{BASE_URL.rstrip('/')}/models",
                headers={"Authorization": f"Bearer {API_KEY}"},
                timeout=5.0
            )

        if response.status_code == 200:
            return {
                "status": "ready"
            }

        return {
            "status": "not_ready"
        }

    except Exception:
        return {
            "status": "not_ready"
        }


@app.post(
    "/chat",
    response_model=ChatResponse
)
async def chat(
    request: Request,
    body: ChatRequest
):
    request_id = str(uuid.uuid4())

    client_id = request.client.host if request.client else "unknown"

    if not check_rate_limit(client_id):
        logger.warning(
            "rate_limit_exceeded request_id=%s client=%s",
            request_id,
            client_id
        )

        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded"
        )

    start_time = time.perf_counter()

    logger.info(
        "request_started request_id=%s",
        request_id
    )

    try:
        agent_instance = await get_agent(request.app)

        result = await asyncio.wait_for(
            run_agent(agent_instance, body.message),
            timeout=AGENT_TIMEOUT
        )

        answer = extract_answer(result["messages"][-1].content)

        duration = time.perf_counter() - start_time

        logger.info(
            "request_completed request_id=%s duration=%.2fs",
            request_id,
            duration
        )

        return ChatResponse(
            answer=answer
        )

    except asyncio.TimeoutError:
        logger.error(
            "request_timeout request_id=%s",
            request_id
        )

        raise HTTPException(
            status_code=504,
            detail="Agent request timed out"
        )

    except Exception:
        logger.exception(
            "agent_failed request_id=%s",
            request_id
        )

        raise HTTPException(
            status_code=500,
            detail="Agent execution failed"
        )