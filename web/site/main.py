"""The TimeCopilot site, on Render: password, form and results.

It computes nothing: each analysis is sent to the Hugging Face Space of
`web/space`, in the background, and the page asks for its state. Settings, all
in environment variables:

- SITE_PASSWORD: the password of the site, the same as in the Space;
- HF_SPACE: the Space, as "user/name";
- HF_TOKEN: a Hugging Face token that can read it;
- LLM_API_KEY, optional: a key used when the visitor gives none, with
  LLM_PROVIDER (google, openai or anthropic) and LLM_MODEL.
"""

import hashlib
import hmac
import os
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from gradio_client import Client
from markdown_it import MarkdownIt

PASSWORD = os.environ["SITE_PASSWORD"]  # no password, no site
HF_SPACE = os.environ["HF_SPACE"]
HF_TOKEN = os.environ.get("HF_TOKEN") or None
HERE = Path(__file__).parent

COOKIE = "session"
SESSION_SECONDS = 12 * 3600
MAX_FAILURES, FAILURE_WINDOW = 10, 300
"""Wrong passwords accepted, all visitors together, in 5 minutes."""
MAX_BODY = 12_000_000
MAX_ACTIVE = 5
JOB_SECONDS = 2 * 3600
"""How long a result stays readable."""
WAKE_SECONDS = 15 * 60
"""How long to wait for a Space that wakes up or is being rebuilt."""

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
markdown = MarkdownIt("commonmark", {"html": False, "breaks": True}).enable("table")
jobs: dict[str, dict[str, Any]] = {}
failures: deque[float] = deque()


# ---------------------------------------------------------------- password


def sign(expires: int) -> str:
    """A session signed with the password: changing it closes every session."""
    mac = hmac.new(PASSWORD.encode(), f"session:{expires}".encode(), hashlib.sha256)
    return f"{expires}.{mac.hexdigest()}"


def is_open(cookie: str | None) -> bool:
    expires, _, _ = (cookie or "").partition(".")
    if not (expires.isascii() and expires.isdigit()) or int(expires) < time.time():
        return False
    return hmac.compare_digest((cookie or "").encode(), sign(int(expires)).encode())


@app.middleware("http")
async def guard(request: Request, call_next):
    """Everything under /api needs the session, except the login itself."""
    path = request.url.path
    private = path.startswith("/api/") and path != "/api/login"
    if private and not is_open(request.cookies.get(COOKIE)):
        return JSONResponse({"error": "Session fermée."}, status_code=401)
    if request.method == "POST":
        size = request.headers.get("content-length", "")
        if not size.isdigit() or int(size) > MAX_BODY:
            return JSONResponse({"error": "Fichier trop gros."}, status_code=413)
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'"
    )
    return response


@app.post("/api/login")
async def login(request: Request):
    now = time.time()
    while failures and failures[0] < now - FAILURE_WINDOW:
        failures.popleft()
    if len(failures) >= MAX_FAILURES:
        return JSONResponse(
            {"error": "Trop d'essais. Réessaie dans 5 minutes."}, status_code=429
        )
    given = str((await request.json()).get("password", ""))
    if not hmac.compare_digest(given.encode(), PASSWORD.encode()):
        failures.append(now)
        return JSONResponse({"error": "Mot de passe incorrect."}, status_code=401)
    response = JSONResponse({"ok": True})
    response.set_cookie(
        COOKIE,
        sign(int(now) + SESSION_SECONDS),
        max_age=SESSION_SECONDS,
        httponly=True,
        samesite="strict",
        secure="RENDER" in os.environ,  # set by Render, which serves https
    )
    return response


@app.post("/api/logout")
def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(COOKIE)
    return response


# ---------------------------------------------------------------- analyses


def connect() -> Client:
    """A client of the Space, waiting while it wakes up: the first request
    wakes a sleeping Space."""
    deadline = time.time() + WAKE_SECONDS
    while True:
        try:
            return Client(HF_SPACE, token=HF_TOKEN, verbose=False, download_files=False)
        except Exception as error:
            # an invalid state is final: build failed, Space paused
            if "invalid state" in str(error) or time.time() > deadline:
                raise
            time.sleep(10)


def work(job: dict[str, Any], endpoint: str, payload: dict[str, Any]) -> None:
    try:
        client = connect()
        job["state"] = "running"
        call = client.submit(payload, api_name=endpoint)
        while not call.done():
            rank = call.status().rank
            job["state"] = "queued" if rank else "running"
            time.sleep(1)
        result = call.result()
        if result.get("report"):
            result["report_html"] = markdown.render(result["report"])
        if result.get("answer"):
            result["answer_html"] = markdown.render(result["answer"])
        job["result"] = result
    except Exception as error:
        print(f"{endpoint} failed: {type(error).__name__}", flush=True)
        job["result"] = {
            "error": "Le calcul sur Hugging Face ne répond pas "
            f"({type(error).__name__}). Réessaie dans quelques minutes."
        }
    job["state"] = "done"


def start(endpoint: str, payload: dict[str, Any]) -> JSONResponse:
    now = time.time()
    for old in [k for k, j in jobs.items() if j["start"] < now - JOB_SECONDS]:
        del jobs[old]
    if sum(j["state"] != "done" for j in jobs.values()) >= MAX_ACTIVE:
        return JSONResponse(
            {"error": "Trop d'analyses en cours. Réessaie dans un moment."},
            status_code=429,
        )
    if not payload.get("api_key") and os.environ.get("LLM_API_KEY"):
        payload["api_key"] = os.environ["LLM_API_KEY"]
        payload["provider"] = os.environ.get("LLM_PROVIDER", "google")
        payload["model"] = os.environ.get("LLM_MODEL", "gemini-3.1-flash-lite")
    payload["password"] = PASSWORD
    job_id = uuid.uuid4().hex
    job = jobs[job_id] = {"state": "waking", "start": now, "result": None}
    threading.Thread(target=work, args=(job, endpoint, payload), daemon=True).start()
    return JSONResponse({"job": job_id})


@app.get("/api/settings")
def settings():
    return {"site_key": bool(os.environ.get("LLM_API_KEY"))}


@app.post("/api/run")
async def run(request: Request):
    return start("/run", await request.json())


@app.post("/api/ask")
async def ask(request: Request):
    return start("/ask", await request.json())


@app.get("/api/jobs/{job_id}")
def job_state(job_id: str):
    if (job := jobs.get(job_id)) is None:
        return JSONResponse(
            {"error": "Le site a redémarré : relance l'analyse."}, status_code=404
        )
    return {
        "state": job["state"],
        "seconds": round(time.time() - job["start"]),
        "result": job["result"],
    }


# ---------------------------------------------------------------- page


@app.get("/health")
def health():
    return {"ok": True}


STATIC = {"index.html", "app.js", "style.css", "icon.svg"}


@app.get("/{name:path}")
def page(name: str):
    name = name or "index.html"
    if name not in STATIC:
        return JSONResponse({"error": "Page introuvable."}, status_code=404)
    return FileResponse(HERE / "static" / name)
