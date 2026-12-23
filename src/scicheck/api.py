"""The web service.

    POST /verify      check one claim, against the library or against papers sent with the request
    GET  /health      is the service ready, and which library does it use
    GET  /demo-runs   recorded real checks, so the page also works without a model key
    GET  /            the page

Nothing a visitor sends is stored or written to the log.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .agent import MAX_PAPERS, check_claim, check_papers
from .answer import Answer
from .config import load_settings
from .corpus import Document, one_line, split_sentences
from .guard import DailyBudget, RateLimiter, env_int
from .llm_client import LLMClient
from .pipeline import Pipeline
from .ui import PAGE

MAX_BODY = 128 * 1024
log = logging.getLogger("scicheck")
DEMO_RUNS = Path(__file__).with_name("demo_runs.json")


class Paper(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")      # blank text counts as empty
    title: str = Field("", max_length=300)
    text: str = Field(min_length=1, max_length=6000, description="abstract or a short text")


class VerifyRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")      # "paper" instead of "papers" is an error
    claim: str = Field(min_length=3, max_length=1000)
    papers: Optional[List[Paper]] = Field(None, min_length=1, max_length=MAX_PAPERS,
                                          description="your own papers; if given, the library is not used")


def create_app(library: Optional[Pipeline] = None, rate_limit: Optional[int] = None,
               daily_calls: Optional[int] = None) -> FastAPI:
    limiter = RateLimiter(env_int("SCICHECK_RATE_LIMIT", 30) if rate_limit is None else rate_limit)
    budget = DailyBudget(env_int("SCICHECK_LLM_DAILY_BUDGET", 500) if daily_calls is None else daily_calls)

    @asynccontextmanager
    async def start(app: FastAPI):
        logging.basicConfig(level=logging.INFO, format="%(message)s")
        app.state.settings = load_settings()          # a wrong setting stops the start with a clear message
        app.state.library = library or Pipeline.load()
        app.state.library.dense.load_model()          # load now, not during the first request
        yield

    app = FastAPI(title="SciCheck", version=__version__, lifespan=start,
                  description="Check a scientific claim against papers. Every verdict shows its source sentence.")
    app.state.budget = budget

    @app.middleware("http")
    async def every_request(request: Request, call_next):
        started, rid = time.perf_counter(), uuid.uuid4().hex[:12]
        request.state.id = rid
        size = request.headers.get("content-length", "")
        if request.method == "POST" and (not size.isdigit() or "transfer-encoding" in request.headers):
            response = JSONResponse({"detail": "The request needs a content-length."}, 411)
        elif request.method == "POST" and int(size) > MAX_BODY:
            response = JSONResponse({"detail": "The request is too large (128 KB at most)."}, 413)
        else:
            try:
                response = await call_next(request)
            except Exception as e:
                log.error(json.dumps({"event": "error", "id": rid, "type": type(e).__name__}))
                response = JSONResponse({"detail": f"Internal error, id {rid}."}, 500)
        response.headers.update({"X-Request-ID": rid, "X-Content-Type-Options": "nosniff",
                                 "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer"})
        route = request.scope.get("route")            # the address of an unknown page could contain visitor text
        log.info(json.dumps({"event": "request", "id": rid, "path": route.path if route else "unknown",
                             "status": response.status_code,
                             "ms": round((time.perf_counter() - started) * 1000)}))
        return response

    @app.exception_handler(RequestValidationError)
    async def bad_input(_: Request, error: RequestValidationError):
        """One plain sentence. It never repeats what the visitor sent."""
        first = error.errors()[0]
        if first["type"] == "extra_forbidden":
            return JSONResponse({"detail": "The request has an unknown field. Use 'claim' and 'papers' with 'title' and 'text'."}, 422)
        where = " ".join(str(x) for x in first["loc"] if x != "body")
        return JSONResponse({"detail": f"Please check '{where or 'request'}': {first['msg']}."}, 422)

    @app.post("/verify")
    def verify(req: VerifyRequest, request: Request) -> dict:
        claim = one_line(req.claim)
        # Behind an AWS function address the visitor is the address AWS passes on to the web server.
        if not limiter.allow(request.client.host if request.client else "unknown"):
            raise HTTPException(429, "Too many requests. Please wait a minute.")
        client = LLMClient(request.app.state.settings, take=budget.take)
        if req.papers:
            answer: Answer = check_papers(claim, own_papers(req.papers), client)
        else:
            answer = check_claim(claim, request.app.state.library, client)
        log.info(json.dumps({"event": "check", "id": request.state.id, "own_papers": len(req.papers or []), "status": answer.status,
                             "label": answer.label, "calls": answer.calls, "tokens": answer.tokens,
                             "seconds": answer.seconds}))
        return answer.to_dict()

    @app.get("/health")
    async def health(request: Request) -> dict:
        settings, docs = request.app.state.settings, request.app.state.library.docs
        return {"status": "ok", "version": __version__, "papers": len(docs),
                "library": docs[0].source or "own library",
                "model": settings.model if settings.available else None,
                "calls_today": budget.used, "calls_per_day": budget.limit}

    @app.get("/demo-runs")
    async def demo_runs() -> list:
        return json.loads(DEMO_RUNS.read_text(encoding="utf-8")) if DEMO_RUNS.exists() else []

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def page() -> str:
        return PAGE

    return app


def own_papers(papers: List[Paper]) -> List[Document]:
    return [Document(f"own-{i}", one_line(p.title) or f"Paper {i}", tuple(split_sentences(p.text)), "own")
            for i, p in enumerate(papers, 1)]


app = create_app()
