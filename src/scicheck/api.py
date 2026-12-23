"""The web service.

    POST /find        search only: the funnel and the ranked core sentences. No model, no key needed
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
from typing import Any, Collection, Dict, List, Literal, Optional, Set, Tuple

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .agent import MAX_PAPERS, PAPERS_PER_SEARCH, check_claim, check_papers
from .answer import Answer
from .config import load_settings
from .core import SHOW, CoreFinder, closest, pick
from .corpus import Document, one_line, split_sentences
from .guard import DailyBudget, RateLimiter, env_int
from .llm_client import LLMClient
from .pipeline import CANDIDATES, Pipeline
from .ui import PAGE

MAX_BODY = 128 * 1024
MAX_SENTENCES = 200          # in one own paper; every sentence costs computing time. Normal text of 6,000 characters has about 50
log = logging.getLogger("scicheck")
DEMO_RUNS = Path(__file__).with_name("demo_runs.json")

# ---------------------------------------------------------------- what a request may contain


class Paper(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")      # blank text counts as empty
    title: str = Field("", max_length=300)
    text: str = Field(min_length=1, max_length=6000, description="abstract or a short text")


class SentenceId(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str = Field(min_length=1, max_length=200)
    number: int = Field(ge=1, le=10_000, description="sentence number in the paper, from 1")


class VerifyRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")      # "paper" instead of "papers" is an error
    claim: str = Field(min_length=3, max_length=1000)
    papers: Optional[List[Paper]] = Field(None, min_length=1, max_length=MAX_PAPERS,
                                          description="your own papers; if given, the library is not used")
    hide: List[SentenceId] = Field(default_factory=list, max_length=50,
                                   description="sentences that must not be used: does the verdict change without them?")

    def hidden(self) -> Set[Tuple[str, int]]:
        return {(s.doc_id, s.number) for s in self.hide}


class FindRequest(VerifyRequest):
    mode: Literal["learned", "both", "words", "meaning"] = Field(
        "learned", description="how sentences are ranked: learned weights, or words and meaning without learning")


# ---------------------------------------------------------------- the service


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
        app.state.finder = CoreFinder(app.state.library)
        app.state.by_id = {d.doc_id: d for d in app.state.library.docs}
        yield

    app = FastAPI(title="SciCheck", version=__version__, lifespan=start,
                  description="Find the one sentence that supports or contradicts a claim, and show why it was chosen.")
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
            return JSONResponse({"detail": "The request has an unknown field. Use 'claim', 'papers' with 'title' and 'text', "
                                           "'hide' with 'doc_id' and 'number', and in /find also 'mode'."}, 422)
        where = " ".join(str(x) for x in first["loc"] if x != "body")
        return JSONResponse({"detail": f"Please check '{where or 'request'}': {first['msg']}."}, 422)

    def count_visitor(request: Request) -> None:
        """Both POST addresses share one limit. A search costs no model call, but it costs computing time."""
        # Behind an AWS function address the visitor is the address AWS passes on to the web server.
        if not limiter.allow(request.client.host if request.client else "unknown"):
            raise HTTPException(429, "Too many requests. Please wait a minute.", headers={"Retry-After": "60"})

    @app.post("/find")
    def find(req: FindRequest, request: Request) -> dict:
        count_visitor(request)
        state = request.app.state
        found = find_core(one_line(req.claim), state.library, state.finder,
                          own_papers(req.papers) if req.papers else None, req.hidden(), req.mode)
        log.info(json.dumps({"event": "find", "id": request.state.id, "own_papers": len(req.papers or []),
                             "mode": req.mode, "sentences": found["funnel"]["sentences"], "best": found["best"],
                             "above_floor": found["above_floor"]}))
        return found

    @app.post("/verify")
    def verify(req: VerifyRequest, request: Request) -> dict:
        count_visitor(request)
        claim, state = one_line(req.claim), request.app.state
        client = LLMClient(state.settings, take=budget.take)
        if req.papers:
            papers = own_papers(req.papers)
            answer: Answer = check_papers(claim, papers, client, hide=req.hidden(), finder=state.finder)
            by_id = {d.doc_id: d for d in papers}
        else:
            answer = check_claim(claim, state.library, client, hide=req.hidden(), finder=state.finder)
            by_id = state.by_id
        log.info(json.dumps({"event": "check", "id": request.state.id, "own_papers": len(req.papers or []), "status": answer.status,
                             "label": answer.label, "calls": answer.calls, "tokens": answer.tokens,
                             "seconds": answer.seconds}))
        return with_abstracts(answer.to_dict(), by_id)

    @app.get("/health")
    async def health(request: Request) -> dict:
        settings, docs = request.app.state.settings, request.app.state.library.docs
        return {"status": "ok", "version": __version__, "papers": len(docs),
                "library": docs[0].source or "own library",
                "model": settings.model if settings.available else None,
                "calls_today": budget.used, "calls_per_day": budget.limit}

    @app.get("/demo-runs")
    async def demo_runs(request: Request) -> list:
        runs = json.loads(DEMO_RUNS.read_text(encoding="utf-8")) if DEMO_RUNS.exists() else []
        # A recording of version 1 has no board. This page would say wrong things about it, so it is left out.
        return [{**run, "answer": with_abstracts(run["answer"], request.app.state.by_id)} for run in runs if "board" in run["answer"]]

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def page() -> str:
        return PAGE

    return app


# ---------------------------------------------------------------- helpers


def own_papers(papers: List[Paper]) -> List[Document]:
    """The same text twice is one paper: a copy is no second opinion. The first title stays, and the ids have no gaps."""
    titles: Dict[Tuple[str, ...], str] = {}
    for i, p in enumerate(papers, 1):
        sentences = tuple(split_sentences(p.text))
        if len(sentences) > MAX_SENTENCES:
            raise HTTPException(422, f"Paper {i} has too many very short sentences ({MAX_SENTENCES} at most).")
        titles.setdefault(sentences, one_line(p.title) or f"Paper {i}")
    return [Document(f"own-{k}", title, sentences, "own") for k, (sentences, title) in enumerate(titles.items(), 1)]


def find_core(claim: str, library: Pipeline, finder: CoreFinder, papers: Optional[List[Document]] = None,
              hide: Collection[Tuple[str, int]] = (), mode: str = "learned") -> Dict[str, Any]:
    """The search half of a check: which sentences would the model get to see, and why these?

    The same steps as the first look of the agent, so the page can show them before the model answers.
    """
    if papers is None:
        merged = library.rank(claim, 2 * CANDIDATES)       # both searches together; papers found twice count once
        read = [library.docs[i] for i, _ in merged[:PAPERS_PER_SEARCH]]
        in_library, candidates, places = len(library.docs), len(merged), SHOW
    else:
        read = papers
        in_library = candidates = len(papers)
        places = max(SHOW, len(papers))                    # every own paper keeps its place
    ranked = [c for c in finder.rank(claim, read, mode, found=papers is None) if c.key not in hide]
    picked = pick(ranked, places)
    shown, near = {c.key for c in picked}, closest(picked)      # the agent, too, compares only the shown sentences with the floor
    return {
        "claim": claim, "mode": mode,
        "funnel": {"papers": in_library, "candidates": candidates, "read": len(read),
                   "sentences": len(ranked), "shown": len(shown)},
        "best": ranked[0].score if ranked else 0.0,
        # Two different scales: "best" is a core score, "closest" is the closeness of the nearest shown sentence.
        # Only "closest" is compared with the floor. Below it no sentence is about the claim, and the model is not asked.
        "closest": near, "floor": finder.floor, "above_floor": near >= finder.floor,
        "sentences": [{"rank": k, "doc_id": c.doc.doc_id, "title": c.doc.title, "number": c.n, "text": c.text,
                       "score": c.score, "shown": c.key in shown, "signals": c.signals, "parts": c.parts}
                      for k, c in enumerate(ranked, 1)],
        "papers": [{"doc_id": d.doc_id, "title": d.title} for d in read],
        "abstracts": {d.doc_id: list(d.sentences) for d in read},
    }


def with_abstracts(answer: Dict[str, Any], by_id: Dict[str, Document]) -> Dict[str, Any]:
    """Add the full texts for the person who reads the page. They are added after the check: the model never gets them."""
    ids = [p["doc_id"] for p in answer.get("papers_read") or []] + [s["doc_id"] for s in answer.get("board") or []]
    texts = {i: list(by_id[i].sentences) for i in dict.fromkeys(ids) if i in by_id}
    return {**answer, "abstracts": {**(answer.get("abstracts") or {}), **texts}}      # a recording can bring its own texts


app = create_app()
