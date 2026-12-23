"""FastAPI 服务：把核查流程包成 HTTP 接口。

    uvicorn scicheck.api:app --port 8000        # 或者 make serve
    打开 http://127.0.0.1:8000/docs 可以直接在网页上试接口

接口：
    GET  /health              服务状态：论文库大小、检索方式、是否接了大模型
    POST /verify              核查一句说法，返回判定 + 证据句 + 候选论文（可选带 trace）
    GET  /documents/{doc_id}  取一篇论文的标题和全部句子（点开看原文用）
    GET  /                    演示网页（调 POST /verify，展示判定、证据句、检索分数和 trace）
    GET  /metrics             Prometheus 文本格式的指标：请求数、判定分布、延迟、LLM 调用与 token

上线相关的保护（见 guard.py）：/verify 按客户端限流；LLM 每日调用预算用完后
自动退回规则判定；可选 Bearer token；每个请求带 X-Request-ID 并写一行 JSON 日志。

论文库和索引只在启动时建一次（lifespan），之后每个请求复用。
环境变量：
    SCICHECK_CORPUS     论文库路径，默认 data/corpus.jsonl
    SCICHECK_RETRIEVER  auto / dense / hash（见 pipeline.py）
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import PROJECT_ROOT, load_settings
from .guard import (SECURITY_HEADERS, DailyBudget, Metrics, RateLimiter, client_key,
                    default_budget, default_rate_limiter, token_ok)
from .pipeline import Pipeline
from .trace import Trace
from .ui import PAGE

log = logging.getLogger("scicheck.api")
if not log.handlers:                      # 一行一条 JSON，直接写 stderr，方便容器日志采集
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(_h)
    log.setLevel(os.environ.get("SCICHECK_LOG_LEVEL", "INFO").upper())
    log.propagate = False

DEFAULT_CORPUS = PROJECT_ROOT / "data" / "corpus.jsonl"


class VerifyRequest(BaseModel):
    """POST /verify 的请求体。"""

    claim: str = Field(..., min_length=1, max_length=1000, description="要核查的说法")
    top_k: int = Field(5, ge=1, le=20, description="保留前几篇候选论文")
    judge: Literal["auto", "rules", "llm", "agent"] = Field(
        "auto", description="auto：配了 key 就用多轮 agent，否则规则；agent：多轮 agent；"
                            "llm：固定流程，判断一次；rules：只用规则")
    include_trace: bool = Field(False, description="是否返回每一步的运行轨迹")


def create_app(pipeline: Optional[Pipeline] = None,
               rate_limiter: Optional[RateLimiter] = None,
               budget: Optional[DailyBudget] = None) -> FastAPI:
    """建 FastAPI 应用。

    参数：
        pipeline      测试时可以直接传一个建好的 Pipeline；不传就在启动时按环境变量加载
        rate_limiter  /verify 的限流器；不传按 SCICHECK_RATE_LIMIT 建（默认每分钟 30 次）
        budget        LLM 每日调用预算；不传按 SCICHECK_LLM_DAILY_BUDGET 建（默认 500 次）
    """
    limiter = rate_limiter or default_rate_limiter()
    llm_budget = budget or default_budget()
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if pipeline is not None:
            app.state.pipeline = pipeline
        else:
            corpus = Path(os.environ.get("SCICHECK_CORPUS") or DEFAULT_CORPUS)
            if not corpus.exists():
                raise RuntimeError(f"corpus not found: {corpus}")
            app.state.pipeline = Pipeline.load(corpus)
        yield

    app = FastAPI(
        title="SciCheck",
        description="Evidence-grounded scientific claim verification: "
                    "every verdict cites a sentence in a source paper, or abstains.",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.metrics = metrics
    app.state.budget = llm_budget

    @app.middleware("http")
    async def observe(request: Request, call_next):
        """每个请求：分配 request id、计时、写一行 JSON 日志、加安全响应头。"""
        rid = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex[:16]
        request.state.request_id = rid
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            metrics.inc("scicheck_http_requests_total", path=request.url.path, status="500")
            log.exception(json.dumps({"event": "unhandled_error", "request_id": rid,
                                      "path": request.url.path}))
            response = JSONResponse({"detail": "internal error", "request_id": rid},
                                    status_code=500)
        else:
            route = request.scope.get("route")
            path = getattr(route, "path", None) or "unmatched"
            metrics.inc("scicheck_http_requests_total", path=path,
                        status=str(response.status_code))
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        response.headers["X-Request-ID"] = rid
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        log.info(json.dumps({"event": "request", "request_id": rid,
                             "method": request.method, "path": request.url.path,
                             "status": response.status_code, "ms": elapsed_ms}))
        return response

    def _guard(request: Request) -> None:
        """/verify 和 /api 共用：先验 token，再限流。"""
        if not token_ok(request.headers):
            raise HTTPException(status_code=401, detail="missing or invalid bearer token")
        peer = request.client.host if request.client else None
        allowed, retry_after = limiter.check(client_key(request.headers, peer))
        if not allowed:
            metrics.inc("scicheck_rate_limited_total")
            raise HTTPException(status_code=429, detail="rate limit exceeded, slow down",
                                headers={"Retry-After": str(retry_after)})

    def _run(p: Pipeline, claim: str, top_k: int, judge: str, include_trace: bool,
             request: Request) -> Dict[str, Any]:
        settings = load_settings()
        budget_note = ""
        if judge != "rules" and settings.available and not llm_budget.has_room():
            judge = "rules"                      # 预算用完：降级到规则判定，而不是报错
            budget_note = "Daily LLM budget reached; answered by the offline rule verifier."
            metrics.inc("scicheck_llm_budget_fallback_total")
        uses_llm = judge != "rules" and settings.available
        trace = Trace(project="scicheck", mode=("llm" if judge == "llm" else "agent") if uses_llm else "rules")
        started = time.perf_counter()
        ans = p.answer(claim, top_k=top_k, judge_mode=judge, settings=settings, trace=trace)
        elapsed = time.perf_counter() - started
        body = ans.to_dict()
        body.pop("trace", None)
        body["latency_ms"] = round(elapsed * 1000, 1)
        body["usage"] = dict(trace.usage)
        body["request_id"] = request.state.request_id
        if budget_note:
            body["budget_note"] = budget_note
        if include_trace:
            body["trace"] = trace.to_dict()
        calls = int(trace.usage.get("calls", 0))
        llm_budget.spend(calls)
        metrics.observe_latency(elapsed)
        metrics.inc("scicheck_verdicts_total", label=body["verdict"]["label"],
                    mode=str(body.get("mode", "rules")))
        metrics.inc("scicheck_llm_calls_total", calls)
        metrics.inc("scicheck_llm_tokens_total", int(trace.usage.get("total_tokens", 0)))
        log.info(json.dumps({"event": "verify", "request_id": request.state.request_id,
                             "label": body["verdict"]["label"], "mode": body.get("mode"),
                             "ms": body["latency_ms"], "llm_calls": calls,
                             "tokens": int(trace.usage.get("total_tokens", 0)),
                             "claim_chars": len(claim)}))
        return body

    def _pipeline(request: Request) -> Pipeline:
        return request.app.state.pipeline

    @app.get("/health")
    def health(request: Request) -> Dict[str, Any]:
        p = _pipeline(request)
        settings = load_settings()
        return {
            "status": "ok",
            "version": __version__,
            "documents": len(p.docs),
            "sentences": len(p.sent_texts),
            "retriever": p.retriever_info(),
            "llm": {
                "available": settings.available,
                "provider": settings.provider if settings.available else None,
                "model": settings.model if settings.available else None,
                "daily_budget": llm_budget.limit,
                "calls_today": llm_budget.used,
            },
            "rate_limit_per_minute": limiter.limit,
        }

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics_endpoint() -> str:
        return metrics.render()

    @app.post("/verify")
    def verify(req: VerifyRequest, request: Request) -> Dict[str, Any]:
        claim = req.claim.strip()
        if not claim:
            raise HTTPException(status_code=422, detail="claim must not be blank")
        _guard(request)
        return _run(_pipeline(request), claim, req.top_k, req.judge, req.include_trace, request)

    @app.get("/documents/{doc_id}")
    def document(doc_id: str, request: Request) -> Dict[str, Any]:
        p = _pipeline(request)
        doc = p.doc_by_id(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"unknown doc_id: {doc_id}")
        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "source": doc.source,
            "year": doc.year,
            "sentences": [{"sid": i, "sentence_no": i + 1, "text": s}
                          for i, s in enumerate(doc.sentences)],
        }

    # ---- 演示网页；/api 是旧版页面用的 GET 接口，保留兼容 ----
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return PAGE

    @app.get("/api", include_in_schema=False)
    def legacy_api(claim: str, request: Request) -> Dict[str, Any]:
        claim = claim.strip()
        if not claim:
            raise HTTPException(status_code=400, detail="claim must not be blank")
        if len(claim) > 1000:
            raise HTTPException(status_code=422, detail="claim too long (max 1000 chars)")
        _guard(request)
        return _run(_pipeline(request), claim, 5, "auto", False, request)

    return app


app = create_app()
