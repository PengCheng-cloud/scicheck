"""FastAPI 服务：把核查流程包成 HTTP 接口。

    uvicorn scicheck.api:app --port 8000        # 或者 make serve
    打开 http://127.0.0.1:8000/docs 可以直接在网页上试接口

接口：
    GET  /health              服务状态：论文库大小、检索方式、是否接了大模型
    POST /verify              核查一句说法，返回判定 + 证据句 + 候选论文（可选带 trace）
    GET  /documents/{doc_id}  取一篇论文的标题和全部句子（点开看原文用）
    GET  /                    原来的极简网页（内部调 /api）

论文库和索引只在启动时建一次（lifespan），之后每个请求复用。
环境变量：
    SCICHECK_CORPUS     论文库路径，默认 data/corpus.jsonl
    SCICHECK_RETRIEVER  auto / dense / hash（见 pipeline.py）
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .config import PROJECT_ROOT, load_settings
from .pipeline import Pipeline
from .trace import Trace
from .web import PAGE

DEFAULT_CORPUS = PROJECT_ROOT / "data" / "corpus.jsonl"


class VerifyRequest(BaseModel):
    """POST /verify 的请求体。"""

    claim: str = Field(..., min_length=1, max_length=1000, description="要核查的说法")
    top_k: int = Field(5, ge=1, le=20, description="保留前几篇候选论文")
    judge: Literal["auto", "rules", "llm"] = Field(
        "auto", description="auto：配了 key 就用大模型，否则规则；rules：强制规则；llm：强制大模型")
    include_trace: bool = Field(False, description="是否返回每一步的运行轨迹")


def create_app(pipeline: Optional[Pipeline] = None) -> FastAPI:
    """建 FastAPI 应用。

    参数 pipeline：测试时可以直接传一个建好的 Pipeline；不传就在启动时按环境变量加载。
    """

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
        version="0.2.0",
        lifespan=lifespan,
    )

    def _pipeline(request: Request) -> Pipeline:
        return request.app.state.pipeline

    @app.get("/health")
    def health(request: Request) -> Dict[str, Any]:
        p = _pipeline(request)
        settings = load_settings()
        return {
            "status": "ok",
            "documents": len(p.docs),
            "sentences": len(p.sent_texts),
            "retriever": p.retriever_info(),
            "llm": {
                "available": settings.available,
                "provider": settings.provider if settings.available else None,
                "model": settings.model if settings.available else None,
            },
        }

    @app.post("/verify")
    def verify(req: VerifyRequest, request: Request) -> Dict[str, Any]:
        claim = req.claim.strip()
        if not claim:
            raise HTTPException(status_code=422, detail="claim must not be blank")
        p = _pipeline(request)
        settings = load_settings()
        trace = Trace(project="scicheck", mode="llm" if settings.available else "rules")
        started = time.perf_counter()
        ans = p.answer(claim, top_k=req.top_k, judge_mode=req.judge,
                       settings=settings, trace=trace)
        body = ans.to_dict()
        body.pop("trace", None)
        body["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        body["usage"] = dict(trace.usage)
        if req.include_trace:
            body["trace"] = trace.to_dict()
        return body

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

    # ---- 原来的极简网页：页面里的 JS 调 GET /api?claim=... ----
    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def index() -> str:
        return PAGE

    @app.get("/api", include_in_schema=False)
    def legacy_api(claim: str, request: Request) -> Dict[str, Any]:
        claim = claim.strip()
        if not claim:
            raise HTTPException(status_code=400, detail="claim must not be blank")
        return _pipeline(request).answer(claim, judge_mode="auto").to_dict()

    return app


app = create_app()
