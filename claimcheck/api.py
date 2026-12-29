"""HTTP API. Run with: uvicorn claimcheck.api:app"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse

from .config import Settings
from .llm import LLMError
from .models import CheckRequest, Chunk, Report, ReviewRequest
from .service import ClaimCheckService, NotFound, build_service

log = logging.getLogger("claimcheck")
PAGE = Path(__file__).parent / "static" / "index.html"


def _http_error(error: Exception) -> HTTPException:
    if isinstance(error, NotFound):
        return HTTPException(404, str(error))
    if isinstance(error, TimeoutError):
        return HTTPException(504, "The check took too long. Try shorter copy.")
    log.warning("model call failed: %s", error)  # details stay in the log, not the response
    return HTTPException(502, "The language model is unavailable. Try again soon.")


def create_app(settings: Settings | None = None, service: ClaimCheckService | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build_service(settings)
        yield
        app.state.service.store.close()

    app = FastAPI(title="ClaimCheck", version="2.0.0", lifespan=lifespan)

    async def run_check(body: CheckRequest, on_step=None) -> Report:
        async with asyncio.timeout(settings.request_timeout_s):
            report = await app.state.service.check(
                body.drug, body.copy_text, body.suggest_rewrite, on_step)
        log.info("check=%s drug=%s status=%s claims=%d ms=%d tokens=%d cached=%s", report.id,
                 report.drug, report.status.value, len(report.verdicts), report.latency_ms,
                 report.tokens, report.cached)
        return report

    @app.get("/", include_in_schema=False)
    async def page():
        return FileResponse(PAGE)

    @app.get("/healthz")
    async def health() -> dict:
        svc = app.state.service
        return {"status": "ok", "checker": svc.workflow.checker.name, "drugs": len(svc.store.drugs())}

    @app.get("/v1/drugs")
    def drugs() -> list[dict]:
        return app.state.service.store.drugs()

    @app.get("/v1/search")
    def search(drug: str, q: str = Query(min_length=2, max_length=300),
               k: int = Query(default=5, ge=1, le=20)) -> list[Chunk]:
        svc = app.state.service
        try:
            return svc.retriever.search(svc.find_drug(drug)["id"], q, k)
        except (NotFound, LLMError) as error:
            raise _http_error(error) from None

    @app.post("/v1/checks")
    async def create_check(body: CheckRequest) -> Report:
        try:
            return await run_check(body)
        except (NotFound, TimeoutError, LLMError) as error:
            raise _http_error(error) from None

    @app.post("/v1/checks/stream")
    async def stream_check(body: CheckRequest) -> StreamingResponse:
        """Server-sent events: one `step` for each finished stage, then `report` or `error`."""

        async def events() -> AsyncIterator[str]:
            queue: asyncio.Queue[str | None] = asyncio.Queue()
            task = asyncio.create_task(run_check(body, queue.put_nowait))
            task.add_done_callback(lambda _: queue.put_nowait(None))
            try:
                while (step := await queue.get()) is not None:
                    yield _event("step", {"name": step})
                try:
                    yield _event("report", task.result().model_dump(mode="json"))
                except (NotFound, TimeoutError, LLMError) as error:
                    yield _event("error", {"detail": _http_error(error).detail})
                except Exception:
                    log.exception("check failed")
                    yield _event("error", {"detail": "Something went wrong. Check the server log."})
            finally:
                task.cancel()  # stop paying for model calls if the browser has gone

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache"})

    @app.get("/v1/checks/{check_id}")
    def get_check(check_id: str) -> Report:
        report = app.state.service.store.get_check(check_id)
        if report is None:
            raise HTTPException(404, "No check with that id.")
        return report

    @app.post("/v1/checks/{check_id}/reviews")
    def review_claim(check_id: str, body: ReviewRequest) -> dict:
        try:
            app.state.service.review(check_id, body)
        except NotFound as error:
            raise _http_error(error) from None
        return {"saved": True}

    @app.get("/v1/reviews/export")
    def export_reviews() -> PlainTextResponse:
        """Human decisions as evaluation examples, one JSON object per line."""
        rows = app.state.service.store.reviewed_claims()
        lines = [json.dumps({"drug": r["drug"], "claim": r["claim"], "label": r["label"],
                             "section": r["section"], "kind": "reviewed"}) for r in rows]
        return PlainTextResponse("\n".join(lines))

    @app.get("/v1/stats")
    def stats() -> dict:
        store = app.state.service.store
        reviewed = store.reviewed_claims()
        return {"drugs": store.stats(), "reviewed_claims": len(reviewed),
                "reviewer_agreed": sum(r["label"] == r["predicted"] for r in reviewed)}

    return app


def _event(name: str, data: dict) -> str:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


app = create_app()
