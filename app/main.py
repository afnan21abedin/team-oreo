from __future__ import annotations

import logging
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.models import ApiError
from app.ordering import OrderingManager, SESSION_RETENTION_SECONDS
from app.session import SessionStore
from app.validation import parse_raw_json_object, validate_event

logger = logging.getLogger("night_watch")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def create_app(
    store: SessionStore | None = None,
    retention_seconds: float = SESSION_RETENTION_SECONDS,
) -> FastAPI:
    app = FastAPI(title="Night Watch", docs_url=None, redoc_url=None)
    session_store = store or SessionStore()
    ordering = OrderingManager(session_store, retention_seconds=retention_seconds)
    app.state.store = session_store
    app.state.ordering = ordering

    @app.exception_handler(ApiError)
    async def handle_api_error(_request: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"error": exc.code})

    @app.exception_handler(StarletteHTTPException)
    async def handle_http_exception(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": str(exc.detail)},
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "INTERNAL_ERROR"},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        started = time.perf_counter()
        session_id = "-"
        seq: object = "-"
        event_type = "-"
        status_code = 500
        try:
            raw_body = await request.body()
            event = parse_raw_json_object(raw_body)
            session_id = str(event.get("session_id", "-"))
            seq = event.get("seq", "-")
            event_type = str(event.get("type", "-"))
            validate_event(event)
            status_code, body = await ordering.dispatch(event)
            return JSONResponse(status_code=status_code, content=body)
        except ApiError as exc:
            status_code = exc.status_code
            raise
        finally:
            latency_ms = (time.perf_counter() - started) * 1000.0
            logger.info(
                "decide session=%s seq=%s type=%s status=%s latency_ms=%.2f",
                session_id,
                seq,
                event_type,
                status_code,
                latency_ms,
            )

    return app


app = create_app()
