from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.models import ApiError
from app.session import SessionStore
from app.validation import parse_raw_json_object, validate_event


def create_app() -> FastAPI:
    app = FastAPI(title="Night Watch", docs_url=None, redoc_url=None)
    store = SessionStore()
    app.state.store = store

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
        _request: Request, _exc: Exception
    ) -> JSONResponse:
        return JSONResponse(
            status_code=500,
            content={"error": "INTERNAL_ERROR"},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/decide")
    async def decide(request: Request) -> JSONResponse:
        raw_body = await request.body()
        event = parse_raw_json_object(raw_body)
        validate_event(event)
        status_code, body = store.handle_event(event)
        return JSONResponse(status_code=status_code, content=body)

    return app


app = create_app()
