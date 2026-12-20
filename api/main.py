"""CascadeGuard HTTP service (FastAPI).

    uvicorn api.main:create_app --factory

Loads the models named in the config, then serves the API and the dashboard.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path as _Path
from typing import Any

import yaml
from fastapi import FastAPI
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response
from starlette.types import ASGIApp

# Allow running as `uvicorn api.main:app` from repo root without install.
_REPO_ROOT = _Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from api.service import RunService  # noqa: E402
from core.alerts import AlertDispatcher, build_sink  # noqa: E402
from core.embeddings import load_embedder  # noqa: E402
from core.engine import CascadeGuardEngine  # noqa: E402
from storage.calibration_store import CalibrationStore, scoring_fingerprint  # noqa: E402
from storage.repository import InMemoryTraceRepository, make_postgres_repository  # noqa: E402

_LOGGER_NAME = "cascadeguard"

# Standard LogRecord attributes — anything else on the record is caller `extra`.
_STD_LOG_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


class JsonFormatter(logging.Formatter):
    """One JSON object per line: timestamp, level, logger, message + extras."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _STD_LOG_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(config: dict[str, Any]) -> logging.Logger:
    """Configure the 'cascadeguard' logger (JSON lines by default).

    config.logging: {json: bool (default true), level: str (default INFO)}.
    Only the app logger is configured — the root logger is never touched, so
    embedding this app into other processes/uvicorn setups stays predictable.
    """
    log_cfg = config.get("logging", {})
    logger = logging.getLogger(_LOGGER_NAME)
    level_name = str(log_cfg.get("level", "INFO")).upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))
    already_json = any(isinstance(handler.formatter, JsonFormatter) for handler in logger.handlers)
    if log_cfg.get("json", True) and not already_json:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """Logs method/path/status/latency(ms) at INFO on the cascadeguard logger."""

    def __init__(self, app: ASGIApp, logger: logging.Logger) -> None:
        super().__init__(app)
        self._log = logger

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._log.info(
                "request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status": 500,
                    "ms": round(elapsed_ms, 3),
                },
            )
            raise
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._log.info(
            "request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "ms": round(elapsed_ms, 3),
            },
        )
        return response


class ApiKeyMiddleware(BaseHTTPMiddleware):
    """Static API-key gate (Phase 15): header value must match auth.api_key.

    Comparison is constant-time (secrets.compare_digest). Exempt paths:
    /docs, /openapi.json, /health — everything else, including /v1/* and the
    mounted dashboard, requires the configured header.
    """

    _EXEMPT_PATHS = frozenset({"/docs", "/openapi.json", "/health"})

    def __init__(self, app: ASGIApp, api_key: str, header: str) -> None:
        super().__init__(app)
        self._api_key = api_key
        self._header = header.lower()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path not in self._EXEMPT_PATHS:
            provided = request.headers.get(self._header, "")
            if not secrets.compare_digest(provided.encode("utf-8"), self._api_key.encode("utf-8")):
                return JSONResponse({"detail": "unauthorized"}, status_code=401)
        return await call_next(request)


def load_config(path: str | None = None) -> dict[str, Any]:
    cfg_path = path or os.environ.get("CASCADEGUARD_CONFIG", "configs/default.yaml")
    with open(cfg_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def calibration_store(config: dict[str, Any]) -> CalibrationStore | None:
    path = config.get("alarm", {}).get("calibration_path")
    return CalibrationStore(path, scoring_fingerprint(config)) if path else None


def build_engine(config: dict[str, Any]) -> CascadeGuardEngine:
    """Load the configured models and the saved calibration."""
    entail_fn = generate_fn = None
    models = config.get("models", {})
    if config.get("scoring", {}).get("tier") == "nli":
        from core.models import NliModel

        entail_fn = NliModel(models["nli"])
        if models.get("load_llm", False):
            from core.models import LocalLLM

            generate_fn = LocalLLM(models["llm"])
    store = calibration_store(config)
    return CascadeGuardEngine(
        config=config,
        embedder=load_embedder(config.get("embeddings", {})),
        entail_fn=entail_fn,
        generate_fn=generate_fn,
        calibration=store.load() if store else None,
    )


def _build_repository(cfg: dict[str, Any]) -> Any:
    """Build the configured storage backend ('memory' default, 'postgres' optional)."""
    storage_cfg = cfg.get("storage", {})
    backend = str(storage_cfg.get("backend", "memory"))
    if backend != "postgres":
        return InMemoryTraceRepository()
    dsn_env_var = str(storage_cfg.get("dsn_env_var", "CASCADEGUARD_PG_DSN"))
    dsn = os.environ.get(dsn_env_var, "")
    if not dsn:
        raise RuntimeError(
            f"storage.backend=postgres requires the DSN env var {dsn_env_var!r} "
            "(e.g. postgresql://cascadeguard:cascadeguard@localhost:5432/cascadeguard)"
        )
    try:
        return make_postgres_repository(dsn=dsn)
    except ImportError as exc:
        raise RuntimeError(
            "storage backend 'postgres' requires pip install cascadeguard[postgres] "
            "(psycopg); set storage.backend=memory or install the extra"
        ) from exc


def create_app(
    config: dict[str, Any] | None = None,
    repository: Any | None = None,
    dispatcher: AlertDispatcher | None = None,
    engine: CascadeGuardEngine | None = None,
) -> FastAPI:
    cfg = config if config is not None else load_config()
    app = FastAPI(title="CascadeGuard", version="1.0.0")
    sinks = [build_sink(s) for s in cfg.get("alerts", {}).get("sinks", [])]
    app.state.config = cfg
    app.state.service = RunService(
        engine or build_engine(cfg),
        repository or _build_repository(cfg),
        dispatcher or AlertDispatcher(sinks),
    )

    ingestion_cfg = cfg.get("ingestion", {})
    if ingestion_cfg.get("mode") == "redis_stream":
        # Fail at start-up rather than on the first request.
        try:
            import redis
        except ImportError as exc:
            raise RuntimeError(
                "ingestion.mode=redis_stream requires pip install cascadeguard[redis]"
            ) from exc
        url = os.environ.get("CASCADEGUARD_REDIS_URL", "redis://localhost:6379/0")
        client = redis.Redis.from_url(url, socket_connect_timeout=2.0, socket_timeout=2.0)
        client.ping()
        app.state.redis = client

    storage_backend = str(cfg.get("storage", {}).get("backend", "memory"))

    @app.get("/", include_in_schema=False)
    def home() -> RedirectResponse:
        return RedirectResponse("/dashboard/")

    @app.get("/health")
    def health() -> dict[str, Any]:
        eng = app.state.service.engine
        return {
            "status": "ok",
            "storage_backend": storage_backend,
            "scoring_tier": eng.tier,
            "llm_loaded": eng.generate_fn is not None,
            "calibrated": eng.calibration.calibrated,
        }

    # Middleware added last runs first, so timing also covers rejected requests.
    auth_cfg = cfg.get("auth", {})
    if auth_cfg.get("enabled", False):
        api_key = str(auth_cfg.get("api_key", ""))
        if not api_key:
            raise RuntimeError("auth.enabled=true requires a non-empty auth.api_key")
        app.add_middleware(
            ApiKeyMiddleware,
            api_key=api_key,
            header=str(auth_cfg.get("header", "X-API-Key")),
        )
    app.add_middleware(RequestTimingMiddleware, logger=setup_logging(cfg))

    from api.routes import calibration, dashboard, decision, demo, ingest

    for module in (ingest, calibration, decision, dashboard, demo):
        app.include_router(module.router)

    dist = _REPO_ROOT / "dashboard" / "dist"
    if dist.is_dir():
        app.mount("/dashboard", StaticFiles(directory=str(dist), html=True), name="dashboard")
    else:

        @app.get("/dashboard", include_in_schema=False)
        def dashboard_not_built() -> dict[str, str]:
            return {"detail": "Dashboard not built. Run: cd dashboard && npm run build"}

    return app
