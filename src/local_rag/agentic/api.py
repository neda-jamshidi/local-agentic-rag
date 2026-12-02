"""Loopback FastAPI application: bounded agent and simulated read APIs."""
from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
import time
import re
import uuid

from fastapi import FastAPI, Query, Request, Path as APIPath
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.exception_handlers import request_validation_exception_handler
from pydantic import ValidationError

from local_rag.core.observability import configure_logging, log_context, event, exception
from local_rag.agentic.contracts import ChatRequest, DecisionRequest
from local_rag.agentic.evidence import build_catalog, current_evidence
from local_rag.agentic.service import AgentService
from local_rag.agentic.tools import ToolGateway
from local_rag.mock_services.schemas import AssetResult, SearchPartsResult, StockResult, WorkOrdersResult, WorkOrderResult
from local_rag.mock_services.store import MockStore, StoreError


def create_app(root=None, data_dir=None, *, base_url="http://127.0.0.1:8000", tool_client=None,
               catalog=None, clock=time.time, evidence_provider=None, guard=None, qa=None, document_admin=None):
    root = Path(root or Path(__file__).resolve().parents[3]).resolve()
    from local_rag.core.bootstrap import ensure_workspace
    ensure_workspace(root)
    configure_logging(root)
    data_dir = Path(data_dir or root / "data/phase4").resolve()
    store = MockStore(data_dir / "operations.sqlite3", catalog if catalog is not None else build_catalog(root), clock=clock)

    def audit(event):
        with (data_dir / "tool-executions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")

    tools = ToolGateway(base_url, client=tool_client, audit=audit)
    agent = AgentService(root, data_dir, store=store, tools=tools, evidence_provider=evidence_provider, guard=guard, qa=qa)

    @asynccontextmanager
    async def lifespan(app):
        yield
        if app.state.document_admin is not None:
            app.state.document_admin.close()
        agent.close()
        tools.close()

    app = FastAPI(title="Local Agentic RAG — SIMULATED", version="0.4.0", lifespan=lifespan,
                  description="Local demonstration prototype. All stock, asset and work-order data are SIMULATED. Work orders are drafts, never maintenance execution.")
    app.state.agent, app.state.store, app.state.tools = agent, store, tools

    @app.middleware("http")
    async def request_logging(request: Request, call_next):
        # Never inspect request bodies/query strings or log arbitrary URL values.
        # Valid tool correlations are diagnostics only, not ownership credentials.
        header_id = request.headers.get("X-Local-RAG-Request-ID", "")
        header_session = request.headers.get("X-Local-RAG-Session-ID", "")
        active = getattr(agent.tools, "context", {})
        internal = (request.url.path.startswith("/mock/")
                    and re.fullmatch(r"REQ-[a-f0-9]{32}", header_id)
                    and re.fullmatch(r"[A-Za-z0-9_-]{1,100}", header_session)
                    and header_id == active.get("request_id") and header_session == active.get("session_id"))
        request_id = header_id if internal else "HTTP-" + uuid.uuid4().hex
        session_id = header_session if internal else None
        request.state.log_request_id, request.state.log_session_id = request_id, session_id
        started = time.perf_counter()
        with log_context(root=root, request_id=request_id, session_id=session_id):
            event("http.request.started", method=request.method)
            try:
                response = await call_next(request)
            except Exception as exc:
                exception("http.request.failed", exc, redact_messages=True, method=request.method,
                          route=getattr(request.scope.get("route"), "path", "unmatched"),
                          duration_seconds=time.perf_counter()-started)
                raise
            with log_context(request_id=request.state.log_request_id,
                             session_id=request.state.log_session_id):
                event("http.request.completed", level="ERROR" if response.status_code >= 500 else "WARNING" if response.status_code >= 400 else "INFO",
                      method=request.method, route=getattr(request.scope.get("route"), "path", "unmatched"),
                      status_code=response.status_code, duration_seconds=time.perf_counter()-started,
                      transport_request_id=request_id)
            return response

    @app.exception_handler(StoreError)
    async def store_error(request, exc):
        exception("http.store_error", exc, reason_code=exc.code)
        return JSONResponse(status_code=404 if exc.code == "not_found" else 400 if exc.code == "invalid_arguments" else 409,
                            content={"status": "error", "code": exc.code, "message": str(exc), "simulation": True, "label": "SIMULATED"})

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(request, exc):
        exception("http.request_contract_error", exc, reason_code="invalid_request_contract")
        return await request_validation_exception_handler(request, exc)

    @app.exception_handler(ValidationError)
    async def validation_error(request, exc):
        exception("http.contract_error", exc, reason_code="invalid_contract")
        return JSONResponse(status_code=422, content={"status": "error", "code": "invalid_contract", "details": exc.errors(include_context=False), "simulation": True})

    def correlate_result(request, result):
        # IDs returned by the service have passed the existing session/ownership
        # checks. This affects telemetry only, never HTTP response contents.
        if not isinstance(result, dict):
            return result
        latest = result.get("latest")
        owned = latest if isinstance(latest, dict) else result
        request.state.log_request_id = owned.get("request_id", request.state.log_request_id)
        request.state.log_session_id = owned.get("session_id", request.state.log_session_id)
        return result

    @app.get("/health")
    def health():
        identity = (evidence_provider or (lambda: current_evidence(root)))()
        return {"status": "ok", "simulation": True, "label": "SIMULATED", "fixture_version": store.fixture_version,
                "generation_id": identity["generation_id"], "evidence_fingerprint": identity["fingerprint"],
                "corpus_ready": identity.get("corpus_ready", True),
                "setup_message": None if identity.get("corpus_ready", True) else "Upload your own local documents, register local embedding assets, then explicitly activate a verified index.",
                "generation_default": "extractive_only", "database": "SQLite", "checkpoint_persistence": "SQLite",
                "tools": ["inventory.search_parts", "inventory.get_stock", "cmms.get_asset", "cmms.list_work_orders", "cmms.get_work_order", "cmms.create_work_order (approved draft only)"]}

    @app.post("/chat")
    def chat(request: ChatRequest, http_request: Request):
        return correlate_result(http_request, agent.chat(request))

    @app.get("/sessions/{session_id}")
    def session(http_request: Request, session_id: str = APIPath(pattern=r"^[A-Za-z0-9_-]{1,100}$")):
        return correlate_result(http_request, agent.state(session_id))

    @app.get("/sessions/{session_id}/conversation")
    def conversation(http_request: Request, session_id: str = APIPath(pattern=r"^[A-Za-z0-9_-]{1,100}$")):
        return correlate_result(http_request, agent.conversation(session_id))

    @app.get("/sessions/{session_id}/trace")
    def trace(http_request: Request, session_id: str = APIPath(pattern=r"^[A-Za-z0-9_-]{1,100}$"),
              request_id: str = Query(pattern=r"^REQ-[a-f0-9]{32}$")):
        return correlate_result(http_request, agent.trace(session_id, request_id))

    @app.post("/sessions/{session_id}/recover")
    def recover(http_request: Request, session_id: str = APIPath(pattern=r"^[A-Za-z0-9_-]{1,100}$")):
        return correlate_result(http_request, agent.recover(session_id))

    @app.get("/actions/{proposal_id}")
    def proposal(proposal_id: str, http_request: Request, session_id: str = Query(pattern=r"^[A-Za-z0-9_-]{1,100}$")):
        value = store.get_proposal(proposal_id)
        if value["session_id"] != session_id:
            raise StoreError("session_mismatch", "This proposal belongs to a different session")
        return correlate_result(http_request, value)

    @app.post("/actions/{proposal_id}/decision")
    def decision(proposal_id: str, request: DecisionRequest, http_request: Request):
        return correlate_result(http_request, agent.decide(proposal_id, request))

    @app.get("/mock/inventory/parts", response_model=SearchPartsResult)
    def search_parts(query: str = Query(min_length=1, max_length=120)):
        return store.search_parts(query)

    @app.get("/mock/inventory/stock/{code}", response_model=StockResult)
    def stock(code: str):
        return store.get_stock(code)

    @app.get("/mock/cmms/assets/{asset_id}", response_model=AssetResult)
    def asset(asset_id: str):
        return store.get_asset(asset_id)

    @app.get("/mock/cmms/work-orders", response_model=WorkOrdersResult)
    def work_orders(asset_id: str):
        return store.list_work_orders(asset_id)

    @app.get("/mock/cmms/work-orders/{work_order_id}", response_model=WorkOrderResult)
    def work_order(work_order_id: str):
        return store.get_work_order(work_order_id)

    from local_rag.document_admin.api import install_admin
    install_admin(app, root, service=document_admin)
    return app
