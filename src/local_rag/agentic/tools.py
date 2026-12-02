"""Allowlisted, schema-checked tools over one fixed loopback mock API."""
from __future__ import annotations
from urllib.parse import quote, urlparse
from datetime import datetime, timezone
import time
import re
import httpx
from local_rag.core.observability import event, exception, log_context, fingerprint
from local_rag.mock_services.schemas import (
    SearchPartsArgs, SearchPartsResult, StockArgs, StockResult,
    AssetArgs, AssetResult, WorkOrdersResult, WorkOrderArgs, WorkOrderResult,
)


class ToolError(RuntimeError):
    pass


class ToolGateway:
    def __init__(self, base_url="http://127.0.0.1:8000", *, client=None, audit=None):
        parsed = urlparse(base_url)
        if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1" or parsed.path not in {"", "/"}
                or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("Tools require the fixed local mock API, never a remote operational endpoint")
        self.client = client or httpx.Client(base_url=base_url, timeout=5, trust_env=False, follow_redirects=False)
        self.owned = client is None
        self.audit = audit or (lambda event: None)
        self.context = {}

    def _emit(self, event):
        self.audit({**self.context, "timestamp": datetime.now(timezone.utc).isoformat(), **event})

    def close(self):
        if self.owned:
            self.client.close()

    def _get(self, tool, path, arguments, response_schema, *, params=None):
        with log_context(request_id=self.context.get("request_id"), session_id=self.context.get("session_id"),
                         sensitive_values=tuple(arguments.values())):
            started = time.perf_counter()
            # Correlation headers are bounded diagnostics, never authorization.
            headers = {}
            if re.fullmatch(r"REQ-[a-f0-9]{32}", self.context.get("request_id", "")):
                headers["X-Local-RAG-Request-ID"] = self.context["request_id"]
            if re.fullmatch(r"[A-Za-z0-9_-]{1,100}", self.context.get("session_id", "")):
                headers["X-Local-RAG-Session-ID"] = self.context["session_id"]
            event("tool.started", tool=tool, argument_fingerprint=fingerprint(str(arguments)), simulation=True)
            try:
                response = self.client.get(path, params=params, headers=headers)
                if response.status_code != 200:
                    raise ToolError(f"Local mock API returned HTTP {response.status_code}")
                raw = response.json()
                # Required wire labels must be present, not synthesized from schema defaults.
                if raw.get("simulation") is not True or raw.get("label") != "SIMULATED":
                    raise ToolError("Tool response lacks explicit simulation labeling")
                result = response_schema.model_validate(raw).model_dump()
                if tool == "inventory.search_parts" and result["query"] != arguments["query"]:
                    raise ToolError("Search response query differs from request")
                if tool == "inventory.get_stock":
                    if result["code"] != arguments["code"]:
                        raise ToolError("Stock response code differs from request")
                    part = result["part"]
                    if part and arguments["code"] not in [part.get(k) for k in ("part_id", "warehouse_code", "manufacturer_code", "approved_product")]:
                        raise ToolError("Stock response identifies another part")
                if tool == "cmms.get_asset" and result["asset"] and result["asset"]["asset_id"] != arguments["asset_id"]:
                    raise ToolError("Asset response differs from requested asset")
                if tool == "cmms.list_work_orders" and result["asset_id"] != arguments["asset_id"]:
                    raise ToolError("Work-order list differs from requested asset")
                if tool == "cmms.get_work_order" and result["work_order"] and result["work_order"]["work_order_id"] != arguments["work_order_id"]:
                    raise ToolError("Work-order response differs from request")
                self._emit({"tool": tool, "arguments": arguments, "status": "ok", "response": result,
                            "seconds": time.perf_counter()-started, "simulation": True, "fixture_version": result["fixture_version"]})
                event("tool.completed", tool=tool, status=result["status"], simulation=True,
                      fixture_version=result["fixture_version"], duration_seconds=time.perf_counter()-started,
                      result_count=len(result.get("parts", result.get("work_orders", []))))
                return result
            except Exception as exc:
                exception("tool.failed", exc, tool=tool, simulation=True, duration_seconds=time.perf_counter()-started)
                self._emit({"tool": tool, "arguments": arguments, "status": "error", "error": type(exc).__name__,
                            "seconds": time.perf_counter()-started, "simulation": True, "fixture_version": "phase4-fixtures-v1"})
                raise ToolError(f"Validated simulated tool failed: {type(exc).__name__}: {exc}") from exc

    def search_parts(self, query):
        args = SearchPartsArgs(query=query).model_dump()
        return self._get("inventory.search_parts", "/mock/inventory/parts", args, SearchPartsResult, params=args)

    def get_stock(self, code):
        args = StockArgs(code=code).model_dump()
        return self._get("inventory.get_stock", "/mock/inventory/stock/"+quote(args["code"], safe=""), args, StockResult)

    def get_asset(self, asset_id):
        args = AssetArgs(asset_id=asset_id).model_dump()
        return self._get("cmms.get_asset", "/mock/cmms/assets/"+args["asset_id"], args, AssetResult)

    def list_work_orders(self, asset_id):
        args = AssetArgs(asset_id=asset_id).model_dump()
        return self._get("cmms.list_work_orders", "/mock/cmms/work-orders", args, WorkOrdersResult, params=args)

    def get_work_order(self, work_order_id):
        args = WorkOrderArgs(work_order_id=work_order_id).model_dump()
        return self._get("cmms.get_work_order", "/mock/cmms/work-orders/"+args["work_order_id"], args, WorkOrderResult)
