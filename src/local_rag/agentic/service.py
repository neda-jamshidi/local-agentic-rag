"""Small durable graph; approval pauses and simulated side effects are separate."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
import time
import uuid

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphInterrupt
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from local_rag.agentic.contracts import AgentState, ChatRequest, DecisionRequest
from local_rag.agentic.routing import classify, PART_CODE
from local_rag.agentic.tools import ToolError
from local_rag.mock_services.store import StoreError
from local_rag.core.observability import configure_logging, log_context, event, exception, span, fingerprint, current_context


def _private_request_values(request):
    """Keep free-form input available for redaction only, never as event fields."""
    payload = request.get("work_order") or {}
    return (request.get("message"), request.get("part_query"), payload.get("title"),
            payload.get("user_report"), payload.get("evidence_question"))


class _ObservedSqliteSaver(SqliteSaver):
    """The existing checkpointer with metadata-only write telemetry."""
    def __init__(self, conn, root):
        super().__init__(conn)
        self.log_root = root

    def put(self, config, checkpoint, metadata, new_versions):
        values = checkpoint.get("channel_values", {})
        with log_context(root=self.log_root, session_id=config["configurable"].get("thread_id"),
                         request_id=values.get("request_id")):
            with span("checkpoint.write", database="checkpoints.sqlite3", checkpoint_id=checkpoint.get("id")):
                return super().put(config, checkpoint, metadata, new_versions)

    def put_writes(self, config, writes, task_id, task_path=""):
        with log_context(root=self.log_root, session_id=config["configurable"].get("thread_id")):
            with span("checkpoint.pending_writes", database="checkpoints.sqlite3", write_count=len(writes)):
                return super().put_writes(config, writes, task_id, task_path)


class AgentService:
    def __init__(self, root: Path, data_dir: Path, *, store, tools,
                 evidence_provider=None, guard=None, qa=None):
        from local_rag.agentic.evidence import current_evidence, assess_work_order, document_qa
        from local_rag.core.artifacts import configure_offline
        self.root, self.data_dir = Path(root).resolve(), Path(data_dir).resolve()
        configure_logging(self.root)
        configure_offline(self.root)
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGCHAIN_TRACING_V2"] = "false"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.store, self.tools = store, tools
        self.evidence_provider = evidence_provider or (lambda: current_evidence(self.root))
        self.guard = guard or (lambda payload: assess_work_order(self.root, payload))
        self.qa = qa or (lambda question, output_dir, **options: document_qa(self.root, question, output_dir, **options))
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.data_dir / "checkpoints.sqlite3", check_same_thread=False)
        self.saver = _ObservedSqliteSaver(self.conn, self.root)
        builder = StateGraph(AgentState)
        for name, fn in {
            "classify": self._classify, "document_qa": self._document,
            "inventory": self._inventory, "cmms_lookup": self._lookup,
            "cmms_proposal": self._propose, "clarify": self._clarify,
            "wait_for_approval": self._wait, "execute": self._execute, "finish": self._finish,
        }.items():
            builder.add_node(name, self._observed_node(name, fn))
        builder.add_edge(START, "classify")
        builder.add_conditional_edges("classify", lambda s: s["route"], {
            "document_qa": "document_qa", "inventory": "inventory", "cmms_lookup": "cmms_lookup",
            "cmms_proposal": "cmms_proposal", "clarification": "clarify"})
        for name in ("document_qa", "inventory", "cmms_lookup", "clarify"):
            builder.add_edge(name, "finish")
        builder.add_conditional_edges("cmms_proposal", lambda s: "wait" if s.get("proposal") else "finish",
                                      {"wait": "wait_for_approval", "finish": "finish"})
        builder.add_conditional_edges("wait_for_approval", lambda s: "execute" if s.get("action_status") == "approved" else "finish",
                                      {"execute": "execute", "finish": "finish"})
        builder.add_edge("execute", "finish")
        builder.add_edge("finish", END)
        self.graph = builder.compile(checkpointer=self.saver)

    def _observed_node(self, name, function):
        # LangGraph may dispatch each node in a fresh worker context. Bind the
        # persisted IDs explicitly; never rely on thread-local inheritance.
        def execute(state):
            private = (state.get("message"),) + _private_request_values(state.get("request") or {})
            with log_context(root=self.root, request_id=state.get("request_id"),
                             session_id=state.get("session_id"), sensitive_values=private):
                started = time.perf_counter()
                event("agent.node.started", node=name, route=state.get("route"))
                try:
                    result = function(state)
                except GraphInterrupt:
                    event("agent.node.paused", node=name, reason_code="human_approval_required",
                          duration_seconds=time.perf_counter() - started)
                    raise
                except BaseException as exc:
                    exception("agent.node.failed", exc, node=name,
                              duration_seconds=time.perf_counter() - started)
                    raise
                event("agent.node.completed", level="WARNING" if result.get("error") else "INFO",
                      node=name, route=result.get("route", state.get("route")),
                      status=result.get("status", result.get("action_status", "completed")),
                      error_type=(result.get("error") or {}).get("type"),
                      duration_seconds=time.perf_counter() - started)
                return result
        execute.__name__ = function.__name__
        return execute

    def _checkpoint(self, config):
        started = time.perf_counter()
        try:
            snapshot = self.graph.get_state(config)
        except Exception as exc:
            exception("checkpoint.read.failed", exc, database="checkpoints.sqlite3",
                      duration_seconds=time.perf_counter() - started)
            raise
        state = snapshot.values or {}
        with log_context(root=self.root, request_id=state.get("request_id"),
                         session_id=config["configurable"]["thread_id"]):
            event("checkpoint.read", level="DEBUG", database="checkpoints.sqlite3",
                  exists=bool(state), next_nodes=list(snapshot.next),
                  interrupted=any(task.interrupts for task in snapshot.tasks),
                  duration_seconds=time.perf_counter() - started)
        return snapshot

    def close(self):
        self.conn.close()

    @contextmanager
    def _exclusive(self):
        # One graph/model request at a time on the 8 GiB demonstration machine.
        with self.lock, (self.data_dir / ".agent.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise StoreError("busy", "Another local agent request is running") from exc
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _config(self, session_id):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", session_id):
            raise ValueError("Invalid session ID")
        return {"configurable": {"thread_id": session_id}, "recursion_limit": 16}

    def _audit(self, state, audit_event, **details):
        if hasattr(self.tools, "context"):
            self.tools.context = {"session_id": state["session_id"], "request_id": state["request_id"]}
        record = {"timestamp": datetime.now(timezone.utc).isoformat(), "session_id": state["session_id"],
                  "request_id": state["request_id"], "event": audit_event, "simulation": True,
                  "fixture_version": self.store.fixture_version, **details}
        with (self.data_dir / "agent-events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        safe = {key: value for key, value in details.items() if key in {
            "requested_intent", "route", "node", "error_type", "proposal_id",
            "payload_hash", "generation_id", "decision", "status"}}
        if isinstance(details.get("result"), dict):
            safe["work_order_id"] = details["result"].get("work_order_id")
        with log_context(root=self.root, request_id=state["request_id"], session_id=state["session_id"]):
            event("agent." + audit_event, simulation=True, **safe)

    def chat(self, request):
        started = time.perf_counter()
        transport_request_id = current_context()["request_id"]
        request = ChatRequest.model_validate(request).model_dump()
        config = self._config(request["session_id"])
        with self._exclusive():
            snapshot = self._checkpoint(config)
            if snapshot.next:
                raise StoreError("pending_approval", "Resume or resolve the pending request before sending another message; natural-language approval is not accepted")
            previous = snapshot.values or {}
            request_id = "REQ-" + uuid.uuid4().hex
            inputs = {"session_id": request["session_id"], "request_id": request_id,
                      "request": request, "message": request["message"], "status": "running",
                      "history": previous.get("history", []), "context": previous.get("context", {}),
                      "clarification": previous.get("clarification"), "proposal": None,
                      "action_status": None, "tool_result": None, "answer": None, "error": None,
                      "response": {}, "trace": []}
            with log_context(root=self.root, request_id=request_id, session_id=request["session_id"],
                             sensitive_values=_private_request_values(request)):
                self._audit(inputs, "request_started", requested_intent=request["intent"])
                event("agent.query.received", query_fingerprint=fingerprint(request["message"]),
                      requested_intent=request["intent"], transport_request_id=transport_request_id)
                with span("agent.request", operation="chat"):
                    self.graph.invoke(inputs, config)
                    response = self._response(config)
                    event("agent.request.outcome", status=response.get("status"), route=response.get("route"),
                          duration_seconds=time.perf_counter()-started)
                    return response

    def state(self, session_id):
        with self._exclusive():
            return self._response(self._config(session_id))

    def conversation(self, session_id):
        """Restore recent displayable turns from the existing graph checkpoints."""
        config = self._config(session_id)
        with self._exclusive():
            # Refresh the pending proposal through the same expiry boundary as /sessions.
            latest = self._response(config)
            current = self._checkpoint(config).values
            turns = [{"request_id": current["request_id"], "message": current["message"],
                      "response": latest}]
            seen = {current["request_id"]}
            for snapshot in self.graph.get_state_history(config, limit=256):
                state = snapshot.values
                request_id = state.get("request_id")
                response = state.get("response") or {}
                if (state.get("session_id") != session_id or not request_id or request_id in seen
                        or response.get("request_id") != request_id):
                    continue
                seen.add(request_id)
                turns.append({"request_id": request_id, "message": state["message"],
                              "response": dict(response)})
                if len(turns) == 20:
                    break
            return {"session_id": session_id, "turns": list(reversed(turns)), "latest": latest,
                    "simulation": True, "label": "SIMULATED"}

    def _audit_tail(self, filename, session_id, request_id):
        """Read a bounded tail of a fixed local audit file; never accept UI paths."""
        path = self.data_dir / filename
        if not path.exists():
            return [], False
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            offset = max(0, stream.tell() - 1024 * 1024)
            stream.seek(offset)
            if offset:
                stream.readline()  # Discard the potentially partial first JSON line.
            lines = stream.read(1024 * 1024).splitlines()
        truncated = bool(offset or len(lines) > 2000)
        events = []
        for line in lines[-2000:]:
            try:
                record = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                continue
            if (isinstance(record, dict) and record.get("session_id") == session_id
                    and record.get("request_id") == request_id):
                events.append(record)
        return events, truncated

    def trace(self, session_id, request_id):
        """Expose checkpoint nodes and actual audited calls for one owned request."""
        config = self._config(session_id)
        if not re.fullmatch(r"REQ-[a-f0-9]{32}", request_id):
            raise StoreError("invalid_arguments", "Invalid request ID")
        with self._exclusive():
            latest = self._response(config)
            snapshot = next((item for item in self.graph.get_state_history(config, limit=256)
                             if item.values.get("session_id") == session_id
                             and item.values.get("request_id") == request_id), None)
            if snapshot is None:
                raise StoreError("not_found", "Request is not in this session's recent checkpoints")
            state = snapshot.values
            response = latest if latest.get("request_id") == request_id else state.get("response") or {}
            graph_records, graph_cut = self._audit_tail("agent-events.jsonl", session_id, request_id)
            tool_records, tool_cut = self._audit_tail("tool-executions.jsonl", session_id, request_id)
            # A field allowlist prevents future internal prompts/debug fields from
            # becoming part of this display API. Operational responses are the
            # existing validated, explicitly simulated ToolGateway records.
            graph_fields = {"timestamp", "session_id", "request_id", "event", "simulation",
                            "fixture_version", "requested_intent", "route", "node", "error_type",
                            "proposal_id", "payload_hash", "generation_id", "decision", "status", "result"}
            tool_fields = {"timestamp", "session_id", "request_id", "tool", "arguments", "status",
                           "response", "seconds", "error", "simulation", "fixture_version"}
            graph_events = [{key: value for key, value in record.items() if key in graph_fields}
                            for record in graph_records]
            tool_calls = [{**{key: value for key, value in record.items() if key in tool_fields},
                           "transport": "http"} for record in tool_records]
            for event in graph_events:
                if event.get("event") == "cmms.create_work_order":
                    tool_calls.append({"timestamp": event["timestamp"], "session_id": session_id,
                        "request_id": request_id, "tool": "cmms.create_work_order", "status": "ok",
                        "arguments": {"proposal_id": event["proposal_id"], "payload_hash": event["payload_hash"]},
                        "response": event["result"], "simulation": True,
                        "fixture_version": event["fixture_version"], "transport": "local_store"})
            tool_calls.sort(key=lambda event: event.get("timestamp", ""))
            # Read diagnostics only after session/request ownership is checked.
            # Candidates never enter the answer, graph context, or tool inputs.
            diagnostics = {}
            if state.get("route") == "document_qa":
                from local_rag.agentic.generation_diagnostics import read_generation_diagnostics
                diagnostics["generation_diagnostics"] = read_generation_diagnostics(
                    self.root, request_id,
                    requested=state.get("request", {}).get("use_qwen") is True,
                    question=state.get("message", ""))
            return {"session_id": session_id, "request_id": request_id, "route": state.get("route"),
                    "status": response.get("status", state.get("status")),
                    "nodes": list(state.get("trace", [])),
                    "next_nodes": list(snapshot.next) if latest.get("request_id") == request_id else [],
                    "graph_events": graph_events, "tool_calls": tool_calls,
                    "audit_truncated": graph_cut or tool_cut, "simulation": True, "label": "SIMULATED",
                    **diagnostics}

    def _response(self, config):
        snapshot = self._checkpoint(config)
        state = snapshot.values
        if not state:
            raise StoreError("not_found", "Conversation does not exist")
        if snapshot.next:
            proposal = self.store.get_proposal(state["proposal"]["proposal_id"]) if state.get("proposal") else None
            if proposal and proposal["status"] in {"expired", "invalidated", "rejected"} and any(t.interrupts for t in snapshot.tasks):
                self.graph.invoke(Command(resume={"terminal": proposal["status"]}), config)
                return self._response(config)
            return {"session_id": state["session_id"], "request_id": state["request_id"],
                    "route": state.get("route"), "status": "pending_approval" if any(t.interrupts for t in snapshot.tasks) else "recovery_required",
                    "proposal": proposal, "trace": state.get("trace", []), "simulation": True,
                    "label": "SIMULATED", "next_nodes": list(snapshot.next)}
        return dict(state["response"])

    def decide(self, proposal_id, decision):
        decision = DecisionRequest.model_validate(decision).model_dump()
        config = self._config(decision["session_id"])
        with self._exclusive():
            proposal = self.store.get_proposal(proposal_id)
            with log_context(root=self.root, request_id=proposal["request_id"], session_id=decision["session_id"],
                             sensitive_values=_private_request_values({"work_order": proposal.get("payload")})):
                with span("agent.approval", proposal_id=proposal_id, decision=decision["decision"]):
                    if proposal["session_id"] != decision["session_id"] or proposal["payload_hash"] != decision["payload_hash"]:
                        raise StoreError("approval_mismatch", "Decision does not match the proposal session and exact payload hash")
                    snapshot = self._checkpoint(config)
                    state = snapshot.values
                    # A terminal replay never resumes a newer conversation turn.
                    if not state or (state.get("proposal") or {}).get("proposal_id") != proposal_id:
                        if proposal["status"] == "executed" and decision["decision"] == "approve":
                            event("agent.approval.replayed", proposal_id=proposal_id, status="executed")
                            return {"session_id": proposal["session_id"], "request_id": proposal["request_id"],
                                    "route": "cmms_proposal", "status": "complete", "proposal": proposal,
                                    "tool_result": proposal["result"], "simulation": True, "label": "SIMULATED", "replayed": True}
                        raise StoreError("approval_mismatch", "The proposal is not this conversation's pending action")
                    if proposal["status"] in {"expired", "invalidated"}:
                        return self._response(config)
                    self.store.record_decision(proposal_id, decision["session_id"], decision["payload_hash"], decision["decision"])
                    self._audit(state, "explicit_decision", proposal_id=proposal_id, decision=decision["decision"], payload_hash=decision["payload_hash"])
                    if snapshot.next:
                        value = Command(resume={"proposal_id": proposal_id, **decision}) if any(t.interrupts for t in snapshot.tasks) else None
                        self.graph.invoke(value, config)
                    response = self._response(config)
                    if proposal["status"] == "executed":
                        event("agent.approval.replayed", proposal_id=proposal_id, status="executed")
                        response["replayed"] = True
                    return response

    def recover(self, session_id):
        """Retry checkpointed computation; this method never supplies approval."""
        config = self._config(session_id)
        with self._exclusive():
            snapshot = self._checkpoint(config)
            state = snapshot.values or {}
            with log_context(root=self.root, request_id=state.get("request_id"), session_id=session_id,
                             sensitive_values=_private_request_values(state.get("request") or {})):
                with span("checkpoint.recovery", database="checkpoints.sqlite3"):
                    retry = bool(snapshot.next and not any(t.interrupts for t in snapshot.tasks))
                    event("checkpoint.recovery.decision", retry=retry, next_nodes=list(snapshot.next),
                          reason_code="retry_checkpointed_task" if retry else "no_unapproved_retry")
                    if retry:
                        self.graph.invoke(None, config)
                    return self._response(config)

    def _classify(self, state):
        result = classify(state["request"], state.get("context", {}), state.get("clarification"))
        self._audit(state, "intent_routed", route=result["route"])
        return {"route": result["route"], "request": result["request"], "trace": ["classify"],
                "clarification": {"route": result.get("target_route"), "request": result["request"], "reason": result["reason"]}
                    if result["route"] == "clarification" else None}

    def _error(self, state, node, exc):
        exception("agent.node.handled_error", exc, node=node)
        self._audit(state, "node_error", node=node, error_type=type(exc).__name__)
        return {"status": "error", "error": {"type": type(exc).__name__, "message": str(exc)},
                "trace": state["trace"]+[node]}

    def _document(self, state):
        try:
            output_dir = self.root / "artifacts/phase4/runs" / state["request_id"]
            result = self.qa(state["message"], output_dir,
                             use_qwen=state["request"]["use_qwen"], cache_only=state["request"]["cache_only"])
            answer = result["answer"]
            if answer.get("generated") is not False:
                raise ValueError("Unverified generated maintenance advice cannot be displayed")
            return {"answer": answer, "status": "complete" if result["status"] == "complete" else "error",
                    "trace": state["trace"]+["document_qa"], "context": {**state["context"], "last_route": "document_qa"}}
        except Exception as exc:
            return self._error(state, "document_qa", exc)

    def _inventory(self, state):
        try:
            query = state["request"]["part_query"]
            exact = bool(PART_CODE.fullmatch(query))
            result = self.tools.get_stock(query) if exact else self.tools.search_parts(query)
            return {"tool_result": result, "status": "complete", "trace": state["trace"]+["inventory"],
                    "context": {**state["context"], "last_part_query": query, "last_route": "inventory"}}
        except Exception as exc:
            return self._error(state, "inventory", exc)

    def _lookup(self, state):
        try:
            request = state["request"]
            if request.get("work_order_id"):
                result = self.tools.get_work_order(request["work_order_id"])
            else:
                asset = self.tools.get_asset(request["asset_id"])
                result = asset if asset["status"] == "unknown_asset" else self.tools.list_work_orders(request["asset_id"])
            return {"tool_result": result, "status": "complete", "trace": state["trace"]+["cmms_lookup"],
                    "context": {**state["context"], "last_asset_id": request.get("asset_id"), "last_route": "cmms_lookup"}}
        except Exception as exc:
            return self._error(state, "cmms_lookup", exc)

    def _propose(self, state):
        try:
            payload = state["request"]["work_order"]
            asset = self.tools.get_asset(payload["asset_id"])
            if asset["status"] != "found":
                return {"status": "clarification_required", "tool_result": asset,
                        "answer": {"answer_it": "L'asset simulato non è noto; specifica un asset valido."},
                        "trace": state["trace"]+["cmms_proposal"]}
            gate = self.guard(payload)
            event("agent.proposal.evidence_gate", allowed=gate["allowed"], generation_id=gate["generation_id"],
                  reason_fingerprints=[fingerprint(reason) for reason in gate.get("reasons", [])],
                  citation_count=len(gate.get("citations", [])))
            identity = self.evidence_provider()
            if not gate["allowed"] or gate["generation_id"] != identity["generation_id"] or gate["fingerprint"] != identity["fingerprint"]:
                return {"status": "blocked", "answer": {"answer_it": "Proposta bloccata: " + "; ".join(gate.get("reasons", []) or ["Le evidenze sono cambiate."]),
                        "citations": gate.get("citations", []), "generated": False}, "trace": state["trace"]+["cmms_proposal"]}
            proposal = self.store.propose(state["session_id"], state["request_id"], payload,
                                          identity["generation_id"], identity["fingerprint"], gate)
            self._audit(state, "proposal_created", proposal_id=proposal["proposal_id"], payload_hash=proposal["payload_hash"], generation_id=identity["generation_id"])
            return {"proposal": proposal, "status": "pending_approval", "trace": state["trace"]+["cmms_proposal"],
                    "context": {**state["context"], "last_asset_id": payload["asset_id"], "last_route": "cmms_proposal"}}
        except Exception as exc:
            return self._error(state, "cmms_proposal", exc)

    def _wait(self, state):
        proposal = self.store.get_proposal(state["proposal"]["proposal_id"])
        if proposal["status"] not in {"pending", "approved"}:
            return {"proposal": proposal, "action_status": proposal["status"]}
        signal = interrupt({"kind": "simulated_work_order_approval", "proposal": proposal,
                            "instruction": "Review the exact payload. Only POST /actions/{proposal_id}/decision with the session and payload_hash can approve or reject."})
        proposal = self.store.get_proposal(proposal["proposal_id"])
        if proposal["status"] in {"expired", "invalidated", "rejected"}:
            return {"proposal": proposal, "action_status": proposal["status"], "trace": state["trace"]+["wait_for_approval"]}
        if (not isinstance(signal, dict) or signal.get("proposal_id") != proposal["proposal_id"]
                or signal.get("session_id") != proposal["session_id"] or signal.get("payload_hash") != proposal["payload_hash"]
                or signal.get("decision") != proposal["decision"] or proposal["status"] != "approved"):
            raise StoreError("approval_mismatch", "Checkpoint resume is not a persisted explicit approval")
        return {"proposal": proposal, "action_status": "approved", "trace": state["trace"]+["wait_for_approval"]}

    def _execute(self, state):
        proposal = self.store.get_proposal(state["proposal"]["proposal_id"])
        try:
            # A committed replay returns its original result even if evidence later changes.
            if proposal["status"] == "executed":
                result = proposal["result"]
                event("agent.execution.replayed", proposal_id=proposal["proposal_id"], work_order_id=result.get("work_order_id"))
            else:
                gate = self.guard(proposal["payload"])
                event("agent.execution.evidence_gate", allowed=gate["allowed"], proposal_id=proposal["proposal_id"],
                      generation_id=gate["generation_id"], reason_count=len(gate.get("reasons", [])))
                identity = self.evidence_provider()
                if (not gate["allowed"] or gate["generation_id"] != identity["generation_id"]
                        or gate["fingerprint"] != identity["fingerprint"]):
                    self.store.invalidate(proposal["proposal_id"], "; ".join(gate.get("reasons", [])))
                    return {"proposal": self.store.get_proposal(proposal["proposal_id"]), "action_status": "invalidated", "trace": state["trace"]+["execute"]}
                result = self.store.execute_approved(proposal["proposal_id"], state["session_id"], proposal["payload_hash"],
                                                     identity["generation_id"], identity["fingerprint"])
            self._audit(state, "cmms.create_work_order", proposal_id=proposal["proposal_id"], payload_hash=proposal["payload_hash"], result=result)
            return {"proposal": self.store.get_proposal(proposal["proposal_id"]), "tool_result": result,
                    "action_status": "executed", "trace": state["trace"]+["execute"]}
        except StoreError as exc:
            exception("agent.execution.rejected", exc, reason_code=exc.code, proposal_id=proposal["proposal_id"])
            return {"proposal": self.store.get_proposal(proposal["proposal_id"]), "action_status": "invalidated" if exc.code not in {"expired", "rejected"} else exc.code,
                    "error": {"type": exc.code, "message": str(exc)}, "trace": state["trace"]+["execute"]}
        # Unexpected failures propagate: LangGraph retains the execute task for retry.

    def _clarify(self, state):
        return {"status": "clarification_required", "answer": {"answer_it": state["clarification"]["reason"], "generated": False},
                "trace": state["trace"]+["clarify"]}

    def _finish(self, state):
        action = state.get("action_status")
        status = {"executed": "complete", "rejected": "rejected", "expired": "expired", "invalidated": "blocked"}.get(action, state["status"])
        response = {"request_id": state["request_id"], "session_id": state["session_id"], "route": state["route"],
                    "status": status, "answer": state.get("answer"), "tool_result": state.get("tool_result"),
                    "proposal": state.get("proposal"), "error": state.get("error"), "simulation": True,
                    "label": "SIMULATED", "trace": state["trace"]+["finish"]}
        history = [row for row in state.get("history", []) if row["request_id"] != state["request_id"]]
        history.extend([{"request_id": state["request_id"], "role": "user", "content": state["message"]},
                        {"request_id": state["request_id"], "role": "assistant", "content": (state.get("answer") or {}).get("answer_it", status), "route": state["route"]}])
        self._audit(state, "request_finished", status=status, route=state["route"])
        return {"response": response, "status": status, "history": history[-40:], "trace": response["trace"]}
