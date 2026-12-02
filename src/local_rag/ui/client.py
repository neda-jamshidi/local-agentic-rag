"""Small HTTP-only UI adapter. Validation and approval remain in the backend."""
from __future__ import annotations

import re
from urllib.parse import quote, urlsplit

import httpx
from pydantic import ValidationError

from local_rag.agentic.contracts import ChatRequest, DecisionRequest
from local_rag.core.observability import event, exception, log_context, span
from local_rag.mock_services.schemas import (
    AssetArgs, AssetResult, Proposal, SearchPartsResult, StockResult, WorkOrderRecord,
    WorkOrderResult, WorkOrdersResult,
)


class BackendError(RuntimeError):
    """A safe Italian presentation error, with an explicit ambiguous-write flag."""

    def __init__(self, message, *, status_code=None, code="backend_error", uncertain=False):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.uncertain = uncertain


_ROUTES = {"document_qa", "inventory", "cmms_lookup", "cmms_proposal", "clarification"}
_STATUSES = {"complete", "clarification_required", "error", "blocked", "rejected", "expired",
             "pending_approval", "recovery_required"}
_RECOVER = "Aggiorna la sessione e, se richiesto, recupera il checkpoint. Non reinviare il messaggio."


def _private_values(value):
    """Register supplied text for traceback redaction; never emit these values."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _private_values(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _private_values(item)]
    return []


def _identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", value):
        raise BackendError("Identificativo non valido.", code="invalid_arguments")
    return quote(value, safe="")


def _simulated(value):
    if not isinstance(value, dict) or value.get("simulation") is not True or value.get("label") != "SIMULATED":
        raise ValueError("Missing explicit simulation label")


def _strings(value):
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _proposal(value, session_id, proposal_id=None, request_id=None, payload_hash=None):
    Proposal.model_validate(value)
    expected = {"session_id": session_id, "proposal_id": proposal_id,
                "request_id": request_id, "payload_hash": payload_hash}
    if any(wanted is not None and value.get(key) != wanted for key, wanted in expected.items()):
        raise ValueError("Proposal identity mismatch")


def _tool_result(value):
    # Reuse operational response contracts; never infer stock, permission or approval here.
    schemas = (("parts", SearchPartsResult), ("part", StockResult), ("asset", AssetResult),
               ("work_orders", WorkOrdersResult), ("work_order", WorkOrderResult),
               ("work_order_id", WorkOrderRecord))
    if not isinstance(value, dict):
        raise ValueError("Invalid tool result")
    for key, schema in schemas:
        if key in value:
            schema.model_validate(value)
            return
    raise ValueError("Unknown tool result contract")


def _agent_response(value, session_id, *, request_id=None, proposal_id=None, payload_hash=None):
    _simulated(value)
    if value.get("session_id") != session_id or not isinstance(value.get("request_id"), str):
        raise ValueError("Conversation identity mismatch")
    if request_id is not None and value["request_id"] != request_id:
        raise ValueError("Request identity mismatch")
    if value.get("status") not in _STATUSES:
        raise ValueError("Unknown agent status")
    if value.get("route") not in _ROUTES and not (value.get("route") is None and value["status"] == "recovery_required"):
        raise ValueError("Unknown agent route")
    if not _strings(value.get("trace", [])) or not _strings(value.get("next_nodes", [])):
        raise ValueError("Invalid execution trace")
    answer = value.get("answer")
    if answer is not None:
        if not isinstance(answer, dict) or not isinstance(answer.get("answer_it"), str):
            raise ValueError("Invalid answer")
        if "generated" in answer and answer["generated"] is not False:
            raise ValueError("Unverified generated answer")
        if value.get("route") == "document_qa" and (
            answer.get("generated") is not False or answer.get("mode") == "generated" or answer.get("operational") is True
        ):
            raise ValueError("Unsafe document answer")
        for key in ("citations", "policy_citations", "excerpts"):
            if key in answer and (not isinstance(answer[key], list) or not all(isinstance(row, dict) for row in answer[key])):
                raise ValueError("Invalid source information")
    if value.get("error") is not None and not isinstance(value["error"], dict):
        raise ValueError("Invalid error")
    if value.get("tool_result") is not None:
        _tool_result(value["tool_result"])
    proposal = value.get("proposal")
    if proposal is not None:
        _proposal(proposal, session_id, proposal_id, value["request_id"], payload_hash)
    elif proposal_id is not None or value["status"] == "pending_approval":
        raise ValueError("Missing proposal")
    return value


_ADMIN_STATUSES = {"queued", "processing", "ready", "active", "failed", "duplicate", "superseded"}


def _admin_job(value, job_id=None):
    """Validate display metadata, leaving document acceptance and publication to FastAPI."""
    if not isinstance(value, dict) or not isinstance(value.get("job_id"), str):
        raise ValueError("Invalid document job")
    if not re.fullmatch(r"JOB-[a-f0-9]{32}", value["job_id"]) or (job_id is not None and value["job_id"] != job_id):
        raise ValueError("Document job identity mismatch")
    if value.get("status") not in _ADMIN_STATUSES:
        raise ValueError("Unknown document processing state")
    if type(value.get("progress")) is not int or not 0 <= value["progress"] <= 100:
        raise ValueError("Invalid document progress")
    if not _strings(value.get("warnings", [])):
        raise ValueError("Invalid document warnings")
    for field in ("stage", "message", "filename", "title", "revision", "language", "uploaded_at", "document_id"):
        if not isinstance(value.get(field), str):
            raise ValueError("Invalid document job metadata")
    for field in ("version_id", "generation_id"):
        if value.get(field) is not None and not isinstance(value[field], str):
            raise ValueError("Invalid document job identity")
    if "duplicate" in value and type(value["duplicate"]) is not bool:
        raise ValueError("Invalid duplicate marker")
    return value


class BackendClient:
    """Loopback-only client. Each POST is sent once; ambiguous results need recovery."""

    def __init__(self, base_url="http://127.0.0.1:8000", *, client=None):
        try:
            parsed = urlsplit(base_url)
            valid = (isinstance(base_url, str) and re.fullmatch(r"http://127\.0\.0\.1:[0-9]+/?", base_url)
                     and parsed.scheme == "http" and re.fullmatch(r"127\.0\.0\.1:[0-9]+", parsed.netloc)
                     and parsed.port is not None and 1 <= parsed.port <= 65535
                     and parsed.path in {"", "/"} and not parsed.query and not parsed.fragment)
        except (TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError("Il backend deve usare http://127.0.0.1:PORTA senza credenziali o percorsi.")
        self.base_url = base_url.rstrip("/")
        self._owned = client is None
        # The existing cold RAG pipeline can run for up to 901 seconds; this does
        # not retry requests or allow simultaneous model loads.
        self._client = client if client is not None else httpx.Client(
            timeout=httpx.Timeout(960.0, connect=3.0, pool=3.0, write=10.0),
            trust_env=False, follow_redirects=False,
        )

    def close(self):
        if self._owned:
            self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _request(self, method, path, *, payload=None, params=None, validate):
        # Never log query parameters, bodies, response text or dynamic route IDs.
        routes = (
            (r"/sessions/[^/]+/recover", "/sessions/{session_id}/recover"),
            (r"/sessions/[^/]+/conversation", "/sessions/{session_id}/conversation"),
            (r"/sessions/[^/]+/trace", "/sessions/{session_id}/trace"),
            (r"/sessions/[^/]+", "/sessions/{session_id}"),
            (r"/actions/[^/]+/decision", "/actions/{proposal_id}/decision"),
            (r"/actions/[^/]+", "/actions/{proposal_id}"),
            (r"/mock/cmms/assets/[^/]+", "/mock/cmms/assets/{asset_id}"),
            (r"/admin/jobs/[^/]+/(retry|activate)", "/admin/jobs/{job_id}/{operation}"),
            (r"/admin/jobs/[^/]+", "/admin/jobs/{job_id}"),
        )
        route = next((template for pattern, template in routes if re.fullmatch(pattern, path)),
                     path if path in {"/health", "/chat", "/admin/documents", "/admin/jobs"} else "other")
        session_id = (payload or {}).get("session_id") or (params or {}).get("session_id")
        if not session_id and path.startswith("/sessions/"):
            session_id = path.split("/")[2]
        with log_context(session_id=session_id, sensitive_values=_private_values(payload)), span("ui.backend_request", method=method, route=route):
            value = self._request_once(method, path, payload=payload, params=params, validate=validate)
            with log_context(request_id=value.get("request_id"), session_id=value.get("session_id", session_id)):
                event("ui.backend_response", method=method, route=route, status=value.get("status"),
                      answer_status=value["answer"].get("status") if isinstance(value.get("answer"), dict) else None)
            return value

    def _request_once(self, method, path, *, payload=None, params=None, validate):
        mutation = method == "POST"
        try:
            response = self._client.request(method, self.base_url + path, json=payload,
                                            params=params, follow_redirects=False)
        except httpx.RequestError as exc:
            exception("ui.backend_transport_failed", exc, method=method)
            uncertain = mutation and not isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout))
            message = "Backend locale non raggiungibile." if not uncertain else "Esito della richiesta non ancora noto. " + _RECOVER
            raise BackendError(message, code="transport_error", uncertain=uncertain) from exc
        if response.status_code != 200:
            event("ui.backend_rejected", level="WARNING", method=method, status_code=response.status_code)
            uncertain = mutation and response.status_code >= 500
            try:
                problem = response.json()
            except ValueError:
                problem = {}
            code = problem.get("code", "http_error") if isinstance(problem, dict) else "http_error"
            if not isinstance(code, str):
                code = "http_error"
            messages = {
                "pending_approval": "Risolvi prima la proposta in attesa di approvazione.",
                "busy": "Il backend sta elaborando un'altra richiesta. Attendi e aggiorna la sessione.",
                "not_found": "Sessione o elemento non trovato.",
                "approval_mismatch": "La conferma non corrisponde alla proposta corrente. Aggiorna la sessione.",
                "session_mismatch": "La proposta appartiene a una sessione diversa.",
                "expired": "La proposta è scaduta. Prepara una nuova proposta.",
            }
            message = messages.get(code, f"Richiesta rifiutata dal backend (HTTP {response.status_code}).")
            if uncertain:
                message += " " + _RECOVER
            raise BackendError(message, status_code=response.status_code, code=code, uncertain=uncertain)
        try:
            value = response.json()
            validate(value)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            exception("ui.backend_contract_failed", exc, method=method, status_code=200)
            message = "Risposta del backend non valida: contenuto non visualizzato."
            if mutation:
                message += " " + _RECOVER
            raise BackendError(message, status_code=200, code="invalid_response", uncertain=mutation) from exc
        return value

    def health(self):
        def validate(value):
            _simulated(value)
            if value.get("status") != "ok" or value.get("generation_default") != "extractive_only":
                raise ValueError("Invalid backend health contract")
        return self._request("GET", "/health", validate=validate)

    def asset(self, asset_id):
        try:
            AssetArgs.model_validate({"asset_id": asset_id})
        except ValidationError as exc:
            raise BackendError("Identificativo asset non valido.", code="invalid_arguments") from exc
        def validate(value):
            AssetResult.model_validate(value)
            if value["asset"] is not None and value["asset"]["asset_id"] != asset_id:
                raise ValueError("Asset identity mismatch")
        return self._request("GET", f"/mock/cmms/assets/{_identifier(asset_id)}", validate=validate)

    def chat(self, payload):
        try:
            request = ChatRequest.model_validate(payload).model_dump()
        except ValidationError as exc:
            raise BackendError("Controlla i campi della richiesta.", code="invalid_arguments") from exc
        return self._request("POST", "/chat", payload=request,
                             validate=lambda value: _agent_response(value, request["session_id"]))

    def state(self, session_id):
        return self._request("GET", f"/sessions/{_identifier(session_id)}",
                             validate=lambda value: _agent_response(value, session_id))

    def recover(self, session_id):
        return self._request("POST", f"/sessions/{_identifier(session_id)}/recover",
                             validate=lambda value: _agent_response(value, session_id))

    def proposal(self, proposal_id, session_id):
        _identifier(session_id)
        return self._request("GET", f"/actions/{_identifier(proposal_id)}", params={"session_id": session_id},
                             validate=lambda value: _proposal(value, session_id, proposal_id))

    def decide(self, proposal_id, session_id, payload_hash, decision):
        try:
            request = DecisionRequest.model_validate({"session_id": session_id, "payload_hash": payload_hash,
                                                       "decision": decision}).model_dump()
        except ValidationError as exc:
            raise BackendError("Conferma non valida. Aggiorna la proposta.", code="invalid_arguments") from exc
        return self._request("POST", f"/actions/{_identifier(proposal_id)}/decision", payload=request,
                             validate=lambda value: _agent_response(value, session_id, proposal_id=proposal_id,
                                                                     payload_hash=payload_hash))

    def conversation(self, session_id):
        def validate(value):
            _simulated(value)
            if value.get("session_id") != session_id or not isinstance(value.get("turns"), list):
                raise ValueError("Invalid conversation")
            seen = set()
            for turn in value["turns"]:
                if not isinstance(turn, dict) or not isinstance(turn.get("message"), str) or not isinstance(turn.get("request_id"), str):
                    raise ValueError("Invalid conversation turn")
                if turn["request_id"] in seen:
                    raise ValueError("Duplicate conversation turn")
                seen.add(turn["request_id"])
                _agent_response(turn["response"], session_id, request_id=turn["request_id"])
            if value["latest"] is not None:
                _agent_response(value["latest"], session_id)
        return self._request("GET", f"/sessions/{_identifier(session_id)}/conversation", validate=validate)

    def trace(self, session_id, request_id):
        if not isinstance(request_id, str) or not re.fullmatch(r"REQ-[a-f0-9]{32}", request_id):
            raise BackendError("Identificativo richiesta non valido.", code="invalid_arguments")
        def validate(value):
            _simulated(value)
            if value.get("session_id") != session_id or value.get("request_id") != request_id:
                raise ValueError("Trace identity mismatch")
            if value.get("route") not in _ROUTES and value.get("route") is not None:
                raise ValueError("Invalid trace route")
            if value.get("status") not in _STATUSES or not _strings(value.get("nodes")) or not _strings(value.get("next_nodes")):
                raise ValueError("Invalid trace state")
            if type(value.get("audit_truncated")) is not bool:
                raise ValueError("Invalid trace metadata")
            if "generation_diagnostics" in value:
                from local_rag.agentic.generation_diagnostics import validate_generation_diagnostics
                if value.get("route") != "document_qa":
                    raise ValueError("Generation diagnostics require a document request")
                validate_generation_diagnostics(value["generation_diagnostics"])
            for key in ("graph_events", "tool_calls"):
                if not isinstance(value.get(key), list):
                    raise ValueError("Invalid trace events")
                for event in value[key]:
                    if (not isinstance(event, dict) or event.get("simulation") is not True
                            or event.get("session_id") != session_id or event.get("request_id") != request_id):
                        raise ValueError("Trace event identity mismatch")
        return self._request("GET", f"/sessions/{_identifier(session_id)}/trace", params={"request_id": request_id}, validate=validate)

    def _admin_request(self, method, path, *, payload=None, validate):
        try:
            return self._request(method, path, payload=payload, validate=validate)
        except BackendError as exc:
            if exc.uncertain:
                raise BackendError(
                    "Esito dell'operazione documentale non ancora noto. Premi Aggiorna stato e controlla gli ultimi caricamenti prima di riprovare.",
                    status_code=exc.status_code, code=exc.code, uncertain=True,
                ) from exc
            messages = {
                "admin_busy": "Un'altra elaborazione documentale è attiva. Attendi e premi Aggiorna stato.",
                "duplicate_content": "Il contenuto è già registrato con un'altra identità o revisione. Controlla il catalogo.",
                "revision_exists": "Questa revisione esiste già. Controlla il caricamento precedente o usa la revisione corretta.",
                "not_ready": "La revisione non ha ancora completato indicizzazione e verifica.",
                "review_required": "Leggi e conferma le segnalazioni prima di attivare la revisione.",
                "stale_generation": "Il corpus è cambiato durante l'elaborazione. Aggiorna stato e riprova l'elaborazione prima di attivare.",
                "source_changed": "Il file salvato non supera il controllo di integrità. La revisione attiva resta invariata.",
                "invalid_document": "Il formato o il contenuto del file non è valido. Usa un PDF o DOCX non vuoto, entro 10 MiB.",
                "not_retryable": "Si può riprovare solo un'elaborazione fallita. Aggiorna stato per vedere il risultato corrente.",
                "no_active_corpus": "Non è disponibile un corpus attivo verificato; il caricamento non può iniziare.",
                "document_processing_error": "Il backend non ha completato la verifica documentale. La revisione attiva resta invariata; controlla lo stato dell'elaborazione.",
                "candidate_invalid": "Le fonti o gli indici non superano la verifica. La revisione precedente resta attiva: aggiorna stato e riprova l'elaborazione.",
            }
            message = messages.get(exc.code)
            if message is None and exc.status_code == 422:
                message = "Controlla nome del file, titolo, revisione, lingua e dimensione: il backend ha rifiutato i dati del caricamento."
            if message:
                raise BackendError(message, status_code=exc.status_code, code=exc.code) from exc
            raise

    def admin_documents(self):
        def validate(value):
            if not isinstance(value, dict) or value.get("prototype") is not True or not isinstance(value.get("documents"), list):
                raise ValueError("Invalid document catalog")
            if value.get("active_generation") is not None and not isinstance(value["active_generation"], str):
                raise ValueError("Invalid active generation")
            for family in value["documents"]:
                if not isinstance(family, dict) or not all(isinstance(family.get(k), str) for k in ("document_id", "title")):
                    raise ValueError("Invalid document family")
                if not isinstance(family.get("versions"), list):
                    raise ValueError("Invalid revision list")
                if family.get("active_version_id") is not None and not isinstance(family["active_version_id"], str):
                    raise ValueError("Invalid active revision")
                for version in family["versions"]:
                    if not isinstance(version, dict) or not all(isinstance(version.get(k), str) for k in
                        ("version_id", "filename", "title", "revision", "language", "registered_at")):
                        raise ValueError("Invalid document revision")
                    if version.get("status") not in {"active", "historical", "staged"}:
                        raise ValueError("Invalid revision state")
        return self._admin_request("GET", "/admin/documents", validate=validate)

    def admin_jobs(self):
        def validate(value):
            if not isinstance(value, dict) or value.get("prototype") is not True or not isinstance(value.get("jobs"), list):
                raise ValueError("Invalid document job list")
            for job in value["jobs"]:
                _admin_job(job)
        return self._admin_request("GET", "/admin/jobs", validate=validate)

    def admin_job(self, job_id):
        return self._admin_request("GET", f"/admin/jobs/{_identifier(job_id)}",
                                   validate=lambda value: _admin_job(value, job_id))

    def admin_upload(self, payload):
        # Metadata/content are passed unchanged; the backend validates formats,
        # size, duplicate identity, authority and processing requirements.
        return self._admin_request("POST", "/admin/documents", payload=payload, validate=_admin_job)

    def admin_activate(self, job_id, *, acknowledge_warnings=False):
        return self._admin_request("POST", f"/admin/jobs/{_identifier(job_id)}/activate",
                                   payload={"acknowledge_warnings": acknowledge_warnings},
                                   validate=lambda value: _admin_job(value, job_id))

    def admin_retry(self, job_id):
        return self._admin_request("POST", f"/admin/jobs/{_identifier(job_id)}/retry",
                                   validate=lambda value: _admin_job(value, job_id))
