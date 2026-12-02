"""Private, correlated JSONL logging shared by the API, UI and model workers.

Only application-owned metadata is emitted: never pass prompts, document text,
answers, tool payloads or credentials. This boundary additionally redacts known
sensitive keys/patterns. Tracebacks retain every frame but omit locals/source code.
No external logging service, dependencies or model imports are used.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import fcntl
import hashlib
import inspect
import json
import logging
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

_REDACTED = "[REDACTED]"
_DEFAULT_ROOT = Path(__file__).resolve().parents[3]
_root = ContextVar("local_rag_log_root", default=None)
_request = ContextVar("local_rag_log_request", default=None)
_session = ContextVar("local_rag_log_session", default=None)
_sensitive = ContextVar("local_rag_log_sensitive", default=())
_MAX_DEPTH = 12
_MAX_ITEMS = 250
_MAX_STRING = 4000
_SENSITIVE_KEYS = {
    "password", "passwd", "secret", "token", "access_token", "refresh_token",
    "api_key", "apikey", "authorization", "cookie", "set_cookie", "credentials",
    "private_key", "email", "phone", "address", "name", "full_name", "username",
    "user", "user_name", "person", "patient", "personal_data", "headers",
    "query", "question", "message", "prompt", "messages", "content", "text",
    "answer", "candidate", "body", "payload", "record_json", "report", "title",
    "description", "arguments", "response", "raw", "stdout", "stderr", "input", "output",
}
_PAYLOAD_KEY = re.compile(r"(?:^|_)(?:raw|payload|prompt|password|credentials|user_report|record_json)(?:_|$)", re.I)
_SECRET_KEY = re.compile(r"(?:^|_)(?:password|passwd|secret|credential|authorization|cookie|api_key|access_token|refresh_token|private_key)(?:_|$)", re.I)
_EMAIL = re.compile(r"[\w.+%-]+@[\w.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<![\w-])(?:\+\d[\d ()-]{7,}\d|\d{3}[- .]\d{3}[- .]\d{4})(?![\w-])")
_HOME = re.compile(r"/(?:Users|home)/[^/\s\"']+")
_AUTH = re.compile(r"\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/-]+=*", re.I)
_ASSIGNMENT = re.compile(r"\b(password|passwd|secret|(?:access[_-]?|refresh[_-]?)?token|api[_-]?key|authorization|credentials|email|phone|username|full[_ ]?name|user[_ ]?report)\s*[:=]\s*[^\r\n]*", re.I)
_QUOTED_VALUE = re.compile(r"\"(?:\\.|[^\"\\])*(?:\"|\\?$)|'(?:\\.|[^'\\])*(?:'|\\?$)", re.S)
_URL = re.compile(r"\b(?:https?|postgres(?:ql)?|mysql)://[^\s\"']+", re.I)
_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def fingerprint(value: str) -> dict:
    """Correlate text without persisting it (a hash is not an anonymization claim)."""
    return {"sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(), "characters": len(value)}


def _identifier(value):
    if value is None or value == "":
        return None
    value = str(value)
    if _IDENTIFIER.fullmatch(value) and not _EMAIL.search(value):
        return value
    return "redacted-" + hashlib.sha256(value.encode()).hexdigest()[:16]


def _scrub_text(value: str) -> str:
    for private in _sensitive.get():
        if private:
            value = value.replace(private, _REDACTED)
    value = _ASSIGNMENT.sub(lambda m: m.group(1) + "=" + _REDACTED, value)
    value = _AUTH.sub(_REDACTED, value)
    # URLs may carry credentials or query values; none are necessary in events.
    value = _URL.sub("[URL REDACTED]", value)
    value = _EMAIL.sub(_REDACTED, value)
    value = _PHONE.sub(_REDACTED, value)
    value = _HOME.sub("/[HOME]", value)
    return value[:_MAX_STRING] + ("…[TRUNCATED]" if len(value) > _MAX_STRING else "")


def sanitize(value: Any, *, _depth: int = 0) -> Any:
    """Fail-closed projection of metadata, with bounded depth and no object repr."""
    if _depth > _MAX_DEPTH:
        return "[DEPTH LIMITED]"
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return _scrub_text(value)
    if isinstance(value, Path):
        return _scrub_text(str(value))
    if isinstance(value, dict):
        result = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= _MAX_ITEMS:
                result["_omitted_items"] = len(value) - _MAX_ITEMS
                break
            if not isinstance(key, str):
                continue
            normalized = re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")
            # Never include arbitrary dict keys with embedded personal data.
            safe_key = _scrub_text(key)[:128]
            private_key = normalized in _SENSITIVE_KEYS or _SECRET_KEY.search(normalized) or _PAYLOAD_KEY.search(normalized)
            # Keep controlled numeric budgets/counts and genuine digest metadata;
            # neither exception permits an arbitrary string payload through.
            safe_metric = normalized in {"prompt_tokens", "prompt_limit", "prompt_token_budget", "output_tokens", "output_token_budget", "input_tokens", "completion_tokens", "payload_bytes"} and isinstance(item, (int, float)) and not isinstance(item, bool)
            safe_digest = normalized in {"payload_hash", "payload_sha256", "prompt_sha256"} and isinstance(item, str) and re.fullmatch(r"[a-fA-F0-9]{64}", item)
            result[safe_key] = (_REDACTED if private_key and not (safe_metric or safe_digest)
                                else sanitize(item, _depth=_depth + 1))
        return result
    if isinstance(value, (tuple, list, set)):
        rows = [sanitize(item, _depth=_depth + 1) for item in list(value)[:_MAX_ITEMS]]
        if len(value) > _MAX_ITEMS:
            rows.append({"_omitted_items": len(value) - _MAX_ITEMS})
        return rows
    return "[OBJECT REDACTED]"


def current_context() -> dict:
    root = _root.get() or os.environ.get("LOCAL_RAG_LOG_ROOT") or _DEFAULT_ROOT
    return {"root": str(Path(root).resolve()),
            "request_id": _identifier(_request.get() if _request.get() is not None else os.environ.get("LOCAL_RAG_REQUEST_ID")),
            "session_id": _identifier(_session.get() if _session.get() is not None else os.environ.get("LOCAL_RAG_SESSION_ID"))}


def child_environment() -> dict:
    """Copy the environment; never mutate it while concurrent requests are active."""
    env = dict(os.environ)
    context = current_context()
    env["LOCAL_RAG_LOG_ROOT"] = context["root"]
    for name in ("request_id", "session_id"):
        key = "LOCAL_RAG_" + name.upper()
        if context[name] is None:
            env.pop(key, None)
        else:
            env[key] = context[name]
    return env


@contextmanager
def log_context(*, root=None, request_id=None, session_id=None, sensitive_values=()):
    tokens = []
    try:
        for variable, value in ((_root, str(Path(root).resolve()) if root is not None else None),
                                (_request, _identifier(request_id)), (_session, _identifier(session_id))):
            if value is not None:
                tokens.append((variable, variable.set(value)))
        if sensitive_values:
            tokens.append((_sensitive, _sensitive.set(_sensitive.get() + tuple(v for v in sensitive_values if isinstance(v, str) and v))))
        yield current_context()
    finally:
        for variable, token in reversed(tokens):
            variable.reset(token)


def _positive_env(name, default, minimum=1, maximum=100_000_000):
    try:
        value = int(os.environ.get(name, default))
        return min(maximum, max(minimum, value))
    except (ValueError, TypeError):
        return default


class _SharedRotatingHandler(logging.Handler):
    """Lock, reopen, rotate and append as one transaction across processes.

    Holding no open data-file descriptor avoids appending to a renamed backup.
    Existing log files are never truncated. A sidecar advisory lock is not a log.
    """
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.failures = 0

    def emit(self, record):
        try:
            context = getattr(record, "local_rag_context", current_context())
            event_name = getattr(record, "local_rag_event", "application.event")
            fields = getattr(record, "local_rag_fields", {})
            row = {"timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
                   "level": record.levelname, "event": event_name,
                   "request_id": context["request_id"], "session_id": context["session_id"],
                   "pid": os.getpid(),
                   "run_kind": os.environ.get("LOCAL_RAG_LOG_RUN_KIND", "application") if os.environ.get("LOCAL_RAG_LOG_RUN_KIND", "application") in {"application", "test", "smoke"} else "application",
                   "fields": sanitize(fields)}
            # Do not call getMessage()/formatException() on arbitrary logging records.
            encoded = (json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n").encode("utf-8")
            directory = Path(context["root"]) / "logs"
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            path = directory / "app.log"
            lock = directory / ".app.log.lock"
            flags = os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            lock_fd = os.open(lock, flags, 0o600)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                max_bytes = _positive_env("LOCAL_RAG_LOG_MAX_BYTES", 5 * 1024 * 1024, minimum=512)
                backups = _positive_env("LOCAL_RAG_LOG_BACKUP_COUNT", 5, maximum=50)
                size = path.stat().st_size if path.exists() else 0
                if size and size + len(encoded) > max_bytes:
                    for index in range(backups - 1, 0, -1):
                        source = directory / f"app.log.{index}"
                        if source.exists():
                            os.replace(source, directory / f"app.log.{index + 1}")
                    os.replace(path, directory / "app.log.1")
                fd = os.open(path, flags | os.O_APPEND, 0o600)
                try:
                    view = memoryview(encoded)
                    while view:
                        written = os.write(fd, view)
                        view = view[written:]
                finally:
                    os.close(fd)
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)
        except Exception:
            # Logging must never alter a safety/approval/business decision or leak
            # a failed record to stderr. Observable without logging recursively.
            self.failures += 1


_logger = logging.getLogger("local_rag.structured")
_logger.setLevel(logging.DEBUG)
_logger.propagate = False
_handler_lock = threading.Lock()
_handler = None


def _ensure_handler():
    global _handler
    if _handler is None:
        with _handler_lock:
            if _handler is None:
                # Idempotent even if re-imported in an interactive process.
                existing = next((h for h in _logger.handlers if getattr(h, "_local_rag_structured", False)), None)
                _handler = existing or _SharedRotatingHandler()
                _handler._local_rag_structured = True
                if existing is None:
                    _logger.addHandler(_handler)
    return _handler


def configure_logging(root=None) -> Path:
    if root is not None:
        _root.set(str(Path(root).resolve()))
    _ensure_handler()
    return Path(current_context()["root"]) / "logs" / "app.log"


def logging_health() -> dict:
    return {"write_failures": _ensure_handler().failures, "path": str(configure_logging())}


def event(name: str, level: str = "INFO", **fields):
    """Emit controlled event names and sanitized application metadata only."""
    try:
        _ensure_handler()
        level_name = str(level).upper()
        number = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING,
                  "ERROR": logging.ERROR, "CRITICAL": logging.CRITICAL}.get(level_name, logging.INFO)
        threshold = {"DEBUG": logging.DEBUG, "INFO": logging.INFO, "WARNING": logging.WARNING,
                     "ERROR": logging.ERROR}.get(os.environ.get("LOCAL_RAG_LOG_LEVEL", "DEBUG").upper(), logging.DEBUG)
        if number < threshold:
            return
        safe_name = name if re.fullmatch(r"[a-zA-Z0-9_.:-]{1,128}", name) else "application.event"
        _logger.log(number, safe_name, extra={"local_rag_event": safe_name, "local_rag_fields": fields,
                                             "local_rag_context": current_context()})
    except Exception:
        # Never change caller behavior due to logging metadata or filesystem errors.
        pass


def _exception_data(exc, seen=None, *, redact_messages=False):
    seen = set() if seen is None else seen
    if id(exc) in seen:
        return {"type": type(exc).__name__, "cycle": True}
    seen.add(id(exc))
    # Error values commonly contain quoted input. Preserve the error explanation
    # while removing these values, in addition to the general scrubber.
    # Validation libraries echo arbitrary field names as well as submitted values.
    # Keep error types/counts, never locations, input values or validator context.
    validation_types = None
    if redact_messages:
        message = "[REDACTED AT UNTRUSTED BOUNDARY]"
    elif type(exc).__name__ in {"ValidationError", "RequestValidationError", "ResponseValidationError"} and callable(getattr(exc, "errors", None)):
        try:
            entries = exc.errors()
            validation_types = [str(row.get("type", "validation_error")) for row in entries if isinstance(row, dict)]
            validation_types = [code if re.fullmatch(r"[a-z0-9_]{1,80}", code) else "validation_error" for code in validation_types]
            message = f"Data validation failed ({len(entries)} errors; input values and locations redacted)"
        except Exception:
            message = "Data validation failed (details redacted)"
    else:
        # Redact assignments first (including multiword values), then complete or
        # unterminated escaped quoted values, all before clipping the result.
        message = _ASSIGNMENT.sub(lambda m: m.group(1) + "=" + _REDACTED, str(exc))
        message = _QUOTED_VALUE.sub(_REDACTED, message)
        message = _scrub_text(message)
    frames = []
    tb = exc.__traceback__
    root = Path(current_context()["root"])
    while tb is not None:
        filename = Path(tb.tb_frame.f_code.co_filename)
        try:
            location = str(filename.relative_to(root))
        except ValueError:
            location = filename.name
        frames.append({"file": location, "line": tb.tb_lineno, "function": tb.tb_frame.f_code.co_name})
        tb = tb.tb_next
    result = {"type": type(exc).__name__, "error_message": message, "frames": frames}
    if validation_types is not None:
        result["validation_error_types"] = validation_types
    cause = exc.__cause__ or (exc.__context__ if not exc.__suppress_context__ else None)
    if cause is not None:
        result["cause"] = _exception_data(cause, seen, redact_messages=redact_messages)
    if isinstance(exc, BaseExceptionGroup):
        result["exceptions"] = [_exception_data(child, seen, redact_messages=redact_messages) for child in exc.exceptions]
    return result


def exception(name: str, exc=None, *, redact_messages=False, **fields):
    exc = exc or sys.exception()
    try:
        details = _exception_data(exc, redact_messages=redact_messages) if exc is not None else {"type": "UnknownError", "frames": []}
        event(name, level="ERROR", **{**fields, "exception": details})
    except Exception:
        event(name, level="ERROR", error_type=type(exc).__name__)


@contextmanager
def span(name: str, **fields):
    started = time.perf_counter()
    event(name + ".started", **fields)
    try:
        yield
    except BaseException as exc:
        elapsed = round((time.perf_counter() - started) * 1000, 3)
        # LangGraph deliberately raises this control signal for human approval.
        if type(exc).__name__ in {"GraphInterrupt", "GraphBubbleUp"}:
            event(name + ".paused", duration_ms=elapsed, **fields)
        else:
            exception(name + ".failed", exc, duration_ms=elapsed, **fields)
        raise
    else:
        event(name + ".completed", duration_ms=round((time.perf_counter() - started) * 1000, 3), **fields)


def observed(name: str, **fields):
    """Time calls without inspecting or recording function arguments/results."""
    def decorate(function):
        if inspect.iscoroutinefunction(function):
            @wraps(function)
            async def asynchronous(*args, **kwargs):
                with span(name, **fields):
                    return await function(*args, **kwargs)
            return asynchronous
        @wraps(function)
        def synchronous(*args, **kwargs):
            with span(name, **fields):
                return function(*args, **kwargs)
        return synchronous
    return decorate
