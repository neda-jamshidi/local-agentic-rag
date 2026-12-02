"""Local Qwen JSON requests and explicit lifecycle; no model downloads."""
from __future__ import annotations

import fcntl
import copy
import json
from pathlib import Path
import resource
import subprocess
import time
import urllib.error
import urllib.request

from local_rag.core.artifacts import configure_offline
from local_rag.models.embedding import assert_lm_studio_unloaded


def transport_schema(schema: dict) -> dict:
    """Remove string-length grammar constraints from a copy, not validation.

    Keep string bounds out of the constrained-decoding grammar. The full
    schema still validates the returned JSON independently. Traverse schema
    positions only, so property names and enum/const/default values survive.
    """
    result = copy.deepcopy(schema)

    def visit(node):
        if not isinstance(node, dict):
            return
        node.pop("minLength", None)
        node.pop("maxLength", None)
        for keyword in ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas"):
            if isinstance(node.get(keyword), dict):
                for value in node[keyword].values():
                    visit(value)
        for keyword in ("items", "additionalItems", "additionalProperties", "contains", "propertyNames",
                        "not", "if", "then", "else", "unevaluatedProperties", "unevaluatedItems"):
            value = node.get(keyword)
            if isinstance(value, list):
                for item in value:
                    visit(item)
            else:
                visit(value)
        for keyword in ("allOf", "anyOf", "oneOf", "prefixItems"):
            for item in node.get(keyword, []):
                visit(item)

    visit(result)
    return result


class QwenTokenizer:
    def __init__(self, root: Path):
        configure_offline(root)
        from transformers import AutoTokenizer
        self.path = Path.home() / ".lmstudio/models/lmstudio-community/Qwen2.5-3B-Instruct-MLX-4bit"
        if not (self.path / "model.safetensors").is_file():
            raise ValueError("The approved existing Qwen model is missing")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.path), local_files_only=True, trust_remote_code=False)

    def count_chat(self, messages: list[dict]) -> int:
        tokens = self.tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
        if not isinstance(tokens, list) or any(type(token) is not int for token in tokens):
            raise ValueError("Qwen tokenizer must return a flat token-ID list for context accounting")
        return len(tokens)

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False, truncation=False))


class LocalQwen:
    """Own only a dedicated instance; refuse to disturb preloaded user models."""
    def __init__(self, root: Path, tokenizer, *, context_limit=4096, timeout=180):
        self.root, self.tokenizer, self.context_limit, self.timeout = root, tokenizer, context_limit, timeout
        self.identifier = "local-rag-qwen25"
        self.lms = str(Path.home() / ".lmstudio/bin/lms")
        self.base_url = "http://127.0.0.1:1234"
        self.lock = None
        self.loaded = False
        self.load_attempted = False
        self.last_request_observation = None
        self.metrics = {"model": "Qwen2.5-3B-Instruct-MLX-4bit", "context_length": context_limit,
                        "parallel": 1, "requests": [], "memory_note": "Client RSS excludes full external LM Studio/MLX/Metal footprint"}

    def _cli(self, arguments):
        started = time.perf_counter()
        completed = subprocess.run([self.lms, *arguments], text=True, capture_output=True, timeout=self.timeout)
        return {"seconds": time.perf_counter() - started, "returncode": completed.returncode,
                "stdout": completed.stdout, "stderr": completed.stderr}

    def _state(self):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(self.base_url + "/api/v1/models", timeout=5) as response:
            return json.load(response)

    def __enter__(self):
        path = self.root / "data/.heavy-model.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = path.open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.metrics["preflight"] = assert_lm_studio_unloaded()
            self.load_attempted = True
            load = self._cli(["load", "qwen2.5-3b-instruct-mlx", "--context-length", str(self.context_limit),
                              "--parallel", "1", "--identifier", self.identifier, "--ttl", "600", "--yes"])
            self.metrics["load"] = load
            if load["returncode"]:
                raise RuntimeError("LM Studio could not load the existing Qwen model")
            self.loaded = True
            state = self._state()
            instances = [(m["key"], instance) for m in state["models"] for instance in m["loaded_instances"]]
            if (len(instances) != 1 or instances[0][0] != "qwen2.5-3b-instruct-mlx"
                    or instances[0][1]["id"] != self.identifier
                    or instances[0][1]["config"].get("context_length") != self.context_limit
                    or instances[0][1]["config"].get("parallel") != 1):
                raise RuntimeError("Loaded Qwen instance/configuration differs from the verified configuration")
            self.metrics["verified_instance"] = instances[0][1]
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def complete(self, messages, schema, *, max_tokens=700, purpose="answer"):
        if not self.loaded:
            raise RuntimeError("Qwen must be loaded through its managed context")
        count = self.tokenizer.count_chat(messages)
        if count + max_tokens + 256 > self.context_limit:
            raise ValueError("Qwen request exceeds the explicit context budget; no truncation allowed")
        payload = {"model": self.identifier, "messages": messages, "temperature": 0,
                   "max_tokens": max_tokens, "stream": False,
                   "response_format": {"type": "json_schema", "json_schema": {"name": "grounded_" + purpose,
                                          "strict": True, "schema": transport_schema(schema)}}}
        request = urllib.request.Request(self.base_url + "/v1/chat/completions",
                   data=json.dumps(payload, ensure_ascii=False).encode(),
                   headers={"Content-Type": "application/json"}, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        started = time.perf_counter()
        try:
            with opener.open(request, timeout=self.timeout) as response:
                raw = json.load(response)
        except Exception as exc:
            error = exc
            if isinstance(exc, urllib.error.HTTPError):
                detail = exc.read().decode("utf-8", errors="replace")
                error = RuntimeError(f"LM Studio HTTP {exc.code}: {detail}")
            observation = {"purpose": purpose, "seconds": time.perf_counter() - started,
                           "local_prompt_tokens": count, "max_tokens": max_tokens,
                           "request": payload, "validation_schema": copy.deepcopy(schema),
                           "response": None, "error_type": type(error).__name__, "error": str(error)}
            self.last_request_observation = observation
            self.metrics["requests"].append({k: v for k, v in observation.items()
                                            if k not in {"request", "response", "validation_schema"}})
            # The worker can retain this observation even when no JSON was received.
            error.request_observation = observation
            if error is exc:
                raise
            raise error from exc
        elapsed = time.perf_counter() - started
        choice = raw["choices"][0]
        result = {"purpose": purpose, "seconds": elapsed, "local_prompt_tokens": count,
                  "max_tokens": max_tokens, "usage": raw.get("usage"),
                  "finish_reason": choice.get("finish_reason"), "content": choice["message"].get("content"),
                  "request": payload, "validation_schema": copy.deepcopy(schema), "response": raw}
        self.last_request_observation = result
        self.metrics["requests"].append({k: v for k, v in result.items() if k not in {"request", "response", "content", "validation_schema"}})
        self.metrics["peak_client_process_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if choice.get("finish_reason") != "stop":
            result["error"] = "Model output did not finish normally; do not display as a validated answer"
        server_prompt = (raw.get("usage") or {}).get("prompt_tokens")
        if server_prompt is None or server_prompt != count:
            result["error"] = "Server prompt token count differs from the verified local chat template; truncation cannot be excluded"
        elif server_prompt + max_tokens > self.context_limit:
            result["error"] = "Server prompt accounting violates the requested context budget"
        return result

    def __exit__(self, *args):
        try:
            if self.loaded or self.load_attempted:
                unload = self._cli(["unload", self.identifier])
                self.metrics["unload"] = unload
                self.loaded = False
                self.load_attempted = False
                if unload["returncode"]:
                    raise RuntimeError("Qwen unload failed; stop before loading another heavy model")
                self.metrics["after_unload"] = assert_lm_studio_unloaded()
        finally:
            if self.lock:
                fcntl.flock(self.lock, fcntl.LOCK_UN)
                self.lock.close()
                self.lock = None
