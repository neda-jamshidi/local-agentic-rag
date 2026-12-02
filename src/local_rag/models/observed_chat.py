"""Metadata-only observations around a supplied local model adapter.

Composition keeps the original model constructor and injected test doubles.
No prompt, inference parameter, lifecycle ownership or validator is changed.
"""
import time
from local_rag.core.observability import event, observed


class ObservedQwen:
    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    @observed("model.qwen_load")
    def __enter__(self):
        started = time.perf_counter()
        event("model.lifecycle_started", model=self.metrics.get("model"), operation="load")
        self.model.__enter__()
        event("model.lifecycle_finished", model=self.metrics.get("model"), operation="load",
              status="verified", duration_ms=(time.perf_counter()-started)*1000)
        return self

    @observed("model.qwen_inference")
    def complete(self, messages, schema, *, max_tokens=700, purpose="answer"):
        event("generation.inference_started", model=self.metrics.get("model"), purpose=purpose,
              output_token_budget=max_tokens, context_limit=getattr(self.model, "context_limit", None))
        started = time.perf_counter()
        result = self.model.complete(messages, schema, max_tokens=max_tokens, purpose=purpose)
        event("generation.inference_finished", level="WARNING" if result.get("error") else "INFO",
              model=self.metrics.get("model"), purpose=purpose, duration_ms=(time.perf_counter()-started)*1000,
              local_prompt_tokens=result.get("local_prompt_tokens"),
              server_prompt_tokens=(result.get("usage") or {}).get("prompt_tokens"),
              completion_tokens=(result.get("usage") or {}).get("completion_tokens"),
              finish_reason=result.get("finish_reason"), accepted=not bool(result.get("error")),
              reason_code="token_accounting_or_finish_guard" if result.get("error") else "transport_completed")
        return result

    @observed("model.qwen_release")
    def __exit__(self, *args):
        started = time.perf_counter()
        event("model.lifecycle_started", model=self.metrics.get("model"), operation="unload")
        result = self.model.__exit__(*args)
        event("model.lifecycle_finished", model=self.metrics.get("model"), operation="unload",
              status="verified" if (self.metrics.get("after_unload") or {}).get("loaded_instances") == [] else "unverified",
              duration_ms=(time.perf_counter()-started)*1000)
        return result
