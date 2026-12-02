"""Lightweight counting with the existing Qwen tokenizer and chat template."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time


class LightQwenTokenizer:
    """Render the actual local template without importing Transformers/Torch.

    Only text chat is supported. The existing local tokenizer.json already contains
    its special tokens. Exact agreement with AutoTokenizer is regression-tested.
    """
    def __init__(self, root: Path):
        started = time.perf_counter()
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        from tokenizers import Tokenizer
        self.path = Path.home() / ".lmstudio/models/lmstudio-community/Qwen2.5-3B-Instruct-MLX-4bit"
        if not (self.path / "model.safetensors").is_file():
            raise ValueError("The approved existing Qwen model is missing")
        config_bytes = (self.path / "tokenizer_config.json").read_bytes()
        tokenizer_bytes = (self.path / "tokenizer.json").read_bytes()
        config = json.loads(config_bytes)
        self.tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(config["chat_template"])
        self.identity = {"tokenizer_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
                         "config_sha256": hashlib.sha256(config_bytes).hexdigest()}
        self.metrics = {"load_seconds": time.perf_counter()-started, "implementation": "local tokenizers + stored Jinja template; no Torch"}

    def render(self, messages):
        if not messages or any(m.get("role") not in {"system", "user", "assistant"}
                               or not isinstance(m.get("content"), str) or m.get("tool_calls") for m in messages):
            raise ValueError("Only nonempty text-chat messages without tool calls are supported")
        return self.template.render(messages=messages, tools=None, add_generation_prompt=True)

    def count_chat(self, messages):
        return self.count(self.render(messages))

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)
