"""Local-only model selection with sequential Qwen lifecycle management.

No weights are loaded by the tokenizer. The LM adapter reuses the established
JSON transport, exact server/local token guard, and owned-instance cleanup.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime
import fcntl
import hashlib
from importlib import metadata
import json
from pathlib import Path
import time

from local_rag.core.artifacts import configure_offline
from local_rag.models.embedding import assert_lm_studio_unloaded
from local_rag.models.lm_studio import LocalQwen


_MODELS = {
    "qwen25": {"repo": "lmstudio-community/Qwen2.5-3B-Instruct-MLX-4bit",
               "api_key": "qwen2.5-3b-instruct-mlx"},
    "qwen3": {"repo": "lmstudio-community/Qwen3-4B-Instruct-2507-MLX-4bit",
              "api_key": "qwen3-4b-instruct-2507-mlx"},
}


def model_spec(alias: str) -> dict:
    """Return a fresh explicit configuration; no lookup, download, or API call."""
    if not isinstance(alias, str) or alias not in _MODELS:
        raise ValueError("Select the approved qwen25 or qwen3 model alias")
    entry = _MODELS[alias]
    return {"alias": alias, **entry,
            "local_path": str(Path.home() / ".lmstudio/models" / entry["repo"]),
            "identifier": f"local-rag-{alias}", "context_limit": 4096, "parallel": 1}


def _validated_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError("Model specification must be an approved model_spec dictionary")
    expected = model_spec(spec.get("alias"))
    if any(spec.get(key) != value for key, value in expected.items()):
        raise ValueError("Model path/key/context/instance differs from the approved comparison configuration")
    return deepcopy(spec)


def _template_text(path, config):
    # Transformers gives the separate local template priority over legacy JSON.
    separate = path / "chat_template.jinja"
    if separate.is_file():
        return separate.read_text(encoding="utf-8"), separate.name
    template = config.get("chat_template")
    if isinstance(template, list):
        template = {entry["name"]: entry["template"] for entry in template}
    if isinstance(template, dict):
        if "default" not in template:
            raise ValueError("Multiple stored chat templates require an explicit default")
        template = template["default"]
    if not isinstance(template, str) or not template.strip():
        raise ValueError("The downloaded model has no nonempty stored chat template")
    return template, "tokenizer_config.json:chat_template"


def _compile_template(text):
    from jinja2 import exceptions, nodes
    from jinja2.ext import Extension
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class GenerationText(Extension):
        # Generation annotations track assistant masks in Transformers; those
        # masks are not used here. Their body still renders identically.
        tags = {"generation"}

        def parse(self, parser):
            line = next(parser.stream).lineno
            body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
            return nodes.CallBlock(self.call_method("body_text"), [], [], body).set_lineno(line)

        def body_text(self, caller):
            return caller()

    def raise_exception(message):
        raise exceptions.TemplateError(message)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                extensions=[GenerationText, "jinja2.ext.loopcontrols"])
    environment.filters["tojson"] = lambda value, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    environment.globals["raise_exception"] = raise_exception
    environment.globals["strftime_now"] = lambda format: datetime.now().strftime(format)
    return environment.from_string(text)


class ConfiguredTokenizer:
    """Use each model's own local tokenizer and actual stored text-chat template."""
    def __init__(self, root: Path, spec: dict):
        started = time.perf_counter()
        self.spec = _validated_spec(spec)
        self.path = Path(self.spec["local_path"])
        configure_offline(Path(root))
        weights = self.path / "model.safetensors"
        index = self.path / "model.safetensors.index.json"
        if not weights.is_file() and not index.is_file():
            raise ValueError("The approved model must already be downloaded; no automatic download is permitted")
        if index.is_file():
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            if not shards or any(not (self.path / shard).is_file() for shard in shards):
                raise ValueError("The approved local model is missing indexed weight shards")
        config_bytes = (self.path / "tokenizer_config.json").read_bytes()
        tokenizer_bytes = (self.path / "tokenizer.json").read_bytes()
        config = json.loads(config_bytes)
        template, template_source = _template_text(self.path, config)
        from tokenizers import Tokenizer
        self.tokenizer = Tokenizer.from_file(str(self.path / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.template = _compile_template(template)
        self.special_tokens = {}
        for name in ("bos_token", "eos_token", "pad_token", "unk_token", "sep_token", "cls_token", "mask_token", "additional_special_tokens"):
            value = config.get(name)
            if isinstance(value, dict):
                value = value.get("content")
            elif isinstance(value, list):
                value = [item.get("content") if isinstance(item, dict) else item for item in value]
            if value is not None:
                self.special_tokens[name] = value
        self.identity = {"model_alias": self.spec["alias"], "repo": self.spec["repo"],
                         "tokenizer_sha256": hashlib.sha256(tokenizer_bytes).hexdigest(),
                         "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
                         "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
                         "template_source": template_source}
        self.metrics = {"load_seconds": time.perf_counter()-started,
                        "implementation": "local tokenizers + actual stored Jinja template; no Torch/Transformers",
                        "tokenizers_version": metadata.version("tokenizers"), "jinja2_version": metadata.version("jinja2"),
                        "truncation": False, "padding": False}

    def render(self, messages):
        if not isinstance(messages, list) or not messages or any(
                not isinstance(message, dict) or message.get("role") not in {"system", "user", "assistant"}
                or not isinstance(message.get("content"), str) or message.get("tool_calls")
                or any(message.get(key) is not None for key in ("reasoning", "reasoning_content", "thinking"))
                for message in messages):
            raise ValueError("Only nonempty text-chat messages without tools or separate reasoning are supported")
        return self.template.render(messages=messages, tools=None, add_generation_prompt=True, **self.special_tokens)

    def token_ids(self, messages):
        return self.tokenizer.encode(self.render(messages), add_special_tokens=False).ids

    def count_chat(self, messages):
        return len(self.token_ids(messages))

    def count(self, text):
        if not isinstance(text, str):
            raise ValueError("Token counting requires text")
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)


class ConfiguredQwen(LocalQwen):
    """One approved local Qwen model at a time, always 4K context/parallel 1."""
    def __init__(self, root: Path, tokenizer, spec: dict, *, timeout=180):
        self.spec = _validated_spec(spec)
        if getattr(tokenizer, "spec", None) != self.spec:
            raise ValueError("Tokenizer and selected Qwen model specifications differ")
        super().__init__(Path(root), tokenizer, context_limit=4096, timeout=timeout)
        self.identifier = self.spec["identifier"]
        self.metrics.update(model=self.spec["repo"].split("/")[-1], model_alias=self.spec["alias"],
                            model_spec=deepcopy(self.spec), tokenizer_identity=deepcopy(getattr(tokenizer, "identity", None)))

    def __enter__(self):
        path = self.root / "data/.heavy-model.lock"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = path.open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.metrics["preflight"] = assert_lm_studio_unloaded()
            self.load_attempted = True
            load = self._cli(["load", self.spec["api_key"], "--context-length", "4096", "--parallel", "1",
                              "--identifier", self.identifier, "--ttl", "600", "--yes"])
            self.metrics["load"] = load
            if load["returncode"]:
                raise RuntimeError("LM Studio could not load the selected approved Qwen model")
            self.loaded = True
            state = self._state()
            instances = [(model["key"], instance) for model in state["models"] for instance in model["loaded_instances"]]
            if (len(instances) != 1 or instances[0][0] != self.spec["api_key"]
                    or instances[0][1]["id"] != self.identifier
                    or instances[0][1]["config"].get("context_length") != 4096
                    or instances[0][1]["config"].get("parallel") != 1):
                raise RuntimeError("Loaded comparison model/instance/configuration differs from the selected specification")
            self.metrics["verified_instance"] = instances[0][1]
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise
