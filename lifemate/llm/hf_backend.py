"""Plain transformers backend with the XGrammar logits processor (xgrammar.contrib.hf). Slower than vLLM; used when
vLLM is unavailable (local debugging, CPU) and to cross-check vLLM outputs. Greedy decoding only."""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class HFConfig:
    model: str
    dtype: str = "bfloat16"
    device: str = "cuda"
    max_tokens: int = 512
    chat_template_kwargs: dict = field(default_factory=lambda: {"enable_thinking": False})
    chat_template: str | None = None
    trust_remote_code: bool = False


class HFBackend:
    def __init__(self, config: HFConfig):
        import torch
        import xgrammar as xgr
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        self.config = config
        self.torch = torch
        self.xgr = xgr
        remote = config.trust_remote_code
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, trust_remote_code=remote)
        self.model = AutoModelForCausalLM.from_pretrained(config.model, dtype=getattr(torch, config.dtype),
                                                          device_map=config.device, trust_remote_code=remote)
        self.model.eval()
        model_config = AutoConfig.from_pretrained(config.model, trust_remote_code=remote)
        text_config = getattr(model_config, "text_config", model_config)
        info = xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=text_config.vocab_size)
        self.compiler = xgr.GrammarCompiler(info)
        self._cache: dict[str, object] = {}
        self.template = open(config.chat_template, encoding="utf-8").read() if config.chat_template else None

    def render(self, messages: list[dict]) -> str:
        kwargs = dict(self.config.chat_template_kwargs)
        if self.template:
            kwargs["chat_template"] = self.template
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)

    def count_tokens(self, messages: list[dict]) -> int:
        return len(self.tokenizer(self.render(messages), add_special_tokens=False)["input_ids"])

    def _grammar(self, schema: dict):
        key = json.dumps(schema, sort_keys=True)
        if key not in self._cache:
            self._cache[key] = self.compiler.compile_json_schema(json.dumps(schema), any_whitespace=False)
        return self._cache[key]

    def candidates(self, messages: list[dict], schema: dict | None, n: int = 1, start: int = 0,
                   role: str = "executor"):
        from .base import Candidate
        if start > 0:
            return []  # greedy only: n, start and role are ignored
        return [Candidate(self.step(messages, schema))]

    def step(self, messages: list[dict], schema: dict | None) -> str:
        from xgrammar.contrib.hf import LogitsProcessor
        inputs = self.tokenizer(self.render(messages), return_tensors="pt", add_special_tokens=False)
        inputs = inputs.to(self.model.device)
        processors = [LogitsProcessor(self._grammar(schema))] if schema is not None else None
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.config.max_tokens, do_sample=False,
                                      logits_processor=processors)
        return self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
