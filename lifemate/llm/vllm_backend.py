"""vLLM offline backend with grammar-constrained decoding (XGrammar).

Usage facts checked against the vLLM 0.31 sources and the Qwen3.5 model card / chat template:
- structured outputs: SamplingParams(structured_outputs=StructuredOutputsParams(json=schema)); older vLLM releases
  used SamplingParams(guided_decoding=GuidedDecodingParams(json=schema)), which is kept as a fallback;
- compact JSON (", " / ": " separators, see llm/grammar.py) needs the engine option
  structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True};
- Qwen3.5 thinks by default; chat_template_kwargs {"enable_thinking": False} makes the generation prompt end with an
  empty <think></think> block, and the template renders this turn's earlier assistant messages the same way;
- Qwen3.5 checkpoints are multimodal; language_model_only=True loads the text model only;
- tool results use role "tool": the template groups them into a user turn inside <tool_response> tags;
- VLLM_BATCH_INVARIANT=1 makes results independent of batch composition (set in runtime/determinism.py);
- SamplingParams(logprobs=0) makes each CompletionOutput carry cumulative_logprob (the log-probability of the sampled
  tokens, from the raw logits by default) and token_ids; their ratio is the mean token log-probability used as a
  tie-break between candidates (agent/select.py).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .base import Candidate, vote


@dataclass
class VLLMConfig:
    model: str
    tokenizer: str | None = None
    dtype: str = "bfloat16"
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.80
    seed: int = 2026
    language_model_only: bool = True
    enable_prefix_caching: bool = True
    enforce_eager: bool = False
    max_tokens: int = 512
    chat_template_kwargs: dict = field(default_factory=lambda: {"enable_thinking": False})
    chat_template: str | None = None  # path of a .jinja file, for checkpoints whose tokenizer has none built in
    trust_remote_code: bool = False
    # step(): greedy, or majority vote over `votes` samples (the first is greedy). The agent loop calls candidates()
    # instead and sets the count itself (agent.candidates in the system config); the sampling settings below apply.
    votes: int = 1
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    extra_engine_args: dict = field(default_factory=dict)


def _structured(schema: dict | None, sampling_kwargs: dict):
    from vllm import SamplingParams
    if schema is None:
        return SamplingParams(**sampling_kwargs)
    try:
        from vllm.sampling_params import StructuredOutputsParams
        return SamplingParams(**sampling_kwargs,
                              structured_outputs=StructuredOutputsParams(json=schema, disable_any_whitespace=True))
    except ImportError:  # vLLM < 0.11
        from vllm.sampling_params import GuidedDecodingParams
        return SamplingParams(**sampling_kwargs, guided_decoding=GuidedDecodingParams(json=schema))


class VLLMBackend:
    def __init__(self, config: VLLMConfig):
        from vllm import LLM
        self.config = config
        engine_args = dict(model=config.model, tokenizer=config.tokenizer or config.model, dtype=config.dtype,
                           max_model_len=config.max_model_len, gpu_memory_utilization=config.gpu_memory_utilization,
                           seed=config.seed, enable_prefix_caching=config.enable_prefix_caching,
                           enforce_eager=config.enforce_eager, trust_remote_code=config.trust_remote_code,
                           structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True})
        if config.language_model_only:
            engine_args["language_model_only"] = True
        engine_args.update(config.extra_engine_args)
        self.llm = LLM(**engine_args)
        self.tokenizer = self.llm.get_tokenizer()
        self.template = open(config.chat_template, encoding="utf-8").read() if config.chat_template else None

    def render(self, messages: list[dict]) -> str:
        kwargs = dict(self.config.chat_template_kwargs)
        if self.template:
            kwargs["chat_template"] = self.template
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)

    def count_tokens(self, messages: list[dict]) -> int:
        return len(self.tokenizer(self.render(messages), add_special_tokens=False)["input_ids"])

    def candidates(self, messages: list[dict], schema: dict | None, n: int) -> list[Candidate]:
        """One greedy output followed by n-1 seeded samples of the same prompt, decoded in one batch (the shared
        prompt is computed once thanks to prefix caching). Seeds are fixed, so the list is reproducible."""
        prompt = self.render(messages)
        common = dict(max_tokens=self.config.max_tokens, logprobs=0 if n > 1 else None)
        requests = [_structured(schema, dict(common, temperature=0.0, seed=self.config.seed))]
        for i in range(1, max(n, 1)):
            requests.append(_structured(schema, dict(common, temperature=self.config.temperature,
                                                     top_p=self.config.top_p, top_k=self.config.top_k,
                                                     seed=self.config.seed + i)))
        outputs = self.llm.generate([prompt] * len(requests), requests, use_tqdm=False)
        result = []
        for o in outputs:
            out = o.outputs[0]
            total, length = out.cumulative_logprob, len(out.token_ids or [])
            result.append(Candidate(out.text, total / length if total is not None and length else 0.0))
        return result

    def step(self, messages: list[dict], schema: dict | None) -> str:
        texts = [c.text for c in self.candidates(messages, schema, self.config.votes)]
        return texts[0] if len(texts) == 1 else vote(texts)


def schema_size(schema: dict) -> int:
    return len(json.dumps(schema))
