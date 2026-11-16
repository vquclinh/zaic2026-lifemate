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
- SamplingParams(logprobs=0) makes each CompletionOutput carry cumulative_logprob (the log-probability of the sampled
  tokens, from the raw logits by default) and token_ids; it is requested whenever several candidates are decoded
  (Candidate.logprob, the mean token log-probability) and by GRPO rollouts (training/batching.py); it does not change
  what is sampled;
- LoRA adapters: LLM(enable_lora=True, max_loras=k, max_lora_rank=r) and generate(..., lora_request=[LoRARequest(name,
  int_id, path) or None per prompt]); one engine serves every role, the base weights are shared;

Roles: `adapters` maps a name to a LoRA folder and `roles` maps plan / executor to an adapter name. A role without an
adapter uses the base model. The final system serves one adapter for both roles; candidate 0 is its greedy output
and later candidates are seeded samples (agent.candidates = 5: the vote of agent/select.py).

Rendering (`render`, llm/chat.py): "template" renders the whole conversation with the chat template at every step;
"incremental" extends the previous prompt with the decoded action and the new tool message and passes token ids, the
rendering the trainer uses (scripts/train_lora.py), so adapters are served with render: incremental.

Training rollouts (scripts/rollouts.py) use `prepare` / `collect` through a batcher (training/batching.py) and pass
their own seed, with `greedy_first: false` so that candidate 0 is sampled as well.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .base import Candidate, vote
from .chat import ChatRenderer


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
    adapters: dict = field(default_factory=dict)  # name -> LoRA folder
    roles: dict = field(default_factory=dict)  # plan / executor -> adapter name
    max_lora_rank: int = 64
    render: str = "template"  # template | incremental (llm/chat.py)
    greedy_first: bool = True  # False: every candidate is sampled (training rollouts)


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
        if config.adapters:
            engine_args.update(enable_lora=True, max_loras=len(config.adapters), max_lora_rank=config.max_lora_rank)
        engine_args.update(config.extra_engine_args)
        self.llm = LLM(**engine_args)
        self.loras = {}
        if config.adapters:
            from vllm.lora.request import LoRARequest
            self.loras = {name: LoRARequest(name, i + 1, path) for i, (name, path) in enumerate(config.adapters.items())}
        self.tokenizer = self.llm.get_tokenizer()
        template = open(config.chat_template, encoding="utf-8").read() if config.chat_template else None
        self.renderer = ChatRenderer(self.tokenizer, config.chat_template_kwargs, template, config.render)

    def render(self, messages: list[dict]) -> str:
        return self.renderer.prompt_text(messages)

    def prompt(self, messages: list[dict]):
        """What generate() is given: the rendered text (template mode) or the token ids (incremental mode)."""
        if self.renderer.mode == "incremental":
            return {"prompt_token_ids": self.renderer.prompt_ids(messages)}
        return self.renderer.text(messages)

    def count_tokens(self, messages: list[dict]) -> int:
        return self.renderer.count_tokens(messages)

    def _adapters(self, role: str) -> list:
        names = self.config.roles.get(role)
        if not names:
            return [None]
        return [self.loras[name] for name in ([names] if isinstance(names, str) else names)]

    def candidates(self, messages: list[dict], schema: dict | None, n: int = 1, start: int = 0,
                   role: str = "executor") -> list[Candidate]:
        """Candidates start .. start+n-1: the greedy output of each adapter of the role first, then seeded samples,
        decoded in one batch (the shared prompt is computed once thanks to prefix caching). Seeds are fixed, so the
        sequence is reproducible."""
        prompts, requests, loras = self.prepare(messages, schema, n, start, role)
        kwargs = {"lora_request": loras} if self.loras else {}
        return self.collect(self.llm.generate(prompts, requests, use_tqdm=False, **kwargs))

    def prepare(self, messages: list[dict], schema: dict | None, n: int = 1, start: int = 0,
                role: str = "executor", seed: int | None = None,
                logprobs: int | None = None) -> tuple[list, list, list]:
        """(prompts, sampling parameters, LoRA requests) of candidates start .. start+n-1."""
        prompt = self.prompt(messages)
        seed = self.config.seed if seed is None else seed
        adapters = self._adapters(role)
        logprobs = logprobs if logprobs is not None else (0 if start + n > 1 else None)
        common = dict(max_tokens=self.config.max_tokens, logprobs=logprobs)
        requests, loras = [], []
        for i in range(start, start + max(n, 1)):
            if i < len(adapters) and self.config.greedy_first:
                requests.append(_structured(schema, dict(common, temperature=0.0, seed=seed)))
            else:
                requests.append(_structured(schema, dict(common, temperature=self.config.temperature,
                                                         top_p=self.config.top_p, top_k=self.config.top_k,
                                                         seed=seed + i)))
            loras.append(adapters[i % len(adapters)])
        return [prompt] * len(requests), requests, loras

    def collect(self, outputs) -> list[Candidate]:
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
