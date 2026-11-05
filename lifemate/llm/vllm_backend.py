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
  tie-break between candidates (agent/select.py);
- LoRA adapters: LLM(enable_lora=True, max_loras=k, max_lora_rank=r) and generate(..., lora_request=[LoRARequest(name,
  int_id, path) or None per prompt]); one engine serves every role, the base weights are shared;
- SamplingParams(logprobs=k) also gives, for every generated token, a dict {token id: Logprob(logprob, rank,
  decoded_token)} of the top-k tokens plus the sampled one (flat_logprobs is off by default). The logits are masked
  by the grammar before the sampler computes them (gpu_model_runner applies the bitmask first), so at the mode value
  only tokens the grammar allows have probability; the plan step reads that position to get P(act / ask / none)
  (agent/plan.py, mode_probs);
- the verifier reads the top-20 next-token log-probabilities (logprobs=20, the engine's default max_logprobs) and
  compares the probability mass of "yes" and "no" tokens.

Roles (round-2 review): `adapters` maps a name to a LoRA folder and `roles` maps plan / executor / verifier to an
adapter name (executor: a list, the ensemble). A role without an adapter uses the base model. With k executor
adapters, candidates 0 .. k-1 are the greedy outputs of each adapter and later candidates are seeded samples taking
the adapters in turn, so a 3-candidate vote with 3 adapters is the ensemble vote of OLISIA (DSTC11 rank 1).

Rendering (`render`, llm/chat.py): "template" renders the whole conversation with the chat template at every step;
"incremental" extends the previous prompt with the decoded action and the new tool message and passes token ids, the
rendering the trainer uses (scripts/train_lora.py), so adapters are served with render: incremental.

Training rollouts (scripts/rollouts.py) use `prepare` / `collect` through a batcher (training/batching.py) and pass
their own seed, with `greedy_first: false` so that candidate 0 is sampled as well.
"""
from __future__ import annotations

import json
import math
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
    roles: dict = field(default_factory=dict)  # plan / verifier -> adapter name; executor -> name or list of names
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
        self._yes_no = None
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
                   role: str = "executor", top_logprobs: int | None = None) -> list[Candidate]:
        """Candidates start .. start+n-1: the greedy output of each adapter of the role first, then seeded samples,
        decoded in one batch (the shared prompt is computed once thanks to prefix caching). Seeds are fixed, so the
        sequence is reproducible and adaptive voting can extend it. With `top_logprobs` = k, every candidate also
        carries its decoded tokens and the top-k alternatives of each (Candidate.tokens / .top)."""
        prompts, requests, loras = self.prepare(messages, schema, n, start, role, top_logprobs=top_logprobs)
        kwargs = {"lora_request": loras} if self.loras else {}
        return self.collect(self.llm.generate(prompts, requests, use_tqdm=False, **kwargs),
                            top=top_logprobs is not None)

    def prepare(self, messages: list[dict], schema: dict | None, n: int = 1, start: int = 0,
                role: str = "executor", seed: int | None = None,
                top_logprobs: int | None = None) -> tuple[list, list, list]:
        """(prompts, sampling parameters, LoRA requests) of candidates start .. start+n-1."""
        prompt = self.prompt(messages)
        seed = self.config.seed if seed is None else seed
        adapters = self._adapters(role)
        logprobs = top_logprobs if top_logprobs is not None else (0 if start + n > 1 else None)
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

    def collect(self, outputs, top: bool = False) -> list[Candidate]:
        result = []
        for o in outputs:
            out = o.outputs[0]
            total, length = out.cumulative_logprob, len(out.token_ids or [])
            candidate = Candidate(out.text, total / length if total is not None and length else 0.0)
            if top and out.logprobs:
                candidate.tokens, candidate.top = self._tokens_and_top(out.token_ids, out.logprobs)
            result.append(candidate)
        return result

    def _token_text(self, token_id: int, entry) -> str:
        text = getattr(entry, "decoded_token", None)
        return text if text is not None else self.tokenizer.decode([token_id])

    def _tokens_and_top(self, token_ids, logprobs) -> tuple[list[str], list[list[tuple[str, float]]]]:
        tokens, top = [], []
        for token_id, alternatives in zip(token_ids, logprobs):
            alternatives = alternatives or {}
            entry = alternatives.get(token_id)
            tokens.append(self._token_text(token_id, entry) if entry is not None else self.tokenizer.decode([token_id]))
            top.append([(self._token_text(t, lp), float(lp.logprob)) for t, lp in alternatives.items()])
        return tokens, top

    def verify(self, conversations: list[list[dict]], role: str = "verifier") -> list[float]:
        """P(yes) / (P(yes) + P(no)) of the next token after each conversation (agent/verifier.py)."""
        from vllm import SamplingParams
        if self._yes_no is None:
            def first_ids(words):
                return {self.tokenizer.encode(w, add_special_tokens=False)[0] for w in words}
            self._yes_no = (first_ids(["yes", "Yes", " yes", " Yes"]), first_ids(["no", "No", " no", " No"]))
        yes, no = self._yes_no
        prompts = [self.prompt(m) for m in conversations]
        params = SamplingParams(max_tokens=1, temperature=0.0, logprobs=20, seed=self.config.seed)
        kwargs = {"lora_request": [self._adapters(role)[0]] * len(prompts)} if self.loras else {}
        outputs = self.llm.generate(prompts, [params] * len(prompts), use_tqdm=False, **kwargs)
        scores = []
        for o in outputs:
            top = (o.outputs[0].logprobs or [{}])[0]
            p_yes = sum(math.exp(lp.logprob) for t, lp in top.items() if t in yes)
            p_no = sum(math.exp(lp.logprob) for t, lp in top.items() if t in no)
            scores.append(p_yes / (p_yes + p_no) if p_yes + p_no > 0 else 0.5)
        return scores

    def step(self, messages: list[dict], schema: dict | None) -> str:
        texts = [c.text for c in self.candidates(messages, schema, self.config.votes)]
        return texts[0] if len(texts) == 1 else vote(texts)


def schema_size(schema: dict) -> int:
    return len(json.dumps(schema))
