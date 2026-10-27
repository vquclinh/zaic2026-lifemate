# Architecture v2: upgrades from the literature review

The review (Claude doc "LifeMate inference architecture review") read 18 papers on multi-agent debate, voting,
planning, verifiers, self-correction, constrained decoding and LLM correction of ASR output. Its conclusion: gains
come from external signals (checks, trained verifiers, task fine-tuning), not from models talking to each other.
Multi-agent debate and intrinsic self-reflection do not beat sampling and voting at equal compute, and do not fit the
30 s / 5B limits.

Architecture v2 keeps one base LLM and adds roles as LoRA adapters on that base (Phase 2 and 3), so the parameter
total stays under the cap:

1. ASR: Qwen3-ASR N-best (optionally fused with a second small ASR).
2. Plan step: request rewrite, mode (act / ask / none), intended calls.
3. Executor loop: grammar-constrained JSON actions.
4. Best-of-N per step: candidates filtered by hard guard checks, majority vote, tie-break.
5. Verifier LoRA (Phase 3): scores surviving candidates for write, stop and ask decisions, no-call included.
6. Guard and one ToolEnv per sample, unchanged.

## Switches (all off in `configs/system_a.yaml`; measured in notebook 02, section 6)

| Upgrade | Switch | Code | Evidence |
|---|---|---|---|
| U1 best-of-N per step | `agent.candidates=N`, `agent.filter_candidates`, `agent.tie_break=greedy\|logprob` | `agent/select.py`, `llm/vllm_backend.py` | Li et al. TMLR 2024; test-time scaling for agents (arXiv 2506.12928); self-certainty (NeurIPS 2025) |
| U2 + U5 plan step with request rewrite | `plan.enabled`, `plan.candidates`, `plan.stop_on_none` | `agent/plan.py`, `PLAN_RULES` in `prompt/builder.py` | Pre-Act (arXiv 2505.09970); alpha-UMi (EMNLP 2024); HyPoradise (NeurIPS 2023) |
| U4b 1-best vs N-best in the prompt | `prompt.nbest` | `prompt/builder.py` | Apple, arXiv 2309.04842: N-best hurts zero-shot, helps after LoRA |
| U4c grounding of exact-match text | `guard.check_grounding` | `guard/grounding.py` | 327 exact strings in train gold come from the final request; DSTC11 speech-aware DST |
| U6 thought field | `grammar.thought=64` | `llm/grammar.py` | CRANE (ICML 2025) |
| U3 verifier LoRA | Phase 3 | | ToolRM (arXiv 2509.11963); GenRM (ICLR 2025) |

Not adopted, with reasons: multi-agent debate, intrinsic self-reflection, tree or beam search against the
environment (every call is recorded), tool retrieval, mixing different LLMs (parameter cap).

Keep rule: a switch stays if it gains at least about 1 point on the 232-sample dev split with real ASR and the
slowest samples stay under the 24 s agent deadline. Rerun the ladder after fine-tuning: N-best and the plan step are
expected to flip from neutral or negative to positive.

Measured so far (CPU, oracle backend): every switch keeps the oracle pipeline at 1.0 on dev; the grounding check
fires on 6 of about 640 checked gold values in train with reference transcripts.
