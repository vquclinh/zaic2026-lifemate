"""End-to-end inference over a split, in two phases so that only one model is on the GPU at a time:

  1. speech recognition of every user turn (history 1-best, final request N-best), cached to a JSONL file;
  2. the agent loop of every sample: prompt, constrained decoding, guard, one ToolEnv session per sample.

Rules kept here (proposal, Section 9): never open state.json or the environment folder, never call env.get_state(),
exactly one ToolEnv per sample, and always write one line per sample, even after an error or a timeout.
"""
from __future__ import annotations

import gc
import json
import logging
import time
import traceback
from pathlib import Path

from ..agent.layers import (
    ExamplePool,
    ItemCheck,
    needs_rewrite,
    parse_rewrite,
    render_examples,
    rewrite_messages,
    rewrite_schema,
    rewritten_nbest,
)
from ..agent.loop import AgentConfig, run_agent
from ..agent.plan import plan_schema
from ..agent.rules import Rules
from ..agent.select import AdaptiveConfig
from ..asr import GoldASR, Transcripts, build_asr, transcribe_sample
from ..asr.biasing import bias_text
from ..asr.ngram import context_text, load_rescorer
from ..config import SystemConfig
from ..guard import Guard, GuardConfig
from ..guard.grounding import Grounding
from ..guard.snapping import Snapper
from ..io.catalog import Catalog
from ..io.dataset import Split, read_jsonl, write_jsonl
from ..io.zaic import load_zaic_tools
from ..llm.grammar import action_schema
from ..prompt import IdIndex, PromptBuilder, PromptConfig
from .watchdog import Deadline

log = logging.getLogger("lifemate")


# -- phase 1: speech recognition -------------------------------------------------------------------
def run_asr(config: SystemConfig, split: Split, samples: list[dict], cache_path: str | Path | None = None) \
        -> dict[str, Transcripts]:
    cached: dict[str, Transcripts] = {}
    if cache_path and Path(cache_path).is_file():
        for row in read_jsonl(cache_path):
            cached[row["id"]] = Transcripts(final_nbest=row["final_nbest"],
                                            history={int(k): v for k, v in row["history"].items()},
                                            seconds=row.get("seconds", 0.0))
    todo = [s for s in samples if s["id"] not in cached]
    if todo and config.asr.kind == "gold":
        for s in todo:
            cached[s["id"]] = transcribe_sample(GoldASR(s), split, s, nbest=1)
    elif todo:
        asr = build_asr(config.asr.kind, **config.asr.args)
        for i, s in enumerate(todo):
            context = bias_text(s, config.asr.bias_terms, extended=config.asr.bias_extended)
            try:
                cached[s["id"]] = transcribe_sample(asr, split, s, config.asr.nbest, context, config.asr.history_bias)
            except Exception:  # noqa: BLE001 - a broken audio file must not stop the run
                log.error("ASR failed on %s\n%s", s["id"], traceback.format_exc())
                cached[s["id"]] = Transcripts(final_nbest=[""])
            if (i + 1) % 50 == 0:
                log.info("ASR %d/%d", i + 1, len(todo))
                if cache_path:  # a crash or a disconnect keeps what is done; the next run resumes from the cache
                    write_jsonl(cache_path, [{"id": k, **v.to_dict()} for k, v in cached.items()])
        del asr
        _free_gpu()
    if cache_path:
        write_jsonl(cache_path, [{"id": k, **v.to_dict()} for k, v in cached.items()])
    return rescore_cache(config, samples, cached)


def rescore_cache(config: SystemConfig, samples: list[dict], cached: dict[str, Transcripts]) -> dict[str, Transcripts]:
    """Round 17: the final request's N-best re-ordered by the n-gram rescorer (asr.lm), with the sample's context
    (history as recognised, replies, tool results, profile). New Transcripts objects: the cache keeps the recogniser's
    order."""
    rescorer = load_rescorer(config.asr.lm)
    if rescorer is None:
        return cached
    by_id = {s["id"]: s for s in samples}
    out, changed = {}, 0
    for key, t in cached.items():
        sample = by_id.get(key)
        if sample is None or len(t.final_nbest) < 2:
            out[key] = t
            continue
        nbest = rescorer.rescore(t.final_nbest, context_text(sample, t.history))
        changed += nbest[0] != t.final_nbest[0]
        out[key] = Transcripts(final_nbest=nbest, history=t.history, seconds=t.seconds)
    log.info("n-gram rescoring: the 1-best of %d of %d requests changed", changed, len(by_id))
    return out


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


# -- phase 2: the agent -----------------------------------------------------------------------------
def build_llm(config: SystemConfig):
    kind = config.llm.kind
    if kind == "vllm":
        from ..llm.vllm_backend import VLLMBackend, VLLMConfig
        args = dict(config.llm.args)
        args.setdefault("seed", config.runtime.seed)
        return VLLMBackend(VLLMConfig(**args))
    if kind == "hf":
        from ..llm.hf_backend import HFBackend, HFConfig
        return HFBackend(HFConfig(**config.llm.args))
    if kind == "oracle":
        return None  # built per sample from the gold calls (train/dev only)
    raise ValueError(f"unknown LLM backend {kind!r}")


class Agent:
    """Everything needed to answer one sample once the transcripts are known."""

    def __init__(self, config: SystemConfig, split: Split, llm):
        self.config = config
        self.split = split
        self.catalog = Catalog.load(split.catalog_path)
        self.zaic = load_zaic_tools(split.split_dir, split.name)
        self.llm = llm
        self.builder = PromptBuilder(self.catalog, PromptConfig(nbest=config.prompt.nbest,
                                                                internal_tools=config.prompt.internal_tools,
                                                                tool_role=config.prompt.tool_role,
                                                                plan=config.plan.enabled,
                                                                thought=config.grammar.thought > 0))
        self._schema_cache: dict[str, dict] = {}
        self.pool = self._example_pool(config)
        self.keep_messages = False  # training: put the final conversation in the log record (training/trajectories.py)

    @staticmethod
    def _example_pool(config: SystemConfig) -> ExamplePool | None:
        """Round 13: the train requests that retrieved examples come from (prompt.examples > 0)."""
        p = config.prompt
        if p.examples <= 0:
            return None
        if not p.examples_data:
            raise ValueError("prompt.examples needs prompt.examples_data (a train split folder)")
        ids_path = Path(p.examples_ids)
        if not ids_path.is_absolute() and not ids_path.is_file():
            ids_path = Path(__file__).resolve().parents[2] / ids_path  # relative to the repository
        ids = ids_path.read_text(encoding="utf-8").split()
        pool = ExamplePool.from_split(Split.load(p.examples_data), ids)
        log.info("example pool: %d requests from %s", len(pool.rows), ids_path)
        return pool

    def _schema(self, installed_apps: dict, ids: IdIndex) -> dict | None:
        g = self.config.grammar
        if not g.enabled:
            return None
        if g.id_constraint:
            return action_schema(self.catalog, installed_apps, self.config.prompt.internal_tools, g.thought, ids,
                                 ask_max_params=g.ask_max_params)
        key = json.dumps(sorted(installed_apps))
        if key not in self._schema_cache:
            self._schema_cache[key] = action_schema(self.catalog, installed_apps, self.config.prompt.internal_tools,
                                                    g.thought, ask_max_params=g.ask_max_params)
        return self._schema_cache[key]

    def _layers(self, sample: dict, heard: list[str], llm, installed: dict, record: dict) -> tuple[list[str], str]:
        """Round 13 layers before the prompt (agent/layers.py): the self-correction rewrite (the N-best list shown to
        the agent) and the retrieved examples (a prompt section). Both are logged in `record`."""
        a, nbest, examples = self.config.agent, list(heard), ""
        if a.self_correct and self.llm is not None and needs_rewrite(heard[0]):
            out = llm.candidates(rewrite_messages(heard[0]), rewrite_schema(), 1, role=a.self_correct_role)
            raw = out[0].text if out else ""
            rewrite = parse_rewrite(raw, heard[0])
            record["self_correct"] = {"raw": raw, "used": rewrite is not None}
            if rewrite is not None:
                nbest = rewritten_nbest(rewrite, heard)
        if self.pool is not None:
            found = self.pool.nearest(heard[0], set(self.catalog.installed_tools(installed)),
                                      self.config.prompt.examples, exclude=sample["id"])
            record["examples"] = [{"id": e["id"], "similarity": e["similarity"]} for e in found]
            examples = render_examples(found)
        return nbest, examples

    def answer(self, sample: dict, transcripts: Transcripts, deadline: Deadline | None = None) -> tuple[dict, dict]:
        """Returns the submission line and a log record."""
        record: dict = {"id": sample["id"], "transcripts": transcripts.to_dict()}
        env = self.zaic.tool_env(sample["id"])  # the one session of this sample
        try:
            llm = self.llm
            oracle = llm is None
            if oracle:
                from ..llm.base import OracleLLM
                llm = OracleLLM((sample.get("label") or {}).get("tool_calls") or [])
            installed = sample["context"].get("installed_apps") or {}
            heard = transcripts.final_nbest or [""]
            nbest, examples = self._layers(sample, heard, llm, installed, record)
            conv, trim = self.builder.build_within_budget(sample, transcripts.history, nbest,
                                                          llm.count_tokens, self.config.prompt.max_prompt_tokens,
                                                          examples)
            record["trim"] = {"short_apps": sorted(trim.short_apps), "shrink_before": trim.shrink_before,
                              "drop_text_before": trim.drop_text_before, "nbest": trim.nbest}
            g = self.config.guard
            grounding = None
            if g.check_grounding:  # the words the model was shown: the N-best it saw, history, profile
                shown = nbest[: trim.nbest or self.config.prompt.nbest]
                grounding = Grounding.from_sample(sample, transcripts.history, shown)
            guard = Guard(self.catalog, installed, env.validate, IdIndex.from_history(sample.get("history") or []),
                          GuardConfig(enabled=g.enabled, check_keys=g.check_keys, check_ask=g.check_ask,
                                      check_repeat=g.check_repeat, check_ref=g.check_ref,
                                      check_grounding=g.check_grounding, max_env_calls=g.max_env_calls,
                                      ask_max_params=self.config.grammar.ask_max_params),
                          grounding=grounding,
                          snapper=Snapper.from_sample(sample, g.snap_ratio) if g.snap else None)
            a, p, v = self.config.agent, self.config.plan, self.config.verifier
            plan = plan_ask = None
            if p.enabled:
                schema = plan_schema(self.catalog, installed, p.request_chars, p.max_calls)
                top = {"top_logprobs": p.top_logprobs} if p.mode_probs or p.ask_threshold is not None else {}
                plan = lambda messages: llm.candidates(messages, schema, p.candidates, role="plan", **top)  # noqa: E731
                if p.ask_threshold is not None:
                    ask_schema = plan_schema(self.catalog, installed, p.request_chars, p.max_calls, modes=("ask",))
                    plan_ask = lambda messages: llm.candidates(messages, ask_schema, 1, role="plan")  # noqa: E731

            def decode(messages, n=a.candidates, start=0):
                return llm.candidates(messages, self._schema(installed, guard.ids), n, start=start, role="executor")

            adaptive = AdaptiveConfig(a.adaptive_first, a.adaptive_step, a.candidates, a.adaptive_confidence) \
                if a.adaptive else None
            verify = getattr(llm, "verify", None) if v.enabled else None
            rules = Rules(self.catalog, sample, heard[0], a.rules, transcripts.history) if a.rules else None
            item_check = None
            if a.item_check and not oracle:  # round 13: needs the listings that Rules keeps track of
                rules = rules or Rules(self.catalog, sample, heard[0], [])

                def ask(messages, schema):
                    out = llm.candidates(messages, schema, 1, role=a.item_check_role)
                    return out[0].text if out else ""

                item_check = ItemCheck(self.catalog, rules._listed, ask, a.item_check_max)
            trace = run_agent(conv, decode, env, guard, self.catalog, sample["context"]["current_time"],
                              AgentConfig(max_steps=a.max_steps, max_invalid=a.max_invalid,
                                          max_internal=a.max_internal, max_rejected=a.max_rejected,
                                          stop_after_ask=a.stop_after_ask, filter_candidates=a.filter_candidates,
                                          tie_break=a.tie_break, vote_key=a.vote_key, plan_stop_on_none=p.stop_on_none,
                                          plan_tracker=a.plan_tracker,
                                          plan_ask_threshold=p.ask_threshold,
                                          adaptive=adaptive, verify_below=v.below, verify_top=v.top),
                              deadline, plan, verify, plan_ask, rules, item_check)
            record["trace"] = trace.to_dict()
            if self.keep_messages:
                record["messages"] = conv.messages()
        except Exception:  # noqa: BLE001 - keep whatever was executed and move on
            record["error"] = traceback.format_exc()
            log.error("agent failed on %s\n%s", sample["id"], record["error"])
        line = {"id": sample["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
        record["line"] = line
        return line, record


def run_split(config: SystemConfig, split_dir: str | Path, out_path: str | Path, ids: list[str] | None = None,
              asr_cache: str | Path | None = None) -> list[dict]:
    """Full inference over a split (or the given ids). Writes the submission file and returns its lines."""
    split = Split.load(split_dir)
    samples = split.subset(ids) if ids else split.samples
    total = Deadline(config.runtime.total_seconds)
    t0 = time.monotonic()
    transcripts = run_asr(config, split, samples, asr_cache)
    log.info("ASR done in %.1fs", time.monotonic() - t0)

    agent = Agent(config, split, build_llm(config))
    log_dir = Path(config.runtime.log_dir) if config.runtime.log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, sample in enumerate(samples):
        if total.expired():
            env = agent.zaic.tool_env(sample["id"])
            lines.append({"id": sample["id"], "tool_calls": [], "state_hash": env.get_state_hash()})
            continue
        t = transcripts.get(sample["id"]) or Transcripts(final_nbest=[""])
        budget = config.runtime.sample_seconds
        if config.runtime.asr_and_agent_seconds is not None and budget is not None:
            budget = max(1.0, min(budget, config.runtime.asr_and_agent_seconds - t.seconds))
        line, record = agent.answer(sample, t, Deadline(budget))
        lines.append(line)
        if log_dir:
            with open(log_dir / f"{sample['id']}.json", "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=1)
        if (i + 1) % 50 == 0:
            log.info("agent %d/%d (%.1fs)", i + 1, len(samples), time.monotonic() - t0)
    write_jsonl(out_path, lines)
    return lines
