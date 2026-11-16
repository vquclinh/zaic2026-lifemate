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

from ..agent.loop import AgentConfig, run_agent
from ..agent.plan import plan_schema
from ..agent.rules import Rules
from ..asr import GoldASR, Transcripts, build_asr, transcribe_sample
from ..asr.biasing import bias_text
from ..config import SystemConfig
from ..guard import Guard, GuardConfig
from ..io.catalog import Catalog
from ..io.dataset import Split, read_jsonl, write_jsonl
from ..io.zaic import load_zaic_tools
from ..llm.grammar import action_schema
from ..prompt import IdIndex, PromptBuilder, PromptConfig
from .watchdog import Deadline

log = logging.getLogger("lifemate")


# -- phase 1: speech recognition -------------------------------------------------------------------
def load_asr(config: SystemConfig):
    """The recogniser of the config (None for the gold transcripts of train/dev)."""
    return None if config.asr.kind == "gold" else build_asr(config.asr.kind, **config.asr.args)


def transcribe_one(asr, config: SystemConfig, split: Split, sample: dict) -> Transcripts:
    """All user turns of one sample. `seconds` covers reading the audio files and recognising them."""
    if asr is None:
        return transcribe_sample(GoldASR(sample), split, sample, nbest=1)
    start = time.monotonic()
    context = bias_text(sample, config.asr.bias_terms)
    try:
        return transcribe_sample(asr, split, sample, config.asr.nbest, context, config.asr.history_bias)
    except Exception:  # noqa: BLE001 - a broken audio file must not stop the run
        log.error("ASR failed on %s\n%s", sample["id"], traceback.format_exc())
        return Transcripts(final_nbest=[""], seconds=time.monotonic() - start)


def run_asr(config: SystemConfig, split: Split, samples: list[dict], cache_path: str | Path | None = None,
            timings: dict | None = None) -> dict[str, Transcripts]:
    cached: dict[str, Transcripts] = {}
    if cache_path and Path(cache_path).is_file():
        for row in read_jsonl(cache_path):
            cached[row["id"]] = Transcripts(final_nbest=row["final_nbest"],
                                            history={int(k): v for k, v in row["history"].items()},
                                            seconds=row.get("seconds", 0.0))
    todo = [s for s in samples if s["id"] not in cached]
    if todo:
        start = time.monotonic()
        asr = load_asr(config)
        if timings is not None:
            timings["load_asr"] = time.monotonic() - start
        for i, s in enumerate(todo):
            cached[s["id"]] = transcribe_one(asr, config, split, s)
            if asr is not None and (i + 1) % 50 == 0:
                log.info("ASR %d/%d", i + 1, len(todo))
                if cache_path:  # a crash or a disconnect keeps what is done; the next run resumes from the cache
                    write_jsonl(cache_path, [{"id": k, **v.to_dict()} for k, v in cached.items()])
        if asr is not None:
            del asr
            _free_gpu()
    if cache_path:
        write_jsonl(cache_path, [{"id": k, **v.to_dict()} for k, v in cached.items()])
    return cached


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
                                                                plan=config.plan.enabled))
        self._schema_cache: dict[str, dict] = {}
        self.keep_messages = False  # training: put the final conversation in the log record (training/trajectories.py)

    def _schema(self, installed_apps: dict) -> dict | None:
        g = self.config.grammar
        if not g.enabled:
            return None
        key = json.dumps(sorted(installed_apps))
        if key not in self._schema_cache:
            self._schema_cache[key] = action_schema(self.catalog, installed_apps, self.config.prompt.internal_tools,
                                                    ask_max_params=g.ask_max_params)
        return self._schema_cache[key]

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
            conv, trim = self.builder.build_within_budget(sample, transcripts.history, heard,
                                                          llm.count_tokens, self.config.prompt.max_prompt_tokens)
            record["trim"] = {"short_apps": sorted(trim.short_apps), "shrink_before": trim.shrink_before,
                              "drop_text_before": trim.drop_text_before, "nbest": trim.nbest}
            g = self.config.guard
            guard = Guard(self.catalog, installed, env.validate, IdIndex.from_history(sample.get("history") or []),
                          GuardConfig(enabled=g.enabled, check_keys=g.check_keys, check_ask=g.check_ask,
                                      check_repeat=g.check_repeat, check_ref=g.check_ref,
                                      max_env_calls=g.max_env_calls,
                                      ask_max_params=self.config.grammar.ask_max_params))
            a, p = self.config.agent, self.config.plan
            plan = None
            if p.enabled:
                schema = plan_schema(self.catalog, installed, p.request_chars, p.max_calls)
                plan = lambda messages: llm.candidates(messages, schema, 1, role="plan")  # noqa: E731

            def decode(messages, n=a.candidates, start=0):
                return llm.candidates(messages, self._schema(installed), n, start=start, role="executor")

            rules = Rules(self.catalog, sample, heard[0], a.rules, transcripts.history) if a.rules else None
            trace = run_agent(conv, decode, env, guard, self.catalog, sample["context"]["current_time"],
                              AgentConfig(max_steps=a.max_steps, max_invalid=a.max_invalid,
                                          max_internal=a.max_internal, max_rejected=a.max_rejected,
                                          stop_after_ask=a.stop_after_ask, filter_candidates=a.filter_candidates),
                              deadline, plan, rules)
            record["trace"] = trace.to_dict()
            if self.keep_messages:
                record["messages"] = conv.messages()
        except Exception:  # noqa: BLE001 - keep whatever was executed and move on
            record["error"] = traceback.format_exc()
            log.error("agent failed on %s\n%s", sample["id"], record["error"])
        line = {"id": sample["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}
        record["line"] = line
        return line, record


def answer_one(agent: Agent, sample: dict, transcripts: Transcripts | None, total: Deadline | None = None,
               log_dir: str | Path | None = None) -> dict:
    """The submission line of one sample. `time` (ms) is the sample's recognition time plus its agent time, so it
    runs from reading the sample's audio to its answer; loading the models is not part of it."""
    config = agent.config
    start = time.monotonic()
    if total is not None and total.expired():
        env = agent.zaic.tool_env(sample["id"])
        line = {"id": sample["id"], "tool_calls": [], "state_hash": env.get_state_hash()}
        asr_seconds = 0.0
    else:
        t = transcripts or Transcripts(final_nbest=[""])
        asr_seconds = t.seconds
        budget = config.runtime.sample_seconds
        if config.runtime.asr_and_agent_seconds is not None and budget is not None:
            budget = max(1.0, min(budget, config.runtime.asr_and_agent_seconds - t.seconds))
        line, record = agent.answer(sample, t, Deadline(budget))
        if log_dir:
            with open(Path(log_dir) / f"{sample['id']}.json", "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=1)
    return {**line, "time": int(round((asr_seconds + time.monotonic() - start) * 1000))}


def run_split(config: SystemConfig, split_dir: str | Path, out_path: str | Path, ids: list[str] | None = None,
              asr_cache: str | Path | None = None) -> list[dict]:
    """Full inference over a split (or the given ids). Writes the submission file and returns its lines.
    `split_dir` may also be the folder that holds the split folder (the organisers mount /data/<split>/)."""
    split = Split.load(split_dir)
    samples = split.subset(ids) if ids else split.samples
    total = Deadline(config.runtime.total_seconds)
    timings: dict = {}
    t0 = time.monotonic()
    transcripts = run_asr(config, split, samples, asr_cache, timings)
    asr_total = time.monotonic() - t0
    log.info("ASR done in %.1fs", asr_total)

    t1 = time.monotonic()
    agent = Agent(config, split, build_llm(config))
    load_llm = time.monotonic() - t1
    log_dir = Path(config.runtime.log_dir) if config.runtime.log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, sample in enumerate(samples):
        lines.append(answer_one(agent, sample, transcripts.get(sample["id"]), total, log_dir))
        if (i + 1) % 50 == 0:
            log.info("agent %d/%d (%.1fs)", i + 1, len(samples), time.monotonic() - t0)
    write_jsonl(out_path, lines)
    load_asr_s = timings.get("load_asr", 0.0)
    times = [line["time"] for line in lines]
    print(f"split: {split.name} ({split.split_dir}), {len(samples)} samples", flush=True)
    print(f"load model: ASR {load_asr_s * 1000:.0f} ms, LLM {load_llm * 1000:.0f} ms", flush=True)
    print(f"predict: {len(samples)} samples, total {sum(times)} ms, mean {sum(times) / max(1, len(times)):.0f} ms, "
          f"max {max(times, default=0)} ms per sample", flush=True)
    print(f"output: {out_path}", flush=True)
    return lines
