"""Batched decoding for training rollouts: many agent loops run in worker threads, and their decode requests are
gathered into one vLLM generate() call.

The agent loop decodes one step at a time and waits for the tool result, so one loop keeps the GPU mostly idle.
Rollouts of many samples (and several rollouts of each) run as threads; each thread's backend (`ThreadLLM`) hands its
requests to the `Batcher`, which waits until every running thread is waiting for the model (or a short window has
passed) and decodes all of them together. vLLM's engine is used from the dispatcher thread only.

Training only: inference keeps one sample at a time within the per-sample time limit.
"""
from __future__ import annotations

import threading
import time

from ..llm.base import Candidate


class Batcher:
    def __init__(self, backend, window: float = 0.02):
        self.backend = backend  # a VLLMBackend
        self.window = window
        self.cond = threading.Condition()
        self.pending: list[dict] = []
        self.active = 0
        self.closed = False
        self.calls = 0
        self.requests = 0
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # -- worker side ----------------------------------------------------------------------------
    def enter(self) -> None:
        with self.cond:
            self.active += 1

    def leave(self) -> None:
        with self.cond:
            self.active -= 1
            self.cond.notify_all()

    def submit(self, prompts: list, params: list, loras: list) -> list:
        job = {"prompts": prompts, "params": params, "loras": loras, "done": threading.Event(), "out": None,
               "error": None}
        with self.cond:
            self.pending.append(job)
            self.cond.notify_all()
        job["done"].wait()
        if job["error"] is not None:
            raise job["error"]
        return job["out"]

    def close(self) -> None:
        with self.cond:
            self.closed = True
            self.cond.notify_all()
        self.thread.join()

    # -- dispatcher -----------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self.cond:
                while not self.pending and not self.closed:
                    self.cond.wait()
                if self.closed and not self.pending:
                    return
                start = time.monotonic()
                while len(self.pending) < self.active and time.monotonic() - start < self.window:
                    self.cond.wait(self.window / 4)
                jobs, self.pending = self.pending, []
            prompts = [p for j in jobs for p in j["prompts"]]
            params = [p for j in jobs for p in j["params"]]
            loras = [x for j in jobs for x in j["loras"]]
            try:
                kwargs = {"lora_request": loras} if self.backend.loras else {}
                outputs = self.backend.llm.generate(prompts, params, use_tqdm=False, **kwargs)
                self.calls += 1
                self.requests += len(prompts)
                k = 0
                for j in jobs:
                    j["out"] = outputs[k:k + len(j["prompts"])]
                    k += len(j["prompts"])
            except Exception as error:  # noqa: BLE001 - handed to every waiting worker
                for j in jobs:
                    j["error"] = error
            for j in jobs:
                j["done"].set()


class ThreadLLM:
    """The backend one rollout sees: the shared engine through the batcher, with the rollout's own seed.

    With `keep_samples`, every decode call is recorded in `samples` (GRPO, training/grpo.py): the decoded text, the
    token ids and the engine's log-probability of them (log-probabilities are requested for this; they do not change
    what is sampled)."""

    def __init__(self, batcher: Batcher, seed: int, keep_samples: bool = False):
        self.batcher = batcher
        self.backend = batcher.backend
        self.seed = seed
        self.n_calls = 0
        self.samples: list[dict] | None = [] if keep_samples else None

    def candidates(self, messages: list[dict], schema: dict | None, n: int = 1, start: int = 0,
                   role: str = "executor", top_logprobs: int | None = None) -> list[Candidate]:
        seed = self.seed + 7919 * self.n_calls  # a new seed at every step of the rollout
        self.n_calls += 1
        logprobs = top_logprobs if top_logprobs is not None else (0 if self.samples is not None else None)
        extra = {"top_logprobs": logprobs} if logprobs is not None else {}
        prompts, params, loras = self.backend.prepare(messages, schema, n, start, role, seed=seed, **extra)
        outputs = self.batcher.submit(prompts, params, loras)
        if self.samples is not None:
            for o in outputs:
                out = o.outputs[0]
                self.samples.append({"text": out.text, "ids": [int(t) for t in out.token_ids or []],
                                     "logprob": out.cumulative_logprob, "finish": out.finish_reason})
        return self.backend.collect(outputs, top=True) if top_logprobs is not None else self.backend.collect(outputs)

    def count_tokens(self, messages: list[dict]) -> int:
        return self.backend.count_tokens(messages)
