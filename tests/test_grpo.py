"""Round 9, GRPO (lifemate/training/grpo.py, scripts/grpo_train.py, scripts/grpo_gate.py, rollouts.py --sampled):
advantages and dynamic sampling, the training-data guards, the decode-call bookkeeping that keeps only exactly
sampled actions, the clipped loss, the batches, the gate, and the whole trainer on a tiny model (two iterations)."""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from conftest import needs_data
from toy_chat import toy_tokenizer

from lifemate.agent.plan import plan_text
from lifemate.llm.chat import ChatRenderer
from lifemate.prompt.builder import action_text
from lifemate.training import grpo
from lifemate.training.batching import Batcher, ThreadLLM
from lifemate.training.trajectories import targets

ROOT = Path(__file__).resolve().parents[1]
HEAD = [{"role": "system", "content": "S"}, {"role": "user", "content": "nhắn tin cho mẹ"}]
PLAN = plan_text("nhắn tin cho mẹ", "act", ["contacts.search"])
SEARCH = action_text("contacts.search", {"query": "mẹ"})
STOP = action_text("stop", {})
RESULT = {"role": "tool", "content": '{"ok": true, "contacts": [{"id": "c_01"}]}'}


def _ids(name: str) -> list[str]:
    return [x.strip() for x in (ROOT / "eval/splits" / name).read_text().splitlines() if x.strip()]


def _row(sid, score, messages=None, sampled=None, **extra):
    messages = messages or HEAD + [{"role": "assistant", "content": PLAN}, {"role": "assistant", "content": SEARCH},
                                   RESULT, {"role": "assistant", "content": STOP}]
    if sampled is None:
        sampled = [{"text": m["content"]} for m in messages if m["role"] == "assistant"]
    return {"id": sid, "score": score, "messages": messages, "targets": targets(messages), "plan": True,
            "sampled": sampled, **extra}


def test_advantages_are_centred_per_group_and_flat_groups_are_dropped():
    rows = [_row("a", 1.0), _row("a", 0.0), _row("a", 0.5), _row("a", 0.0, error=True),
            _row("b", 1.0), _row("b", 1.0), _row("c", 0.0), _row("c", 0.0), _row("d", 0.3)]
    kept, stats = grpo.group_advantages(rows)
    assert [(r["id"], r["advantage"]) for r in kept] == [("a", 0.5), ("a", -0.5)]  # 0.5 = the mean: no term
    assert stats["mixed"] == 1 and stats["all perfect"] == 1 and stats["all zero"] == 1
    assert stats["errors"] == 1 and stats["groups too small"] == 1 and stats["zero advantage"] == 1
    assert stats["mean reward"] == pytest.approx((1 + 0 + 0.5 + 1 + 1 + 0 + 0 + 0.3) / 8)


def test_only_training_requests_are_accepted():
    seen = set(_ids("train_fit_seen.txt"))
    dev, unseen = _ids("train_dev.txt"), _ids("train_dev_unseen.txt")
    assert not seen & set(dev) and not seen & set(unseen)
    some = sorted(seen)[0]
    grpo.check_training_rows([_row(some, 1.0), _row("w201_0_" + some, 1.0, source_id=some)], seen)
    for bad in (_row(dev[0], 1.0), _row(unseen[0], 1.0), _row("w201_0_" + dev[0], 1.0, source_id=dev[0]),
                _row(some, 1.0, measure=True)):
        with pytest.raises(SystemExit):
            grpo.check_training_rows([bad], seen)


def test_decode_calls_line_up_with_the_messages():
    assert grpo.text_mismatch(_row("a", 1.0)) is None
    # the agent rewrote the action (e.g. a snapped name): the conversation no longer holds the sampled text
    sampled = [{"text": PLAN}, {"text": action_text("contacts.search", {"query": "me"})}, {"text": STOP}]
    assert grpo.text_mismatch(_row("a", 1.0, sampled=sampled)) == "rewritten action"
    # a plan that did not parse leaves no message; the actions follow the second decode call
    messages = HEAD + [{"role": "assistant", "content": SEARCH}, RESULT, {"role": "assistant", "content": STOP}]
    sampled = [{"text": '{"request": "x", "mode": "maybe"'}, {"text": SEARCH}, {"text": STOP}]
    row = _row("a", 1.0, messages=messages, sampled=sampled)
    assert grpo.decoded_actions(row) == {2: sampled[1], 4: sampled[2]} and grpo.text_mismatch(row) is None
    # a rejected action is no target, so its decode call is skipped; an unparsable last output has no message
    rejected = action_text("sms.send", {"contact_id": "c_99", "text": "x"})
    messages = HEAD + [{"role": "assistant", "content": PLAN}, {"role": "assistant", "content": rejected},
                       {"role": "tool", "content": '{"ok": false, "not_executed": true, "error": "e"}'},
                       {"role": "assistant", "content": SEARCH}, RESULT]
    sampled = [{"text": PLAN}, {"text": rejected}, {"text": SEARCH}, {"text": "garbage"}]
    row = _row("a", 0.0, messages=messages[:-1], sampled=sampled)
    assert row["targets"] == [2, 5] and grpo.text_mismatch(row) is None
    assert grpo.text_mismatch(_row("a", 1.0, sampled=[{"text": PLAN}])) == "more messages than decode calls"
    assert grpo.text_mismatch({**_row("a", 1.0), "sampled": None}) == "no decode record"


def test_token_match():
    assert grpo.token_match([5, 6, 2], [5, 6], [2]) == 3  # the engine kept the stop token
    assert grpo.token_match([5, 6], [5, 6], [2]) == 2
    assert grpo.token_match([5, 7, 2], [5, 6], [2]) is None  # sampled as other tokens


def test_minibatches_and_iteration_prompts_cover_everything_once():
    parts = grpo.minibatches(10, 4, seed=3)
    assert sorted(i for p in parts for i in p) == list(range(10)) and sorted(map(len, parts)) == [2, 2, 3, 3]
    assert grpo.minibatches(2, 8, seed=0) and len(grpo.minibatches(2, 8, seed=0)) == 2
    pool = [("train", f"s{i}") for i in range(25)] + [("grpo_w201", f"w{i}") for i in range(25)]
    first_pass = [grpo.iteration_prompts(pool, 16, k, seed=1) for k in (1, 2, 3, 4)]
    assert sorted(map(len, first_pass)) == [12, 12, 13, 13]  # ceil(50 / 16) = 4 nearly equal parts
    assert sorted(x for b in first_pass for x in b) == sorted(pool)
    again = grpo.iteration_prompts(pool, 16, 5, seed=1)  # second pass: a new order
    assert again != first_pass[0] and grpo.iteration_prompts(pool, 16, 5, seed=1) == again
    assert grpo.iteration_prompts(pool, 100, 3, seed=1) and len(grpo.iteration_prompts(pool, 100, 3, seed=1)) == 50


def test_clipped_token_loss():
    torch = pytest.importorskip("torch")
    old = torch.zeros(4)
    logp = torch.log(torch.tensor([1.0, 1.5, 0.5, 1.1])).requires_grad_()
    loss, st = grpo.token_loss(torch, logp, old, 2.0, 0.2, 0.28)
    # A > 0: clipped above 1.28 only
    assert loss.tolist() == pytest.approx([-2.0, -2.56, -1.0, -2.2])
    assert st["clipped"].tolist() == [False, True, False, False]
    loss.sum().backward()
    assert logp.grad.tolist() == pytest.approx([-2.0, 0.0, -1.0, -2.2])  # -A * ratio; none where clipped
    loss, st = grpo.token_loss(torch, logp.detach(), old, -1.0, 0.2, 0.28)
    # A < 0: clipped below 0.8 only (a ratio above 1 + eps is not clipped for a negative advantage)
    assert loss.tolist() == pytest.approx([1.0, 1.5, 0.8, 1.1])
    assert st["clipped"].tolist() == [False, False, True, False]
    ref = torch.log(torch.tensor([1.0, 1.0, 1.0, 1.0]))
    loss_kl, st = grpo.token_loss(torch, logp.detach(), old, -1.0, 0.2, 0.28, ref=ref, kl_coef=0.5)
    k3 = [math.exp(-math.log(x)) + math.log(x) - 1 for x in (1.0, 1.5, 0.5, 1.1)]
    assert st["k3"].tolist() == pytest.approx(k3) and min(k3) >= 0 and k3[0] == 0
    assert (loss_kl - loss).tolist() == pytest.approx([0.5 * k for k in k3], abs=1e-6)
    assert not st["k3_capped"].any()
    # a sampled token the policy finds e^-14 times as likely as the reference: k3 ~ 1.2e6, capped at K3_MAX, and the
    # capped token gets no KL gradient (round 9: KL 74.8, gradient norm 1349 on one step)
    far = torch.tensor([0.0, -14.0]).requires_grad_()
    loss_far, st = grpo.token_loss(torch, far, far.detach(), 0.0, 0.2, 0.28, ref=torch.zeros(2), kl_coef=0.04)
    assert st["k3_capped"].tolist() == [False, True] and st["k3"].tolist() == pytest.approx([0.0, grpo.K3_MAX])
    loss_far.sum().backward()
    assert far.grad.tolist() == pytest.approx([0.0, 0.0])


def test_allowed_ids_join_files_and_refuse_measurement_ids(tmp_path):
    seen = tmp_path / "seen.txt"
    seen.write_text("a\nb\n")
    synth = tmp_path / "synth.txt"
    synth.write_text("grpo_hard_00000\n")
    assert grpo.allowed_ids([seen, synth], ROOT / "eval/splits") == {"a", "b", "grpo_hard_00000"}
    for name in ("train_dev.txt", "train_dev_unseen.txt"):
        bad = tmp_path / f"bad_{name}"
        bad.write_text(_ids(name)[0] + "\n")
        with pytest.raises(SystemExit):
            grpo.allowed_ids([seen, bad], ROOT / "eval/splits")


def test_gate_counts_mixed_requests_and_writes_the_pool(tmp_path):
    some = sorted(_ids("train_fit_seen.txt"))[:3]
    rows = []
    for sid, scores, split in ((some[0], [1, 1, 1, 1], "train"), (some[1], [1, 0, 1, 1], "train"),
                               ("w201_0_" + some[0], [0, 0, 0, 0], "grpo_w201"),
                               ("w201_0_" + some[2], [0.5, 1, 1, 1], "grpo_w201")):
        src = None if split == "train" else sid.split("_", 2)[2]
        rows += [{"id": sid, "split": split, "source_id": src, "rollout": k, "score": {"score": s}, "measure": True}
                 for k, s in enumerate(scores)]
    path = tmp_path / "gate.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/grpo_gate.py"), "--rollouts", str(path), "--min-mixed", "2",
                        "--out", str(tmp_path / "gate")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    pool = json.loads((tmp_path / "gate/pool.json").read_text())
    assert pool["passed"] and pool["mixed"] == 2
    assert pool["splits"] == {"grpo_w201": sorted(["w201_0_" + some[0], "w201_0_" + some[2]]), "train": [some[1]]}
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": _ids("train_dev.txt")[0], "split": "train", "score": {"score": 1}}) + "\n")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/grpo_gate.py"), "--rollouts", str(bad), "--out",
                        str(tmp_path / "g2")], capture_output=True, text=True)
    assert r.returncode != 0 and "not from the training requests" in r.stderr
    # a synthetic training split: its ids are allowed through a second id file
    synth = [{"id": "grpo_hard_00001", "split": "grpo_hard", "source_id": "grpo_hard_00001", "rollout": k,
              "score": {"score": s}, "measure": True} for k, s in enumerate([1, 0, 0, 1])]
    path2 = tmp_path / "gate2.jsonl"
    path2.write_text("".join(json.dumps(r) + "\n" for r in synth))
    ids2 = tmp_path / "synth_ids.txt"
    ids2.write_text("grpo_hard_00001\n")
    cmd = [sys.executable, str(ROOT / "scripts/grpo_gate.py"), "--rollouts", str(path2), "--min-mixed", "1",
           "--out", str(tmp_path / "g3")]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode != 0 and "not from the training requests" in r.stderr
    r = subprocess.run(cmd + ["--allowed-ids", str(ROOT / "eval/splits/train_fit_seen.txt"), str(ids2)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "g3/pool.json").read_text())["splits"] == {"grpo_hard": ["grpo_hard_00001"]}
    # --pool mixed leaves out the requests never right (round 9's pool keeps them)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/grpo_gate.py"), "--rollouts", str(path), "--min-mixed", "2",
                        "--pool", "mixed", "--out", str(tmp_path / "g4")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert json.loads((tmp_path / "g4/pool.json").read_text())["splits"] == {"grpo_w201": ["w201_0_" + some[2]],
                                                                             "train": [some[1]]}


class _Out:
    def __init__(self, text):
        self.outputs = [SimpleNamespace(text=text, token_ids=[7, 8, 2], cumulative_logprob=-0.25, finish_reason="stop")]


class _Engine:
    def generate(self, prompts, params, use_tqdm=False):
        return [_Out(p) for p in prompts]


class _Backend:
    loras = {}

    def __init__(self):
        self.llm = _Engine()
        self.asked = []

    def prepare(self, messages, schema, n=1, start=0, role="executor", seed=None, top_logprobs=None):
        self.asked.append(top_logprobs)
        return [messages[-1]["content"]] * n, [seed] * n, [None] * n

    @staticmethod
    def collect(outputs, top=False):
        from lifemate.llm.base import Candidate
        return [Candidate(o.outputs[0].text) for o in outputs]


def test_thread_llm_records_decode_calls():
    backend = _Backend()
    batcher = Batcher(backend, window=0.01)
    out = {}

    def work():
        llm = ThreadLLM(batcher, seed=5, keep_samples=True)
        batcher.enter()
        try:
            llm.candidates([{"role": "user", "content": "q"}], None)
            llm.candidates([{"role": "user", "content": "r"}], None, top_logprobs=20)
        finally:
            batcher.leave()
        out["samples"] = llm.samples

    t = threading.Thread(target=work)
    t.start()
    t.join()
    batcher.close()
    assert backend.asked == [0, 20]  # log-probabilities requested for the record; a caller's top-k kept
    assert out["samples"] == [{"text": "q", "ids": [7, 8, 2], "logprob": -0.25, "finish": "stop"},
                              {"text": "r", "ids": [7, 8, 2], "logprob": -0.25, "finish": "stop"}]


def _grpo_train():
    sys.path.insert(0, str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location("grpo_train", ROOT / "scripts/grpo_train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sampled_rows(tok, rows):
    """Engine records of the rows' assistant messages: the action's tokens and the stop token."""
    r = ChatRenderer(tok, {"enable_thinking": False}, mode="incremental")
    for row in rows:
        row["sampled"] = [{"text": m["content"], "ids": r.encode(m["content"]) + r.eos_ids(), "logprob": None}
                          for m in row["messages"] if m["role"] == "assistant"]
    return rows


def test_items_keep_only_exactly_sampled_tokens():
    tg = _grpo_train()
    tok = toy_tokenizer()
    r = ChatRenderer(tok, {"enable_thinking": False}, mode="incremental")
    rows = _sampled_rows(tok, [_row("a", 1.0, advantage=0.5, reward=1.0), _row("b", 0.0, advantage=-0.5, reward=0.0)])
    rows[1]["sampled"][1]["ids"] = list(reversed(rows[1]["sampled"][1]["ids"]))  # another tokenisation
    items, dropped = tg.build_items(r, rows, max_len=10_000)
    assert len(items) == 1 and dropped == {"other tokenisation": 1}
    it = items[0]
    learned = tok.decode([t for t, x in zip(it["ids"], it["labels"]) if x != -100])
    assert learned == PLAN + "<|im_end|>" + SEARCH + "<|im_end|>" + STOP + "<|im_end|>"
    assert [a[0] for a in it["actions"]] == [len(r.encode(t)) + 1 for t in (PLAN, SEARCH, STOP)]
    assert tg.build_items(r, rows[:1], max_len=10)[1] == {"over 10 tokens": 1}


def _tiny_model(tok):
    torch = pytest.importorskip("torch")
    pytest.importorskip("peft")
    qwen = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    torch.manual_seed(0)
    try:
        config = Qwen3_5TextConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=2, num_key_value_heads=1, head_dim=16, linear_num_value_heads=2,
                                   linear_num_key_heads=1, linear_key_head_dim=16, linear_value_head_dim=16,
                                   layer_types=["linear_attention", "full_attention"], eos_token_id=tok.eos_token_id)
        model = qwen.Qwen3_5ForCausalLM(config)
        model(input_ids=torch.tensor([[1, 2, 3]]))  # the training runtime's linear-attention kernels need CUDA
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"tiny Qwen3.5 model does not run here: {e}")
    return torch, model


def _engine_logprobs(tg, torch, base, adapter, rows, tok):
    """What a sampling engine running `adapter` would report: each action's summed log-probability."""
    from transformers import AutoModelForCausalLM
    tl = sys.modules["train_lora"]
    model = tl.load_init_adapter(AutoModelForCausalLM.from_pretrained(str(base), dtype=torch.float32), str(adapter), 0.0)
    r = ChatRenderer(tok, {"enable_thinking": False}, mode="incremental")
    items, _ = tg.build_items(r, rows, 10_000)
    assert len(items) == len(rows)
    with torch.no_grad():
        for row, it in zip(rows, items):
            lp = tg.token_logprobs(model, torch, it, "cpu", 1.0)[0]
            start = 0
            calls = grpo.decoded_actions(row)
            for i, (n, covered, _) in zip(row["targets"], it["actions"]):
                calls[i]["logprob"] = float(lp[start:start + covered].sum())
                start += n
    return rows


def test_trainer_two_iterations_on_a_tiny_model(tmp_path):
    tok = toy_tokenizer()
    torch, model = _tiny_model(tok)
    import peft
    tg = _grpo_train()
    tl = sys.modules["train_lora"]
    base = tmp_path / "base"
    model.save_pretrained(base)
    tok.save_pretrained(base)
    ref = tmp_path / "ref"
    lora = peft.get_peft_model(model, peft.LoraConfig(r=4, lora_alpha=4, lora_dropout=0.3,
                                                      target_modules=tl.target_regex(False), task_type="CAUSAL_LM"))
    for name, p in lora.named_parameters():
        if "lora_B" in name:
            p.data.normal_(0, 0.1)
    lora.save_pretrained(ref)
    tl.export_for_vllm(ref, base)

    some = sorted(_ids("train_fit_seen.txt"))[:2]
    allowed = tmp_path / "allowed.txt"
    allowed.write_text("\n".join(some) + "\n")
    other = action_text("contacts.search", {"query": "Sếp Dũng"})
    wrong = HEAD + [{"role": "assistant", "content": PLAN}, {"role": "assistant", "content": other}, RESULT,
                    {"role": "assistant", "content": STOP}]

    def rollouts(path, adapter):
        rows = [_row(some[0], 1.0), _row(some[0], 0.0, messages=wrong), _row(some[0], 1.0),
                _row(some[1], 0.0, messages=wrong), _row(some[1], 0.5), _row(some[1], 0.0, messages=wrong)]
        rows = _sampled_rows(tok, rows)
        kept, _ = grpo.group_advantages(rows)  # (kept rows share their decode records with `rows`)
        _engine_logprobs(tg, torch, base, adapter, kept, tok)  # from the adapter that sampled
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return path

    def train(out, rollout_file, *extra):
        cmd = [sys.executable, str(ROOT / "scripts/grpo_train.py"), "--model", str(base), "--ref-adapter", str(ref),
               "--rollouts", str(rollout_file), "--out", str(out), "--allowed-ids", str(allowed), "--device", "cpu",
               "--dtype", "float32", "--minibatches", "2", "--lr", "0.05", "--warmup", "1", "--kl", "0.04", *extra]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return r, (json.loads((out / "train_info.json").read_text()) if (out / "train_info.json").is_file() else None)

    r, info = train(tmp_path / "it1", rollouts(tmp_path / "r1.jsonl", ref))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert info["groups"]["mixed"] == 2 and info["answers"] == 6 and info["steps"] == 2
    assert info["engine gap"]["max_abs"] < 1e-4  # the trainer runs the policy that sampled, token for token
    h = info["history"]
    assert h[0]["ratio"] == pytest.approx(1.0, abs=1e-5) and h[0]["kl"] == pytest.approx(0.0, abs=1e-7)
    assert h[1]["kl"] > 0 and h[1]["old_kl"] != 0  # the second step runs a changed policy
    config = json.loads((tmp_path / "it1/adapter/adapter_config.json").read_text())
    assert config["r"] == 4 and config["lora_dropout"] == 0.0
    from safetensors.torch import load_file
    a0, a1 = load_file(str(ref / "adapter_model.safetensors")), load_file(str(tmp_path / "it1/adapter/adapter_model.safetensors"))
    assert a0.keys() == a1.keys() and any(not torch.equal(a0[k], a1[k]) for k in a0)

    # iteration 2: rollouts of the new adapter; the trainer loads it as the policy and continues the optimizer
    r, info2 = train(tmp_path / "it2", rollouts(tmp_path / "r2.jsonl", tmp_path / "it1/adapter"),
                     "--policy-adapter", str(tmp_path / "it1/adapter"), "--state", str(tmp_path / "it1/optimizer.pt"))
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    assert info2["engine gap"]["max_abs"] < 1e-4  # the policy weights were loaded (else the gap would be large)
    h2 = info2["history"]
    assert [x["step"] for x in h2] == [3, 4]
    assert h2[0]["ratio"] == pytest.approx(1.0, abs=1e-5) and h2[0]["kl"] > 0  # old = policy, reference = soup

    # rollouts that do not come from the adapter being trained stop the run before any update
    rows = [json.loads(x) for x in (tmp_path / "r2.jsonl").read_text().splitlines()]
    for row in rows:
        for call in row["sampled"]:
            call["logprob"] = 0.0 if call["logprob"] is not None else None
    (tmp_path / "r3.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))
    r, info3 = train(tmp_path / "it3", tmp_path / "r3.jsonl")
    assert r.returncode != 0 and "differs from the sampling engine" in r.stderr and info3 is None
    assert not (tmp_path / "it3").exists()


@needs_data
def test_sampled_rollouts_of_the_real_agent_line_up(tmp_path):
    """rollouts.py --sampled with a fake engine on real requests: every trained action of every row is exactly its
    decode call's text (the bookkeeping of grpo.decoded_actions matches the agent loop)."""
    import os
    from lifemate.agent.actions import STOP as STOP_NAME
    from lifemate.io.catalog import ASK_TOOL
    outs = [plan_text("x", "act", ["contacts.search"]), plan_text("x", "none", []),
            plan_text("x", "ask", [ASK_TOOL]), action_text("contacts.search", {"query": "mẹ"}),
            action_text(STOP_NAME, {}), action_text(ASK_TOOL, {"missing_params": ["time"]}),
            action_text("local.calc", {"expression": "1+1"}), "garbage"]
    ids = tmp_path / "ids.txt"
    ids.write_text("\n".join(sorted(_ids("train_fit_seen.txt"))[:12]) + "\n")
    driver = tmp_path / "driver.py"
    driver.write_text(f'''
import random, runpy, sys, types
sys.path.insert(0, {str(ROOT)!r})
import lifemate.runtime.pipeline as pl
from lifemate.llm.base import Candidate
OUTS = {outs!r}
class Out:
    def __init__(self, t):
        self.outputs = [types.SimpleNamespace(text=t, token_ids=[1, 2], cumulative_logprob=-1.0, finish_reason="stop")]
class Engine:
    def generate(self, prompts, params, use_tqdm=False, **kw):
        return [Out(random.Random(p).choice(OUTS)) for p in params]
class Fake:
    loras = {{}}
    llm = Engine()
    def prepare(self, messages, schema, n=1, start=0, role="executor", seed=None, top_logprobs=None):
        return [None] * max(n, 1), [seed + i for i in range(max(n, 1))], [None] * max(n, 1)
    def collect(self, outputs, top=False):
        return [Candidate(o.outputs[0].text) for o in outputs]
    def count_tokens(self, messages):
        return sum(len(m.get("content") or "") for m in messages) // 4
pl.build_llm = lambda config: Fake()
sys.argv = [{str(ROOT / "scripts/rollouts.py")!r}] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
''')
    out = tmp_path / "r.jsonl"
    data = os.path.join(os.environ["LIFEMATE_DATA_ROOT"], "train")
    r = subprocess.run([sys.executable, str(driver), "--data", data, "--config", str(ROOT / "configs/system_a.yaml"),
                        "--ids", str(ids), "--k", "6", "--workers", "8", "--sampled", "--out", str(out),
                        "--set", "plan.enabled=true", "runtime.sample_seconds=null"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) >= 60 and all(row["split"] == "train" and row["sampled"] for row in rows)
    reasons = [grpo.text_mismatch(row) for row in rows]
    assert reasons.count(None) == len(rows), [x for x in reasons if x][:5]
    assert sum(len(row["targets"]) for row in rows) > len(rows)
