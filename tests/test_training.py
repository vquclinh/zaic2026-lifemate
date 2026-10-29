"""Training pipeline: step-by-step chat rendering, training sequences, gold replay trajectories, preference sets,
batched rollouts and the adapter export."""
import json
import threading

import pytest
from conftest import needs_data
from toy_chat import toy_tokenizer

from lifemate.llm.chat import ChatRenderer
from lifemate.training.batching import Batcher, ThreadLLM
from lifemate.training.preferences import build_sets, context_key, first_error, good_index, same_action
from lifemate.training.sequences import pair_sequences, read_mixture, sft_sequences
from lifemate.training.trajectories import targets


def _call(name, **arguments):
    return json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)


STOP = _call("stop")
PLAN = json.dumps({"request": "nhắn mẹ", "mode": "act", "calls": ["contacts.search"]}, ensure_ascii=False)
HEAD = [{"role": "system", "content": "S"}, {"role": "user", "content": "nhắn tin cho mẹ"}]
TRAJ = HEAD + [{"role": "assistant", "content": PLAN},
               {"role": "assistant", "content": _call("contacts.search", query="mẹ")},
               {"role": "tool", "content": '{"ok": true, "contacts": [{"id": "c_01"}]}'},
               {"role": "assistant", "content": STOP}]


@pytest.fixture(scope="module")
def tok():
    return toy_tokenizer()


def test_incremental_prompts_extend_each_other(tok):
    r = ChatRenderer(tok, {"enable_thinking": False}, mode="incremental")
    p1 = r.prompt_ids(TRAJ[:3])  # after the plan: the first action is decoded here
    p2 = r.prompt_ids(TRAJ[:5])  # after the tool result
    action = r.encode(TRAJ[3]["content"])
    assert p2[:len(p1) + len(action)] == p1 + action
    assert p2[len(p1) + len(action)] == r.eos_ids()[0]
    # the plain template renders the earlier action without the think block, so it is not an extension
    t = ChatRenderer(tok, {"enable_thinking": False}, mode="template")
    assert not t.text(TRAJ[:5]).startswith(t.text(TRAJ[:3]) + TRAJ[3]["content"])


def test_training_labels_cover_actions_and_end_of_turn(tok):
    r = ChatRenderer(tok, {"enable_thinking": False}, mode="incremental")
    ids, labels = r.training_ids(TRAJ)
    assert len(ids) == len(labels)
    learned = tok.decode([t for t, x in zip(ids, labels) if x != -100])
    assert learned == PLAN + "<|im_end|>" + TRAJ[3]["content"] + "<|im_end|>" + STOP + "<|im_end|>"
    # the sequence is the prompt of the last step followed by its action
    last = r.prompt_ids(TRAJ[:-1])
    assert ids[:len(last)] == last
    # only the selected targets are learned
    ids2, labels2 = r.training_ids(TRAJ, [5])
    assert tok.decode([t for t, x in zip(ids2, labels2) if x != -100]) == STOP + "<|im_end|>"


def test_template_mode_gives_one_sequence_per_action(tok):
    r = ChatRenderer(tok, {"enable_thinking": False}, mode="template")
    seqs = sft_sequences(r, {"messages": TRAJ, "targets": [2, 3, 5]})
    assert len(seqs) == 3
    first = seqs[1]
    assert tok.decode([t for t, x in zip(first.ids, first.labels) if x != -100]) == TRAJ[3]["content"] + "<|im_end|>"


def test_pair_sequences_share_the_prompt(tok):
    r = ChatRenderer(tok, {"enable_thinking": False}, mode="incremental")
    chosen, rejected = pair_sequences(r, {"messages": TRAJ[:3], "chosen": TRAJ[3]["content"], "rejected": STOP})
    prompt = r.prompt_ids(TRAJ[:3])
    assert chosen.ids[:len(prompt)] == rejected.ids[:len(prompt)] == prompt
    assert tok.decode([t for t, x in zip(rejected.ids, rejected.labels) if x != -100]) == STOP + "<|im_end|>"


def test_rejected_actions_are_not_targets():
    messages = HEAD + [{"role": "assistant", "content": _call("sms.send", content="x")},
                       {"role": "tool", "content": '{"ok": false, "not_executed": true, "error": "e"}'},
                       {"role": "assistant", "content": "not json"},
                       {"role": "tool", "content": '{"ok": false, "not_executed": true, "error": "e"}'},
                       {"role": "assistant", "content": STOP}]
    assert targets(messages) == [6]
    assert targets(TRAJ) == [2, 3, 5]


def test_mixture_weights(tmp_path):
    path = tmp_path / "a.jsonl"
    path.write_text("\n".join(json.dumps({"i": i}) for i in range(10)))
    assert len(read_mixture([str(path)])) == 10
    assert len(read_mixture([f"{path}:2"])) == 20
    assert len(read_mixture([f"{path}:0.5"])) == 5


def _row(messages, score, source="gold", calls=None):
    return {"id": "s1", "transcripts": "asr", "messages": messages, "targets": targets(messages), "score": score,
            "complete": True, "calls": calls or [], "source": source}


def test_preferences_pair_at_the_first_wrong_step():
    fuzzy = lambda name: {"content"} if name == "sms.send" else set()  # noqa: E731
    gold = _row(TRAJ, 1.0)
    other_plan = json.dumps({"request": "nhắn cho mẹ", "mode": "act", "calls": ["contacts.search"]},
                            ensure_ascii=False)
    wrong = HEAD + [{"role": "assistant", "content": other_plan},
                    {"role": "assistant", "content": _call("contacts.search", query="mẹ")},
                    TRAJ[4], {"role": "assistant", "content": _call("sms.send", contact_id="c_01", content="hi")},
                    {"role": "tool", "content": '{"ok": true}'}, {"role": "assistant", "content": STOP}]
    bad = _row(wrong, 0.0, "rollout")
    index = good_index([gold])
    context, chosen, rejected = first_error(bad, index, fuzzy)
    assert chosen == STOP and rejected.startswith('{"name": "sms.send"') and len(context) == 5
    assert context_key(context) == context_key(TRAJ[:5])  # the plan's request text is left out
    sets = build_sets([gold], [bad], fuzzy)
    assert sets["stats"]["pairs"] == 1 and len(sets["verifier"]) == 2
    assert [v["label"] for v in sets["verifier"]] == ["yes", "no"]
    assert sets["verifier"][1]["messages"][-1] == {"role": "assistant", "content": "no"}
    # a perfect rollout becomes an RSFT row
    good = _row(TRAJ, 1.0, "rollout", calls=[{"name": "contacts.search", "arguments": {"query": "mẹ"}}])
    assert build_sets([gold], [good], fuzzy)["stats"]["rsft"] == 1


def test_same_action_uses_the_scorer_rules():
    fuzzy = lambda name: {"content"}  # noqa: E731
    a = _call("sms.send", contact_id="c_01", content="mai chạy bộ dời sang 9 giờ nhé")
    b = _call("sms.send", contact_id="c_01", content="mai chạy bộ dời sang 9 giờ")
    c = _call("sms.send", contact_id="c_02", content="mai chạy bộ dời sang 9 giờ nhé")
    assert same_action(a, b, fuzzy) and not same_action(a, c, fuzzy)
    assert same_action(STOP, STOP, fuzzy) and not same_action(STOP, a, fuzzy)


class _Out:
    def __init__(self, text):
        self.outputs = [type("C", (), {"text": text, "cumulative_logprob": None, "token_ids": []})()]


class _Engine:
    def __init__(self):
        self.batches = []

    def generate(self, prompts, params, use_tqdm=False):
        self.batches.append(len(prompts))
        return [_Out(f"{p}|{s}") for p, s in zip(prompts, params)]


class _Backend:
    loras = {}

    def __init__(self):
        self.llm = _Engine()

    def prepare(self, messages, schema, n=1, start=0, role="executor", seed=None):
        return [messages[-1]["content"]] * n, [seed + i for i in range(n)], [None] * n

    @staticmethod
    def collect(outputs):
        from lifemate.llm.base import Candidate
        return [Candidate(o.outputs[0].text) for o in outputs]

    def count_tokens(self, messages):
        return 1


def test_batcher_gathers_requests_of_waiting_threads():
    backend = _Backend()
    batcher = Batcher(backend, window=0.5)
    results = {}
    barrier = threading.Barrier(8)

    def work(k):
        llm = ThreadLLM(batcher, seed=100 * k)
        batcher.enter()
        barrier.wait()
        try:
            results[k] = [c.text for c in llm.candidates([{"role": "user", "content": f"q{k}"}], None, n=2)]
        finally:
            batcher.leave()

    threads = [threading.Thread(target=work, args=(k,)) for k in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    batcher.close()
    assert results[3] == ["q3|300", "q3|301"]
    assert sum(backend.llm.batches) == 16 and len(backend.llm.batches) <= 2


def test_export_renames_to_checkpoint_names(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import save_file

    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "train_lora", Path(__file__).resolve().parents[1] / "scripts" / "train_lora.py")
    train_lora = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train_lora)

    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        "model.language_model.layers.0.mlp.gate_proj.weight": "a", "model.visual.blocks.0.attn.qkv.weight": "a"}}))
    out = tmp_path / "adapter"
    out.mkdir()
    save_file({"base_model.model.model.layers.0.mlp.gate_proj.lora_A.weight": torch.zeros(2, 4),
               "base_model.model.model.layers.0.mlp.gate_proj.lora_B.weight": torch.zeros(4, 2)},
              str(out / "adapter_model.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps({"target_modules": ".*mlp.*"}))
    report = train_lora.export_for_vllm(out, base)
    assert report["nested_names"] and report["n_missing"] == 0
    from safetensors.torch import load_file
    keys = set(load_file(str(out / "adapter_model.safetensors")))
    assert "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight" in keys
    assert json.loads((out / "adapter_config.json").read_text())["target_modules"] == ["gate_proj"]
    assert "gdn" not in train_lora.target_regex(False) and "linear_attn" in train_lora.target_regex(True)


@needs_data
def test_gold_replay_trajectories(train, dev_ids, tok):
    from lifemate.asr import GoldASR, transcribe_sample
    from lifemate.config import load_config
    from lifemate.runtime.pipeline import Agent
    from lifemate.scoring.scorer import Scorer
    from lifemate.training.trajectories import gold_trajectory
    split, catalog, zaic = train
    config = load_config(None, ["llm.kind=oracle", "guard.enabled=false", "plan.enabled=true",
                                "runtime.log_dir=null"])
    agent = Agent(config, split, None)
    scorer = Scorer(agent.zaic, agent.catalog)
    renderer = ChatRenderer(tok, {"enable_thinking": False}, mode="incremental")
    dev = set(dev_ids)
    samples = [s for s in split.samples if s["id"] not in dev][:40]
    rows = []
    for s in samples:
        row, record = gold_trajectory(agent, scorer, s, transcribe_sample(GoldASR(s), split, s, nbest=1), "reference")
        assert row is not None, record.get("error")
        rows.append(row)
        gold_calls = s["label"]["tool_calls"]
        assert json.loads(row["messages"][row["targets"][0]]["content"])["request"] == s["audio_text"]
        # plan + one action per gold call + stop (no stop after sys.ask_missing_info)
        asks = bool(gold_calls) and gold_calls[-1]["name"] == "sys.ask_missing_info"
        assert len(row["targets"]) == 1 + len(gold_calls) + (0 if asks else 1)
        ids, labels = renderer.training_ids(row["messages"], row["targets"])
        assert sum(1 for x in labels if x != -100) > 0
    assert build_sets(rows, [], catalog.fuzzy_params)["stats"]["pairs"] == 0


def test_interrupted_training_resumes_exactly(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    torch = pytest.importorskip("torch")
    from peft.import_utils import is_torchao_available
    try:
        is_torchao_available()
    except ImportError as e:  # Colab ships a torchao older than peft accepts; notebook 03 uninstalls it
        pytest.skip(f"peft cannot load with this torchao: {e}")
    from toy_chat import toy_tokenizer
    from transformers import Qwen2Config, Qwen2ForCausalLM
    tok = toy_tokenizer()
    torch.manual_seed(0)
    Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=2)).save_pretrained(tmp_path / "tiny")
    tok.save_pretrained(tmp_path / "tiny")
    rows = [{"id": f"s{i}", "messages": HEAD[:1] + [{"role": "user", "content": f"nhắn tin cho mẹ {i}"}] + TRAJ[2:]}
            for i in range(12)]
    (tmp_path / "data.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows))
    script = Path(__file__).resolve().parents[1] / "scripts" / "train_lora.py"
    common = [sys.executable, str(script), "--model", str(tmp_path / "tiny"), "--data", str(tmp_path / "data.jsonl"),
              "--epochs", "2", "--accum", "2", "--dropout", "0", "--device", "cpu", "--dtype", "float32"]

    def run(out, *extra):
        return subprocess.run(common + ["--out", str(tmp_path / out), *extra], check=True, capture_output=True,
                              text=True).stdout

    run("full")
    resume = tmp_path / "resume"
    log = run("cut", "--resume-dir", str(resume), "--stop-after", "5")
    assert "stopped at step 5/12" in log and (resume / "state.pt").is_file()
    log = run("cut", "--resume-dir", str(resume), "--save-every", "4")
    assert "resumed from" in log and "at step 5/12" in log and not resume.exists()
    from safetensors.torch import load_file
    a = load_file(str(tmp_path / "full" / "adapter_model.safetensors"))
    b = load_file(str(tmp_path / "cut" / "adapter_model.safetensors"))
    assert all(torch.equal(a[k], b[k]) for k in a)
