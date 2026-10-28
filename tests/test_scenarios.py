import ast
import random

from conftest import needs_data

from lifemate.synth.invented_catalog import INVENTED_DIR, invented_catalog
from lifemate.synth.scenarios.vi import Voice


def test_voice_keeps_pronouns_consistent():
    for seed in range(400):
        voice = Voice(random.Random(seed))
        text = voice.wrap(f"giúp {voice.me()} đặt nhắc uống thuốc")
        assert text.lower().count(f"giúp {voice.me()}") == 1 and f"giùm {voice.me()}" not in text, text
        if voice.me() == "em":
            assert not text.startswith(("Em ơi", "Con ơi", "Bé ơi")) and not text.rstrip(".!").endswith(" em"), text
        if voice.me() != "cô":
            assert not text.startswith("Con ơi"), text


def test_invented_catalog_matches_the_simulator_code():
    for app in invented_catalog()["apps"]:
        tree = ast.parse((INVENTED_DIR / f"{app['id']}.py").read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        methods = {f.name: [a.arg for a in f.args.args[1:]] for f in cls.body if isinstance(f, ast.FunctionDef)
                   and any(getattr(d, "id", None) in ("read", "write") for d in f.decorator_list)}
        names = {t["name"].split(".", 1)[1] for t in app["tools"]}
        assert names == set(methods), app["id"]
        for tool in app["tools"]:
            params = set(tool["parameters"]["properties"])
            assert params <= set(methods[tool["name"].split(".", 1)[1]]), tool["name"]
            assert set(tool["parameters"]["required"]) <= params, tool["name"]
            for p in tool["parameters"]["properties"].values():
                assert "x-ref" not in p or p["x-ref"].split(".")[0] == app["id"], tool["name"]


@needs_data
def test_scenarios_replay_in_the_extended_runtime(train, tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from lifemate.asr import GoldASR, transcribe_sample
    from lifemate.config import load_config
    from lifemate.io.dataset import Split
    from lifemate.runtime.pipeline import Agent
    from lifemate.scoring.scorer import Scorer
    from lifemate.training.trajectories import gold_trajectory
    split, _, _ = train
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(root / "scripts/make_scenarios.py"), "--base", str(split.split_dir),
                    "--ids", str(root / "eval/splits/train_fit_seen.txt"), "--holdout", str(root / "eval/splits/holdout_apps.txt"),
                    "--set", "invented", "--n", "120", "--out", str(tmp_path)], check=True, capture_output=True)
    synth = Split.load(tmp_path / "scen_invented")
    config = load_config(None, ["llm.kind=oracle", "guard.enabled=false", "plan.enabled=true", "runtime.log_dir=null"])
    agent = Agent(config, synth, None)
    scorer = Scorer(agent.zaic, agent.catalog)
    for s in synth.samples:
        row, record = gold_trajectory(agent, scorer, s, transcribe_sample(GoldASR(s), synth, s, nbest=1), "reference")
        assert row is not None, (s["id"], record.get("error"))


def test_noise_model_learns_chunk_confusions():
    from lifemate.synth.noise import ErrorModel, align, retone, strip_tone
    assert align("nhắn zalo cho bố".split(), "nhắn da lô cho bố".split())[1] == (["zalo"], ["da", "lô"])
    rng = random.Random(0)
    assert all(strip_tone(retone("người", rng))[0] == "ngươi" for _ in range(20))
    assert retone("khuya", random.Random(3)) in {"khúya", "khùya", "khủya", "khũya", "khụya", "khuýa", "khuỳa", "khuỷa",
                                                 "khuỹa", "khuỵa"} and retone("khuya", random.Random(3))[3] != "y"
    pairs = [("nhắn Zalo cho bố nhé", ["nhắn da lô cho bố nhé", "nhắn zalo cho bố nhé"])] * 30 + \
            [("mở đèn phòng khách", ["mở đèn phòng khách"])] * 30
    model = ErrorModel().fit(pairs)
    assert model.chunks["zalo"][(("zalo",), ("da", "lô"))] == 30 and model.p_wrong("zalo") > 0.8 > 0.1 > model.p_wrong("đèn")
    hyps = model.nbest("nhắn Zalo cho mẹ", random.Random(1), k=3)
    assert 1 <= len(hyps) <= 3 and len(set(hyps)) == len(hyps) and "da lô" in " ".join(hyps)
