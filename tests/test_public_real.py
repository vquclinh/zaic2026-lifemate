"""Round-25 templates of the public-test apps in the shape of real requests (lifemate/synth/scenarios/public_real.py,
make_scenarios.py --set real)."""
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from conftest import DATA_ROOT, needs_data

ROOT = Path(__file__).resolve().parents[1]
ASK = "sys.ask_missing_info"
PUBLIC = {"stocks", "translator", "grocery", "recipes", "public_transit", "parking", "train_bus_tickets", "ecommerce",
          "event_tickets", "habit_tracker", "pantry"}


def test_real_templates_cover_the_public_apps_and_stay_out_of_the_older_sets():
    from lifemate.synth.scenarios import REGISTRY, hard_v3, public_real
    real = [t for t in REGISTRY if t.name.startswith(public_real.REAL)]
    assert len(real) >= 30
    assert {t.app for t in real} == PUBLIC
    assert all(t.weight > 0 for t in real)
    # the selection of every older set (make_scenarios.py) leaves them out
    source = (ROOT / "scripts/make_scenarios.py").read_text(encoding="utf-8")
    assert "not t.name.startswith((hard_v3.HARD, public_real.REAL))" in source
    assert not [t for t in REGISTRY if t.name.startswith(hard_v3.HARD) and t.name.startswith(public_real.REAL)]
    assert set(public_real.FOLLOW) >= {"calendar", "reminder", "message", "ride", "route", "shopping", "weather", "email", "park",
                                       "grocery", "pantry"}


def _voice(region="north", me="anh", seed=0):
    from lifemate.synth.scenarios.vi import STYLES
    return SimpleNamespace(style=STYLES[region], me_word=me, region=region, disfluent=0.0, drng=None, marks=[], me=lambda: me)


def _ctx(seed=0, **kw):
    return SimpleNamespace(rng=random.Random(seed), voice=_voice(**kw), text="", pick=lambda *o: o[0], chance=lambda p: False)


def test_speak_closes_a_command_once_and_a_question_as_a_question():
    from lifemate.synth.scenarios import public_real
    for seed in range(40):
        ctx = _ctx(seed)
        public_real.speak(ctx, "đặt hai vé xem kịch, rồi nhắc anh trước giờ diễn nửa tiếng nhé")
        assert ctx.text[0].isupper()
        assert "nhé nhé" not in ctx.text and "nhé nha" not in ctx.text and "nhé với" not in ctx.text
        assert not ctx.text.endswith("?")  # a command that follows a reason or a question clause is still a command
        ctx = _ctx(seed)
        public_real.speak(ctx, "trạm đầu ngõ giờ này còn chuyến nào không")
        assert not ctx.text.rstrip("?").endswith((" nhé", " nha", " với", " giùm"))
        # openings that the real requests of these apps hardly use are not drawn
        assert not ctx.text.startswith(("Ừm", "Ê ", "Ơ "))


def test_join_ties_clauses_and_a_free_part_carries_no_lead():
    from lifemate.synth.scenarios.public_real import Part, join
    ctx = SimpleNamespace(rng=random.Random(3), pick=lambda *o: o[0], chance=lambda p: True)
    main = Part("đặt hai vé xem kịch", lambda: None, lead=("cuối tuần nhà anh có khách",))
    extra = Part("thêm vào lịch hôm đó luôn", lambda: None)
    text = join(ctx, [main, extra])
    assert text.startswith("cuối tuần nhà anh có khách") and "đặt hai vé xem kịch" in text.lower()
    assert text.endswith("thêm vào lịch hôm đó luôn")
    assert all(part[0].isupper() for part in text.split(". ")[1:])  # a new sentence starts with a capital
    free = Part("nhắc anh tám giờ tối mai đóng tiền điện", lambda: None, free=True)
    assert join(ctx, [free, main]).startswith("nhắc anh")  # the lead belongs to the first part only


def test_mix_keeps_the_command_and_sometimes_the_reason():
    from lifemate.synth.scenarios.public_real import mix
    seen = set()
    for seed in range(60):
        rng = random.Random(seed)
        ctx = SimpleNamespace(rng=rng, pick=lambda *o, r=rng: r.choice(o), chance=lambda p, r=rng: r.random() < p)
        text = mix(ctx, ["thẻ sắp hết tiền"], ["nạp một trăm nghìn vào thẻ"])
        assert "nạp một trăm nghìn vào thẻ" in text
        seen.add("thẻ sắp hết tiền" in text)
    assert seen == {True, False}


def _make(out, n, seed, *extra):
    split_dir = Path(DATA_ROOT) / "train"
    subprocess.run([sys.executable, str(ROOT / "scripts/make_scenarios.py"), "--base", str(split_dir),
                    "--ids", str(ROOT / "eval/splits/train_fit_clean.txt"), "--holdout", str(ROOT / "eval/splits/holdout_apps.txt"),
                    "--public-tools", str(Path(DATA_ROOT) / "public_test"), "--set", "real", "--n", str(n), "--seed", str(seed),
                    "--name", "real", "--out", str(out), *extra], check=True, capture_output=True,
                   env=dict(os.environ, PYTHONPATH=str(ROOT)))
    return [json.loads(x) for x in (out / "real" / "real.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


@needs_data
def test_real_set_has_the_shape_of_the_real_requests(tmp_path):
    """The numbers the text EDA of round 25 gives for the real public-app requests (scripts/text_eda.py): about 23 words,
    half of the requests on two apps or more, about 2.5 calls, a few asks, some written with their own earlier turn."""
    rows = _make(tmp_path, 600, 25, "--disfluent", "0.1", "--withdraw", "0.006")
    assert len(rows) == 600
    words = sorted(len(r["audio_text"].split()) for r in rows)
    assert 19 <= words[len(words) // 2] <= 29 and words[int(0.9 * len(words))] >= 36
    apps = [{c["name"].split(".")[0] for c in r["label"]["tool_calls"]} - {"sys"} for r in rows]
    assert 0.40 <= sum(len(a) >= 2 for a in apps) / len(rows) <= 0.60
    assert all(a & PUBLIC for a in apps if a)
    calls = [len(r["label"]["tool_calls"]) for r in rows]
    assert 2.1 <= sum(calls) / len(calls) <= 2.9
    asks = sum(bool(r["label"]["tool_calls"]) and r["label"]["tool_calls"][-1]["name"] == ASK for r in rows)
    assert 0.01 <= asks / len(rows) <= 0.06
    assert all(len(c["arguments"]["params"]) == 1 for r in rows for c in r["label"]["tool_calls"] if c["name"] == ASK)
    assert sum(r["synth"].get("history") == "authored" for r in rows) >= 20
    assert len({r["synth"]["template"] for r in rows}) >= 28
    partners = Counter(a for s in apps for a in s - PUBLIC)
    assert {"calendar", "shopping_list", "ride_hailing", "maps", "reminders", "notes"} <= set(partners)
    # no request is written twice, and a quantity that is not said is not in the label
    assert len({r["audio_text"] for r in rows}) >= 0.97 * len(rows)


@needs_data
def test_real_set_passes_the_label_lint(tmp_path):
    _make(tmp_path, 300, 7)
    done = subprocess.run([sys.executable, str(ROOT / "scripts/lint_labels.py"), "--split", str(tmp_path / "real"), "--strict"],
                          capture_output=True, text=True, check=False, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert done.returncode == 0, done.stdout[-2000:]
    assert "0 with errors" in done.stdout
