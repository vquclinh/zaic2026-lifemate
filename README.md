# zaic2026-lifemate

Zalo AI Challenge 2026, track **LifeMate**: a spoken Vietnamese request (with conversation history) is turned into
the tool calls a phone assistant must make. Cascade system: speech recognition (N-best) → a small LLM agent that
emits one JSON action per step under a grammar, with a guard layer in front of the organisers' tool runtime.

The full design is in [docs/proposal/system_proposal.pdf](docs/proposal/system_proposal.pdf); facts measured while
building Phase 1 are in [docs/phase1_findings.md](docs/phase1_findings.md). The upgrades chosen from the two literature
reviews (best-of-N per step, plan step, grounding check; adaptive voting, LoRA roles and executor ensemble, verifier,
name snapping), each a config switch, are listed in [docs/architecture_v2.md](docs/architecture_v2.md).

> The organiser data must not be shared outside the team. It is never committed (see `.gitignore`).

## Layout

| Path | Content |
|---|---|
| `lifemate/io` | split detection, sample reading, tool catalog, loading the split's own `zaic_tools` |
| `lifemate/scoring` | exact local metric (bipartite matching, fuzzy F1, state hash), error taxonomy, reports |
| `lifemate/prompt` | prompt builder shared by inference and training: compact schemas, calendar, history, ID index, token budget |
| `lifemate/llm` | action grammar (XGrammar JSON schema), step-by-step chat rendering, vLLM and transformers backends, scripted backends for tests |
| `lifemate/synth` | synthetic training splits: renamed worlds, augmentations checked by replay, scenario templates for the public-test apps and the invented apps (`invented/`; round 4: `v4_catalog.py`, eight held out of training), speech noise model, split writer, `zaic_tools` shim |
| `lifemate/training` | trajectories from gold replays and rollouts, training sequences, batched rollouts, RSFT / DPO / verifier sets |
| `lifemate/agent` | action parsing, internal helpers (`local.calc`, `local.time`), plan step, candidate selection and adaptive voting, verifier, the agent loop |
| `lifemate/guard` | pre-execution checks (including grounding of exact-match text), name snapping, and their calibration on gold calls |
| `lifemate/asr` | Qwen3-ASR and PhoWhisper backends, bias text, WER / CER |
| `lifemate/runtime` | two-phase pipeline (ASR, then agent), CLI, time budgets, determinism |
| `configs` | `system_a.yaml`, `system_b.yaml`, `fallback_qwen3.yaml`, `oracle.yaml`, `gold_asr.yaml` |
| `eval` | dev split, unseen-app dev split, evaluation, scoring, ASR benchmark, transcript cache of a split, token statistics, guard calibration, error types and habits of a run |
| `notebooks` | Colab: 01 ASR benchmark and fine-tuning, 02 zero-shot baselines, first public submission and upgrade ladder, 03 LLM training (SFT, rollouts, RSFT, DPO, verifier), 04 measurements, 05 round 3 (hard requests), 06 round 4 (new apps), 07 round 5 (on-policy DPO on sft2's own errors), 08 round 6 (ask threshold on the plan step), 09 round 7 (weight soup of sft2 and sft3), 10 round 8 (room for voting and a verifier on soup70) |
| `docker` | scoring image skeleton (offline, models baked in) |
| `scripts` | model download, parameter count, PhoWhisper fine-tuning, synthetic splits, label checker, SFT data, LoRA trainer, scored rollouts, preference sets |
| `tests` | unit tests; data tests run when `LIFEMATE_DATA_ROOT` is set |

## Setup

```bash
pip install -r requirements-dev.txt          # vLLM 0.31.0, transformers 5.17.0, xgrammar 0.2.7, ...
export LIFEMATE_DATA_ROOT=/path/to/data       # folder holding train/ and public_test/
python -m pytest -q tests
```

## Common commands

```bash
# Dev split (already committed in eval/splits/)
python eval/build_dev_split.py --data $LIFEMATE_DATA_ROOT/train

# Plumbing check: reference transcripts + gold calls through the whole pipeline (expected score 1.0)
python eval/run_eval.py --data $LIFEMATE_DATA_ROOT/train --config configs/oracle.yaml \
    --ids eval/splits/train_dev.txt --out result/eval/oracle

# System A on dev, LLM alone (reference transcripts) and full (real ASR)
python eval/run_eval.py --data $LIFEMATE_DATA_ROOT/train --config configs/system_a.yaml \
    --ids eval/splits/train_dev.txt --out result/eval/a_dev_goldasr --set asr.kind=gold asr.nbest=1 prompt.nbest=1
python eval/run_eval.py --data $LIFEMATE_DATA_ROOT/train --config configs/system_a.yaml \
    --ids eval/splits/train_dev.txt --out result/eval/a_dev

# Submission for a split (what the Docker image runs)
python -m lifemate.runtime.predict --data $LIFEMATE_DATA_ROOT/public_test --config configs/system_a.yaml \
    --out result/public/submission.jsonl

# ASR benchmark, token statistics, guard calibration, parameter count
python eval/asr_benchmark.py --data $LIFEMATE_DATA_ROOT/train --ids eval/splits/train_dev.txt --out result/asr
python eval/token_stats.py --data $LIFEMATE_DATA_ROOT/public_test --tokenizer Qwen/Qwen3.5-4B
python scripts/train_asr.py --data $LIFEMATE_DATA_ROOT/train --model models/PhoWhisper-large --out models/PhoWhisper-large-ft
python eval/cache_asr.py --data $LIFEMATE_DATA_ROOT/train --config configs/system_a.yaml --out result/asr_cache/train.jsonl
python eval/calibrate_guards.py --data $LIFEMATE_DATA_ROOT/train --grounding --snap
python eval/compare_runs.py result/eval/a_dev result/eval/ablation/* --out result/eval/ablation/summary.md
python scripts/param_count.py models/Qwen3.5-4B --exclude visual model.visual
python eval/build_unseen_split.py --data $LIFEMATE_DATA_ROOT/train      # already committed in eval/splits/
python scripts/make_synth.py --base $LIFEMATE_DATA_ROOT/train --ids eval/splits/train_fit_seen.txt \
    --holdout eval/splits/holdout_apps.txt --worlds 0-15 --out result/synth
python scripts/make_scenarios.py --base $LIFEMATE_DATA_ROOT/train --ids eval/splits/train_fit_seen.txt \
    --holdout eval/splits/holdout_apps.txt --public-tools $PUBLIC_TOOLS --set public --n 6000 --out result/synth
python scripts/make_scenarios.py --base $LIFEMATE_DATA_ROOT/train --ids eval/splits/train_fit_seen.txt \
    --holdout eval/splits/holdout_apps.txt --set invented --exclude-apps clinic_booking school_portal traffic_fines \
    --n 6000 --out result/synth
python scripts/noisy_cache.py --cache result/asr_cache/train.jsonl --base $LIFEMATE_DATA_ROOT/train \
    --ids eval/splits/train_fit_seen.txt --split result/synth/scen_public result/synth/scen_invented \
    --out result/asr_cache/scen_noisy.jsonl

# Round 4: the gate set of the eight held-out apps, the label checker, and the habits of a run's errors
python scripts/make_scenarios.py --eval --base $LIFEMATE_DATA_ROOT/train --ids eval/splits/train_dev.txt \
    --holdout eval/splits/holdout_apps.txt --set v4eval --per-app --seed 31 --n 320 --name v4_gate --out result/synth
python scripts/lint_labels.py --split $LIFEMATE_DATA_ROOT/train result/synth/v4_gate
python eval/habits.py --run result/eval/v4_gate_sft2 --data result/synth/v4_gate --out result/eval/v4_gate_habits

# Round 5: pairs at the first wrong step of the model's own rollouts, sorted by the error they correct, and the gate
python scripts/build_preferences.py --data result/synth/dpo_hard --gold result/sft/dpo_hard.jsonl \
    --rollouts result/rollouts/dpo_hard.jsonl --out result/pref/dpo_hard
python scripts/dpo_pairs.py --pref result/pref/dpo_hard --data result/synth/dpo_hard --out result/pairs

# Round 15 (ASR): error groups (step 0), TTS text, TTS audio (own runtime: pip install vieneu==3.8.3), fine-tuning
python eval/asr_groups.py --data $LIFEMATE_DATA_ROOT/train --asr-run runs/round15/dev_asr --gold-run runs/round15/dev_gold \
    --out runs/round15/asr_groups_dev.md
python scripts/make_tts_text.py --data $LIFEMATE_DATA_ROOT/train --synth result/synth/tts_public_15 result/synth/tts_hard_15 \
    --synth-max 3000 --dense 12000 --disfluent 0.04 --out runs/round15/tts_text.jsonl
python scripts/tts_synth.py --text runs/round15/tts_text.jsonl --out runs/round15/tts/shard_00 --start 0 --limit 4000
python scripts/train_asr.py --data $LIFEMATE_DATA_ROOT/train --model models/PhoWhisper-large-ft --out models/PhoWhisper-large-ft-tts \
    --lr 5e-6 --epochs 3 --extra runs/round15/tts/shard_*/manifest.jsonl --extra-ratio 2.0 --aug-reverb 0.3

# Round 16 ("think then call", notebooks/nb16_cells.py): teacher jobs for the decision steps of an SFT mixture, the
# teacher's thoughts (H100, data building only), thoughts + verified local.time / local.calc helpers written into the
# mixture, then an adapter served with grammar.thought=240 (optional leading "thought" field + THOUGHT_RULES)
python scripts/thought_jobs.py --data runs/sft/gold_asr_seen.jsonl:2 runs/sft/gold_ref_seen.jsonl:1 --out runs/round16/thoughts
python scripts/teacher_thoughts.py --jobs runs/round16/thoughts/jobs.jsonl --out runs/round16/thoughts/teacher_pilot.jsonl \
    --model models/Qwen3-32B-FP8 --sample 300
python scripts/thought_pilot.py --dir runs/round16/thoughts --answers runs/round16/thoughts/teacher_pilot.jsonl \
    --out runs/round16/thoughts/pilot.md
python scripts/teacher_thoughts.py --jobs runs/round16/thoughts/jobs.jsonl --out runs/round16/thoughts/teacher.jsonl \
    --model models/Qwen3-32B-FP8
python scripts/audit_thoughts.py --dir runs/round16/thoughts --out runs/round16/thoughts/audit
python scripts/apply_thoughts.py --dir runs/round16/thoughts --out runs/round16/sft_thought.jsonl \
    --control runs/round16/sft_control.jsonl --drop runs/round16/thoughts/audit_drop.txt
# step 2c: counterfactual ask twins (a second item with the same name in the list read before the last write)
python scripts/make_ask_pairs.py --data runs/round16/sft_thought.jsonl --n 1500 --out runs/round16/ask_twins.jsonl
# Round 17 (notebooks/nb17_cells.py): an in-domain n-gram LM re-orders the final request's N-best (lifemate/asr/ngram.py);
# tuned on train_fit_seen only, then switched on with asr.lm (corpus_eval.txt for dev / unseen, corpus_all.txt for the
# test; the Docker image needs both files of runs/round17/lm copied next to the models)
python scripts/lm_tune.py --data $LIFEMATE_DATA_ROOT/train --cache result/asr_cache/train.jsonl \
    --extra runs/round15/tts_text.jsonl --out runs/round17/lm
python -m lifemate.runtime.predict --data $LIFEMATE_DATA_ROOT/public_test --config configs/system_a.yaml \
    --set asr.lm.corpus=runs/round17/lm/corpus_all.txt asr.lm.params=runs/round17/lm/params.json
# Round 17, step 2 (measure first): the round-15 TTS recordings of scenario requests linked back to their samples
# (make_tts_text.py --origins), a measuring set, synthetic vs real recognition of the same words, then the agent on both
python scripts/make_tts_text.py ... --out runs/round17/tts/tts_text.jsonl --origins runs/round17/tts/origins.jsonl
python scripts/tts_eval_set.py --tts-text runs/round17/tts/tts_text.jsonl --origins runs/round17/tts/origins.jsonl \
    --synth /content/synth15 --splits tts_public_15 tts_invented_15 --shards runs/round15/tts/shard_*.tar --out runs/round17/tts_eval
python scripts/noisy_cache.py ... --final-text runs/round17/tts_eval/final_text.jsonl --out runs/round17/tts_eval/cache_syn.jsonl
python scripts/tts_transcribe.py --config configs/system_a.yaml --set-dir runs/round17/tts_eval --synth /content/synth15 \
    --base-cache runs/round17/tts_eval/cache_syn.jsonl --out runs/round17/tts_eval
```

Any config field can be overridden with `--set key.sub=value` (YAML values, e.g. `runtime.sample_seconds=null`).

## Colab

The notebooks mount Google Drive and keep everything in the shared folder `MyDrive/ZAIC-LifeMate` or one folder below My Drive (the same path in
every account): organiser data under `data/`, checkpoints under `models/`, every run under `runs/`. The data and the
checkpoints are copied to the Colab disk only as a read cache. Drive is slow with thousands of small files, so
uploading the organiser's original .zip to `data/` makes this copy take minutes instead of up to an hour; a runtime
that already has the cache skips it. Runs are written to the Colab disk and copied to Drive by `sync()` at the end of
each cell, so a Drive disconnect during a run loses nothing; the setup cell moves the leftovers of a dropped mount
aside and mounts again.

## Runtime rules

- One `ToolEnv` per sample; every call that reaches `env.call` is recorded, so the guard stops likely-wrong calls
  before execution and feeds the reason back to the model.
- The runtime never opens `state.json` or `<split>_environment/`, and never calls `env.get_state()`.
- Every sample gets a submission line, also after an error or a timeout (calls already made are kept).
- Test splits are never labelled or used for training.

## Phases

| Phase | Dates (2026) | Content |
|---|---|---|
| GĐ1 | to 30 Oct | foundation and full runtime, ASR benchmark, zero-shot baselines, first public submission |
| GĐ2 | 31 Oct – 4 Nov | data engine and SFT v1 |
| GĐ3 | 5 – 11 Nov | scale, rejection-sampling fine-tuning, GRPO |
| GĐ4 | 12 – 16 Nov | freeze and submit (upload 1 by 14 Nov, final by 16 Nov) |
