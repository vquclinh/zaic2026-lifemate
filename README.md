# zaic2026-lifemate

Zalo AI Challenge 2026, track **LifeMate**: a spoken Vietnamese request (with conversation history) is turned into
the tool calls a phone assistant must make. Cascade system: speech recognition (3-best) → a small LLM agent that
emits one JSON action per step under a grammar, with a guard and hand-written rule families in front of the
organisers' tool runtime.

> The organiser data must not be shared outside the team. It is never committed (see `.gitignore`).

## The submitted system

| Part | What | Where |
|---|---|---|
| Recogniser | PhoWhisper-large fine-tuned on the train audio (dev never used), 5 beams, 3-best, a 10-term bias prompt (names from the history and the profile) on every turn | `lifemate/asr`, `scripts/train_asr.py`, notebook 01 |
| Language model | Qwen3.5-4B, language model only (vision tower and mtp head stripped from the image's copy), served by vLLM with the incremental renderer | `lifemate/llm`, `scripts/strip_model.py` |
| Adapter | LoRA `grpo10_it12`: SFT (`sft2`, notebook 03) → SFT on hard requests (`sft3`, notebook 05) → weight soup 70/30 (`soup70`, notebook 09) → GRPO, 12 iterations (notebooks 11 and 12) | `scripts/train_lora.py`, `scripts/soup_adapters.py`, `scripts/grpo_train.py`, `lifemate/training` |
| Agent | a plan step, then one action per step decoded under a JSON grammar; 5 candidates per step (greedy + 4 seeded samples), the guard drops those that fail a hard check, then a vote on the whole call (earliest candidate on a tie) | `lifemate/agent/loop.py`, `plan.py`, `select.py`, `lifemate/llm/grammar.py` |
| Guard and rules | pre-execution checks (keys, ask, repeats, IDs) and the rule families of `DEFAULT_RULES` | `lifemate/guard`, `lifemate/agent/rules.py`, `rules30.py`, `lifemate/config.py` |
| Limits | 24 s per sample for the agent, at most 28 s for recognition and agent together (the limit is 30 s on an A30); about 5.83B parameters in the image by the estimate before cell 36 counts it (limit 6B, LLM + LoRA under 5B) | `lifemate/config.py`, `lifemate/runtime` |

Public test score: 71.85. The image's config (`configs/system_final.yaml`) is written by
`scripts/make_final_config.py` from `configs/system_a.yaml`, the chosen recogniser, the adapter and the settings above
(`llm.args.render=incremental`, `plan.enabled=true`, `agent.candidates=5`).

## Layout

| Path | Content |
|---|---|
| `lifemate/io` | split detection, sample reading, tool catalog, loading the split's own `zaic_tools` |
| `lifemate/scoring` | the local metric (bipartite matching, fuzzy F1, state hash), error taxonomy, reports |
| `lifemate/prompt` | prompt builder shared by inference and training: compact schemas, calendar, history, ID index, token budget |
| `lifemate/llm` | action grammar (XGrammar JSON schema), step-by-step chat rendering, vLLM backend, scripted backends for tests |
| `lifemate/agent` | action parsing, internal helpers (`local.calc`, `local.time`), plan step, candidate selection, rule families, the agent loop |
| `lifemate/guard` | pre-execution checks |
| `lifemate/asr` | PhoWhisper backend, bias text, WER / CER |
| `lifemate/runtime` | two-phase pipeline (ASR, then agent), CLI, time budgets, determinism |
| `lifemate/synth` | training data: renamed worlds, scenario templates for the public-test apps and invented apps, hard requests, speech noise model, split writer, `zaic_tools` shim |
| `lifemate/training` | trajectories from gold replays and rollouts, training sequences, batched rollouts, GRPO |
| `configs` | `system_a.yaml` (base of every run), `oracle.yaml` and `gold_asr.yaml` (train / dev checks) |
| `eval` | dev and unseen-app dev splits, evaluation, scoring, ASR benchmark and choice, transcript cache, run comparison |
| `scripts` | model download, parameter count, PhoWhisper fine-tuning, synthetic splits, label checker, SFT data, LoRA trainer, weight soup, scored rollouts, GRPO, final config, model strip |
| `notebooks` | Colab notebooks that made the submitted weights, in order: 01, 03, 05, 09, 11, 12; `nb18_cells.py` builds and checks the Docker bundle |
| `docker` | the submission image (organisers' layout: `predict.sh`, `predict.py`, `start_jupyter.sh`, `predict_notebook.ipynb`) |
| `tests` | unit tests; data tests run when `LIFEMATE_DATA_ROOT` is set |
| `docs/proposal` | the system proposal |

## Reproducing the weights (training)

The training ran in Google Colab notebooks (A100 or H100 for the LLM steps, L4 for the recogniser and the checks).
Every script has a fixed seed (`train_asr.py`, `train_lora.py`, `grpo_train.py`, `make_synth.py`: 2026;
`make_scenarios.py`, `rollouts.py`: 7 unless the notebook passes another; `noisy_cache.py`: 13), and the inference
seed is `runtime.seed: 2026`.

**What to download first**

| What | Where | Put it in the notebooks' Drive folder |
|---|---|---|
| organisers' data (train, public_test) | the challenge portal, or `data/organiser/*.tar` of the release folder | `ZAIC-LifeMate/data/` (the notebooks copy it to `/content/data/`) |
| base models | https://huggingface.co/Qwen/Qwen3.5-4B, https://huggingface.co/vinai/PhoWhisper-large | downloaded by the notebooks (`scripts/download_models.py`) |
| our training data and trained weights | Drive folder `release_wokeupat3am` (link below; `MANIFEST.md` lists every file with its md5; the synthetic splits themselves are rebuilt by the notebooks with fixed seeds, the SFT and GRPO files made from them are in `data/`) | `weights/*` -> `models/`, `weights/adapters/*` -> `runs/adapters/`, `data/*` -> `runs/*`, `data/synth.tar.gz` extracted in `/content` (gives `/content/synth`) |

Link of the training data and weights (not changed after 16/11/2026 23:59):
https://drive.google.com/drive/folders/11GacxD2DJSgcqvDjQI_BE_5qJxAwShrH?usp=sharing

**Which organiser samples were used.** The release folder holds the organisers' train and public_test folders as
given (`data/organiser/`); the id lists in `eval/splits/` say exactly which train samples each step used:

| Id list | Samples | Used for |
|---|---|---|
| `train_fit.txt` | 1,313 | PhoWhisper fine-tuning (`scripts/train_asr.py` default), gold-replay SFT (`scripts/build_sft.py --ids`) |
| `train_fit_seen.txt` | 1,171 | `train_fit.txt` without the samples of the 4 apps of `holdout_apps.txt`: base of the renamed worlds (`make_synth.py`), of the noisy-transcript model (`noisy_cache.py`) and the real requests of GRPO |
| `train_dev.txt`, `train_dev_unseen.txt` | 232, 142 | measurement only, never trained on |

public_test was never labelled or trained on; only its tool catalog and zaic_tools (no samples, no labels) were read by
`scripts/make_scenarios.py --public-tools` to write synthetic scenarios for its apps. private_test is not used.

**Order** (each notebook starts with the same setup cells: Drive, clone, data, packages, cuDNN; its outputs go to
`ZAIC-LifeMate/runs`, checkpoints to `ZAIC-LifeMate/models`).

1. `01_asr_benchmark.ipynb`: PhoWhisper-large with and without the bias prompt on dev, fine-tuning on the train
   audio (`models/PhoWhisper-large-ft`), the choice of the recogniser (`runs/asr_choice/system_a_asr.yaml`) and the
   cross-fitted transcript cache of train (two fold models, so the LLM learns from realistic recognition errors:
   `runs/asr_cache/`).
2. `03_train_llm.ipynb`: synthetic data (renamed worlds, new-app scenarios, noisy transcripts: `/content/synth`,
   `runs/sft/`) and SFT from gold replays: `runs/adapters/sft2`.
3. `05_round3.ipynb`: hard and disfluent requests (`runs/round3/`), `sft3` trained on from `sft2`.
4. `09_round7_soup.ipynb`: weight soup of `sft2` and `sft3` (α = 0.7): `runs/adapters/soup70`.
5. `11_round9_grpo.ipynb`, then `12_round10_grpo_large.ipynb`: GRPO from `soup70` (`runs/round9/`, `runs/round10/`);
   iteration 12 of round 10 is `grpo10_it12`, the adapter of the image.
6. `nb18_cells.py`, cells 0, 34S, 34, 35, 36: the Docker bundle (`configs/system_final.yaml`, adapter, model list),
   a check that the bundle alone gives the submitted answers, the limits on a 24 GB GPU, and the stripped LLM folder
   (`models/Qwen3.5-4B-text`). Cell 37 copies the training data and weights into `release_wokeupat3am`.
7. The image: section "Docker" below.

The notebooks from 03 on read notebook 01's config through `eval/choose_asr.py --rebase`, which puts its recogniser on
the current `configs/system_a.yaml` and stops if the file differs anywhere else.

## Setup and commands

```bash
pip install -r requirements-dev.txt          # vLLM 0.31.0, transformers 5.17.0, xgrammar 0.2.7, peft 0.21.2
export LIFEMATE_DATA_ROOT=/path/to/data       # folder holding train/ and public_test/
python -m pytest -q tests

# Plumbing check: reference transcripts + gold calls through the whole pipeline (expected score 1.0)
python eval/run_eval.py --data $LIFEMATE_DATA_ROOT/train --config configs/oracle.yaml \
    --ids eval/splits/train_dev.txt --out result/eval/oracle

# Submission for a split, as the Docker image runs it
python -m lifemate.runtime.predict --data $LIFEMATE_DATA_ROOT/public_test --config configs/system_final.yaml \
    --out result/submission.jsonl

# Parameters of what ships
python scripts/param_count.py models/Qwen3.5-4B-text
python scripts/param_count.py models/PhoWhisper-large-ft
```

Any config field can be overridden with `--set key.sub=value` (YAML values, e.g. `runtime.sample_seconds=null`).

## Docker (organisers' guide)

The image follows the organisers' Docker guide: the code is in `/code`, the split is mounted at `/data`
(`/data/private_test/...`, or the split folder itself), and the answers go to `/result`.

| In the image | From the repository |
|---|---|
| `/code/predict.sh`, `/code/predict.py` | `docker/`: runs the final config, writes `/result/submission.jsonl` (id, tool_calls, state_hash, time in ms) and prints the load and predict times |
| `/code/start_jupyter.sh`, `/code/predict_notebook.ipynb` | `docker/`: Jupyter on port 9777 (password zac2026); the notebook runs the same code cell by cell and writes `/result/jupyter_submission.jsonl` |
| `/code/lifemate`, `/code/configs/system_final.yaml` | inference code and the bundle's final config |
| `/code/saved_models/` | `./models`: `Qwen3.5-4B-text/`, `PhoWhisper-large-ft/`, `adapters/grpo10_it12/` (only the weights used at inference) |
| `/code/training_code/` | the whole repository (training code, notebooks, this README) |

```bash
cp runs/docker_bundle/system_final.yaml configs/system_final.yaml      # paths /code/saved_models/...
docker build -f docker/Dockerfile -t zac2026-wokeupat3am:v1 .
docker run --gpus '"device=0"' -v /path/to/data:/data:ro -v $PWD/result:/result zac2026-wokeupat3am:v1 \
    /bin/bash /code/predict.sh
docker run -it --gpus '"device=0"' -p 9777:9777 -v /path/to/data:/data:ro -v $PWD/result:/result \
    zac2026-wokeupat3am:v1 /bin/bash /code/start_jupyter.sh
docker save zac2026-wokeupat3am:v1 | gzip > zac2026_wokeupat3am.tar.gz && md5sum zac2026_wokeupat3am.tar.gz
```

The image is built on `nvidia/cuda:13.2.0-devel-ubuntu22.04` (the guide's base: Python 3.10) with the packages of
`requirements.txt`, and runs offline (no model is downloaded at run time). The seed is fixed in the config (`runtime.seed: 2026`,
also the vLLM sampling seed) and in the image (`PYTHONHASHSEED=2026`). Each sample's `time` is its recognition time
(reading its audio files and transcribing them) plus its agent time; loading the models is not part of it, because
the two phases load one model each (recogniser first, then the LLM) so that only one is on the GPU at a time.

## Models, context length and data

- Recogniser: `vinai/PhoWhisper-large` (BSD-3-Clause), fine-tuned on the train audio: `PhoWhisper-large-ft`.
- Language model: `Qwen/Qwen3.5-4B` (Apache-2.0), language model only, context 16,384 tokens (`max_model_len`),
  with the LoRA adapter `grpo10_it12`. LLM + LoRA under 5B parameters, whole system under 6B (nb18 cells 34 and 36).
- Agent loop: one JSON action per step (a tool call, `ask` or `stop`) decoded under a grammar built from the split's
  tool catalog and installed apps; each call goes through the guard, then the split's `ToolEnv`, and its result is
  added to the conversation before the next step (`lifemate/agent/loop.py`).
- Training data: the organisers' train split (dev and unseen-app dev held out), plus synthetic splits written by
  `lifemate/synth` and `scripts/make_synth.py` / `scripts/make_scenarios.py` with fixed seeds (renamed worlds,
  scenario templates for invented apps, hard and disfluent requests, noisy transcripts). Notebooks 03 and 05 build them.
- Download links: section "Reproducing the weights" (base models are not in the image, as the guide asks).

## Runtime rules

- One `ToolEnv` per sample; every call that reaches `env.call` is recorded, so the guard stops likely-wrong calls
  before execution and feeds the reason back to the model.
- The runtime never opens `state.json` or `<split>_environment/`, and never calls `env.get_state()`.
- Every sample gets a submission line, also after an error or a timeout (calls already made are kept).
- Decoding is deterministic: greedy first candidate, fixed seeds for the others, fixed seeds everywhere else.
- Test splits are never labelled or used for training; dev and unseen-app dev are only measured.

## What was removed

Methods that were tried and not kept for the submitted system are no longer in the repository; `docs/removed.md`
lists them with the round that measured them.
