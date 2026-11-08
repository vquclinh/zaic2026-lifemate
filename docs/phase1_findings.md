# Phase 1 findings (data and tooling facts the code relies on)

All numbers come from the organiser release v3.2.0 (train 1,545 samples, public_test 634 samples).

## Data
- **Audio.** 16 kHz, mono, 16-bit PCM WAV; 1.1 to 20.2 s, median 4.2 s (3,000 files checked). Shorter than
  Whisper's 30 s window, so PhoWhisper always decodes in short-form mode.
- **Unseen apps.** public_test has 36 apps, 11 of which never appear in train (ecommerce, event_tickets, grocery,
  habit_tracker, pantry, parking, public_transit, recipes, stocks, train_bus_tickets, translator). The 88 tools
  shared by both catalogs have identical schemas. The prompt renders every schema from the split's own catalog and
  the grammar is built from it, so no tool name is hard-coded; GĐ2 data must cover unseen-style apps.
- **Date and time formats.** Only 9 train parameters carry a JSON-schema `format`, but 18 more say the format in the
  description ("ISO-8601 đầy đủ giây và offset múi giờ", "YYYY-MM-DD", "HH:MM"). Every gold value matches one of
  three shapes: `2026-11-16T17:00:00+07:00`, `2026-11-16`, `19:00`. The grammar enforces these shapes from either
  cue (llm/grammar.py). Non-fuzzy arguments are compared exactly, so this removes a whole class of misses.
- **XGrammar's own `time` format is HH:MM:SS+offset**, which the zaic validator and the gold data reject; formats are
  therefore always replaced by explicit patterns.
- **Ask.** 217 gold asks in train, every one names exactly one parameter and is the last call. The organisers'
  sample_submission shows a two-parameter ask (format example only), so the limit is a setting
  (`grammar.ask_max_params`, guard `ask_max_params`); the leaderboard can settle it.
- **Argument order.** 3,537 of 3,541 gold calls list arguments in catalog order. The grammar enforces catalog order,
  so training targets are written with `Catalog.order_arguments`.
- **No shared conversations.** All 1,018 samples with history have distinct histories, so a plain stratified dev
  split does not leak (eval/splits/train_dev.txt, 232 samples, 14 strata).

## Tooling checks
- Local scorer reproduces the metric: gold = 1.0 on all 1,545 train samples.
- Oracle run (reference transcripts + gold calls through prompt, guard, loop, scorer) = 1.0 on all train samples.
- Guard calibration on 3,541 gold calls: hard checks never fire; soft checks fire 3 times (2 repeated
  `loyalty.redeem` calls, 1 chat_id not visible in the history), and the "insist" rule lets them through.
- Every gold action (1,681 checked, incl. stop) is accepted by the compiled XGrammar grammar; a reordered or
  uninstalled call is refused.
- XGrammar with any_whitespace=False emits ", " and ": " separators, identical to `json.dumps` defaults, so training
  targets and constrained outputs agree byte for byte. vLLM needs `disable_any_whitespace=True` for this.
- Prompt size (characters, 3-best placeholder): median about 11k, p95 about 16.7k, max about 20k. Token counts with
  the real tokenizer are measured in notebook 02.

## Model and library facts (checked in the official sources)
- vLLM 0.31.0 wheel: torch==2.13.0, xgrammar==0.2.7, transformers>=5.10.4,<5.18. Registry has
  Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLM and Qwen3ASRForConditionalGeneration;
  `language_model_only` is an engine argument.
- vLLM batch invariance (VLLM_BATCH_INVARIANT=1) needs compute capability >= 8.0 and is not documented for hybrid
  linear-attention models; it is opt-in (`runtime.batch_invariant`).
- vLLM refuses JSON schemas that mix pattern/format with minLength/maxLength; our schemas never do.
- Qwen3.5 chat template: thinking on by default; `enable_thinking=False` adds an empty think block to the generation
  prompt; tool results (role "tool") are grouped into a user turn inside `<tool_response>` tags.
- Qwen3-ASR in transformers >= 5.10 (`Qwen/Qwen3-ASR-0.6B-hf`): `apply_transcription_request(audio, language=,
  prompt=)`; the prompt (context / hotwords) becomes the system message, a forced language is a prefill. The
  `qwen-asr` package pins transformers 4.57.6 and is not used. Size about 0.9B (HF metadata).
- PhoWhisper-large: 1.55B; trained without prompts, so prompting is an ablation, off by default.
- Spark-X2.6-4B (System B LLM): needs trust_remote_code, its own chat_template.jinja, and the Spark-plugin for
  vLLM; its card pins transformers 4.57.1 and lists English and Chinese only. It runs in a separate environment.

## ASR benchmark on real audio (notebook 01, dev split: 232 samples, 709 user turns, A100)

| variant | WER | CER | final WER | final oracle WER (3-best) | s / turn |
|---|---|---|---|---|---|
| qwen3_asr_vi | 0.3492 | 0.2415 | 0.3300 | 0.3116 | 0.807 |
| qwen3_asr_auto | 0.3614 | 0.2580 | 0.3339 | 0.3118 | 0.912 |
| qwen3_asr_vi_bias10 | 0.3280 | 0.2281 | 0.3162 | 0.2961 | 0.796 |
| phowhisper_large | 0.2709 | 0.1852 | 0.2510 | 0.2510 | 1.885 |
| phowhisper_large_bias10 | 0.2567 | 0.1726 | 0.2452 | 0.2452 | 1.929 |

- PhoWhisper-large with the 10-term bias prompt is System A's recogniser now: 7 points less final-request WER than
  the best Qwen3-ASR variant. The bias prompt helps both models (0.6 to 1.4 points).
- PhoWhisper's oracle WER equalled its 1-best because all 232 final requests had a single hypothesis: Whisper's
  generate() repeats the input instead of returning beam alternatives (`_expand_variables_for_generation` in
  transformers 5.x). Fixed in lifemate/asr/phowhisper.py with the plain GenerationMixin path; the N-best gain is
  measured again in notebook 02 (prompt.nbest 3 vs 1).
- PhoWhisper writes numbers as words ("bảy rưỡi", "năm mươi phần trăm", "hai sáu độ") and everything in lower case
  without commas, while the references mix digits and words; part of the WER is number format, not recognition.
  Names come out in lower case ("phan hùng" for "Phạm Hùng"): name snapping (case and tone marks restored from known
  values) and the plan step's rewrite address this.
- Real errors concentrate on colloquial or dialect openings ("Ơi, chuyển giúp tôi" heard as "ấy rèn giúp tấu"),
  names and rare words ("laptop" as "nâng nâng táp").
- Speed: about 1.9 s per turn on the A100 with prompts decoded one by one; on the A30 recognition alone can take
  10 s for a 3-turn sample, so the agent deadline is now capped by `runtime.asr_and_agent_seconds` (28 s) minus the
  recognition time of the sample.

## Organiser audio: noise and pauses (600 train files)

- Noise floor (10th percentile of 20 ms frame levels): p10 -88.6 dB, median -58.8 dB, p90 -40.6 dB, max -29 dB: a mix
  of clean files and files with noise added on purpose. Speech-to-floor distance p10 19 dB.
- Pauses inside the utterance: 28% of files have one of 0.4 s or more, 4% one of 0.8 s or more (up to 1.2 s);
  leading silence median 0.46 s.
- Responses, each measured on dev: an optional front-end (lifemate/asr/audio.py `preprocess`: trim, shorten pauses,
  level the volume) and fine-tuning PhoWhisper on the train audio (scripts/train_asr.py) with the organisers' own
  background noise (taken from the non-speech parts of train files) and inserted pauses as augmentation. This brings
  Stage 1 of the proposal (ASR fine-tuning, Section 5.6) forward to GĐ1 with real train audio only; open corpora and
  TTS audio join in GĐ2.
- Transcripts used to train the LLM come from cross-fitting (two models, each trained on one half of train_fit,
  transcribe the other half), so they keep realistic recognition errors.

## PhoWhisper fine-tuned on the train audio (notebook 01, section 2; dev never used for training)

3 epochs, lr 1e-5, effective batch 16, 4,327 turns of train_fit, augmentation with the organisers' own noise and
inserted pauses; A100.

| variant | WER | CER | final WER | final oracle WER (3-best) | s / turn |
|---|---|---|---|---|---|
| phowhisper_large_bias10 (base) | 0.2567 | 0.1726 | 0.2452 | 0.2452 | 1.929 |
| phowhisper_ft | 0.0890 | 0.0634 | 0.0860 | 0.0697 | 1.285 |
| phowhisper_ft_bias10 | 0.0819 | 0.0591 | 0.0819 | 0.0660 | 1.280 |

- Final-request WER 24.5% to 8.2%; part of the gain is the transcript style of the references (digits for amounts and
  times), which is also how gold arguments are written. The N-best fix works: the oracle 3-best is 1.6 points better.
- After fine-tuning, pauses no longer matter (WER 7.4% to 8.8% across pause lengths); the remaining errors grow with
  noise (7.0% on clean files, 13.4% with a noise floor above -35 dB).
- Audio front-end on the base model (section 3): shortening pauses 24.5% to 24.1% final WER; trim + pauses + level
  24.9%. Not adopted: fine-tuning removes the pause effect and gains far more.

## Zero-shot System A on dev (notebook 02, A100; fine-tuned PhoWhisper bias10 transcripts, Qwen3.5-4B zero-shot)

| run | score | F1 no hash | hash acc | s mean | s p95 | s max |
|---|---|---|---|---|---|---|
| reference transcripts, 1-best (3a) | 0.3331 | 0.4459 | 0.5129 | 1.22 | 2.61 | 6.15 |
| ASR 3-best (3b, base) | 0.2862 | 0.3969 | 0.4526 | 1.10 | 2.46 | 5.93 |
| ASR 1-best (3c) | 0.2970 | 0.4178 | 0.4655 | 1.26 | 3.50 | 5.91 |
| + grounding check | 0.2883 | 0.4006 | 0.4569 | 1.11 | 2.46 | 5.93 |
| + best-of-4 / best-of-8 / best-of-8 logprob | 0.2809 / 0.2782 / 0.2811 | | | 1.76 / 2.12 / 2.13 | | |
| + adaptive 8 | 0.2745 | 0.3856 | 0.4440 | 3.10 | 9.23 | 15.09 |
| + adaptive 8 + verifier (base model) | 0.2997 | 0.4131 | 0.4612 | 3.28 | 9.59 | 17.24 |
| + plan / plan + stop on none / plan vote 3 | 0.2476 / 0.2476 / 0.2401 | 0.3944 | 0.4569 | 1.81 | 3.30 | 6.60 |
| + thought 64 | 0.2965 | 0.3916 | 0.4828 | 7.88 | 23.28 | 30.33 |
| + name snapping | 0.2862 | 0.3969 | 0.4526 | 1.10 | 2.48 | 5.96 |
| best-of-8 + plan + grounding | 0.2442 | 0.3912 | 0.4569 | 3.10 | 6.68 | 13.28 |

- With 232 samples one standard error of the score is about 3 points, so only the plan step's loss (-4 to -5 points,
  wrong_tool 0.23 to 0.34) is clearly real. Recognition errors cost about 4 points (3a to 3c).
- Zero-shot, the 1-best transcript beats the 3-best list (+1.1), as the Apple N-best study predicts; voting does not
  help a model whose errors are systematic; the base model as verifier gains 1.4 points at 3x the time; the thought
  field is too slow (p95 23 s, max 30 s). Snapping changed no call.
- Points are lost mainly on the decision to ask (ask_decision 0.31) and on the tool choice (wrong_tool 0.23), which is
  what fine-tuning (notebook 03) targets. The plan step and the N-best list are to be measured again after SFT.

Public leaderboard (634 samples), same system: 3-best 0.3030, 1-best 0.3296 (dev: 0.2862 and 0.2970). Same direction
and order of size as dev, with public about 2 to 3 points higher: dev is a usable guide for decisions.
