# Removed in the clean-up (round 37)

Everything below was built and measured during the competition and is not part of the submitted system
(PhoWhisper-large-ft 3-best + Qwen3.5-4B + LoRA `grpo10_it12` + `DEFAULT_RULES` + plan step + 5-candidate vote).
"Not kept" means only that the final system does not use it; whether a method could work with another setup is a
separate question that these runs did not settle. The code is in the git history before this commit.

## Inference switches (all were off in the submitted system)

| Removed | Config key it had | Round |
|---|---|---|
| Grounding check of exact-match text against what was heard | `guard.check_grounding` | review upgrades (U4c) |
| Snapping names to known values | `guard.snap`, `guard.snap_ratio` | round 2 |
| Adaptive voting (stop drawing candidates once the vote is confident) | `agent.adaptive*` | round 2 |
| Yes / no verifier adapter on split votes | `verifier.*` | round 2 |
| Plan vote over several plan candidates, stop when the plan says none | `plan.candidates`, `plan.stop_on_none` | round 2 |
| Log-probability tie-break of the vote | `agent.tie_break` | round 2 |
| Executor ensemble (several adapters voting per step) | `llm.args.roles.executor` as a list | round 2, round 29 |
| Ask threshold on the plan step's mode probability | `plan.ask_threshold`, `plan.mode_probs` | round 6 |
| Plan tracker (reminder of planned writes before a stop) | `agent.plan_tracker` | round 11 |
| Self-correction rewrite, retrieved examples, item check | `agent.self_correct`, `prompt.examples`, `agent.item_check` | round 13 |
| "Thought" field before an action | `grammar.thought` | round 16 |
| ID-constrained grammar | `grammar.id_constraint` | — |
| n-gram rescoring of the 3-best | `asr.lm` | round 17 |
| Extended bias list (assistant replies and profile places, 30 terms) | `asr.bias_extended` | round 3 |
| Audio front-end and speech denoiser before the recogniser | `asr.args.preprocess` | rounds 1 and 18 |
| Wider beam pool for the N-best | `asr.args.nbest_pool` | — |
| Match vote key (free-text arguments do not split the vote) | `agent.vote_key` | round 29 |
| Batch-invariant kernels | `runtime.batch_invariant` | — |
| Rules `sell_held` and `wallet_short` (off since round 32) | `agent.rules` | rounds 30 and 32 |

Older config files that still carry these keys are read with `eval/choose_asr.py --rebase`, which accepts them only
when they are off.

## Recognisers and models

Qwen3-ASR-0.6B (notebook 01), gipformer and a second recognition pass (round 23); the transformers LLM backend;
System B (Spark-X2.6-4B) and the Qwen3 fallback config.

## Training methods and data

- DPO and RSFT from rollouts, and the preference / verifier sets (notebook 03 sections 2 to 4, round 5);
- "think then call" teacher thoughts and counterfactual ask twins (round 16);
- synthetic speech (TTS) for PhoWhisper, matched or not to the real recordings (rounds 15, 17, 27);
- value-swapped copies of the training requests for GRPO (round 24), pseudo labels from the public test (round 25),
  real-request GRPO pools and the two-half swap (rounds 25 to 28).

## Notebooks and analysis scripts

Notebooks 02, 04, 06, 07, 08 and 10, `nb16_cells.py`, `nb17_cells.py`, and the cells of `nb18_cells.py` before cell
34; the analysis scripts of those rounds (ASR error groups, keyword recall, ceiling, ensemble pick, history check,
route check, timing, token statistics, guard calibration, real gain) and their tests.

## Kept on purpose

`lifemate/synth` is kept whole, including the round-4 held-out apps and the round-25 real-shaped templates: it
generates the training data of the submitted adapter, and taking templates out could change the random draws of the
data the notebooks rebuild.
