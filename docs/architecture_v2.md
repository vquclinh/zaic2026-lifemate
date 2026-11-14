# Architecture v2: upgrades from the literature review

The review (Claude doc "LifeMate inference architecture review") read 18 papers on multi-agent debate, voting,
planning, verifiers, self-correction, constrained decoding and LLM correction of ASR output. Its conclusion: gains
come from external signals (checks, trained verifiers, task fine-tuning), not from models talking to each other.
Multi-agent debate and intrinsic self-reflection do not beat sampling and voting at equal compute, and do not fit the
30 s / 5B limits.

Architecture v2 keeps one base LLM and adds roles as LoRA adapters on that base (Phase 2 and 3), so the parameter
total stays under the cap:

1. ASR: PhoWhisper-large N-best with a bias prompt (chosen over Qwen3-ASR-0.6B in notebook 01).
2. Plan step: request rewrite, mode (act / ask / none), intended calls.
3. Executor loop: grammar-constrained JSON actions.
4. Best-of-N per step: candidates filtered by hard guard checks, majority vote, tie-break.
5. Verifier LoRA (Phase 3): scores surviving candidates for write, stop and ask decisions, no-call included.
6. Guard and one ToolEnv per sample, unchanged.

## Switches (all off in `configs/system_a.yaml`; measured in notebook 02, section 6)

| Upgrade | Switch | Code | Evidence |
|---|---|---|---|
| U1 best-of-N per step | `agent.candidates=N`, `agent.filter_candidates`, `agent.tie_break=greedy\|logprob` | `agent/select.py`, `llm/vllm_backend.py` | Li et al. TMLR 2024; test-time scaling for agents (arXiv 2506.12928); self-certainty (NeurIPS 2025) |
| U2 + U5 plan step with request rewrite | `plan.enabled`, `plan.candidates`, `plan.stop_on_none` | `agent/plan.py`, `PLAN_RULES` in `prompt/builder.py` | Pre-Act (arXiv 2505.09970); alpha-UMi (EMNLP 2024); HyPoradise (NeurIPS 2023) |
| U4b 1-best vs N-best in the prompt | `prompt.nbest` | `prompt/builder.py` | Apple, arXiv 2309.04842: N-best hurts zero-shot, helps after LoRA |
| U4c grounding of exact-match text | `guard.check_grounding` | `guard/grounding.py` | 327 exact strings in train gold come from the final request; DSTC11 speech-aware DST |
| U6 thought field | `grammar.thought=64` | `llm/grammar.py` | CRANE (ICML 2025) |
| U3 verifier LoRA | Phase 3 | | ToolRM (arXiv 2509.11963); GenRM (ICLR 2025) |

Not adopted, with reasons: multi-agent debate, intrinsic self-reflection, tree or beam search against the
environment (every call is recorded), tool retrieval, mixing different LLMs (parameter cap).

Keep rule: a switch stays if it gains at least about 1 point on the 232-sample dev split with real ASR and the
slowest samples stay under the 24 s agent deadline. Rerun the ladder after fine-tuning: N-best and the plan step are
expected to flip from neutral or negative to positive.

Measured so far (CPU, oracle backend): every switch keeps the oracle pipeline at 1.0 on dev; the grounding check
fires on 6 of about 640 checked gold values in train with reference transcripts.

## Round 2: streams, roles and training (Claude doc "LifeMate super-system review, round 2")

The second review read 22 papers (ICLR, NeurIPS, ICML, EMNLP and the DSTC10 / DSTC11 winners). Its conclusion: the
large gains come from training a small model on data verified by execution and then RL with an exact reward; at
inference, compute is spent only where candidates disagree, and an ensemble helps only when its members were trained
on different data. The inference side is split into four streams:

1. Recognition: ASR N-best, then name snapping (and, after the ASR benchmark, number and time normalisation).
2. Decision: the plan step is the router; `plan.candidates=3` votes on the mode (act / ask / none).
3. Execution: per step, each executor adapter proposes candidates, hard guard checks filter them, an adaptive vote
   picks one, and the verifier breaks split votes.
4. Safety: guard, one ToolEnv, the 24 s watchdog (unchanged).

Every role (plan, executor ensemble, verifier) is a LoRA adapter on the one base model, so the parameter total stays
under the cap.

| Upgrade | Switch | Code | Evidence |
|---|---|---|---|
| Adaptive voting | `agent.adaptive`, `agent.adaptive_first/step/confidence`, max = `agent.candidates` | `agent/select.py` (`adaptive_select`, `majority_confidence`) | Adaptive-Consistency (EMNLP 2023): 3.3x fewer samples for a 0.1 point loss |
| Router vote | `plan.enabled`, `plan.candidates=3`, `plan.stop_on_none` | `agent/plan.py` | ToolBeHonest (EMNLP 2024); Learning to Ask (EMNLP 2025) |
| LoRA roles and executor ensemble | `llm.args.adapters`, `llm.args.roles` | `llm/vllm_backend.py` | OLISIA (DSTC11 rank 1): 5 models on different data 40.2 to 43.5 JGA, on the same data 40.4; alpha-UMi (EMNLP 2024) |
| Verifier on split votes | `verifier.enabled`, `verifier.below`, `verifier.top` | `agent/verifier.py`, `VLLMBackend.verify` | GenRM (ICLR 2025); ToolRM (arXiv 2509.11963) |
| Name snapping | `guard.snap`, `guard.snap_ratio` | `guard/snapping.py` | DSTC11 speech-aware DST (rank 3): proper-noun post-processing 26.2 to 34.1 JGA; OLISIA noun correction |
| Transcript cache of all train | `eval/cache_asr.py` (notebook 01, section 2) | `runtime/pipeline.py` (`run_asr`, resumable) | Apple N-best study; OLISIA: train on what the recogniser hears |

Ensemble order: with k executor adapters, candidates 0 .. k-1 are the greedy outputs of the adapters and later ones
are seeded samples taking the adapters in turn; `agent.adaptive_first = k` therefore starts with the plain ensemble
vote. Without adapters every role runs on the base model, so all switches can be measured zero-shot now.

Measured so far (CPU, oracle backend, train): the oracle pipeline with every switch on (round 1 and round 2) stays at
1.0 on dev. Name snapping at ratio 0.85 changes none of the 3,541 gold calls of train (2 at ratio 0.8, an old e-mail
and a similar café name; e-mail addresses and links are now never snapped). Snapping can only help values the phone
has shown: about 80 of 782 free exact-match gold values are spelled out in the history or results.

## Training pipeline (GĐ2)

Notebook 03 runs it on an A100. Every training row is made by running the real agent, so prompts, tool results,
annotations and action texts are those of inference.

| Step | Script | Code | Notes |
|---|---|---|---|
| Step-by-step rendering | `llm.args.render: incremental` | `llm/chat.py` | the prompt of step k+1 extends step k token for token; the Qwen3 template renders earlier actions of a turn without the think block, so with the plain template a trajectory is not one sequence |
| SFT data from gold | `scripts/build_sft.py` | `training/trajectories.py` | oracle replay of the gold calls on cross-fitted ASR transcripts and on reference transcripts; the plan's request is the reference transcript; replays that miss the gold state are dropped |
| LoRA trainer (SFT, DPO) | `scripts/train_lora.py` | `training/sequences.py` | loss on action tokens and end-of-turn only, logits only at target positions; DPO reference = starting adapter, optional NLL term (RPO); export renames weights to the checkpoint names vLLM maps |
| Scored rollouts | `scripts/rollouts.py` | `training/batching.py` | k sampled rollouts per sample, 64 agent loops in threads sharing batched vLLM calls; reward = 1[hash] x F1 |
| RSFT, DPO pairs, verifier rows | `scripts/build_preferences.py` | `training/preferences.py` | RSFT: perfect rollouts (STaR; ReST-EM); DPO at the first wrong step (Step-DPO), steps compared with the scorer's rules; verifier yes/no rows on the same contexts |

Dev is refused by every training script. LoRA defaults: rank 32, alpha 64, attention and MLP projections
(`--gdn` adds the linear-attention projections); SFT lr 2e-4, DPO lr 2e-5 and beta 0.1.

## Synthetic data (GĐ2)

The private test may hold apps that no training sample uses, so the model must read each tool's schema rather than
recall names. Synthetic samples are written as ordinary splits (`lifemate/synth/split.py`): every script reads them
like train, and a small `zaic_tools` shim (`lifemate/synth/shim`) translates the calls back to the base names and runs
them in the organisers' own runtime, so tool results, rejections and state hashes are theirs. Synthetic data is
training data only; nothing of it is read at inference.

| Step | Script | Code | What it makes |
|---|---|---|---|
| A · renamed worlds | `scripts/make_synth.py` | `synth/world.py`, `synth/augment.py` | one split per world: train_fit samples with apps, tools and parameters renamed (synonyms, word order, snake or camel case; types, enums, descriptions and x- annotations kept), IDs renumbered, unused apps dropped, unrelated apps added (other catalog group, keywords not in the request), and negatives whose apps were uninstalled (gold: no call). Each sample is replayed and kept only if every result equals the source result once IDs are mapped |
| Unseen-app dev | `eval/build_unseen_split.py` | | 4 train-only apps held out: their 142 train_fit samples are a dev set, all training uses `train_fit_seen.txt`, and the synthetic samples uninstall those apps |
| B · public-test apps | `scripts/make_scenarios.py --set public` | `synth/scenarios/__init__.py`, `public_apps.py`, `vi.py`, `common.py`, `synth/runtime.py` | 59 templates for the 11 apps of the public test catalog, run on the copy of their tool definitions and simulator code (never their states or labels). A template generates the app state, writes the request (regional styles, one pronoun per speaker, spoken numbers, times and days) and makes the gold calls in the simulator, so IDs come from real results; the rest of the sample comes from a train_fit carrier. Act, ask and withdrawal labels, and combinations with calendar, reminders, SMS and chat |
| B2 · public-test apps, real shape (round 25) | `scripts/make_scenarios.py --set real` | `synth/scenarios/public_real.py` | 30 templates for the same 11 apps written to the shape of the real requests that use them (`scripts/text_eda.py`: about 23 words, half on two apps or more, 2.5 calls): a main part on a public app and, for half of the requests, one or two follow-ups on the apps the real requests go on to (calendar, a ride, a route, the shopping list, messages, notes, weather, an e-mail draft, parking near a station, a grocery order, the pantry), a reason, references back, self-corrections, and for tickets an earlier turn written with the request. Follow-up weights follow the partner apps counted on the public requests; the older sets rebuild byte for byte |
| C · invented apps | `scripts/make_scenarios.py --set invented` | `synth/invented/*.py`, `synth/invented_catalog.py`, `synth/scenarios/invented_*.py` | 37 apps written as organiser-style simulator classes with catalog entries, 166 templates. Round 1 used the first 12 (hotel, clinic, table and car booking, pets, laundry, traffic fines, air quality, sports, gas and water delivery, school portal, gym classes); round 2 (notebook 03, section 1f) adds 25: mobile carrier, expenses, toll account, public services, lunar calendar, phone settings, timer, power outages, cinema, home repair, house cleaning, salon and spa, sports courts, pharmacy, courier, marketplace, insurance, connected car, baby tracker, photo gallery, health metrics, family locator, vehicle care, video streaming, parental control. Every ask names one missing parameter, as in train. Three apps stay out of training: their requests on dev carriers are the new-app set `evalscen_invented`, rebuilt with the round-1 wording (`--eval` implies `--voice 1`) |
| Renamed scenario worlds | `scripts/make_synth.py --base <scenario split>` | | the step A renaming and augmentations applied to the B and C splits |
| D · speech noise | `scripts/noisy_cache.py` | `synth/noise.py` | a synthetic N-best for requests without a recording, from an error model learned on the cross-fitted cache of train_fit (chunk confusions, per-word error rates, tone and diacritic errors on rare words, N-best length), calibrated to the real 1-best WER on held-out train_fit. History turns keep the carrier's real transcripts |

Every scenario sample is replayed by the oracle agent and kept only if it reaches the gold state (all kept in the
local runs). Notebook 03 trains round 1 three ways (real only, plus A, plus A to D) and scores each on dev, the
unseen-app dev set, two renamed dev splits (`make_synth.py --eval`, made from dev and never trained on) and the
new-app set; a component stays only if it helps on the new sets without a significant loss on dev.

Later (GĐ3): three executor adapters on different data mixtures for the ensemble vote, and GRPO with the leaderboard
metric as reward once RSFT and DPO have been measured.

GRPO pool at real proportions (round 26): `scripts/grpo_pool.py` draws the pool from the gated candidates (the real
train requests, swapped copies of them, a fresh public-app set of the B2 templates) by app group, at the mean of the
group shares of the real train requests and of the public test (own answers, counted per group only), with caps per
family of gold calls, per source request and on asks, and requests nearest to half right first (notebook nb18, cells
24-25).

### Fit on all labelled requests (round 27)

dev (232) and unseen (142) are never trained on while models are compared. The one exception is the last step: the
model that is kept gets one short pass on their gold trajectories (heard transcripts twice, reference transcripts
once) with a replay of the mixture it comes from (`scripts/build_sft.py --final-fit` lifts the dev guard; notebook
nb18, cell 26). After that pass dev and unseen cannot judge the adapter; the public score does. Cell 26 first tries
the step on it12, so its effect is known before it is applied to the final model.

### How models are judged (round 27)

meas_real25 is no longer a measure: it is generated by the templates of A1's training data, and A1 gained 6 to 15
points on it while losing about 2 on the public test. A model is judged on dev and unseen pooled by request (374 real
requests no adapter was trained on), with the gain also given on the hard tier (organiser ids from 500 on: long,
several apps, references to earlier turns; it12 scores about 74 there against 96 on the templated ids below 500)
(`eval/real_gain.py`). v4_gate stays a check that apps no one trained on are not harmed. The public score decides;
a difference under about 1.5 points (10 requests) is a tie. The pseudo-label gate chooses one threshold on dev and
unseen for both groups of requests (`scripts/pseudo_labels.py gate --one-filter`).

### Synthetic speech matched to the real recordings (round 27, S1)

Round 15's TTS clips were mixed into the recogniser's training as VieNeu produced them; round 24's audio EDA found them
far from the organisers' recordings on speech level, silence before the speech, band edge and noise floor, which
training-time augmentation does not change. `lifemate/asr/match.py` gives each clip one real recording's
measurements (a donor row of `scripts/audio_eda.py`, which now also reports the band edge `cutoff`): cut to its
speech, low-passed at the donor's band edge, scaled to its speech level, padded with its silences, and the organisers'
noise added at its noise floor. `scripts/train_asr.py --extra-match` does this at training time (then only speed and
pauses are added); `scripts/tts_match.py` writes a sample so the match is checked with `audio_eda.py compare` before
any training (notebook nb18, cells 27 and 28). Speaking rate is matched first: `audio_eda.py texts` reads the
transcript of each real turn (train ids only) and the label of each TTS clip, `features --texts` adds words per second
of speech, and a clip whose word count is known is resampled to its donor's rate (at most 1.6x faster or 0.75x slower).
This resampling also moves the pitch by the same factor; pitch is not matched otherwise. Mumbled speech is not
simulated. Cell 27's first run left the clips' spectrum darker than the recordings' (centroid p50 418 vs 998 Hz, so
the measured band edge stayed low too): `audio_eda.py eq` fits an equaliser from the raw clips' median voiced spectrum
to the real one (up to 4 kHz, held above, +-15 dB), and `match_real` applies it before the donor's band edge
(`tts_match.py --eq`, `train_asr.py --extra-eq`). One shared curve matched the median centroid but not its spread
(real recordings differ by phone and speaker), so the equaliser also keeps one curve per real recording (smoothed over
450 Hz) and each clip takes the curve of the recording it is matched to. A new recogniser is judged by it12 on dev (unseen's
audio is in the recogniser's training ids) and then on public; the LLM is not retrained.

S1 redo (cell 29). Cell 28's recogniser was flat on dev WER (8.13% to 8.00%) with more misheard arguments (5 to 8
requests), and the audit of 12/11 found a flaw in the run rather than in the idea: a synthetic clip had no bias
context, so it was never trained with a Whisper prompt. Real turns get one half of the time; at 2x synthetic clips
that left 1 turn in 6 with a prompt, while every turn is prompted when the recogniser serves. `train_asr.py
--extra-prompt` gives a synthetic clip the term list of a random real request (names it does not say, as 80% of the
real lists are for their turn) and puts one proper phrase of its own label in as often as a real turn says one of its
terms (`biasing.borrowed_terms`; the rate is measured from the training turns, 19.8% on train_fit). The rest of the
run is cell 28's. It is judged on dev and, unless it12 loses more than half a point there, on the public test.

Result (13/11): dev WER 8.13% to 7.40%, requests with a misheard exact argument 5 to 7, it12 on dev 81.02 to 79.71
(-1.31 +-3.30, 9 better / 16 worse), public 71.18 against 71.38. Of the 25 dev requests that moved, 15 moved with a
word that decides the answer (7 repaired, 8 broken, three of the broken ones on sentences the shipped recogniser
heard without error) and 10 with punctuation or filler words only (2 better, 8 worse: a policy that is right four
times in five loses more than it gains from any reshuffle of its input). The flaw is fixed and the idea is measured:
TTS audio helps common words, not the words the answer depends on. The shipped recogniser stays.

## Round 28 (A3): GRPO on real requests the model never trained on, by a two-half swap

The audit of 12/11 separated two things in the failed runs on top of it12. Supervised passes (sftR, sftA, the pass on
dev + unseen gold) all lost, also on v4_gate with unrelated new data: one pass is about 278 steps at lr 5e-5, some 15
times the weight movement of all of round 10's GRPO (96 steps at 5e-6 with a KL penalty to the start). GRPO with the
KL penalty is the only procedure whose public results were not negative (+0.60, +0.29), and its weakness was the
pool: generated requests and copies of train requests the policy already answers (round 24's pool went from 0.75 to
0.94 and nothing moved on dev or unseen). The real requests the policy has not memorised are dev (232) and unseen
(142). Round 28 trains on them without giving up the measurement:

- `scripts/real_halves.py` cuts the 374 into halves a and b of 187 (`eval/splits/real_half_{a,b}.txt`), stratified
  by set, tier, ask and app group; of the seeds 28 to 33 the cut where it12 scores most alike on both (79.9 / 78.3).
- A run trains on one half and is measured on the other, then they swap: every real request is answered once by a
  model that never trained on it. `--real-half a|b` on `rollouts.py`, `grpo_train.py` and `make_value_swap.py` is the
  only way a dev or unseen id gets into training code (`training/grpo.py`, `real_half_ids`); without it they are
  refused as before, and with it every measuring id outside that half is refused.
- The pool of a half (`scripts/half_pool.py`): its real requests whose 8 sampled answers score differently, and at
  most two such copies per request (names and arguments swapped with values of the training requests, worlds 0 and
  428; copies that only change world, apps and tool names, worlds 429 and 430). Cell 30 counts this before any
  training and stops below 30 mixed real requests or a pool of 90.
- Cell 31: round 10's settings, the requests per iteration scaled so that 12 iterations make about four passes over
  the pool (as round 10 did), 4 optimizer steps per iteration when an iteration has fewer than 96 requests.
- Judging, in this order: v4_gate (a model more than 1 point below the start is not kept; on the held-out half the
  "unseen" requests are no longer on unseen apps, since the other half holds requests on the same apps), the
  held-out half, then the public test. Cell 32 pools the two halves (374), keeps one iteration for both, and writes
  public files for both models and for their soup (it12 plus the mean of the two changes: a model that learned from
  all 374, which only v4_gate and the public test can judge).
- `START28` at the top of cells 30 to 32 names the start ('it12' or 'grpo24_it12'). Another start keeps its own
  folder (`runs/round28_<start>`), adapter names and public files, because the gate, the pools and the base runs all
  depend on the start.

The base of a comparison must be run by the same code. Cell 13's runs of it12 (r24_dev 80.59, r24_unseen 76.69)
predate three rules of 11/11 (train_1210 and train_1347 are still wrong in them), so later runs compared with them
looked about 0.4 better than they were (grpo24, S1). Cells 29 and 30 run the base again with the current code, and
cell 30 also writes it12's public file with the current code, the base of the public files that follow.

## Round 29: the vote and the ensemble (cell 33)

Only the chosen action is executed at each step (one ToolEnv per request, and every call made is in the
submission), so candidates are voted per step, never as whole answers.

- **Vote key.** Until round 29 the vote counted the exact text of a call. Two candidates that send the same message
  to the same contact in other words were two different votes, and a minority that stops could win. 17% of the gold
  calls, in 35% of the public requests, have such a free-text argument (`x-match: fuzzy` in the catalog).
  `agent.vote_key=match` (`agent/select.py`: `match_key`, `text_medoid`) votes on the tool and the arguments that
  are scored exactly, and inside the winning group takes the wording with the highest mean token-F1 to the others
  (the earliest on a tie, so greedy when it is there). The default stays `exact`: nothing shipped changes.
- **Members.** An ensemble gains only where its members disagree and the majority is right, and a member far below
  the others pulls it down. Cell 33 does not fix the members in advance. Every candidate adapter answers the 374
  real requests alone (greedy, all rules); candidates more than `CLOSE33` points below it12 are left out;
  `eval/ensemble_pick.py` simulates the vote per request for every group of three with it12 and keeps the group with
  the highest simulated score. Candidates: grpo24_it12, grpo24_it8, soup70, and cell 32's models (the model of each
  half answers the other half; the soup of the two is what would ship). soupA70, soupA50 and allreal are about 2
  points lower on the public test and are not candidates.
- **Parameters first.** LLM + adapters must stay under 5B and the system under 6B. The cell counts the LLM without
  its vision tower, the recogniser and every adapter before any run, and a group that does not fit is not
  considered.
- **Views.** it12 reading only the first, or the first two, recogniser hypotheses is the same adapter with another
  input: no parameters, and other mistakes. Cell 33 measures both alone and in the simulated vote; voting over views
  at each step is not written yet.
- **Runs.** `ens3` (plans and actions voted), `ens3_step` (actions voted, it12's plan), `vote5` (it12's greedy action
  + 4 samples) and the control `vote5x` (the old key), each against it12 run by the same code. A public file needs a
  gain on the real requests and v4_gate within 1 point.
- History: round 8 measured the ceiling of five samples at +3.6 (dev) but the better answer was the majority once in
  twelve; round 11's offline vote over four adapters of one family was noise. All strong adapters here come from one
  family, so the expected gain is small; the table says how often the members disagree before any ensemble runs.

## The image (cell 34)

Every submission ran `predict` with the recogniser config of notebook 01 (`runs/asr_choice/system_a_asr.yaml`) plus
notebook flags (`llm.args.render=incremental`, `plan.enabled=true`, `prompt.nbest=3`, the adapter flags). The image
must not depend on flags, so `scripts/make_final_config.py` writes `configs/system_final.yaml` with all of them and the
image's folders (`/app/models/...`), and `docker/entrypoint.sh` runs it with no `--set`. Cell 34 checks that this
file alone, pointed at the runtime's folders, gives the submitted answers on 40 public requests (with the cached
transcripts and with live recognition), counts the parameters of what ships, and lists what goes into `./models`.


## Round 30: rules read from the organiser data

A full read of train, the 374 held-out answers that are still wrong and the 634 public answers, with three sources
the earlier rounds did not use: the history turns (the organisers' own calls with their results, 1,330 in public,
including the 11 public-only apps), the released tool code (which calls an app turns down), and the generator batch of
a sample, read from its context (`agent/rules30.py: data_batch`). Twelve families are added to `DEFAULT_RULES`
(`transfer_source` from round 29 and eleven in `agent/rules30.py`); the table in that module gives the evidence of each.

Offline replay against the round-29 rule set (scripts/rule_gates.py replay, CPU, no model):

| set | answers changed | points |
|---|---|---|
| train gold (1,545) | 3 worse (`day_filter`: the day said was about something else) | -0.07 |
| dev (232, it12) | 1 | +0.14 |
| unseen (142, it12) | 5 (3 better, 2 still wrong for another reason) | +0.49 |
| public (634, it12 base) | 17 (no labels) | - |

Most families block a call the app would turn down anyway (the turned-down call would count as an extra call in the
score) or fix an argument whose convention the history turns show; none is keyed to a sample.

## Round 31: the organisers' history turns as a measuring set

Every assistant turn of a conversation history is an organiser answer: the calls made for the user turn before it,
with their results. Training learns the final request only, so these turns (public 1,299, train 3,491) are labelled
real requests that nothing was tuned on. `eval/history_check.py` answers each one as a request of its own (same
context, the earlier turns as history) with the full agent. The app state of a history turn is not shipped, so a
replay environment checks the schema with the split's own zaic_tools and returns the recorded result of the answer
call a call matches (scoring rules); a call that matches nothing gets a stand-in and counts as wrong. Score: F1
without the hash.

Gold check (oracle model, the answer calls replayed through guard and rules, no GPU): public 98.2 %, train 99.0 %
exact before round 31. The misses were rules disagreeing with the organisers on these simpler turns, plus two
labels whose arguments the catalog does not have and three asks naming two parameters (ask_max_params = 1, every
one of the 217 final-request asks names one). Each rule that acted was checked against all organiser answers
(final requests and history turns):

| rule | organiser answers that agree / disagree | decision |
|---|---|---|
| empty_relax | 0 / 14 (empty filtered read, then stop); on the 1,545 finals it lowers train_0640 and lifts train_1031 (it rescues a day_filter miss) | off by default; public decides (cell 33C) |
| day_filter (rand batch) | 78 / 13 | kept |
| near_seq (seq batch) | 12 / 2 | kept |
| produce before robot_vacuum.start | finals 17 / 2, history 13 / 11 | kept |
| produce before an ID ask with no read anywhere | history asks directly 10 times | kept (finals read first) |
| symbol_first | history quotes the symbol at once 10 times (the symbol is not in anything the agent sees) | kept |

After round 31: public 98.6 %, train 99.1 % exact under the oracle. Nb18 cell 33C runs it12 on the public turns and
on the turns of the 374 dev and unseen requests, and vote5 with the round-31 rules on v4_gate and public.

## Round 32: rules that block and let the model pick again are off; four rules narrowed

Public patches isolated the round-30 rules from run-to-run drift (about 17 to 21 answers move between two runs of the
same code): the answers the rules changed were swapped into an already scored file, nothing else.

| public file | score |
|---|---|
| vote5, round-29 rules | 71.74 |
| + 16 round-30 rule answers | 71.52 |
| + 14 of them, without the sell_held and the wallet_short answer | **71.82** |

Both left-out answers come from a block: the rule stopped a call the app would turn down, and the model's next pick
was wrong in another way (another symbol sold, another amount paid). sell_held and wallet_short are off by default
(code kept, `agent.rules` can name them), like empty_relax since round 31.

Near misses (invented sentences close to what each rule looks for) showed four rules acting where they should not:

| rule | wrong fire | change |
|---|---|---|
| day_filter | "chủ nhật này hay chủ nhật sau" gave one day | two weekday mentions are a choice: no date |
| servings_unsaid | dropped servings after "hai vợ chồng", "ba mẹ con", "hai đứa nhỏ", "3 khách", "nấu cho bốn" | a count before a family / guest word, or "cho / đủ / đãi" + a count, keeps servings |
| bus_not_train | "xe lửa", "đường sắt" (trains) and "gọi xe ra bến" (a ride) set type=bus | train words added; a ride to the station is not a coach |
| meeting_contacts | "họp với Ban giám đốc", "Phòng Kế toán", "nói chuyện với Mẹ", "Zalo" | groups, family words and apps after "với" are not contacts unless a title precedes ("chị Ba") |

Checks: the oracle run on the organisers' history turns is unchanged turn by turn (public 98.6 %, train 99.1 %
exact); the replay of the gold, dev and unseen runs and of the vote5 public answers changes no answer except
public_0516 (sell_held). Nb18 cell 33C (round 32) runs the history turns and vote5 with the r32 rules on real, v4_gate
and public; public_r32_vote5.jsonl is the Docker candidate.

## Round 33: empty_relax on again; the history turns cannot judge a rule

Cell 33C answered the organisers' history turns with it12: 70.4 % exact on public, 71.2 % on the turns of the 374 real
requests. Most of the misses are conventions, not errors: the history turns are written with other argument habits
than the final answers, which are what is scored. Counted on train:

| tool (batch) | final answers | history turns |
|---|---|---|
| contacts.search (early) | query in 143 of 143 | empty in 55 of 55 |
| smart_home.get_status (early) | no argument in 69 of 69 | room in 101 of 102 |
| tasks.list (rand) | no argument in 14 of 14 | status in 34 of 57 |
| alarm.create (rand) | label in 1 of 21 | label in 25 of 36 |
| banking.transfer (rand) | note in 1 of 12 | note in 18 of 24 |

The history assistant also asks for a confirmation in words before acting ("em đặt luôn nhé?"), which the final
answers never do. Two consequences: training on the history turns would teach conventions that contradict the
scored answers (closed), and the round-31 evidence against empty_relax (14 history turns) does not hold.

The r32 public run (empty_relax off) scored 71.25, against 71.82 for the patch with the same rules and empty_relax on.
Of its answers that differ from the vote5 run of round 28, 15 are reads empty_relax had relaxed: without the full
list the model shortens a misheard event or contact name and searches again, stops before booking, or invents a phone
number. empty_relax is on again (sell_held and wallet_short stay off). Nb18 cell 33D runs vote5 with the r33 rules on
real and public; public_r33_vote5.jsonl is the Docker candidate.

## Round 34: routing requests by kind (a check before any build)

`eval/route_check.py` asks whether sending one kind of request to another finished run would beat r33. Kinds are
known at inference: the data batch, the history length, the heard request's length, the planner's mode, the number
of apps it planned and the first one. Routes are chosen on one half of the 374 real requests and scored on the other,
then the halves swap, one feature at a time; a route needs a 3-point lead over at least 15 requests of the choosing
half. Nb18 cell 33E runs it on every real run folder of cells 30 to 33D (CPU only). A routed system is built only if a
feature's cross-checked gain is clearly above zero.

Result: no feature gained on both halves (the nine runs score 78.8 to 80.5 on real), so no routed system was built.

## Round 35: the final system on a 24 GB GPU, and the Docker bundle

The kept system is r33: it12, vote5 (`agent.candidates=5`) and the default rules of `lifemate/config.py` (public
71.85 for its own run). It had only run on A100 and H100 cards; the scoring GPU is an A30 with 24 GB. Nb18 cell 34S
replaces notebook 12's config cell (which asks for more than 30 GB) on an L4, cell 34 writes the image's config with
vote5 baked in and checks 40 public requests against public_r33_vote5.jsonl, and cell 35 runs the whole public split
with that config alone, live recognition and the submission time limits, in four resumable parts. It reports peak GPU
memory, seconds per request (mean, p99, max, deadline stops, margin to 30 s) and the answers that differ from the
submitted file. An L4 has less memory than an A30 and about a third of its memory bandwidth, so passing there is a
pessimistic check.
