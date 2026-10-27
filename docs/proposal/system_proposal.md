# LifeMate System Proposal

## Summary

LifeMate asks for an agent that hears a spoken Vietnamese request and turns it into the right sequence of tool calls on a simulated phone. The agent must leave every app in the state the user wanted, ask for missing information when the request is incomplete, and do nothing when no installed app can help. This document is the reference design for our entry. We will build the code from it.

We propose a **cascaded, schema-driven, guarded tool agent**:

1. A Vietnamese **ASR** model transcribes every user turn (the history and the final request) and returns several hypotheses (N-best) for the final request.
2. A **prompt builder** renders the request, the conversation history, the user context and the JSON schemas of the installed apps into one prompt. The schemas are read from the split's own catalog at run time.
3. A **~4B LLM** runs a step-by-step tool loop. Each step is decoded under a grammar generated from the schemas, so every call is syntactically valid.
4. A **guard layer** written in code checks every call before it reaches `env.call`. Once a call reaches `env.call` it is logged and scored, and it cannot be taken back.
5. Small **internal tools** (arithmetic, date and time shifts) run inside our process and never touch the environment.

The model architecture is the easy part. The result depends on three things, and the plan puts most of its effort into them:

- **Generalising to apps the model has never seen.** The private test brings new apps and a new version of `zaic_tools`, and it is released only after our solution is frozen. A **data engine** writes hundreds of new, executable apps in the `zaic_tools` framework, renames and rewrites existing ones, and keeps only samples that run correctly in the environment. The model learns to read schemas instead of memorising 46 apps.
- **Getting write calls exactly right.** A sample scores zero unless the final state hash matches, and the hash depends on every ID, number, enum and timestamp in the write calls. Constrained decoding, the guard layer, the internal calculators, ASR N-best with contextual biasing, and a calendar table in the prompt all target this.
- **Optimising the official metric directly.** Training runs supervised fine-tuning (SFT), then rejection-sampling fine-tuning (RFT), then GRPO reinforcement learning. The GRPO reward is the official per-sample score, computed by replaying the model's calls in `zaic_tools`. Recent evidence shows that SFT tends to memorise its training distribution while on-policy RL generalises to new rules and forgets less, so RL on many synthetic apps is our main lever for the unseen private apps, and SFT is kept short.

We build **two complete configurations** in parallel and choose between them with the internal dev sets and the public leaderboard:

| Configuration | ASR | LLM | Total parameters |
|----------------|----------------------|------------------------------------|--------------------------|
| System A | Qwen3-ASR-0.6B | Qwen3.5-4B (language model only) | about 4.7 to 5.0B |
| System B | PhoWhisper-large | Spark-X2.6-4B | about 5.65B |

The two configurations share the same code, the same data engine and the same training recipes. Only the model checkpoints differ.

## 1. Problem definition

### 1.1 Task

Each sample gives the agent:

- `audio`: the user's final spoken request in Vietnamese, sometimes mixed with English words (WAV, 16 kHz, mono).
- `context`: `current_time` and `timezone`, the user's location (`lat`, `lng`), a `user_profile` (name, home and work address, city), and `installed_apps`, which lists each installed app and the tools it exposes. A sample may only call the tools of its installed apps, plus `sys.ask_missing_info`, which is always available.
- `history`: earlier turns of the same conversation, possibly empty. User turns carry audio only (train also carries `audio_text`). Assistant turns carry `text` and, when tools were used, `tool_calls` and `tool_results`. The effects of those calls are already applied to the environment.
- An **execution environment**: the user's app data, reachable only through the organisers' `zaic_tools` library (`ToolEnv`). Reading `state.json` or any other file under `<split>_environment/` is forbidden.

The agent must produce the ordered list of tool calls that handles the **final** request, plus the `state_hash` of the final environment state. Three behaviours are expected:

- **Act**: call the tools needed to complete the request, usually reading first (to find IDs) and then writing.
- **Ask**: call `sys.ask_missing_info {"tool_name": ..., "params": [...]}` when a required parameter cannot be determined. This can come after other calls that could already be completed.
- **Abstain**: return `[]` when no installed app can serve the request, or when the user withdraws it.

### 1.2 Scoring

For sample $i$ with gold calls $G_i$ and submitted calls $\hat{Y}_i$:

- If $G_i = \emptyset$: $s_i = 1$ if $\hat{Y}_i = \emptyset$, else $s_i = 0$.
- Otherwise: $s_i = \mathbf{1}[h_i = h_i^{*}] \cdot F1_i$, with $F1_i = \frac{2 P_i R_i}{P_i + R_i}$ (zero when $M_i = 0$), $P_i = \frac{M_i}{M_i + U_i}$ and $R_i = \frac{M_i}{|G_i|}$.

The final score is the mean $S = \frac{1}{N}\sum_i s_i$.

Here $h_i$ is the submitted state hash and $h_i^{*}$ the gold one. $M_i$ is the number of matched calls and $U_i$ the number of unmatched submitted calls, **including calls rejected with a schema error**. A submitted call matches a gold call when the tool name is the same, every non-fuzzy argument is identical, and every fuzzy argument (`x-match: fuzzy`) has token-F1 > 0.6 after lowercasing and Unicode NFC. Each call matches at most one call, and order does not matter.

Consequences that shape the design:

- **The hash is a gate.** One wrong or missing write call makes the whole sample worth zero.
- **Read calls count in F1.** An extra read lowers precision, and a missing read lowers recall. For example, with three gold calls, one extra read gives F1 = 0.857 and one missing read gives F1 = 0.8. The agent must read what the gold labels read and nothing more.
- **Rejected calls are not free.** They count in $U$. Schema validity must be guaranteed before `env.call`.
- **Free text is forgiving.** Message bodies, titles and place strings are scored by token-F1 > 0.6 and are excluded from the hash.
- **Tie-break.** Ties are broken first by F1 computed without the hash check, then by lower average processing time per sample. Faithful read calls and a fast pipeline both matter.

### 1.3 Hard constraints

| Rule | Value |
|--------------------------------------|--------------------------------------------------------------|
| Total parameters (ASR, LLM and everything else) | fewer than 6B |
| LLM parameters and context | fewer than 5B, context at most 16,384 tokens |
| Time per sample | 30 s; a sample that times out or fails scores 0 |
| Scoring hardware | 1 × NVIDIA A30 (24 GB), 16-core Xeon Gold 6442Y, 64 GB RAM |
| Network | fully offline Docker image; no external API or service at inference |
| Reproducibility | fixed seeds, deterministic decoding; if a re-run differs, the organisers average 5 runs |
| Models and data | open-source models released before 26 Oct 2026 with licences that allow use; OSI-licensed code |
| Synthetic data | may be generated with other LLMs or TTS during development; never used at inference |
| Test data | labelling public or private test, manually or with models, to train or tune is forbidden |
| Environment access | never read, copy or parse `<split>_environment/`; exactly one `ToolEnv` per sample; every call made on it must appear in the submission; app data is seen only through tool calls, so the runtime never calls `env.get_state()` |
| Audio | the organisers state that the audio is about 100% recorded by real speakers of different ages, genders and regions (North, Central, South), with some common English words |
| Final solution | Docker image with training code, inference code and data; at most 2 uploads (the last counts), deadline 16 Nov |

### 1.4 Competition timeline

| Date | Event |
|----------------------|------------------------------------------------------------------------------|
| 26 Oct to 16 Nov | Public test round: 5 leaderboard submissions per day |
| 16 Nov, 23:59 | Final Docker image uploaded (Google Drive link plus checksum, at most 2 uploads) |
| 20 Nov, 09:00 | Private test and its environment released |
| 23 Nov, 23:59 | Private test results submitted (produced by the frozen image) |
| 2 Dec | Winners announced, after the organisers re-run the images |

The most important fact here is that **the solution is frozen four days before the private test exists**. Everything that must adapt to the private split (catalog, tools, hash rules) has to be read from `/data` at run time.

## 2. What the data tells us

All numbers come from our analysis of data package v3.2.0 (built 24 Oct 2026).

### 2.1 Data at a glance

| | train | public_test | private_test |
|-------------------------|------------------------------|-------------------------|--------------------|
| Samples | 1,545 | 634 | about 600 |
| WAV files (all user turns) | 5,036 | 1,933 | unknown |
| Audio duration | 6.8 h | 2.8 h | unknown |
| Apps / tools in catalog | 46 / 147 | 36 / 122 | new apps expected |
| Labels | `audio_text`, `tool_calls`, `tool_results`, `final_state` | none, not even transcripts | none |

Other facts:

- Audio is 16 kHz mono. A file lasts 4.9 s on average (median 4.1 s, longest 22.3 s). Final requests are longer, 7.2 s on average. With history, a public sample carries 15.7 s of audio on average and 82.8 s at most.
- A sample installs 3 to 18 apps, about 9 on average. Users live in five cities: Hà Nội 51%, TP.HCM 22%, Đà Nẵng 16%, Cần Thơ and Huế. Times fall in September to December 2026.
- 66% of train samples have a history: 4.5 turns on average, at most 24.
- A final request averages 22 words (at most 67). Speech is natural and colloquial. It includes regional words from all three regions ("chỗ mô", "rứa", "hông", "ni") and inserted English words ("SMS", "Zalo", "book", "cancel", "invoice", "meeting").
- According to the organisers, the audio is recorded by real speakers, not synthesised. Test audio will therefore be real speech, and our only labelled real speech in this domain is the 6.8 h of train audio.
- If the full schemas of the installed apps, the context, the history and the tool results are rendered as JSON, a prompt has 16K characters at the median, 25.6K at p95 and 30.3K at most. At roughly 3 characters per token that is at most about 10K tokens: inside the 16,384-token limit, but not by much. Vietnamese often tokenises at fewer characters per token, so the real count is measured with each candidate's tokenizer before the budget rules of Section 6.3 are fixed.

### 2.2 Sample types

| Type | Samples | Share | Note |
|------------------------|----------|---------|---------------------------------------------------------|
| Write, no question | 1,093 | 70.7% | the main case |
| Ask, nothing written | 138 | 8.9% | 60 of them are a single `sys.ask_missing_info` call |
| Read only | 124 | 8.0% | the hash is correct automatically if nothing is written |
| Out of scope (`[]`) | 111 | 7.2% | 42 are requests the user withdraws ("thôi khỏi"); the rest need an app that is not installed, or are small talk |
| Write some, then ask | 79 | 5.1% | do what can be done, then ask |

Gold trajectories are short: 2.29 calls on average and at most 6, with 1,599 read calls, 1,725 write calls and 217 ask calls in total. A sample touches 1.5 apps on average and at most 5.

### 2.3 Conventions of the gold labels

Because read calls are scored, the agent has to reproduce the annotators' habits, not just complete the task.

- **IDs are never invented.** Of 1,278 arguments marked `x-ref`, 964 come from a read in the same turn and 313 from `tool_results` in the history. Only 1 cannot be traced. When an ID is already in the history, gold does not read it again.
- **Read before write.** The most common first calls are `bill_payment.list_bills`, `smart_home.get_status`, `contacts.search` and `calendar.list_events`. Reads usually have no arguments, but filter when it matters (`smart_home.get_status {"floor": 2}`, `weather.get_forecast {"date": ...}`).
- **Ambiguity leads to a question.** In 66 cases gold calls `contacts.search`, gets two people with the same name, and then asks for `contact_id`. When the name is clear but the amount is missing, gold still searches first and then asks for `amount`.
- **`sys.ask_missing_info` is always the last call** (217 of 217), and it always names **exactly one** parameter (217 of 217, although the format example in `sample_submission.jsonl` shows two). The most frequently missing parameters are `contact_id` (73), `amount` (21), `time` (10) and `start` (7).
- **Formats.** All 455 datetime arguments are full ISO-8601 with seconds and `+07:00`. The 148 date arguments are `YYYY-MM-DD`. Money is an integer (for example `845000`). Of 4,565 arguments, 1,070 are optional parameters, so knowing when to fill an optional field also matters.
- **Free text.** There are 740 fuzzy arguments (reminder text, message body, pickup point and so on). Gold keeps them short and close to the speaker's words ("mai chạy bộ dời sang 09:00 nhé").
- **Noise.** In 30 cases gold calls `contacts.search {}` without a query although the name was clear; most cases do pass the query. Two samples repeat an identical call. `contacts.get` never appears.

### 2.4 Reasoning patterns

- **Conditionals** (199 requests, 13%): "Mai mà mưa thì huỷ lịch đá bóng rồi gọi báo Minh, không mưa thì thôi." The agent reads the forecast first and branches on the result.
- **Numeric comparison**: "trả tiền mạng bằng ví, ví không đủ thì trả bằng ngân hàng"; "hoá đơn nào tới hạn trong 5 ngày thì trả, cái nào quá 500 nghìn thì để đó".
- **Combining sources**: "chuyển cho Lê Minh đúng tiền nước tháng này" means read the bill, take the amount, read the beneficiaries, then transfer.
- **Time arithmetic over the history**: the user left home at 13:20 (an earlier turn), the trip takes 20 minutes (an earlier maps result), and "bốn tiếng sau nhắc uống thuốc" gives `time = 17:40`.
- **Back-reference**: "đúng số thùng cô nhắc gọi anh Lộc hồi nãy" refers to a number said 8 turns earlier.
- **Self-correction mid-sentence**: "nhắn Minh là huỷ cà phê… mà thôi khỏi huỷ, nói dời qua tám giờ".
- **Several intents in one request**: 57 samples use 4 or more apps. If one intent can be done and another lacks information, gold does the first and then asks.
- **Small talk in the history** ("mệt muốn xỉu", "cảm ơn em nha") must be ignored.

### 2.5 Mechanics of the execution environment

We read the whole of `zaic_tools` (about 2,400 lines of standard-library Python, one file per app):

- `env.call()` appends every call to the log before running it, rejected calls included. `env.validate()` checks the schema and logs nothing, so it can be called any number of times.
- A call is rejected (`{"ok": false, "error": ...}`) **only** for a schema error. That covers an unknown or uninstalled tool, a missing `required` field, a wrong type, enum, range or format, and a missing `x-one-of` group.
- **Semantic errors are silent.** A non-existent ID, an insufficient balance or an empty search is not an error. The tool runs, changes nothing and returns `{"ok": true, "done": false, ...}`, or an empty list. The call is still logged and still counts as unmatched.
- The hash is the SHA-256 of a canonical state. The canonical form drops `_meta`, drops the information apps (`LIVE_APPS`), and drops free-text keys (`FREE_TEXT_KEYS`). It also lowercases strings, collapses spaces, joins numbers to units ("700 cm" = "700cm") and sorts lists of scalars. **These sets differ between splits.** Train's `LIVE_APPS` are exchange_rate, fuel_price, gold_price, lottery and weather; public keeps only fuel_price, gold_price and weather. Train's free-text keys include `expression`; public adds `text`.
- Replaying the gold calls reproduces `final_state` and every `tool_result` for 1,545 of 1,545 train samples. **The environment is fully deterministic, and an exact local scorer is possible.**
- Apps register themselves automatically (`apps/<app>.py`, an `App` subclass with `@read` and `@write` methods). A lower-level `Simulator(sample, catalog)` builds a session from a state given inline. This lets the data engine and the RL loop run synthetic apps and states without any `state.json` file.

### 2.6 Public test versus train

- Public uses 36 apps. 25 of them are shared with train (88 shared tools, with identical schemas) and **11 are new** (34 new tools): grocery, recipes, parking, public_transit, pantry, train_bus_tickets, ecommerce, event_tickets, stocks, translator and habit_tracker.
- **410 of 634 public samples (64.7%) install at least one new app**, and public histories already call all 11 of them.
- 21 train apps never appear in public. Each split sees only part of a larger "universe" of apps, and the organisers state that the private test has other apps again.
- Public has no transcripts at all, so ASR must also transcribe the user turns of the history.
- Everything else matches train: city mix, history length (4.1 turns on average, 34% without history) and number of installed apps (8.5).

### 2.7 Design implications

- **D1. Generalisation to unseen tools is requirement number one.** A model fine-tuned only on the 46 train apps would be at risk on 65% of public samples, and on more of private.
- **D2. Write calls decide whether a sample scores at all; read calls decide how much.** IDs, amounts, enums and times must be exact. Reads must follow gold conventions.
- **D3. Times and amounts are where errors concentrate:** 455 ISO datetimes and 146 amounts must match exactly, and both depend on ASR hearing numbers correctly.
- **D4. Knowing when not to act (21% of samples: `[]` or ask) is easy to lose** with an over-eager model.
- **D5. The history must be fully understood**, including the transcripts of earlier user turns and the IDs in earlier results, because gold does not re-read what it already knows.
- **D6. Nothing about the split may be hard-coded.** Catalog, tools and hash rules all come from `/data`.
- **D7. `validate` is free and the scorer is exact.** We can iterate quickly without spending leaderboard submissions, and we can block schema errors before they are logged.
- **D8. Silent semantic failures (`done: false`) need our own checks**, because the environment will not raise them as errors.
- **D9. Test audio is real speech.** ASR adaptation must lean on real recordings (train audio and openly licensed Vietnamese corpora). TTS audio is mainly a source of domain vocabulary and of realistic ASR noise for LLM training, not the main ASR training signal.

## 3. Lessons from the literature

We reviewed the work most relevant to each part of the system, with priority to A*/A venues and to widely adopted "classic" papers. A second, deeper review added the recent work on RL generalisation, call-level credit assignment, spoken tool use and ASR biasing, which changed several defaults of the design.

### 3.1 Tool-use agents and benchmarks

| Work | Venue | Key idea | What we take |
|-----------------|--------------|-------------------------------------|--------------------------------|
| ReAct | ICLR 2023 | interleave reasoning and actions, observe results, continue | the step loop: short reasoning, one action, observe |
| Toolformer | NeurIPS 2023 | self-supervised tool-use data, filtered by actual usefulness | filter synthetic data by real execution |
| ToolLLM | ICLR 2024 | 16K real APIs, multi-step data, generalises to unseen APIs | API diversity is the key to generalisation |
| Gorilla | NeurIPS 2024 | training with API documentation in context reduces hallucinated arguments | always train with the schema in the prompt; never rely on memorised tools |
| API-Bank | EMNLP 2023 | taxonomy of tool-use abilities: call, retrieve, plan | per-ability breakdown of our evaluation |
| AppWorld | ACL 2024 | stateful app ecosystem; evaluation by state-based unit tests | state-based checking matches the organisers' hash |
| τ-bench | ICLR 2025 | tool-agent-user conversations judged by final database state | the reward is the official state check, as in τ-bench |
| BFCL | ICML 2025 | AST-based call evaluation, "irrelevance" and multi-turn categories | our evaluation categories (empty, ask, multi-step) |
| When2Call | NAACL 2025 | when to call, when to ask, when to refuse | 21% of our samples are ask or abstain |
| ToolSandbox | NAACL 2025 (Findings) | stateful, conversational tool use; time canonicalisation is the hardest category; small open models hallucinate arguments and pick the first match instead of asking | `local.time` and the calendar table; ask on ambiguity; ID provenance guard |
| BFCL Audio | ICML 2026 | spoken function calling, cascade and end-to-end suites; the worst errors are "quiet" ones (misheard names and numbers); noise costs about 10 points even for the best system | entity-focused ASR metrics; noise augmentation |
| Audio2Tool | arXiv 2026 | 30K spoken tool-use queries; tool choice survives speech far better than arguments; cascades stay ahead of end-to-end models on complex tiers | cascade; effort on argument values |

### 3.2 Data synthesis for generalisation to unseen tools

| Work | Venue | Key idea | What we take |
|-----------------|--------------|-------------------------------------|--------------------------------|
| ToolACE | ICLR 2025 | 26,507 synthesised APIs over 390 domains; multi-agent dialogue generation; dual-layer (rule + model) verification; complexity matched to the model | an API pool built by an LLM, rule and model checks, data of "just right" difficulty. Its ablation shows that removing non-tool data drops irrelevance detection sharply, so we keep `[]` and ask samples |
| Hammer | ICLR 2025 | function masking: random renaming of tools and parameters; irrelevance augmentation | renaming variants of every app force the model to read descriptions |
| BUTTON | ICLR 2025 | compose atomic tasks bottom-up into multi-step tasks | composition of conditional and multi-intent requests |
| APIGen-MT | NeurIPS 2025 (D&B) | first a verified task blueprint with ground-truth actions, then a simulated human-agent dialogue; agentic feedback raises task validity from 28% to 70%; xLAM-2-3B reaches 65.1 on BFCL v3 | blueprint first, utterance second; labels are correct by construction; feedback loop on rejected blueprints |
| Magnet | ACL 2025 | multi-turn data from random walks on a tool dependency graph, with merge, insert and split operations (split creates missing-information turns); negatives from the student's own errors for multi-turn DPO | dependency-graph sampling of call chains; DPO on our model's own errors as a cheap complement to GRPO |
| Agent-FLAN | ACL 2024 (Findings) | agent data in chat format with loss on assistant turns only; capabilities are learned at different speeds; negative samples cut action hallucination | chat-format trajectories; explicit negatives (`[]`, ask); balance by capability |
| EnvScaler | arXiv 2026 | LLM-written programmatic environments with state, validated by trial agents; SFT then RL; large gains for Qwen3-4B on BFCL multi-turn and τ-bench | exactly our app factory on top of `zaic_tools` |
| AgentScaler | arXiv 2025 | 30K APIs grouped into 1,000+ simulated database domains | environment diversity matters more than more samples per environment |
| Agent-World | arXiv 2026 | scaling environments and tasks for general agents | confirms the scaling direction |

### 3.3 Reinforcement learning for tool use

| Work | Venue | Key idea | What we take |
|-----------------|--------------|-------------------------------------|--------------------------------|
| DeepSeekMath (GRPO), DeepSeek-R1 | arXiv 2024, Nature 2025 | group-relative policy optimisation without a value model; verifiable rewards | GRPO with a programmatic reward |
| ToolRL | NeurIPS 2025 | fine-grained reward on tool name, parameter names and values; RL from a cold start beats SFT; longer reasoning does not help | partial-credit reward as an ablation; short reasoning |
| Tool-N1 | ICLR 2026 | R1-style GRPO for tool calling; a **binary** exact-match reward beats fine-grained partial rewards (84.8 vs 83.7 on BFCL), which invite reward hacking; RL beats SFT on the same data | the official score itself is the default reward |
| SFT Memorizes, RL Generalizes | ICML 2025 | SFT degrades out-of-distribution rule variants while outcome-based RL improves them; SFT is still needed first to fix the output format | short SFT for format and conventions, then RL for unseen apps |
| RL's Razor | ICLR 2026 | forgetting is predicted by the KL shift from the base model on the new task; on-policy RL reaches the same task score with a much smaller shift than SFT | track KL to the base model; prefer RL over longer SFT |
| MT-GRPO | NeurIPS 2025 | turn-level advantages for multi-turn tool use instead of one trajectory-level advantage; much better and more stable than outcome-only GRPO | call-level credit from matching each call against gold |
| GiGPO | NeurIPS 2025 | step-level advantages from grouping identical states across the rollouts of a task, at almost no extra cost; +9 to 13 points over GRPO on agent benchmarks | step-level grouping in our deterministic environment |
| DAPO | arXiv 2025 | clip-higher, dynamic sampling, token-level loss | drop groups whose rewards are all equal |
| STaR | NeurIPS 2022 | fine-tune on the model's own correct samples | the RFT stage between SFT and GRPO |
| WiSE-FT, Model soups | CVPR 2022, ICML 2022 | interpolating or averaging fine-tuned weights improves robustness under distribution shift at no inference cost | checkpoint averaging and interpolation, selected on unseen-app dev |
| HybridFlow (verl) | EuroSys 2025 | efficient RLHF / RL framework | a candidate training framework |

### 3.4 Speech, ASR and spoken agents

| Work | Venue | Key idea | What we take |
|-----------------|--------------|-------------------------------------|--------------------------------|
| Whisper | ICML 2023 | large-scale weakly supervised multilingual ASR; prompt conditioning | base of PhoWhisper; prompt-based biasing |
| PhoWhisper | ICLR 2024 (Tiny Papers) | Whisper fine-tuned on 844 h of Vietnamese across accents | candidate ASR (BSD-3) |
| Qwen3-ASR | arXiv 2026 | LLM-based ASR, 52 languages including Vietnamese, context biasing, Apache-2.0 | candidate ASR |
| Vietnamese ASR: A Revisit | EACL 2026 Findings | re-evaluation of Vietnamese ASR; Central accents are hardest | regional coverage in fine-tuning and evaluation |
| Contextual biasing for Whisper | arXiv 2023 | biasing lists improve rare-word recognition | bias towards names and terms of the sample |
| HyPoradise | NeurIPS 2023 (D&B) | an LLM corrects ASR from the N-best list, even recovering words absent from the list | the LLM receives the N-best list |
| VoiceAgentBench | arXiv 2025 | cascades match or beat speech-LLMs on spoken tool use; sequential calls are hardest | cascade architecture |
| From Text to Voice | arXiv 2026 | speech input mostly causes argument-value errors (40 to 57% of errors) | focus robustness on names and numbers |
| SpecAugment | Interspeech 2019 | spectrogram augmentation | ASR fine-tuning |
| ViMD | EMNLP 2024 | 102 h of spontaneous speech from 63 provincial dialects; Central dialects have the highest WER | Central-accent weighting; candidate data if its licence allows |
| Speak & Spell (EPA) | arXiv 2024 | LLM-driven, phonetically plausible ASR errors placed on slot values make spoken dialogue models robust to entity errors | text-level ASR-noise simulation on argument words |
| N-best prompting for LLMs (Apple) | arXiv 2023 | giving the LLM the N-best list beats the 1-best on spoken understanding tasks | N-best for the final request |
| Hotword retrieval and RL for LLM-ASR | arXiv 2025 | a short, retrieved bias list (top-2) beats long lists, whose distractors hurt; training with distractor words limits false biasing | small, relevance-ranked bias lists; distractors during ASR fine-tuning |

### 3.5 Inference-time techniques

| Work | Venue | Key idea | What we take |
|-----------------|--------------|-------------------------------------|--------------------------------|
| PAL, CodeAct | ICML 2023, ICML 2024 | delegate computation to code instead of the LLM | internal `calc` and `time` tools |
| CRITIC | ICLR 2024 | self-correction works when grounded in external feedback | guards give concrete, rule-based feedback |
| Self-consistency | ICLR 2023 | vote over sampled reasoning paths | optional seeded voting per step |
| XGrammar | MLSys 2025 | near-zero-overhead grammar-constrained decoding | calls always match the schema |
| Let Me Speak Freely | EMNLP 2024 (Industry) | strict format constraints can hurt reasoning | constrain only the call, leave the short reasoning free |
| vLLM, SGLang | SOSP 2023, NeurIPS 2024 | paged KV cache, prefix caching, structured generation | serving engine with prefix caching |
| LLMCompiler | ICML 2024 | parallel function calling | rejected: our calls depend on each other, and gold is sequential |
| ThinkBrake | arXiv 2025 | small reasoning models often reach the right tool call and then overwrite it by thinking further; an oracle stop raises BFCL accuracy from 85.8% to 94.2% | reasoning off or very short by default; length decided by ablation |

### 3.6 What we deliberately do not adopt

- **End-to-end speech LLMs.** The smallest audio-native candidates (for example Gemma 4 E2B, 5.1B total) already exceed the 5B LLM limit. VoiceAgentBench finds that cascades do as well or better, and a cascade lets us fine-tune and debug each stage separately.
- **Long chain-of-thought.** ToolRL finds that it does not improve tool calling, and it costs time under a 30 s limit.
- **Look-ahead on a shadow environment.** Creating a second `ToolEnv` to try calls and then redo them is explicitly forbidden.
- **Pseudo-labelling test audio or inputs.** Forbidden as labelling of test data.
- **A larger ASR (Qwen3-ASR-1.7B, about 2.04B).** Together with a 4B LLM it exceeds 6B.
- **On-policy distillation (GKD, MiniLLM).** It needs the teacher's token probabilities. Our teacher is an API model that only writes data, so distillation happens through data, never through logits.
- **Long bias lists for the ASR.** Distractor terms hurt more than they help.
- **Tool retrieval as a separate model.** Prompts fit within 16K tokens. Schema compaction is enough, with relevance-based trimming as a fallback.

## 4. System overview

### 4.1 Design principles

- **P1. Schema-driven, never hard-coded.** Tool names, parameters, enums, `x-ref` links, fuzzy fields and hash rules come from the split's catalog and `zaic_tools` under `/data`. The same binary must run on a split it has never seen.
- **P2. Code does what code can do.** Date arithmetic, money arithmetic, comparisons, ID bookkeeping, schema checks and stopping rules are deterministic code. The models only do what needs language understanding.
- **P3. Nothing reaches `env.call` unchecked.** A logged call cannot be undone, so every call passes the guard layer first.
- **P4. Train on what the model will see.** The LLM is trained on transcripts produced by our own ASR (N-best), with prompts rendered by the same prompt builder code that runs at inference.
- **P5. Optimise the official metric.** The local scorer reproduces the official formula exactly, and the RL reward is that score.
- **P6. Measure, do not guess.** Model choices (ASR, LLM, thinking length, voting) are settled by experiments on fixed dev sets, not by published benchmark numbers.
- **P7. Deterministic by construction.** Greedy decoding, fixed seeds, one sample at a time and pinned versions mean that a re-run gives byte-identical output.

### 4.2 Architecture

```mermaid
flowchart TD
    AU["Audio of all user turns<br/>(history and final request)"] --> ASR["ASR<br/>N-best per turn, contextual biasing"]
    CX["Sample context<br/>time, location, profile, installed apps"] --> PB["Prompt builder<br/>compact schemas, calendar table,<br/>history with IDs, N-best request"]
    CT["Split catalog and zaic_tools<br/>read from /data"] --> PB
    ASR --> PB
    PB --> LLM
    subgraph LOOP["Agent loop (until the LLM stops)"]
        LLM["LLM about 4B<br/>grammar-constrained, one action per step"] -->|candidate call| GU["Guard layer<br/>validate, ID provenance,<br/>duplicates, ask-last, budget"]
        GU -->|rejected, with hint| LLM
        GU -->|accepted| ENV["ToolEnv.call<br/>(logged, scored)"]
        ENV -->|tool result| LLM
        LLM <-->|local call| IT["Internal tools<br/>calc, time"]
    end
    ENV --> OUT["result/submission.jsonl<br/>tool_calls + state_hash"]
```

Read from top to bottom: audio becomes text, text and schemas become a prompt, and the LLM then calls tools one step at a time. Every call goes through the guard layer before `env.call`, because from that moment it is logged and counts in the score.

### 4.3 Two configurations built in parallel

| | System A | System B |
|--------------|-------------------------------------------|-------------------------------------------|
| ASR | Qwen3-ASR-0.6B (Apache-2.0, Jan 2026), about 0.9B including the audio encoder (Hugging Face metadata) | PhoWhisper-large (BSD-3), 1.55B |
| LLM | Qwen3.5-4B (Apache-2.0, Feb 2026), language model only, about 4B | Spark-X2.6-4B (Apache-2.0, released 19 Oct 2026), about 4.1B |
| Total | about 4.7 to 5.0B | about 5.65B |
| Strengths | strongest multilingual base, long context, good agentic scores (TAU2 79.9), context biasing in the ASR | Vietnamese-specialised ASR; LLM with very high self-reported BFCL-v4 (71.8) |
| Open risks | the published checkpoint may include a vision encoder (we load and count only the language model); hybrid Gated DeltaNet architecture needs engine and training-framework support | Vietnamese ability of Spark-X2.6 is unknown (its card lists English and Chinese only); it needs trust_remote_code and a separate vLLM plugin, and its card pins transformers 4.57.1, so it runs in its own environment; 0.35B margin under the 6B limit |

Fallback LLM for either system: Qwen3-4B-Instruct-2507 (about 4.0B).

**Exact parameter counts are measured** with `sum(p.numel())` on the exact weights each image loads, before anything is frozen.

How we keep both configurations alive without doubling the work:

- **One codebase.** The ASR and LLM are behind small interfaces (`ASRBackend.transcribe(...) -> NBest`, `LLMBackend.step(...) -> Action`). A configuration is a YAML file.
- **One data engine.** Synthetic samples are model-independent. Their ASR inputs are produced by both ASR models, and the LLMs are trained on a mixture of both ASRs' outputs, so any ASR can be paired with any LLM.
- **One training recipe.** SFT, RFT and GRPO scripts are model-agnostic and use each model's own chat template.
- **Selection.** Local dev sets first (Section 11). Then the public leaderboard, used under the protocol of Section 12. Cross pairs (Qwen3-ASR + Spark, PhoWhisper + Qwen3.5) are tried locally at no extra cost.

### 4.4 Per-sample control flow

```python
def infer(sample, split, root, models, deadline):
    env = ToolEnv(split, sample["id"], root=root)   # exactly one env per sample
    try:
        turns = collect_user_turns(sample)           # history turns + final request
        bias = biasing_terms(sample, catalog)        # app names, enums, known names
        asr = models.asr.transcribe(turns, bias=bias, nbest=3)
        ids = IdIndex.from_history(sample["history"])  # IDs already observed
        prompt = build_prompt(sample, catalog, asr, ids)
        grammar = grammar_for(sample, catalog)       # installed tools only
        for step in range(MAX_STEPS):                # MAX_STEPS = 8 (gold max: 6)
            if time_left(deadline) < SAFETY_MARGIN:
                break
            action = models.llm.step(prompt, grammar=grammar)
            if action.kind == "stop":
                break
            if action.kind == "internal":            # local.calc / local.time
                prompt.append_internal(action, run_internal(action))
                continue                             # never logged
            verdict = guard.check(action.call, env, ids, prompt.calls)
            if not verdict.ok:                       # never sent to env.call
                prompt.append_feedback(action.call, verdict.hint)
                continue
            result = env.call(action.call.name, action.call.arguments)
            ids.add_from_result(action.call, result)
            prompt.append_result(action.call, result)
            if action.call.name == "sys.ask_missing_info":
                break                                # ask is always last
    except Exception as err:
        log_error(sample["id"], err)                 # still write the line
    return env.get_tool_calls(), env.get_state_hash()
```

## 5. Module 1: ASR

### 5.1 Role

The ASR model transcribes **every** user turn: the final request and every user turn of the history. Public and private data contain no transcripts, and the history is needed for back-references and IDs (D5). Errors here propagate directly into argument values: names, amounts and times (D3). The module is therefore judged on entity accuracy, not only on word error rate.

### 5.2 Candidates

| Model | Size | Licence | Notes |
|--------------------|--------------|------------|------------------------------------------------------|
| Qwen3-ASR-0.6B | about 0.9B (Hugging Face metadata; Qwen3-0.6B decoder plus the audio encoder) | Apache-2.0 | LLM-based ASR, Vietnamese supported (FLEURS-vi WER 8.52 before fine-tuning; 5.55 for the 1.7B model), context string in the system prompt for biasing, vLLM support |
| PhoWhisper-large | 1.55B | BSD-3 | Whisper-large fine-tuned on 844 h of multi-accent Vietnamese; prompt conditioning |
| PhoWhisper-medium | 769M | BSD-3 | lighter reference point |

Excluded: Qwen3-ASR-1.7B (parameter budget), ChunkFormer and VieGem-ASR (non-commercial licences).

### 5.3 Selection protocol

On the dev part of train (real audio with `audio_text`), each candidate is measured, before and after fine-tuning, on:

| Metric | Definition | Why |
|--------------------|--------------------------------------------------|------------------------------|
| WER, CER | standard, after the text normalisation of 5.5 | overall accuracy |
| Entity error rate | share of proper names, numbers, amounts, times and dates in `audio_text` that are not reproduced exactly | these become argument values |
| N-best oracle entity rate | the same, taking the best hypothesis among the N | what the LLM can recover from N-best |
| End-to-end score | the whole pipeline scored with the official formula | the number that actually matters |
| Latency | seconds per sample on the target GPU | 30 s budget |

### 5.4 Inference

- **All turns of a sample in one batch.** At most about 83 s of audio per sample, so this is cheap.
- **Beam search with N-best.** Beam size 5. Up to 3 distinct hypotheses are kept for the final request, after case and punctuation normalisation. History turns use the 1-best only, to keep the prompt short.
- **Contextual biasing.** A per-sample list of likely words is passed as the Qwen3-ASR context, or as the Whisper initial prompt. Candidates are the `name_vi` of the installed apps, enum values that are words, proper names found in history tool results (contacts, places, merchants, songs), and the profile name and city. Recent work on LLM-based ASR shows that **short lists beat long ones**, because distractor terms cause false biasing. The list is therefore ranked by relevance (names from the history first) and kept small; its size (0, 10, 30) is an ablation. During ASR fine-tuning, bias lists include distractor terms, so the model learns to ignore entries that were not spoken.
- **Determinism.** Fixed beam size, no sampling, fixed padding and batch composition.

### 5.5 Text normalisation

Training targets follow the written style of `audio_text`: digits for numbers and times ("1 tiếng", "09:00"), Vietnamese diacritics, and English words as spoken ("book", "AC"). The same normaliser is applied to ASR outputs before WER is computed, so that differences in style are not counted as errors.

### 5.6 Fine-tuning

- **Data.** Test audio is real speech (D9), so real recordings come first:
  - all 5,036 train files with transcripts, final and history turns alike, excluding dev samples;
  - openly licensed Vietnamese corpora: Common Voice (CC0) and FLEURS (CC-BY 4.0) first. ViMD, Bud500, GigaSpeech 2 and similar sets are used only if their licences are verified to allow it; VIVOS is CC BY-NC-SA and stays out unless the organisers confirm it is acceptable;
  - synthetic TTS audio of synthetic requests (Section 9.11) for the domain vocabulary: Vietnamese names, merchants, places, amounts and English loanwords. GPU time is not a constraint, so TTS audio is produced in large volume and with many cloned voices. Its share in each batch starts at about a third and is raised as long as the entity error rate on **real** dev audio keeps improving (10.7), so the model does not drift towards synthetic voices.
- **Augmentation.** SpecAugment, additive noise, room reverberation, speed perturbation (0.9 to 1.1), telephone and codec simulation, gain changes.
- **Accent coverage.** TTS voices from all three regions, with extra weight on Central accents, the hardest in recent Vietnamese ASR studies.
- **Validation.** Split by sample. When train speakers can be clustered, also hold out speakers, so the dev set measures generalisation to new voices.
- **Recipe starting points.** Whisper-large: AdamW, learning rate about 1e-5, warm-up, 3 to 5 epochs, early stopping on entity error rate. Qwen3-ASR: the official fine-tuning recipe.

### 5.7 Caching for LLM training

Every training utterance (real and synthetic) is transcribed once by **both** ASR models. Their N-best lists are stored next to the sample. The LLM is trained on a mixture of the two, plus a small share of gold transcripts for stability.

### 5.8 Not allowed

We never transcribe public or private test audio in order to train on it, and we never adapt to it without supervision. That would be labelling of test data.

## 6. Module 2: Prompt builder

### 6.1 Layout

The prompt is built in a fixed order. The stable parts come first, so the serving engine's prefix cache is reused across the steps of a sample:

1. **System rules.** Role; output protocol; conventions (ISO datetime with seconds and `+07:00`, `YYYY-MM-DD` dates, integer money, IDs only from observed results, `sys.ask_missing_info` last, `[]` when nothing applies, read before write, no re-reading of what the history already shows).
2. **Tools.** Compact schemas of the installed apps' tools, plus `sys.ask_missing_info` and the internal tools.
3. **Context.** Current time with weekday, timezone, location, user profile.
4. **Calendar table.** Today through the Sunday of next week (at most 14 days). Each row gives the date, the Vietnamese weekday, and markers for "hôm nay", "mai", "mốt" and "tuần sau". Code computes it, so the LLM looks up "thứ 6 tuần sau" instead of calculating it.
5. **History.** For each turn: the user transcript (ASR 1-best), the assistant text, and the assistant's tool calls and results. Results are kept in full whenever the budget allows, because they carry the IDs.
6. **Final request.** The N-best hypotheses, numbered, best first.
7. **This turn so far.** The calls made in this turn, their results, internal-tool results and guard feedback.

### 6.2 Compact schema format

The catalog JSON is rendered as one block per tool, keeping everything the model needs and nothing else:

```text
sms.send [write] Gửi SMS cho liên hệ hoặc số điện thoại.
  contact_id: string, ref contacts.contacts (ID liên hệ, lấy từ contacts.search)
  phone_number: string (Số điện thoại, giữ nguyên chuỗi)
  content: string, fuzzy, required
  one of: [contact_id] | [phone_number]
contacts.search [read] Tìm liên hệ theo tên, quan hệ hoặc số điện thoại; ...
  query: string (Tên, quan hệ (mẹ, vợ, sếp) hoặc số điện thoại)
```

The format mirrors the catalog fields one to one (kind, type, enum, range, required, `x-ref`, `x-match`, `x-one-of`, description), so a new app needs no special handling. Apps keep catalog order. Tools keep app order.

### 6.3 Token budget

The hard limit is 16,384 tokens, prompt plus everything generated. The builder reserves room for generation (8 steps of at most about 256 tokens). If the rendered prompt is still too long, it applies these steps in order until the prompt fits:

1. Shorten long descriptions of tools whose app is not mentioned in the request or the history.
2. Truncate long lists inside old history results, keeping IDs and names.
3. Drop the assistant `text` of the oldest history turns.
4. Keep only the 1-best of the final request.

On train data the full schemas take about 10K characters at the median and 20K at most, so these steps should rarely trigger. They exist for private splits with more apps.

### 6.4 ID index

Alongside the prompt, the builder keeps an index of every identifier observed so far. It holds every value under `id` or `*_id` keys in history results and history call arguments, tagged with the app and the collection it came from. The guard layer (Section 8) uses it. It is updated after every `env.call` of the current turn.

## 7. Module 3: Agent LLM and decoding

### 7.1 Step protocol

Each step, the model emits:

1. an optional short reasoning segment, then
2. exactly one action:
   - a **tool call** `{"name": ..., "arguments": {...}}` in the model's native tool-call format;
   - an **internal call** (`local.calc` or `local.time`); or
   - **stop**, an empty final assistant message, which ends the turn immediately.

The model does not write a spoken reply at the end, because replies are not scored. Stopping right away saves time.

The default is **no reasoning or a very short one** (at most about 64 tokens). Small reasoning models often find the right call and then talk themselves out of it (ThinkBrake), and longer reasoning does not improve tool calling (ToolRL). Tool-N1 found that a short structured reasoning step helps on realistic inputs, so "none" and "short" are both tested (10.7).

### 7.2 Grammar-constrained decoding

For each sample, a grammar is compiled (XGrammar, through the serving engine) from the installed tools' schemas:

- `name` is one of the installed tools, `sys.ask_missing_info`, or an internal tool;
- `arguments` follow that tool's JSON schema: types, enums, minimum and maximum, integer without separators, the date and datetime patterns used by `zaic_tools`, and required fields;
- for `sys.ask_missing_info`, `tool_name` is restricted to installed tools and `params` to strings.
- **Optional ID constraint.** The grammar is recompiled at each step (XGrammar compiles in milliseconds), and every `x-ref` argument becomes an enum of the IDs observed so far for its collection (Section 6.4). The model then cannot write an unobserved ID at all, which addresses the argument hallucination that ToolSandbox found typical of small models. Because gold has one untraceable ID in 1,278, this mode is compared against the softer guard of Section 8 (10.7).

Only the action is constrained, and the reasoning segment is free. Strict format constraints over the whole output can hurt reasoning ("Let Me Speak Freely"). `x-one-of` and cross-field rules are left to `env.validate` in the guard layer.

### 7.3 Internal tools

| Tool | Arguments | Returns | Typical use |
|--------------|-------------------------------------|------------------------|-------------------------|
| `local.calc` | `expression`: arithmetic on numbers with `+ - * / // % ( )`, `min`, `max`, `abs`, `round`, comparisons and `and`, `or`, `not` | `{"value": number or bool}` | "chuyển nốt số còn lại", "nếu số dư dưới 2 triệu", splitting a bill |
| `local.time` | `base` (ISO datetime or `"now"`), optional `add_minutes`, `add_hours`, `add_days`, `set_time` ("HH:MM") | `{"datetime": ISO with +07:00, "date": "YYYY-MM-DD", "weekday": "Thứ Bảy"}` | "dời muộn 1 tiếng", "bốn tiếng sau", "8 giờ tối mai" |

Both are evaluated by a small, safe interpreter in our process (an AST whitelist, no `eval`). They are never sent to `env.call`, so they are not logged and do not affect the score. The synthetic training trajectories include these calls where they are needed, so the model learns to use them.

### 7.4 Optional seeded voting

At selected steps (for example the first write call), the engine samples k candidates (k = 5, temperature 0.7) with k fixed seeds. The candidates are canonicalised (sorted keys, normalised strings), and the most frequent call wins, with ties broken by the greedy candidate. This happens before `env.call` and leaves no trace in the log. It is deterministic because the seeds are fixed. It is enabled only if it improves dev scores within the time budget (10.7).

### 7.5 Serving

- **Engine.** vLLM (or SGLang) in offline mode, bf16 (the A30 has no FP8), `max_model_len = 16384`, automatic prefix caching, fixed seed, temperature 0.
- **One sample at a time.** This avoids batch-dependent numerics. A batch-invariant kernel mode is enabled where the engine provides it.
- **Memory plan on the A30 (24 GB).** About 8 to 8.5 GB of LLM weights, 1.5 to 3.5 GB of ASR weights, and the rest for KV cache and activations. Qwen3.5's linear-attention layers keep the KV cache small.

## 8. Module 4: Guard layer

### 8.1 Why

The environment logs a call as soon as it is made, and silent failures (`done: false`) look like successes. CRITIC shows that self-correction works when it is grounded in external signals, not in self-critique. The guards are deterministic rules that produce concrete feedback for the LLM.

### 8.2 Checks

| Check | Fires when | Action | Evidence from train |
|--------------|------------------------------|------------------------------|--------------------------|
| Schema | `env.validate` returns an error: missing required field, wrong type, enum or format, missing `x-one-of` group, tool not installed | the error text is returned to the LLM as feedback, at most 2 retries, then the call is dropped | rejected calls count in U; `validate` logs nothing |
| ID provenance | an argument marked `x-ref` holds a value that is not in the ID index for that collection | feedback: "this ID has not been observed; read it first". If the model insists with the same value on the next step, the call is allowed | 1,277 of 1,278 `x-ref` values in gold come from observed results |
| Duplicate | the exact same call (name and canonical arguments) was already made in this turn | dropped | only 2 duplicate calls in all gold labels |
| Ask last | a call follows `sys.ask_missing_info` | the loop stops right after the ask | ask is last in 217 of 217 cases |
| Ask target | `tool_name` of an ask is not an installed tool, or `params` names a parameter that tool does not have | feedback, then dropped | the params must be real parameter names of that tool |
| Budget | more than 8 environment calls, or less than the safety margin left on the clock | stop | gold has at most 6 calls |
| Silent failure | a result has `done: false` | a note is added to the context so the model does not chain dependent writes on a failed one | `done: false` appears once in all gold results |

### 8.3 Calibration

**A rule that blocks correct calls is worse than no rule.** Every guard is calibrated by replaying all gold trajectories through it. A guard may be enabled only if it blocks no gold call, apart from documented exceptions that it handles softly, such as the one untraceable `x-ref` value, which is handled by the "insist" rule. The same replay runs as a unit test in continuous integration.

### 8.4 Failure safety

- A global watchdog per sample stops the loop when the safety margin is reached (about 5 s before the 30 s limit) and still writes the submission line.
- Any exception in ASR, the prompt builder or the LLM is caught. The line is written with `env.get_tool_calls()` (every call made so far) and `env.get_state_hash()`.
- Calls already sent stay in the submission, because the rules require every call made on the env to appear.

## 9. Module 5: Data engine

### 9.1 Goal

The data engine is the part of the system that decides whether we win. The model must learn to **read a schema and act on it**, because the private test will contain apps it has never seen. Every paper on generalising to unseen tools reaches the same answer: many different environments, every sample checked by execution, and a training signal that rewards correct execution (ToolACE, Hammer, EnvScaler, AgentScaler).

The engine runs on CPU (in our development environment). Only the audio steps need a GPU (Colab). The teacher model that writes apps, tasks and utterances is Claude. The rules allow synthetic data from other models during development.

### 9.2 Pipeline

```mermaid
flowchart LR
    S1["1. App sources<br/>46 train, 11 public,<br/>new domains"] --> S2["2. App factory<br/>code + schema,<br/>auto tests, trial agent"]
    S2 --> S3["3. App pool<br/>new apps, renamed variants,<br/>distractor apps"]
    S3 --> S4["4. Context and<br/>initial state sampler"]
    S4 --> S5["5. Task blueprint<br/>intent + gold calls,<br/>5 sample types"]
    S5 --> S6["6. Execution check<br/>in zaic_tools"]
    S6 --> S7["7. Utterance writer<br/>spoken and written forms,<br/>multi-turn history"]
    S7 --> S8["8. Cross-check<br/>independent solver,<br/>dedup, balance"]
    S8 --> S9["9. Audio<br/>TTS, augmentation,<br/>ASR N-best"]
    S9 --> OUT["SFT and RL datasets"]
```

Steps 2, 6 and 8 are filters: step 2 drops broken apps, step 6 drops blueprints that do not execute as intended, and step 8 drops utterances that do not determine their labels.

### 9.3 Step 1: App sources

Three layers:

1. **Existing apps.** The 46 train apps and the 11 public-only apps, using the organisers' catalogs and `zaic_tools` code. For public apps we use **only their schema and code** to generate new samples of our own. We never use public test samples, audio or `public_test_environment` files. We first keep the 11 public apps out of training to measure generalisation (Sections 11 and 12), then add them to the final training mix.
2. **New domains of Vietnamese daily life** that no split has shown yet. Examples: electricity and water utilities, clinic appointments, pharmacy orders, health insurance, school portal and tuition, tutoring, car maintenance, motorbike rental, hotel booking, tours, cinema tickets, sports-court booking, gym classes, pet care, laundry, home cleaning services, garden and plant IoT, baby monitor, elderly-care alerts, postal and courier services, public-service appointments, traffic-fine lookup, electronic toll wallet, EV charging, connected car (lock, climate), karaoke, photo albums, cloud files, sleep and water-intake trackers, period and health trackers, charity donations, restaurant reservations, coffee-shop loyalty, secondhand marketplace, real-estate rental, job applications, ticketed museum visits, wedding and event planning, tax and invoice lookup, and more.
3. **Variants** of every app in the pool (step 3).

### 9.4 Step 2: App factory

For each domain, the teacher writes an **app specification**, then the code and the catalog entry:

- **Specification.** App id, `name_vi`, group, description; state collections and their fields (with realistic Vietnamese values); 2 to 6 tools, each `read` or `write`, with parameters, `required`, enums, ranges, `x-ref` links to collections (its own or other apps', for example `contacts.contacts`), fuzzy free-text fields, and an `x-one-of` where natural; the conditions under which a write returns `done: false` (missing ID, insufficient balance, closed slot, and so on); whether the app is an information app (live, read-only).
- **Code.** A Python module in exactly the organisers' style: an `App` subclass, one method per tool, `@read` and `@write` decorators, the `base.App` helpers (`find`, `new_id`, `read`, `create`, `patch`, `delete`), and no third-party imports.
- **Catalog entry.** JSON in the organisers' wording conventions: "ID …, lấy từ …"; "Số nguyên, không dấu chấm hay phẩy, ví dụ 2"; "ISO-8601 đầy đủ giây và offset múi giờ, ví dụ …"; "YYYY-MM-DD, ví dụ …".
- **State generator.** A function that produces a random but realistic initial state for the app, with a fixed seed per sample.

An app enters the pool only if it passes **all** acceptance tests:

1. It imports and registers in our private copy of the `zaic_tools` app registry. The organisers' package is never modified.
2. Its catalog entry is valid, every catalog tool has a method, and every method has a catalog entry.
3. Property tests: each read leaves the state unchanged; each write with valid arguments changes the state; a write with a non-existent ID returns `done: false` and changes nothing; the same calls always give the same hash.
4. A trial agent (the teacher, with no access to the code) completes three generated tasks on the app using only the schema. Failures are fed back to fix ambiguous descriptions.

### 9.5 Step 3: App pool and variants

Following Hammer, each app in the pool can be instantiated as a **variant**:

- consistent renaming of the app id, tool names and parameter names (for example `sms.send` becomes `tin_nhan.gui`, and `contact_id` becomes `recipient_ref`), applied to both the catalog and an adapter that maps the new names back to the original implementation;
- paraphrased descriptions, in the same organisers' style;
- shuffled parameter and tool order;
- **distractor apps**: near-duplicates installed together (two e-wallets, two reminder apps, a "notes" and a "tasks" app), so that the model has to read descriptions to pick the right one.

Variants are generated on the fly when a sample is built. One task therefore exists under many surface forms, and the model cannot rely on names it has memorised.

### 9.6 Step 4: Context and initial state sampler

- **Time.** September to December 2026, with a realistic time-of-day distribution.
- **Place and profile.** Cities follow the train mix (Hà Nội 51%, TP.HCM 22%, Đà Nẵng 16%, Cần Thơ, Huế), with real district names and plausible addresses. Profile names follow Vietnamese forms of address ("Anh Thành", "Em Linh", "Chị Hoa", "Sếp Dũng").
- **Installed apps.** 3 to 18 per sample (mean about 9, as in train). The apps the task needs, plus distractors drawn from the pool.
- **States.** Each installed app's state generator runs with a per-sample seed. Shared entities are consistent across apps: the same contacts appear in contacts, sms and banking beneficiaries. Ambiguity is planted on purpose where the task needs it (two contacts named Lan).

### 9.7 Step 5: Task blueprints

Following APIGen-MT, the teacher does **not** write an utterance and then guess its labels. It writes a **blueprint**: the user's intent, the gold call sequence, and, for multi-turn samples, the earlier turns with their calls. The utterance is written after the blueprint has been checked.

The target mix of sample types follows train:

| Type | Target share |
|----------------------------------------------------------------------|------------------------------|
| Write, no question | about 70% |
| Ask, nothing written | about 9% |
| Read only | about 8% |
| Out of scope (`[]`), including withdrawn requests and missing apps | about 7% |
| Write some, then ask | about 5% |

Call chains are sampled, as in Magnet, by random walks on a **tool dependency graph**: an edge links tool A to tool B when an output field of A can fill a parameter of B (for example an ID collection named by an `x-ref`). The graph is built automatically from the catalog. Three operations then shape the chain: *merge* (two intents in one request), *insert* (a hidden dependency, such as a lookup the user does not mention) and *split* (a required value removed from the request, which produces an ask sample).

Complexity knobs, sampled independently: conditionals (about 13%), numeric comparison, combining sources, time arithmetic over the history, back-references several turns away, self-correction, multiple intents (up to 4 or 5 apps), ambiguity that must lead to a question, small talk in the history, and English loanwords.

**Gold conventions** (Section 2.3) are written into the teacher's instructions with real train examples of the same type: read only what is needed and once; reuse IDs from the history instead of re-reading; filter reads only when the request names a filter; full ISO datetimes with `+07:00`; integer money; short free text close to the user's words; ask with the exact parameter names; ask last.

**Multi-turn histories** are generated as earlier blueprints executed on the same state, in order. The final request starts from the resulting state, exactly like the organisers' data, where history effects are already applied. Each history assistant turn also gets a short `text` reply.

### 9.8 Step 6: Execution check

Each blueprint is replayed with the `zaic_tools` `Simulator`, with states given inline. It is kept only if:

- no call is rejected;
- every write that should succeed returns `ok` without `done: false`, and every planted failure returns `done: false`;
- every `x-ref` argument is traceable to an earlier result in the turn or the history;
- `sys.ask_missing_info`, if present, is last and names real parameters of an installed tool;
- the state change matches the intent: the right collections change, and nothing else does.

The replay produces `tool_results`, `final_state` and the gold `state_hash`. These are the labels for SFT and the reference for the RL reward.

### 9.9 Step 7: Utterance writer

For each checked blueprint, the teacher writes the user's words in **two forms**:

- **`spoken_text`**: what is read aloud by TTS. Numbers are spoken as words ("hai trăm rưỡi", "năm chục k", "tám giờ tối"). It may contain fillers ("ờ", "à"), self-corrections and regional words.
- **`audio_text`**: the canonical written transcript in the style of the train `audio_text` (digits, "09:00"). It is the ASR training target and the gold-transcript input.

Diversity knobs: register and forms of address; Northern, Central and Southern vocabulary; politeness particles ("nha", "nhé", "dùm", "giùm"); code-switching ("book", "check", "cancel", "AC"); implicit references ("cái sớm nhất", "người hôm qua"); spoken numbers and times; partial or vague requests (for ask samples); and out-of-scope requests that sound plausible.

### 9.10 Step 8: Cross-check, deduplication and balance

- **Independent solver.** A separate solver gets only the transcript, the context, the history and the schemas. It is a different prompt from the writer and, as soon as one exists, our own SFT model. The sample is kept if the solver's calls score 1.0 against the blueprint under the official scorer. Otherwise the utterance is rewritten once and re-checked, then dropped. This removes utterances that do not determine their labels, ToolACE's "model check" layer.
- **Deduplication.** Near-duplicate utterances are removed (character 5-gram MinHash, Jaccard above 0.8), and so are near-identical (call sequence, slot values) pairs.
- **Balance.** Caps per app, per tool and per type keep the mix close to the targets of 9.7.

### 9.11 Step 9: Audio

- **TTS candidates:** VieNeu-TTS, F5-TTS-Vietnamese and VietTTS. They are chosen by a listening test by a native speaker and by the ASR error rate on their output. Voices are cloned from reference clips of train speakers (train data may be used for training), covering both genders, several ages and all three regions.
- **Augmentation:** the same as for ASR training (5.6). A share of clean audio is kept.
- **Transcription:** both ASR models transcribe the result, and the N-best lists are cached (5.7).
- **Text-level ASR noise.** TTS voices are cleaner than real users, so ASR errors on TTS audio underestimate real errors. Following EPA (Speak & Spell), we also simulate errors directly on text. An **error bank** is built by running our ASR models on the real train audio and aligning their output with `audio_text`, which gives real Vietnamese confusions (tones, diacritics, final consonants, regional pronunciations, English loanwords). The generator then rewrites a share of training transcripts with errors drawn from the bank, placed preferentially on argument words (names, numbers, times). This is cheap, needs no GPU, and covers far more samples than TTS.

### 9.12 Error-driven generation

After every evaluation round, the error taxonomy (11.4) tells the engine what to produce next. Generation concentrates on the error types that cost the most points, and on tasks of "just right" difficulty for the current model (solved in some samples but not all), as ToolACE does.

### 9.13 Scale targets

| Component | Target (adjusted by measurement) |
|---------------------------|---------------------------------|
| Real train samples (dev held out) | about 1,300, upweighted about 3 times |
| Synthetic samples on train apps | 10K to 15K |
| Synthetic samples on the 11 public apps | 3K to 5K (excluded from the "blind" track, 12.3) |
| New apps in the pool | 150 to 300 |
| Synthetic samples on new apps | 15K to 25K |
| Renamed variants | applied on the fly to 30 to 50% of samples |
| Negatives (`[]` and ask) | matched to train shares |

EnvScaler and AgentScaler both find that adding new environments helps more than adding samples to existing ones. When we have to choose, we add apps.

### 9.14 Data format

Synthetic samples use the same fields as `train.jsonl`, plus what the generator needs:

```json
{
  "id": "syn_000123",
  "source": {"generator": "v1", "apps": ["sms@v3", "contacts@v1"],
             "variant_seed": 812},
  "context": {
    "current_time": "...", "timezone": "Asia/Ho_Chi_Minh",
    "location": {}, "user_profile": {},
    "installed_apps": {
      "sms": {"tools": ["sms.send", "sms.read_recent"], "state": {}}
    }
  },
  "history": [
    {"role": "user", "audio_text": "...", "spoken_text": "...", "audio": "..."},
    {"role": "assistant", "text": "...", "tool_calls": [], "tool_results": []}
  ],
  "audio_text": "...",
  "spoken_text": "...",
  "audio": "audio/syn_000123/syn_000123.wav",
  "asr": {
    "qwen3_asr": {"final": ["...", "...", "..."], "history": ["..."]},
    "phowhisper": {"final": ["..."], "history": ["..."]}
  },
  "label": {"tool_calls": [], "tool_results": [], "final_state": {},
            "state_hash": "..."},
  "meta": {"type": "write", "knobs": ["conditional", "history_ref"],
           "crosscheck": 1.0}
}
```

App states live inline under `installed_apps[app].state`, which is the input the `Simulator` accepts. No `state.json` file is created.

## 10. Module 6: Training

### 10.1 Overview

```mermaid
flowchart LR
    B0["Stage 0<br/>base selection:<br/>zero-shot + pilot SFT"] --> A1["Stage 1<br/>ASR fine-tuning"]
    A1 --> S2["Stage 2<br/>SFT on real +<br/>synthetic trajectories"]
    S2 --> R3["Stage 3<br/>RFT: keep the model's<br/>own perfect trajectories"]
    R3 --> G4["Stage 4<br/>GRPO in zaic_tools,<br/>reward = official score"]
    G4 --> SEL["Checkpoint selection<br/>dev sets + public LB"]
```

### 10.2 Stage 0: base selection

For each LLM candidate (Qwen3.5-4B, Spark-X2.6-4B, Qwen3-4B-Instruct-2507):

- **zero-shot** with our prompt builder, on the train dev set and on synthetic samples of unseen apps;
- **a pilot SFT** (about 3K samples, 1 epoch, identical for all candidates), then the same evaluation;
- tokenizer efficiency on Vietnamese (tokens per character), which affects context use and speed;
- engine compatibility on Ampere (vLLM version, kernels, grammar backend) and training-framework support.

The candidate with the best pilot score on unseen apps wins its configuration slot. Published benchmark numbers do not decide.

### 10.3 Stage 1: ASR fine-tuning

As described in 5.6, run once per ASR candidate. It runs before LLM training, because the LLM trains on this ASR's outputs.

### 10.4 Stage 2: SFT

- **Format.** Multi-step trajectories rendered by the runtime prompt builder itself, so there is no train/inference skew. The sequence is: prompt, then assistant action, tool result, assistant action, and so on, ending with stop. Internal-tool calls and guard feedback appear exactly as at inference. Loss is computed only on assistant tokens.
- **Input variants.** The final request appears as N-best from either ASR (the main case), as 1-best, or as the gold transcript (a small share). History turns use ASR 1-best.
- **Mixture.** Real train (upweighted), synthetic on train apps, synthetic on new apps, synthetic on public apps (final track only), all with renamed variants on the fly.
- **Keep SFT short.** SFT fixes the output format, the gold conventions and the basic skills. Longer SFT memorises the training apps and moves the model further from its base, which predicts forgetting (SFT Memorizes, RL Generalizes; RL's Razor). We stop at the best unseen-app dev score, usually after 1 to 2 epochs, and log the KL divergence to the base model on dev prompts.
- **Starting hyperparameters.** Full fine-tuning in bf16; learning rate about 1e-5 with cosine decay and 3% warm-up; effective batch of about 64 sequences; 1 to 2 epochs; maximum length 16,384; gradient checkpointing; 8-bit AdamW if memory is tight. Fallback: LoRA with rank 64 to 128 on all linear layers.
- **Hardware.** One Colab H100. Jobs checkpoint to Google Drive regularly and can resume, because Colab sessions can end.

### 10.5 Stage 3: RFT

For each training task, the SFT model generates 8 trajectories (temperature 0.8) in the environment. Trajectories scoring 1.0 are kept, preferring the shortest. The model is then fine-tuned for one more epoch on these, mixed with the original data, and only for tasks where it was inconsistent. This is a cheap step that firms up behaviour before RL, in the spirit of STaR.

### 10.6 Stage 4: GRPO

- **Environment.** Each rollout runs our real agent loop, with prompt builder, guards and internal tools, against a fresh `Simulator`. Synthetic samples use inline state. Train samples use `ToolEnv`, which is the organisers' access path.
- **Reward.**
  $r = s_{\text{official}} - \lambda_2 \, n_{\text{rejected}} - \lambda_3 \, \mathbf{1}[\text{format failure or timeout}]$.
  Here $s_{\text{official}}$ is the per-sample score of Section 1.2, with the gold hash obtained by replaying the gold calls in a fresh environment. It is already graded (F1 behind a hash gate), so no extra shaping is needed by default. Tool-N1 found that fine-grained partial rewards invite reward hacking and do worse than an exact-match reward. A ToolRL-style partial term $\lambda_1 r_{\text{partial}}$, annealed to 0, is kept only as an ablation for tasks where the group rarely scores above 0.
- **Call-level credit.** One advantage for the whole trajectory blurs which call was good or bad. Following MT-GRPO and GiGPO, each environment call also gets a call-level reward: +1 if it matches a still-unmatched gold call, $-1$ otherwise (an extra read, a wrong write, a rejected call). Call-level rewards are normalised within the group, and the token advantage of a call is $A = A_{\text{trajectory}} + \omega A_{\text{call}}$, with $\omega$ tuned on dev. As in GiGPO, steps taken from the same situation in different rollouts (same environment state and same calls so far) are also grouped, which compares alternative next calls directly. Both signals come from the gold calls we already have and add almost no cost.
- **Algorithm settings (starting point).** Group size 8, learning rate about 1e-6, small or zero KL coefficient, clip-higher, and dynamic sampling that drops groups whose rewards are all equal (DAPO). At most 8 environment calls and about 256 new tokens per step.
- **Task pool.** Train (without dev) plus synthetic tasks where the RFT model's pass rate is between 1/8 and 7/8. New apps and the most costly error types get priority.
- **Framework.** verl or verl-agent (multi-turn tool rollouts with vLLM or SGLang, and a GiGPO implementation), with TRL as a fallback. Support for the chosen architecture is checked on day one.
- **Monitoring.** Reward, call count per sample, ask and `[]` rates, and the KL to the SFT model are logged. A falling call rate or a collapse of the ask rate is an early sign of reward hacking.

### 10.6b Fallback: preference optimisation on our own errors

If GRPO is too slow on Colab, a cheaper step replaces it, following Magnet. The RFT model is run on the training tasks. Wherever it fails, its wrong trajectory becomes the rejected answer and the gold trajectory (rendered by the runtime prompt builder) the chosen one, and the model is trained with multi-turn DPO. This reuses the RFT rollouts and needs no reward model.

### 10.7 Ablations

| Factor | Options | Decided by |
|----------------------------|------------------------------------------|------------------------------|
| Reasoning before each action | none / short (at most about 64 tokens) / medium | dev score and latency |
| ASR hypotheses given to the LLM | 1 / 3 | dev score |
| Seeded voting | k = 1 / 5, at the first write only or at every step | dev score within the time budget |
| Internal tools | on / off | dev score on time and money tasks |
| Renamed-variant share | 0 / 30 / 50% | unseen-app dev score |
| Real versus synthetic weighting | 1x / 3x / 5x real | dev score on both dev sets |
| Calendar table | on / off | dev score on date tasks |
| Guards | each on / off | dev score and calibration replay |
| ID constraint in the grammar | off / on (Section 7.2) | dev score; calibration replay |
| ASR bias-list size | 0 / 10 / 30 terms | entity error rate; end-to-end dev score |
| Open real-speech corpora in ASR fine-tuning | without / with a small share | entity error rate on real train dev audio |
| TTS share in ASR fine-tuning | about 1/3 / 1/2 / 2/3 of each batch | entity error rate on real train dev audio |
| Text-level ASR noise share | 0 / 25 / 50% of transcripts | real-audio dev score |
| GRPO reward | official score / plus annealed partial term | unseen-app dev score |
| Call-level credit $\omega$ | 0 / 0.5 / 1 | unseen-app dev score |
| Weight averaging | last checkpoint / average of the last checkpoints / interpolation with the SFT model | unseen-app and public-app dev scores |

### 10.8 Checkpoint selection

Before selection, we try **weight averaging**, which costs nothing at inference: the average of the last few checkpoints of a run, and the interpolation $\theta = (1-\alpha)\,\theta_{\text{SFT}} + \alpha\,\theta_{\text{RL}}$ for a few values of $\alpha$ (WiSE-FT, Model soups). These usually hold up better under distribution shift, which is exactly the private-test situation.

A checkpoint is promoted when it improves the **composite dev score** (the mean of the train dev set, the unseen-app dev set and the public-app dev set; see 11.2) without lowering any one of them by more than one point. A promoted checkpoint is then confirmed on the public leaderboard (Section 12).

## 11. Evaluation protocol

### 11.1 Local scorer

The scorer re-implements the official formula exactly:

- It replays the submitted calls in a fresh environment of the **same split's** `zaic_tools`, and gets the gold hash by replaying the gold calls the same way.
- Matching is a maximum bipartite matching between submitted and gold calls, which satisfies "each call matches at most one call; order is not considered". Two calls are compatible when the names are equal, the non-fuzzy arguments are identical, and the fuzzy arguments have token-F1 > 0.6 after lowercasing and NFC.
- The official tokenisation for token-F1 is not published. We implement whitespace tokenisation and also report the score under the letters-and-digits tokeniser of `zaic_tools`, so that we know how sensitive the result is.
- It also reports the tie-break metric (F1 without the hash).

Its foundation is already verified: replaying gold reproduces `final_state` for 1,545 of 1,545 train samples.

### 11.2 Dev sets

| Set | Built from | Question it answers |
|------------------|------------------------------------------|----------------------------------------|
| Train dev | about 15% of train samples (real audio), never trained on, stratified by type | how strong are we on known apps and real voices? |
| Unseen-app dev | synthetic samples on a group of apps excluded from all training data (rotated between experiments), with TTS audio | does the model read schemas, or memorise them? |
| Public-app dev | synthetic samples on the 11 public-only apps while they are excluded from training | how do we do on apps written by the organisers that we never trained on? This is the closest proxy for the private test |
| Public leaderboard | 634 public samples, 5 submissions per day | final confirmation (Section 12) |

All local sets are frozen once created, and results are tracked per commit.

### 11.3 Reported metrics

- The official score, and F1 without the hash.
- Hash accuracy on samples whose gold has writes.
- Accuracy on `[]` samples, and precision and recall of asking.
- Breakdowns by sample type, by seen versus unseen app, by history length, by number of calls, and by condition (clean or noisy, TTS or real audio).
- Latency per sample (p50, p95, maximum), split into ASR, prefill and decoding.

### 11.4 Error taxonomy

Each failed sample is assigned automatically to exactly one first cause:

1. ASR entity error: the transcript's name, number or time differs from the reference (when one exists);
2. wrong or missing app or tool;
3. missing read (an ID, filter or condition source was not read);
4. extra call (a read gold did not make, a repeated call, a hallucinated write);
5. wrong argument value (time, date, amount, enum or ID);
6. asked when the task was doable, or acted when it should have asked;
7. acted on an out-of-scope request, or abstained on a valid one;
8. timeout or crash.

The error table drives the next round of data generation (9.12) and the next ablations.

### 11.5 Regression suite and determinism

- A fixed set of about 200 dev samples runs on every significant change, with a pass/fail threshold.
- The guard calibration replay (8.3) runs as a unit test.
- Determinism test: the full public set is run twice in the final Docker image, and the two submission files must be byte-identical.

## 12. Using the public leaderboard

### 12.1 What is allowed

The leaderboard returns one aggregate score per submission. Using that score to compare systems is the intended use. What the rules forbid is **labelling** public test data, manually or with models, to train or tune. Concretely:

- **Allowed:** submitting our system's outputs and using the scores to choose between configurations, checkpoints and settings; looking at aggregate statistics of our own system's behaviour on public inputs (crash rate, schema rejections, guard triggers, how often it asks or abstains, prompt lengths, latency).
- **Not allowed:** writing down the correct answer for any public sample; asking any model to produce answers for public samples in order to train on them; training on public audio or transcripts; adapting the ASR to public audio.

### 12.2 Submission budget

About 5 submissions a day for about 20 days, roughly 100 in total. Default daily allocation:

| Slot | Use |
|------------|----------------------------------------------------------------------------------------|
| 1 | the current best system (regression check) |
| 2 to 4 | controlled experiments: one change at a time, each pre-registered with its expected effect on dev |
| 5 | reserve for a fix or a confirmation |

### 12.3 Avoiding overfitting to public

The private test has apps that public does not have. Two safeguards:

- **A "blind" track.** Until the final week, the main line of models is trained **without** the 11 public-only apps. Its public score then measures generalisation to unseen apps, which is what the private test demands. Decisions about architecture, prompts, guards and training recipes are made on this track. In the final week, the same recipe is retrained with the public apps included (a change of data only), because more environments help.
- **Agreement rule.** A change is accepted only if dev and public move in the same direction. A public gain below about 2 points that dev does not confirm is treated as noise. With 634 samples and per-sample scores between 0 and 1, the standard error of a difference between two systems is in the order of 1 to 2 points.

### 12.4 Choosing between System A and System B

1. Compare the two configurations and their cross pairs on the three local dev sets.
2. Submit the best two to the public leaderboard on the same day.
3. If they differ by less than the noise level, prefer the one with the better unseen-app score, then the faster one, since the tie-break favours lower time.

## 13. Runtime, packaging and reproducibility

### 13.1 Loading the split at run time

- The organisers mount the private test folder, with the same structure as `public_test`, at `/data`. The split name is read from the `*.jsonl` file name in `/data` (excluding `sample_submission.jsonl`). The catalog is `<split>_tools_catalog.json`.
- `ToolEnv(split, id, root)` expects the split folder inside `root`. We create a temporary folder that holds a symlink named after the split and pointing to `/data`, and pass that folder as `root`. The mounted data is never touched.
- `zaic_tools` is imported from `/data` (by putting `/data` first on `sys.path`), never from a copy in the image, so the private split's own rules (hash canon, free-text keys, live apps, new apps) apply.
- Our code never opens anything under `<split>_environment/`. Only `ToolEnv` does.
- The runtime never calls `env.get_state()`. The agent sees app data only through the results of its own tool calls, as the task statement requires. `get_state()` is used only by our offline scorer and data engine.

### 13.2 Docker image

- Base image: CUDA 12.x runtime compatible with Ampere, Python 3.11, pinned PyTorch, vLLM (or SGLang) and XGrammar.
- Model weights baked into the image. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. The image is tested with `--network none`.
- The entry point reads `/data` and writes `result/submission.jsonl`, plus per-sample logs (timings, ASR N-best, steps, guard events) that help explain any difference in a re-run. Paths will follow the organisers' Docker guideline when it is published.
- The rules require the image to contain **training code, inference code and data**: the repository, the data-engine outputs (synthetic data, generated apps) and the training scripts are included, except for the organisers' data, which we may not redistribute.

### 13.3 Time budget on the A30

The A30 is an Ampere GPU with about half the compute and memory bandwidth of an A100. Planned targets, to be replaced by measurements:

| Stage | Target on the A30 |
|-----------------------------------------------------------------|-----------------------------------|
| Model loading | once, at start-up |
| ASR of all turns of a sample (up to about 83 s of audio) | at most 3 s |
| Prompt prefill, with prefix caching across steps | at most 2 s |
| Decoding (a few short steps) | at most 8 s |
| Total per sample | at most 15 s; hard stop at about 25 s |

Colab has no A30. On an A100 we require at most about half of these targets, and we will try to rent an A30 for a few hours for the final check. If time is short, the fallbacks are, in order: no voting, 1-best ASR for history turns, shorter reasoning, and INT8 weights.

### 13.4 Reproducibility checklist

- Seeds fixed for Python, NumPy, PyTorch and the serving engine. Temperature 0 for every decision that is not voting, and fixed seeds for voting.
- One sample at a time through the LLM; deterministic or batch-invariant kernels where available.
- Pinned versions of every library, recorded in the image.
- Sorted iteration everywhere a set or a dictionary could change order (bias lists, schema rendering, ID index).
- Before each upload, two full runs on public in the final image, compared byte for byte.

## 14. Repository layout

```text
lifemate/
├── README.md
├── docs/proposal/        system_proposal.md, .tex, .pdf, figures, build script
├── configs/              system_a.yaml, system_b.yaml, sft.yaml, grpo.yaml,
│                         data_engine.yaml
├── lifemate/             runtime package (imported by training and Docker)
│   ├── io/               split detection, dataset reading, zaic_tools loader
│   ├── asr/              backend interface, qwen3_asr.py, phowhisper.py,
│   │                     biasing.py, normalize.py
│   ├── prompt/           schema_compact.py, calendar.py, history.py,
│   │                     budget.py, builder.py, id_index.py
│   ├── llm/              backend interface, vllm_backend.py, grammar.py,
│   │                     voting.py
│   ├── agent/            loop.py, internal_tools.py, actions.py
│   ├── guard/            checks.py, calibration.py
│   ├── scoring/          scorer.py, matching.py, taxonomy.py
│   └── runtime/          predict.py, watchdog.py, determinism.py, logging.py
├── data_engine/
│   ├── domains/          domain list and app specifications
│   ├── factory/          spec -> code + catalog entry; acceptance tests;
│   │                     trial agent
│   ├── apps/             accepted generated apps (code + catalog fragments)
│   ├── variants/         renaming adapters, paraphrases, distractors
│   ├── scenarios/        context sampler, state samplers, blueprints,
│   │                     execution check
│   ├── utterances/       spoken and written forms, regional lexicon
│   ├── crosscheck/       independent solver, deduplication, balancing
│   ├── audio/            TTS runners, augmentation, ASR caching
│   └── export/           SFT, RFT and GRPO datasets
├── training/
│   ├── asr/              fine-tuning scripts per ASR
│   ├── sft/              trajectory rendering, trainer config
│   ├── rft/              sampling and filtering
│   └── grpo/             environment wrapper, reward, trainer config
├── eval/                 dev-set builders, run_eval.py, reports, regression suite
├── docker/               Dockerfile, entry script, offline and determinism checks
├── notebooks/            Colab notebooks (ASR benchmark, SFT, GRPO, timing)
└── tests/                unit tests (scorer, guards, prompt budget, internal tools)
```

The organisers' data is not committed (`.gitignore`). It is mounted or downloaded locally, as their licence note requires.

## 15. Roadmap to 16 November

The work is organised in four large phases. Each phase ends at the point where GPU jobs (TTS, ASR fine-tuning, SFT, RFT, GRPO) have to run on Colab, so the code of a whole phase is written in one go.

**GRPO is part of the core plan**, because on-policy RL is the strongest known lever for generalising to unseen apps (Section 3.3). A strong SFT system by 4 November remains the safety net: if RL slips, the SFT or RFT system is what we ship.

| Phase | Dates | Code and data | GPU jobs (Colab) | Leaderboard use | Done when |
|--------------|---------|------------------------------------|--------------------|------------|----------------|
| 1. Foundation and full runtime | 27 to 30 Oct | repository; loader; exact scorer; guard calibration replay; the whole runtime (ASR backends, prompt builder, vLLM + XGrammar backend, agent loop, guards, internal tools, watchdog); dev sets; error taxonomy; Docker skeleton; tests | ASR benchmark on real train audio; zero-shot baselines of A and B; token counts per tokenizer | baselines of A and B | the full pipeline runs end to end on dev and public, on time |
| 2. Data engine and SFT v1 | 31 Oct to 4 Nov | the whole data engine (app factory, variants, dependency-graph blueprints, execution check, utterances, cross-check, ASR error bank, text-level noise); synthetic dataset v1; scripts for TTS, ASR caching, ASR fine-tuning and SFT | TTS audio; ASR fine-tuning; ASR caching; SFT v1 of A and B (blind track) | SFT v1 of A and B | SFT v1 beats the baselines on dev and public |
| 3. Scale, RFT and GRPO | 5 to 11 Nov | new domains at scale; error-driven generation; RFT, GRPO (call-level credit) and DPO-fallback scripts; ablations; weight averaging | RFT; GRPO; ablation runs | experiments on the blind track; choice of A or B | unseen-app dev clearly up and stable over two checkpoints |
| 4. Freeze and submit | 12 to 16 Nov | final data mix with public apps; retraining with the chosen recipe; final Docker image; offline, determinism and timing checks | final training; A30 timing check | confirmation of the image's output | **upload 1 (safety) by 14 Nov**, **upload 2 (final) by 16 Nov**, checksums verified |
| After freeze | 20 to 23 Nov | run the frozen image on private; submit | none | none | submitted before the deadline |

**Cut lines if we fall behind**, in order: replace GRPO by the DPO fallback (10.6b); drop voting; reduce new apps to about 100; keep 1-best ASR for history.

## 16. Risks and mitigations

| Risk | Impact | Mitigation |
|--------------------------------|----------------|----------------------------------------------------|
| Private apps differ strongly from anything seen | large score drop | app factory with diverse domains; renamed variants; unseen-app and public-app dev sets; blind track |
| Private `zaic_tools` changes rules (hash canon, free-text keys, live apps) | silent mismatches | load `zaic_tools` from `/data`; never re-implement hash rules in the runtime |
| Parameter count over the limit (vision encoder in Qwen3.5-4B, ASR size) | disqualification | measure exact counts of the loaded weights on day one; load the language model only |
| Hybrid architecture not supported by the serving engine on Ampere or by the training framework | blocks System A | check on day one; Qwen3-4B-Instruct-2507 as a drop-in fallback |
| A30 timing over budget | zeroed samples | budgets and watchdog; measure on an A100 with a 2x margin; rent an A30 for the final check |
| Non-determinism between runs | averaged score, lower trust | greedy decoding, one sample at a time, pinned versions, byte-identical double run |
| ASR errors on names and numbers | wrong arguments, hash failures | fine-tuning, biasing, N-best, entity-focused metrics |
| Synthetic data does not match real speech or real users | weaker transfer | real train upweighted; real-audio dev; voice cloning from train speakers; error-driven generation |
| Overfitting to the public leaderboard | private drop | blind track; agreement rule; pre-registered experiments |
| Colab sessions end mid-job | lost time | frequent checkpoints to Drive; resumable scripts |
| Terms of use of the teacher model for training other models | compliance | check the provider's terms before mass generation |
| Real test speech differs from TTS audio | ASR and LLM errors on real voices | real train audio and openly licensed real corpora first; text-level ASR noise from a real-audio error bank; real-audio dev set decides |
| Licences of external speech corpora | disqualification | use only corpora whose licences are verified (CC0, CC-BY first); record each source in the README |
| Reward hacking in GRPO (fewer calls, no asks) | lower F1 or wrong behaviour | official score as reward; monitoring of call and ask rates; KL tracking |
| Noise in gold (`contacts.search {}`, duplicates) | ceiling on F1 | learn the majority convention; accept the small loss |
| Docker size and the two-upload limit | failed submission | build the image early; upload a safety version by 14 Nov |
| Only 20 days | unfinished pipeline | cut lines (Section 15); SFT first |

## 17. Open questions

1. The organisers' Docker guideline: exact output path, base image, entry point.
2. The official tokenisation for fuzzy token-F1.
3. Exact parameter counts of the chosen checkpoints, as loaded.
4. Access to an A30 for final timing.
5. The teacher's terms of use regarding training other models.
6. TTS choice, after a listening test by a native speaker.
7. Whether private apps overlap with public apps. This does not change the plan, but it changes how much the final track gains from public apps.
8. Whether `sys.ask_missing_info` can name several parameters. All 217 train asks name exactly one, while the format example names two. We follow the train labels.
9. The exact licences of the Vietnamese speech corpora we may add (Section 5.6).

## References

1. Yao et al. ReAct: Synergizing Reasoning and Acting in Language Models. ICLR 2023. arXiv:2210.03629
2. Schick et al. Toolformer: Language Models Can Teach Themselves to Use Tools. NeurIPS 2023. arXiv:2302.04761
3. Qin et al. ToolLLM: Facilitating Large Language Models to Master 16000+ Real-world APIs. ICLR 2024. arXiv:2307.16789
4. Patil et al. Gorilla: Large Language Model Connected with Massive APIs. NeurIPS 2024. arXiv:2305.15334
5. Li et al. API-Bank: A Comprehensive Benchmark for Tool-Augmented LLMs. EMNLP 2023. arXiv:2304.08244
6. Trivedi et al. AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents. ACL 2024. arXiv:2407.18901
7. Yao et al. τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains. ICLR 2025. arXiv:2406.12045
8. Patil et al. The Berkeley Function Calling Leaderboard (BFCL). ICML 2025.
9. Ross et al. When2Call: When (not) to Call Tools. NAACL 2025.
10. Liu et al. ToolACE: Winning the Points of LLM Function Calling. ICLR 2025. arXiv:2409.00920
11. Lin et al. Hammer: Robust Function-Calling for On-Device Language Models via Function Masking. ICLR 2025. arXiv:2410.04587
12. Chen et al. Facilitating Multi-turn Function Calling via Compositional Instruction Tuning (BUTTON). ICLR 2025. arXiv:2410.12952
13. Prabhakar et al. APIGen-MT: Agentic Pipeline for Multi-Turn Data Generation via Simulated Agent-Human Interplay. NeurIPS 2025 (Datasets and Benchmarks). arXiv:2504.03601
14. EnvScaler: Scaling Tool-Interactive Environments for LLM Agents via Programmatic Synthesis. arXiv:2601.05808
15. AgentScaler: Towards General Agentic Intelligence via Environment Scaling. arXiv:2509.13311
16. Agent-World. arXiv:2604.18292
17. Shao et al. DeepSeekMath (GRPO). arXiv:2402.03300
18. DeepSeek-AI. DeepSeek-R1. Nature 2025. arXiv:2501.12948
19. Qian et al. ToolRL: Reward is All Tool Learning Needs. NeurIPS 2025. arXiv:2504.13958
20. Yu et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. arXiv:2503.14476
21. Zelikman et al. STaR: Bootstrapping Reasoning With Reasoning. NeurIPS 2022. arXiv:2203.14465
22. Agarwal et al. On-Policy Distillation of Language Models (GKD). ICLR 2024. arXiv:2306.13649
23. Sheng et al. HybridFlow: A Flexible and Efficient RLHF Framework (verl). EuroSys 2025. arXiv:2409.19256
24. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). ICML 2023. arXiv:2212.04356
25. Le et al. PhoWhisper: Automatic Speech Recognition for Vietnamese. ICLR 2024 Tiny Papers. arXiv:2406.02555
26. Qwen Team. Qwen3-ASR Technical Report. arXiv:2601.21337
27. Vietnamese ASR: A Revisit. Findings of EACL 2026.
28. Sun et al. Can Contextual Biasing Remain Effective with Whisper and GPT-2? arXiv:2309.09552
29. Chen et al. HyPoradise: An Open Baseline for Generative Speech Recognition with Large Language Models. NeurIPS 2023. arXiv:2309.15701
30. VoiceAgentBench. arXiv:2510.07978
31. From Text to Voice. arXiv:2605.15104
32. Park et al. SpecAugment. Interspeech 2019. arXiv:1904.08779
33. Gao et al. PAL: Program-aided Language Models. ICML 2023. arXiv:2211.10435
34. Wang et al. Executable Code Actions Elicit Better LLM Agents (CodeAct). ICML 2024. arXiv:2402.01030
35. Gou et al. CRITIC: Large Language Models Can Self-Correct with Tool-Interactive Critiquing. ICLR 2024. arXiv:2305.11738
36. Wang et al. Self-Consistency Improves Chain of Thought Reasoning. ICLR 2023. arXiv:2203.11171
37. Dong et al. XGrammar: Flexible and Efficient Structured Generation Engine. MLSys 2025. arXiv:2411.15100
38. Tam et al. Let Me Speak Freely? Format Restrictions and LLM Performance. EMNLP 2024 Industry. arXiv:2408.02442
39. Kwon et al. Efficient Memory Management for LLM Serving with PagedAttention (vLLM). SOSP 2023. arXiv:2309.06180
40. Zheng et al. SGLang: Efficient Execution of Structured Language Model Programs. NeurIPS 2024. arXiv:2312.07104
41. Kim et al. An LLM Compiler for Parallel Function Calling. ICML 2024. arXiv:2312.04511
42. Lu et al. ToolSandbox: A Stateful, Conversational, Interactive Evaluation Benchmark for LLM Tool Use Capabilities. NAACL 2025 (Findings). arXiv:2408.04682
43. BFCL Audio: an audio function-calling evaluation for large language models. ICML 2026.
44. Audio2Tool: Speak, Call, Act. A Dataset for Benchmarking Speech Tool Use. arXiv:2604.22821
45. Magnet: Multi-turn Tool-use Data Synthesis and Distillation via Graph Translation. ACL 2025. arXiv:2503.07826
46. Chen et al. Agent-FLAN: Designing Data and Methods of Effective Agent Tuning for Large Language Models. ACL 2024 (Findings). arXiv:2403.12881
47. Zhang et al. Nemotron-Research-Tool-N1: Exploring Tool-Using Language Models with Reinforced Reasoning. ICLR 2026. arXiv:2505.00024
48. Chu et al. SFT Memorizes, RL Generalizes: A Comparative Study of Foundation Model Post-training. ICML 2025. arXiv:2501.17161
49. Shenfeld et al. RL's Razor: Why Online Reinforcement Learning Forgets Less. ICLR 2026. arXiv:2509.04259
50. Reinforcing Multi-Turn Reasoning in LLM Agents via Turn-Level Reward Design and Credit Assignment (MT-GRPO). NeurIPS 2025. arXiv:2505.11821
51. Feng et al. Group-in-Group Policy Optimization for LLM Agent Training (GiGPO). NeurIPS 2025. arXiv:2505.10978
52. Wortsman et al. Robust Fine-Tuning of Zero-Shot Models (WiSE-FT). CVPR 2022. arXiv:2109.01903
53. Wortsman et al. Model Soups: Averaging Weights of Multiple Fine-tuned Models Improves Accuracy without Increasing Inference Time. ICML 2022. arXiv:2203.05482
54. Multi-Dialect Vietnamese: Task, Dataset, Baseline Models and Challenges (ViMD). EMNLP 2024. arXiv:2410.03458
55. Speak & Spell: LLM-Driven Controllable Phonetic Error Augmentation for Robust Dialogue State Tracking. arXiv:2409.06263
56. Leveraging Large Language Models for Exploiting ASR Uncertainty. arXiv:2309.04842
57. Contextual Biasing for LLM-Based ASR with Hotword Retrieval and Reinforcement Learning. arXiv:2512.21828
58. ThinkBrake: Mitigating Overthinking in Tool Reasoning. arXiv:2510.00546

## Appendix A. Worked example

Train sample `train_0001`. Context: current time `2026-11-28T07:10:00+07:00` (Saturday), user "Em Linh" in Đà Nẵng, 12 apps installed, no history.

Request (`audio_text`): "Nếu mai mưa thì dời chạy bộ muộn 1 tiếng, nhắn Sếp Dũng giờ mới; không mưa thì thôi."

| Step | Action | Result (abridged) | Guard |
|------|----------------------------------------------------|------------------------|------------------|
| 1 | `weather.get_forecast {"date": "2026-11-29"}`, with "mai" looked up in the calendar table | `rain: true, condition: "mưa rào"` | schema ok |
| 2 | `calendar.list_events {}` | `evt_01` "chạy bộ", 08:00 to 09:00 on 29 Nov; `evt_02` "đá bóng" | schema ok |
| 3 | `local.time {"base": "2026-11-29T08:00:00+07:00", "add_hours": 1}`, then the same for the end time | `09:00`, `10:00` | internal, not logged |
| 4 | `calendar.update_event {"event_id": "evt_01", "start": "2026-11-29T09:00:00+07:00", "end": "2026-11-29T10:00:00+07:00"}` | ok | `evt_01` observed in step 2 |
| 5 | `contacts.search {"query": "Sếp Dũng"}` | `c_08` "Sếp Dũng" | schema ok |
| 6 | `sms.send {"contact_id": "c_08", "content": "mai chạy bộ dời sang 09:00 nhé"}` | ok | `c_08` observed in step 5 |
| 7 | stop | | |

The logged calls are steps 1, 2, 4, 5 and 6. They equal the gold calls. Steps 4 and 6 produce the gold state, so the hash matches. The sample scores 1.0.

The example also shows two typical ways to lose points. If the ASR heard "Sếp Dũng" as "Sếp Dụng", the search would still find `c_08`, because search ignores diacritics, but the query argument would differ from gold. If the model had computed "muộn 1 tiếng" itself and written 10:00, the hash would fail and the sample would score 0.

Two contrasting samples:

- `train_0048`, "Ờ à, gọi cho Lan nhé.": `contacts.search {"query": "Lan"}` returns two contacts named Lan, so the agent calls `sys.ask_missing_info {"tool_name": "phone.call", "params": ["contact_id"]}` and stops.
- `train_0019`, "Chị ơi, giúp tôi đặt phòng khách sạn ở Đà Lạt với nhé." (only smart_home, alarm and weather installed): no app can book hotels, so the answer is `[]`.

## Appendix B. Prompt skeleton

```text
[SYSTEM]
You are LifeMate, an assistant that completes the user's spoken request
by calling tools. Rules:
- one action per step; IDs only from observed results;
- ISO datetimes with seconds and +07:00; dates YYYY-MM-DD; money as integers;
- read before write, but do not re-read what the history already shows;
- if a required value cannot be determined, call sys.ask_missing_info last;
- if no installed app fits the request, stop with no call.

[TOOLS]
<compact schemas of installed apps, sys.ask_missing_info, local.calc, local.time>

[CONTEXT]
Now: Thứ Bảy 2026-11-28 07:10 (+07:00), Asia/Ho_Chi_Minh.
Location: Đà Nẵng (16.0544, 108.2022).
User: Em Linh; home 88 Nguyễn Văn Linh, Hải Châu, Đà Nẵng;
      work Công viên phần mềm, Hải Châu, Đà Nẵng.

[CALENDAR]
2026-11-28 Thứ Bảy (hôm nay)
2026-11-29 Chủ Nhật (mai)
2026-11-30 Thứ Hai (mốt, tuần sau)
...

[HISTORY]
<user transcript / assistant text / tool calls and results, oldest first>

[REQUEST]
1. Nếu mai mưa thì dời chạy bộ muộn 1 tiếng, nhắn Sếp Dũng giờ mới;
   không mưa thì thôi.
2. <second hypothesis>
3. <third hypothesis>

[THIS TURN]
<calls, results, internal results and guard feedback so far>
```

## Appendix C. Glossary

| Term | Meaning |
|----------------------|------------------------------------------------------------------------------|
| Sample | one test item: final audio request, context, history, environment |
| Gold calls | the reference tool calls of a sample |
| Write call | a call that changes state; it decides the hash |
| Read call | a call that only reads; it affects F1, not the hash |
| Ask | `sys.ask_missing_info`, a meta call naming missing parameters |
| `x-ref` | marks an argument that must be an ID from app data |
| Fuzzy argument | free text scored by token-F1 > 0.6, excluded from the hash |
| N-best | the top N transcription hypotheses of the ASR |
| Guard | a deterministic check applied before `env.call` |
| Blind track | models trained without the public-only apps, to estimate private-test generalisation |
| Variant | a renamed and rewritten copy of an app, used to prevent memorisation |
