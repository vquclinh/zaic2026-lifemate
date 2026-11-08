# Round 16 cells: "think then call" (thoughts + verified helpers on the decision steps of the SFT data), then a new
# SFT adapter from the base model (sftT) and a control on the very same rows without thoughts (sftC), measured on dev,
# unseen and the round-4 gate of eight never-trained apps against grpo10_it12, all with the 12 rules.
# Run them in notebook 12 (its setup cells first: Drive, repo clone, data, pip install, cuDNN, config cell 7), on an
# H100 (the teacher needs ~80 GB; training and evaluation run on the same runtime). One cell at a time, in order.
# Progress of every long step: tail -f /content/runs/round10/run.log


# ===================================================================================================================
# CELL 1 · nb16_pull: the latest commit into the cloned repo (only when no eval or training is running)
# ===================================================================================================================
import os, subprocess
REPO = '/content/zaic2026-lifemate'
git = lambda *a: subprocess.run(['git', '-C', REPO, *a], check=True, capture_output=True, text=True).stdout.strip()
print('before:', git('log', '--oneline', '-1'))
git('fetch', '-q', 'origin')
git('reset', '-q', '--hard', git('rev-parse', '--abbrev-ref', 'origin/HEAD'))
print('after: ', git('log', '--oneline', '-1'))
# every round-16 step runs as a script (sh), so the check reads the files instead of importing lifemate here
cfg = open(f'{REPO}/lifemate/config.py', encoding='utf-8').read()
assert '"event_end"' in cfg and os.path.isfile(f'{REPO}/lifemate/training/ask_pairs.py') \
    and os.path.isfile(f'{REPO}/scripts/audit_thoughts.py'), 'the round-16 commit is not on the remote yet'
print('ok: event_end rule, thoughts, ask twins and audit present')


# ===================================================================================================================
# CELL 2 · nb16_jobs (CPU work, ~10-20 min): the mixture that will be trained, and one teacher job per decision step
#   mixture = the sft2 data (real gold replays, 16 renamed worlds, round-2 scenarios of the public and invented apps)
#             + the round-3 hard requests of sft3, with the weights those runs used
# ===================================================================================================================
import json
R16 = f'{OUT_ROOT}/round16'
restore('round16'); os.makedirs(R16, exist_ok=True)
restore('sft')
os.makedirs(f'{OUT_ROOT}/round3', exist_ok=True)
ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round3/sft', f'{OUT_ROOT}/round3/'], check=True)
S2, S3 = f'{OUT_ROOT}/sft', f'{OUT_ROOT}/round3/sft'
MIX_T = ([f'{S2}/gold_asr_seen.jsonl:2', f'{S2}/gold_ref_seen.jsonl:1']
         + [f'{S2}/synth_w{w:02d}.jsonl:0.25' for w in range(16)]
         + [f'{S2}/{n}.jsonl:0.2' for n in ('scen_public2', 'scen_invented2')]
         + [f'{S2}/{p}_w{w:02d}.jsonl:0.04' for p in ('scenpub2', 'sceninv2') for w in range(1, 5)]
         + [f'{S3}/hard_train.jsonl:0.5'] + [f'{S3}/hardw_w{w:02d}.jsonl:0.2' for w in (1, 2)])
missing = [s.rsplit(':', 1)[0] for s in MIX_T if not os.path.isfile(s.rsplit(':', 1)[0])]
assert not missing, f'not found: {missing}'
TH = f'{R16}/thoughts2'   # v2 of the teacher prompt (rules + installed apps); v1 (thoughts/) is kept on Drive
if not os.path.isfile(f'{TH}/jobs_report.json'):
    sh(f'python scripts/thought_jobs.py --data {" ".join(MIX_T)} --out {TH}', 'thought jobs')
    sync('round16')
print(open(f'{TH}/jobs_report.json').read())


# ===================================================================================================================
# CELL 3 · nb16_teacher_pilot (H100): the teacher on 300 RANDOM jobs (the same 300 every time: seed 16), then
#   runs/round16/<TH>/pilot.md: counts (unusable answers, helpers proposed / verified against the action, thought
#   length, give-away words) + 25 random steps + 10 steps with a helper -> SEND pilot.md
#   THINK = True: Qwen3 thinking mode (reasons before answering; ~30-40 min for 300 jobs); pilot.md then also shows,
#   next to each thought, what the run without thinking wrote for the same job (when that run exists).
#   Teacher: Qwen3-32B in FP8 (Apache-2.0), only for building training data, never at inference. Downloaded to the
#   local disk only (33 GB; Hugging Face download again in a new runtime).
# ===================================================================================================================
THINK = True
TEACHER = '/content/models/Qwen3-32B-FP8'
if not os.path.isfile(f'{TEACHER}/.download_complete'):
    sh(f'python scripts/download_models.py --repos Qwen/Qwen3-32B-FP8 --out /content/models', 'download teacher')
PILOT_PLAIN, PILOT_THINK = f'{TH}/teacher_pilot.jsonl', f'{TH}/teacher_pilot_think.jsonl'
PILOT = PILOT_THINK if THINK else PILOT_PLAIN
sh(f'python scripts/teacher_thoughts.py --jobs {TH}/jobs.jsonl --out {PILOT} --model {TEACHER} --sample 300'
   + (' --thinking' if THINK else ''), 'teacher pilot')
other = PILOT_PLAIN if THINK and os.path.isfile(PILOT_PLAIN) else None
REPORT = f'{TH}/pilot_think.md' if THINK else f'{TH}/pilot.md'
sh(f'python scripts/thought_pilot.py --dir {TH} --answers {PILOT} --out {REPORT}'
   + (f' --compare {other}' if other else ''), 'pilot report')
sync('round16')
print(open(REPORT).read()[:6000])
from google.colab import files; files.download(REPORT)


# ===================================================================================================================
# CELL 4 · nb16_teacher_full (H100, ~3 h with THINK): every job; a stopped run continues where it stopped (run it again)
# ===================================================================================================================
FULL = f'{TH}/teacher.jsonl'
if not os.path.isfile(FULL) and os.path.isfile(PILOT):
    subprocess.run(['cp', PILOT, FULL], check=True)   # the pilot's answers are reused (same THINK setting)
sh(f'python scripts/teacher_thoughts.py --jobs {TH}/jobs.jsonl --out {FULL} --model {TEACHER}'
   + (' --thinking' if THINK else ''), 'teacher full')
sync('round16')
print(subprocess.run(f'tail -3 {LOG}', shell=True, capture_output=True, text=True).stdout)


# ===================================================================================================================
# CELL 4b · nb16_audit (CPU, a few minutes): automatic checks of every thought (numbers that are nowhere in the
#   prompt, stops without a reason, asks with nothing missing, writes that say ask, not English) -> SEND audit.md
#   (counts per kind and source + 40 flagged and 40 unflagged answers). Wait for the go before cell 5.
# ===================================================================================================================
AUDIT = f'{TH}/audit'
sh(f'python scripts/audit_thoughts.py --dir {TH} --out {AUDIT}', 'audit thoughts')
sync('round16')
print(open(f'{AUDIT}.md').read()[:4000])
from google.colab import files; files.download(f'{AUDIT}.md')


# ===================================================================================================================
# CELL 5 · nb16_apply_train (CPU ~10 min, then three trainings of ~3-5 h each on the H100)
#   sftT:   the mixture with thoughts and verified helpers (flagged thoughts of cell 4b left out: USE_DROP)
#   sftC:   the very same rows without them (control)
#   sftT2c: sftT + the counterfactual ask twins of step 2c (scripts/make_ask_pairs.py, from the sftT rows)
#   All three: a new adapter from the base model with the sft2 recipe (rank 32, lr 2e-4, one pass; the mixture is
#   already sampled, so weight 1). sftT - sftC is the effect of the thoughts, sftT2c - sftT the effect of the twins;
#   sftT - grpo10_it12 decides what is used (grpo10_it12 also has sft3, the soup and GRPO: +1.1 dev / +1.8 unseen
#   over sft2). Checkpoints go to Drive every 100 steps: run the cell again after a lost runtime and it continues.
# ===================================================================================================================
USE_DROP = True
TWINS_N = 1500
SFT_T, SFT_C = f'{R16}/sft_thought.jsonl', f'{R16}/sft_control.jsonl'
TWINS, SFT_T2C = f'{R16}/ask_twins.jsonl', f'{R16}/sft_thought_ask.jsonl'
if not (os.path.isfile(SFT_T) and os.path.isfile(SFT_C)):
    drop = f' --drop {AUDIT}_drop.txt' if USE_DROP and os.path.isfile(f'{AUDIT}_drop.txt') else ''
    sh(f'python scripts/apply_thoughts.py --dir {TH} --out {SFT_T} --control {SFT_C}{drop}', 'apply thoughts')
    sync('round16')
print(open(f'{TH}/apply_report.md').read())
if not os.path.isfile(SFT_T2C):
    sh(f'python scripts/make_ask_pairs.py --data {SFT_T} --n {TWINS_N} --out {TWINS}', 'ask twins')
    subprocess.run(f'cat {SFT_T} {TWINS} > {SFT_T2C}', shell=True, check=True)
    sync('round16')
print(open(f'{TWINS}.report.md').read()[:3000])
# Several sequences per forward pass (same loss and steps; the trainer checks it against one sequence per pass on
# the first step, and falls back if they differ). A run stopped earlier continues from its checkpoint with it.
MICRO = 32768
ORDER = (('sftT', SFT_T), ('sftT2c', SFT_T2C), ('sftC', SFT_C))   # the control last: sft2 can stand in for it
for NAME, DATA in ORDER:
    if not os.path.isfile(f'{ADAPTERS}/{NAME}/train_info.json'):
        sh(f'python scripts/train_lora.py --model {LLM} --data {DATA} --epochs 1 --out {ADAPTERS}/{NAME} '
           f'--resume-dir {DRIVE_RUNS}/resume/{NAME} --micro-tokens {MICRO}', f'train {NAME}')
        sync('adapters')
    print(NAME, open(f'{ADAPTERS}/{NAME}/train_info.json').read()[:600])


# ===================================================================================================================
# CELL 6 · nb16_eval (H100, ~1.5 h): on dev, unseen and the round-4 gate (320 requests of 8 apps no adapter was
#   trained on: the closest stand-in for the new apps of the private test), all with today's code and the 12 rules:
#     it12  = grpo10_it12 (what is submitted now), sftC = control, sftT = thoughts (grammar.thought=240),
#     sftT2c = thoughts + ask twins (when trained)
#   On dev / unseen it12 is not run again: the round-15 run (grpo10_it12, same code, 11 rules) is the first row, and
#   event_end (rule 12) adds 0 on dev and +0.53 on unseen (offline replay). On v4_gate it12 has no earlier run, so it
#   runs there. sft2 (CONTROL) only tells why sftT wins or loses; set CONTROL = False to skip it.
# ===================================================================================================================
THOUGHT = ['grammar.thought=240']
ensure_drive()
os.makedirs(f'{OUT_ROOT}/round15', exist_ok=True); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)
for run in ('dev_asr', 'unseen_asr'):   # only the two baseline runs (round15/ also holds GBs of TTS audio)
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round15/{run}', f'{OUT_ROOT}/round15/'], check=True)
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):   # only the gate set, not the whole round4 folder
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True)
    subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
EVAL16 = {'dev': ('/content/data/train', f'--ids {SETS["dev"]}', ASR_CACHE),
          'unseen': ('/content/data/train', f'--ids {SETS["unseen"]}', ASR_CACHE),
          'v4_gate': (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl')}
if not os.path.isfile(f'{ADAPTERS}/sftC/train_info.json') and not os.path.isfile(f'{ADAPTERS}/sft2/adapter_config.json'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/sft2', ADAPTERS + '/'], check=False)
MODELS16 = {'it12': adapter_flags(f'{ADAPTERS}/grpo10_it12'),
            'sft2': adapter_flags(f'{ADAPTERS}/sft2'),   # the stand-in control when sftC is not trained
            'sftC': adapter_flags(f'{ADAPTERS}/sftC'),
            'sftT': adapter_flags(f'{ADAPTERS}/sftT') + THOUGHT,
            'sftT2c': adapter_flags(f'{ADAPTERS}/sftT2c') + THOUGHT}
trained = lambda k: os.path.isfile(f'{ADAPTERS}/{k}/train_info.json')
MODELS16 = {k: v for k, v in MODELS16.items()
            if k == 'it12' or (k == 'sft2' and not trained('sftC')
                               and os.path.isfile(f'{ADAPTERS}/sft2/adapter_config.json')) or (k != 'sft2' and trained(k))}
CONTROL = True   # False: no sft2 run (it only explains a result; it is never submitted)
if not CONTROL:
    MODELS16.pop('sft2', None)
for key, (data, ids, cache) in EVAL16.items():
    runs = [f'{OUT_ROOT}/round15/{key}_asr'] if key in SETS else []
    for name, extra in MODELS16.items():
        if name == 'it12' and key in SETS:
            continue   # known: round15/<set>_asr is it12 with the same code, 11 rules (event_end: dev +0, unseen +0.53)
        out = f'{R16}/{key}_{name}'
        if not os.path.isfile(f'{out}/report.md'):
            sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
               f'--set {flags(NO_LIMIT + extra)}', f'eval {key} {name}')
            sync('round16')
        runs.append(out)
    subprocess.run(f'python eval/compare_runs.py {" ".join(runs)} --base {runs[0]} --out {R16}/cmp_{key}.md > /dev/null',
                   shell=True, check=True, cwd='/content/zaic2026-lifemate')
    print(f'## {key} (first row is the base)'); print(open(f'{R16}/cmp_{key}.md').read())
sync('round16')


# ===================================================================================================================
# CELL 7 · nb16_public (H100, ~20-40 min per adapter): the public-test file of the adapter(s) chosen from cell 6,
#   with the submission settings (time limits on, 12 rules, the public transcript cache of notebook 03). Each adapter
#   is copied to Drive runs/adapters/<name>; each file is runs/submission/public_r16_<name>.jsonl. Earlier files are
#   never overwritten. Set PICK after reading cell 6 (e.g. ['sftT2c'] or ['sftT2c', 'sftT']).
# ===================================================================================================================
PICK = []
assert PICK, 'set PICK to the adapter(s) chosen from the cell 6 tables'
THOUGHT = ['grammar.thought=240']           # adapters trained with thoughts are served with the thought field on
THOUGHT_NAMES = {'sftT', 'sftT2c'}
restore('submission')
SUB = f'{OUT_ROOT}/submission'
assert os.path.isfile(f'{SUB}/public_asr_cache.jsonl'), 'submission/public_asr_cache.jsonl not found on Drive'
for name in PICK:
    dest = f'{ADAPTERS}/{name}'
    assert os.path.isfile(f'{dest}/adapter_config.json'), f'{name} is not trained (cell 5)'
    ensure_drive()
    subprocess.run(['rsync', '-a', dest, f'{DRIVE_RUNS}/adapters/'], check=True)
    target = f'{SUB}/public_r16_{name}.jsonl'
    if not os.path.isfile(target):
        extra = adapter_flags(dest) + (THOUGHT if name in THOUGHT_NAMES else [])
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
           f'--asr-cache {SUB}/public_asr_cache.jsonl --out {target} --set {flags(extra)}', f'public {name}')
    print(sum(1 for _ in open(target)), 'lines in', target)
    sync('submission')
    from google.colab import files; files.download(target)
