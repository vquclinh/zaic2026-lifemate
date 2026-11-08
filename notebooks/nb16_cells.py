# Round 16 cells: "think then call" (thoughts + verified helpers on the decision steps of the SFT data), then a new
# SFT adapter from the base model, measured on dev and unseen against grpo10_it12 + rules.
# Run them in notebook 12 (its setup cells first: Drive, repo clone, data, pip install, cuDNN, config cell 7), on an
# H100 (the teacher needs ~80 GB; training and evaluation run on the same runtime). One cell at a time, in order.
# Progress of every long step: tail -f /content/runs/round10/run.log


# ===================================================================================================================
# CELL 1 · nb16_pull: the latest commit into the cloned repo (only when no eval or training is running)
# ===================================================================================================================
import importlib, os, subprocess, sys
REPO = '/content/zaic2026-lifemate'
git = lambda *a: subprocess.run(['git', '-C', REPO, *a], check=True, capture_output=True, text=True).stdout.strip()
print('before:', git('log', '--oneline', '-1'))
git('fetch', '-q', 'origin')
git('reset', '-q', '--hard', git('rev-parse', '--abbrev-ref', 'origin/HEAD'))
print('after: ', git('log', '--oneline', '-1'))
for m in [m for m in sys.modules if m == 'lifemate' or m.startswith('lifemate.')]:
    del sys.modules[m]
importlib.invalidate_caches()
from lifemate.config import DEFAULT_RULES
assert len(DEFAULT_RULES) == 12 and os.path.isfile(f'{REPO}/lifemate/training/thoughts.py'), \
    'the round-16 commit is not on the remote yet'
print('ok:', len(DEFAULT_RULES), 'rules, thoughts module present')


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
TH = f'{R16}/thoughts'
if not os.path.isfile(f'{TH}/jobs_report.json'):
    sh(f'python scripts/thought_jobs.py --data {" ".join(MIX_T)} --out {TH}', 'thought jobs')
    sync('round16')
print(open(f'{TH}/jobs_report.json').read())


# ===================================================================================================================
# CELL 3 · nb16_teacher_pilot (H100, ~15 min incl. the download): the teacher on 300 jobs, 25 of them printed to
#   runs/round16/thoughts/pilot.md -> SEND pilot.md BEFORE the full run (the thoughts are read by hand first)
#   Teacher: Qwen3-32B in FP8 (Apache-2.0), only for building training data, never at inference. Downloaded to the
#   local disk only (33 GB; not copied to Drive).
# ===================================================================================================================
import random
TEACHER = '/content/models/Qwen3-32B-FP8'
if not os.path.isfile(f'{TEACHER}/.download_complete'):
    sh(f'python scripts/download_models.py --repos Qwen/Qwen3-32B-FP8 --out /content/models', 'download teacher')
PILOT = f'{TH}/teacher_pilot.jsonl'
sh(f'python scripts/teacher_thoughts.py --jobs {TH}/jobs.jsonl --out {PILOT} --model {TEACHER} --limit 300',
   'teacher pilot')
jobs = {json.loads(l)['key']: json.loads(l) for l in open(f'{TH}/jobs.jsonl')}
answers = [json.loads(l) for l in open(PILOT)]
random.Random(16).shuffle(answers)
lines = ['# Teacher pilot', '', f"{len(answers)} answers, {sum(1 for a in answers if not a.get('thought'))} unusable", '']
for a in answers[:25]:
    user = jobs[a['key']]['messages'][1]['content']
    lines += [f"## {a['kind']}", '```', user[user.index('# History'):][:2500], '```',
              f"- thought: {a.get('thought')}", f"- helper: {json.dumps(a.get('helper'), ensure_ascii=False)}", '']
open(f'{TH}/pilot.md', 'w').write('\n'.join(lines))
sync('round16')
print('\n'.join(lines[:60]))
from google.colab import files; files.download(f'{TH}/pilot.md')


# ===================================================================================================================
# CELL 4 · nb16_teacher_full (H100, ~1.5-3 h): every job; a stopped run continues where it stopped (run it again)
# ===================================================================================================================
FULL = f'{TH}/teacher.jsonl'
if not os.path.isfile(FULL) and os.path.isfile(PILOT):
    subprocess.run(['cp', PILOT, FULL], check=True)   # the pilot's answers are reused
sh(f'python scripts/teacher_thoughts.py --jobs {TH}/jobs.jsonl --out {FULL} --model {TEACHER}', 'teacher full')
sync('round16')
print(subprocess.run(f'tail -3 {LOG}', shell=True, capture_output=True, text=True).stdout)


# ===================================================================================================================
# CELL 5 · nb16_apply_train (CPU ~10 min, then training ~3-5 h on the H100): thoughts into the mixture, then SFT of a
#   new adapter from the base model (the sft2 recipe: rank 32, lr 2e-4, one pass; the mixture is already sampled, so
#   weight 1). Checkpoints go to Drive every 100 steps: run the cell again after a lost runtime and it continues.
# ===================================================================================================================
SFT_T = f'{R16}/sft_thought.jsonl'
if not os.path.isfile(SFT_T):
    sh(f'python scripts/apply_thoughts.py --dir {TH} --out {SFT_T}', 'apply thoughts')
    sync('round16')
print(open(f'{TH}/apply_report.md').read())
NAME = 'sftT'
if not os.path.isfile(f'{ADAPTERS}/{NAME}/train_info.json'):
    sh(f'python scripts/train_lora.py --model {LLM} --data {SFT_T} --epochs 1 --out {ADAPTERS}/{NAME} '
       f'--resume-dir {DRIVE_RUNS}/resume/{NAME}', f'train {NAME}')
    sync('adapters')
print(open(f'{ADAPTERS}/{NAME}/train_info.json').read()[:600])


# ===================================================================================================================
# CELL 6 · nb16_eval (H100, ~30 min): sftT (+ the 12 default rules, thought field on) on dev and unseen, against
#   grpo10_it12 + 11 rules (round 15 dev_asr / unseen_asr: same transcripts, same config). Note: event_end (rule 12)
#   alone is worth +0.53 on unseen and 0 on dev (offline replay), so compare unseen with that in mind.
# ===================================================================================================================
THOUGHT = ['grammar.thought=240']
os.makedirs(f'{OUT_ROOT}/round15', exist_ok=True)
ensure_drive()
for run in ('dev_asr', 'unseen_asr'):   # only the two baseline runs (round15/ also holds GBs of TTS audio)
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round15/{run}', f'{OUT_ROOT}/round15/'], check=True)
for key, ids in SETS.items():
    out = f'{R16}/{key}_sftT'
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {ids} --out {out} '
           f'--asr-cache {ASR_CACHE} --set {flags(NO_LIMIT + adapter_flags(f"{ADAPTERS}/{NAME}") + THOUGHT)}',
           f'eval {key} sftT')
        sync('round16')
    base = f'{OUT_ROOT}/round15/{key}_asr'
    subprocess.run(f'python eval/compare_runs.py {base} {out} --base {base} --out {R16}/cmp_{key}.md > /dev/null',
                   shell=True, check=True, cwd='/content/zaic2026-lifemate')
    print(f'## {key}: grpo10_it12 + rules (first row) vs sftT'); print(open(f'{R16}/cmp_{key}.md').read())
sync('round16')
