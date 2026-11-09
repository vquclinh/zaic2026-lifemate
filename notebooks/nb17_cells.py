# Round 17 cells, step 1a: an in-domain n-gram LM re-orders the recogniser's 3-best (lifemate/asr/ngram.py). Nothing
# is trained and the ASR is not run again: the transcript caches stay as they are, the rescorer only changes which
# hypothesis comes first (asr.lm in the config). The agent is grpo10_it12 with the 12 rules (what is submitted now).
# Run them in notebook 12 (its setup cells first: Drive, repo clone, data, pip install, cuDNN, config cell 7), on an
# H100 or an A100. One cell at a time, in order. Progress of the long steps: tail -f /content/runs/round17/run.log


# ===================================================================================================================
# CELL 1 · nb17_pull: the latest commit into the cloned repo
# ===================================================================================================================
import os, subprocess
REPO = '/content/zaic2026-lifemate'
git = lambda *a: subprocess.run(['git', '-C', REPO, *a], check=True, capture_output=True, text=True).stdout.strip()
print('before:', git('log', '--oneline', '-1'))
git('fetch', '-q', 'origin')
git('reset', '-q', '--hard', git('rev-parse', '--abbrev-ref', 'origin/HEAD'))
print('after: ', git('log', '--oneline', '-1'))
assert os.path.isfile(f'{REPO}/lifemate/asr/ngram.py') and os.path.isfile(f'{REPO}/scripts/lm_tune.py'), \
    'the round-17 commit is not on the remote yet'
print('ok: n-gram rescorer present')


# ===================================================================================================================
# CELL 2 · nb17_tune (CPU, ~1 min): alpha / beta / gamma chosen on train_fit_seen only (5-fold cross-fit of the LM);
#   dev and unseen are only reported. Corpus: the train references (final requests + user history turns) and the
#   28k round-15 TTS texts (scenario requests of the public / invented apps, dense numbers and names).
#   -> runs/round17/lm: params.json, corpus_eval.txt (no dev / unseen text), corpus_all.txt (all train: for the
#      test), report.md, changed_dev.txt, changed_unseen.txt
# ===================================================================================================================
R17 = f'{OUT_ROOT}/round17'
restore('round17'); os.makedirs(R17, exist_ok=True)
LOG = f'{R17}/run.log'
LM = f'{R17}/lm'
os.makedirs(f'{OUT_ROOT}/round15', exist_ok=True)
ensure_drive()   # only the text file (round15/ also holds GBs of TTS audio)
subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round15/tts_text.jsonl', f'{OUT_ROOT}/round15/'], check=True)
if not os.path.isfile(f'{LM}/params.json'):
    sh(f'python scripts/lm_tune.py --data /content/data/train --cache {ASR_CACHE} '
       f'--extra {OUT_ROOT}/round15/tts_text.jsonl --out {LM}', 'lm tune')
    sync('round17')
print(open(f'{LM}/report.md').read()[:3500])


# ===================================================================================================================
# CELL 3 · nb17_gate (H100 ~10-15 min): the agent again ONLY on the requests whose 1-best changes (the others get
#   the very same input, so the same answer), once with the recogniser's order (base) and once re-ordered (lm),
#   same code, same adapter, greedy. Change = (sum of lm - base scores) / size of the whole set, in points.
#   -> runs/round17/{dev,unseen}_{base,lm}, runs/round17/gate.md  -> SEND gate.md
# ===================================================================================================================
import json
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
LM_EVAL = [f'asr.lm.corpus={LM}/corpus_eval.txt', f'asr.lm.params={LM}/params.json']
SIZE = {'dev': 232, 'unseen': 142}
gate = ['# Round 17 gate: n-gram rescoring of the 3-best (it12, 12 rules)', '',
        '| set | changed requests | base (their mean) | lm (their mean) | better | worse | change on the set (points) |',
        '|---|---|---|---|---|---|---|']
delta, rows = {}, []
for key in ('dev', 'unseen'):
    ids = f'{LM}/changed_{key}.txt'
    n = sum(1 for x in open(ids) if x.strip())
    sc = {}
    for name, extra in (('base', IT12), ('lm', IT12 + LM_EVAL)):
        out = f'{R17}/{key}_{name}'
        if not os.path.isfile(f'{out}/report.md'):
            sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {ids} --out {out} '
               f'--asr-cache {ASR_CACHE} --set {flags(NO_LIMIT + extra)}', f'eval {key} {name}')
            sync('round17')
        sc[name] = {r['id']: r['score'] for r in map(json.loads, open(f'{out}/scores.jsonl'))}
    d = [sc['lm'][i] - sc['base'][i] for i in sc['base']]
    delta[key] = 100 * sum(d) / SIZE[key]
    gate.append(f"| {key} | {n} | {sum(sc['base'].values()) / n:.3f} | {sum(sc['lm'].values()) / n:.3f} | "
                f"{sum(x > 0 for x in d)} | {sum(x < 0 for x in d)} | {delta[key]:+.2f} |")
    rows += [f'- {key} {i}: {sc["base"][i]:.2f} -> {sc["lm"][i]:.2f}' for i in sc['base'] if sc['lm'][i] != sc['base'][i]]
gate += ['', f"public estimate (0.43 dev + 0.57 unseen): {0.43 * delta['dev'] + 0.57 * delta['unseen']:+.2f} points",
         '', '## Requests whose score changed', ''] + rows
open(f'{R17}/gate.md', 'w').write('\n'.join(gate) + '\n')
sync('round17')
print('\n'.join(gate))
from google.colab import files; files.download(f'{R17}/gate.md')


# ===================================================================================================================
# CELL 4 · nb17_public: NOT RUN. The gate of cell 3 failed (09/11: 62 changed requests, 0 better, 5 worse; dev -1.44,
#   unseen -0.16, public estimate -0.71): the agent already reads through the recogniser's errors with the 3-best it
#   was trained on, so re-ordering only changes its input. Step 1 (1a and the 10-best 1b) is closed; kept for the record.
# (was: H100 ~20-40 min; only after the go from cell 3): the public-test file with the submission
#   settings (time limits on, 12 rules, the public transcript cache of notebook 03) and the LM of every train text
#   (corpus_all.txt). The log line "n-gram rescoring: the 1-best of N of 634 requests changed" says how many moved.
#   -> runs/submission/public_r17_lm.jsonl (never overwritten)
# ===================================================================================================================
restore('submission')
SUB = f'{OUT_ROOT}/submission'
assert os.path.isfile(f'{SUB}/public_asr_cache.jsonl'), 'submission/public_asr_cache.jsonl not found on Drive'
LM_TEST = [f'asr.lm.corpus={LM}/corpus_all.txt', f'asr.lm.params={LM}/params.json']
target = f'{SUB}/public_r17_lm.jsonl'
if not os.path.isfile(target):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {target} --set {flags(IT12 + LM_TEST)}', 'public lm')
print(sum(1 for _ in open(target)), 'lines in', target)
print(subprocess.run(f'grep "n-gram rescoring" {LOG} | tail -1', shell=True, capture_output=True, text=True).stdout)
sync('submission')
from google.colab import files; files.download(target)


# ###################################################################################################################
# STEP 2 (measure first): does the agent lose more on REAL recognition errors of new-app requests than on the synthetic
# errors its scenario training data had? The round-15 TTS voices read ~16k scenario requests (public-test apps,
# invented apps, round-3 hard templates) that no one has used for the agent. Cells 5-7 run on the current runtime
# (after cell 1 pulled this commit).
# ###################################################################################################################


# ===================================================================================================================
# CELL 5 · nb17_tts_set (CPU, ~15-30 min): step 2.0
#   1. the six round-15 scenario splits again (the very same commands and seeds 15 / 16 as nb15_tts_text_cell.py)
#   2. scripts/make_tts_text.py again with --origins: it must give BYTE FOR BYTE the tts_text.jsonl the voices read
#      (checked here), and it also writes which scenario sample and turn each row is
#   3. scripts/tts_eval_set.py: 200 random requests of tts_public_15 (the 11 public-test apps) and 200 of
#      tts_invented_15 whose FINAL request was recorded; their clips are copied out of the Drive shards
#   4. scripts/noisy_cache.py --final-text: the synthetic N-best of the same words (the error model of the training
#      data); history turns = the carrier's real transcripts
#   -> runs/round17/tts (tts_text.jsonl, origins.jsonl), runs/round17/tts_eval, runs/round17/synth15.tgz
# ===================================================================================================================
import filecmp, glob, shutil
from concurrent.futures import ThreadPoolExecutor
R17 = f'{OUT_ROOT}/round17'
restore('round17'); os.makedirs(R17, exist_ok=True)
LOG = f'{R17}/run.log'
SYN15 = '/content/synth15'
TT = f'{R17}/tts'; TE = f'{R17}/tts_eval'
os.makedirs(TT, exist_ok=True)
PUBLIC_TOOLS = next((p for p in (f'{DRIVE}/public_tools', '/content/data/public_test') if os.path.isdir(f'{p}/zaic_tools')), None)
assert PUBLIC_TOOLS, 'public_tools not found on Drive'
SETS15 = {'public': f'--set public --public-tools {PUBLIC_TOOLS}',
          'invented': '--set invented --exclude-apps clinic_booking school_portal traffic_fines',
          'hard': '--set hard'}
SPLITS15 = {f'tts_{s}_{seed}': (opts, seed) for seed in (15, 16) for s, opts in SETS15.items()}   # the round-15 order
if not os.path.isdir(f'{SYN15}/tts_public_15') and os.path.isfile(f'{R17}/synth15.tgz'):
    os.makedirs(SYN15, exist_ok=True); subprocess.run(['tar', 'xzf', f'{R17}/synth15.tgz', '-C', SYN15], check=True)


def make15(name):
    if os.path.isfile(f'{SYN15}/{name}_stats.json'):   # written last: the split is complete
        return name, 0
    shutil.rmtree(f'{SYN15}/{name}', ignore_errors=True)
    opts, seed = SPLITS15[name]
    r = subprocess.run(f'python scripts/make_scenarios.py --base /content/data/train --ids eval/splits/train_fit_seen.txt '
                       f'--holdout eval/splits/holdout_apps.txt {opts} --n 4500 --seed {seed} --disfluent 0.04 '
                       f'--out {SYN15} --name {name} > {R17}/text_{name}.log 2>&1', shell=True, cwd=REPO)
    return name, r.returncode


with ThreadPoolExecutor(max_workers=max(1, min(6, (os.cpu_count() or 2) - 1))) as pool:
    for name, code in pool.map(make15, SPLITS15):
        print(name, 'ok' if code == 0 else f'FAILED, see runs/round17/text_{name}.log')
        assert code == 0, f'scenario split {name} failed'
if not os.path.isfile(f'{R17}/synth15.tgz'):
    subprocess.run(f'tar czf {R17}/synth15.tgz -C {SYN15} ' + ' '.join(f'{n} {n}_stats.json' for n in SPLITS15
                   if os.path.exists(f'{SYN15}/{n}')), shell=True, check=True)
if not os.path.isfile(f'{TT}/origins.jsonl'):
    sh(f'python scripts/make_tts_text.py --data /content/data/train --synth {" ".join(f"{SYN15}/{n}" for n in SPLITS15)} '
       f'--synth-max 3000 --dense 12000 --central-share 0.3 --disfluent 0.04 --out {TT}/tts_text.jsonl '
       f'--origins {TT}/origins.jsonl', 'tts text again (with origins)')
ensure_drive()
subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round15/tts_text.jsonl', f'{OUT_ROOT}/round15/'], check=True)
same = filecmp.cmp(f'{TT}/tts_text.jsonl', f'{OUT_ROOT}/round15/tts_text.jsonl', shallow=False)
print('tts_text.jsonl identical to the one the voices read:', same)
assert same, 'NOT identical: the clips cannot be linked to their samples. Stop here and send runs/round17/run.log'
SHARDS = sorted(glob.glob(f'{DRIVE_RUNS}/round15/tts/shard_*.tar'))
assert SHARDS, 'no TTS shards on Drive (runs/round15/tts/shard_*.tar)'
if not os.path.isfile(f'{TE}/final_text.jsonl'):
    sh(f'python scripts/tts_eval_set.py --tts-text {TT}/tts_text.jsonl --origins {TT}/origins.jsonl --synth {SYN15} '
       f'--splits tts_public_15 tts_invented_15 --shards {" ".join(SHARDS)} --n 200 --out {TE}', 'tts eval set')
if not os.path.isfile(f'{TE}/cache_syn.jsonl'):
    sh(f'python scripts/noisy_cache.py --cache {ASR_CACHE} --base /content/data/train --ids eval/splits/train_fit_seen.txt '
       f'--split {SYN15}/tts_public_15 {SYN15}/tts_invented_15 --final-text {TE}/final_text.jsonl '
       f'--out {TE}/cache_syn.jsonl', 'synthetic noise of the same words')
sync('round17')
print(open(f'{TE}/report.md').read()[:3000])


# ===================================================================================================================
# CELL 6 · nb17_tts_asr (GPU, ~10-20 min): step 2.1. The 400 recordings through the recogniser of the submission
#   (PhoWhisper-large-ft, beam 5, 3-best, 10-term bias prompt) -> runs/round17/tts_eval/cache_real.jsonl, cache_text.jsonl
#   and wer.md (synthetic vs real WER of the same words)  -> SEND wer.md
# ===================================================================================================================
FT = '/content/models/PhoWhisper-large-ft'
if not os.path.isfile(f'{FT}/.download_complete'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{MODELS}/PhoWhisper-large-ft', '/content/models/'], check=True)
assert os.path.isfile(f'{FT}/.download_complete'), 'models/PhoWhisper-large-ft not found on Drive'
if not os.path.isfile(f'{TE}/wer.md'):
    sh(f'python scripts/tts_transcribe.py --config {CFG} --set-dir {TE} --synth {SYN15} '
       f'--base-cache {TE}/cache_syn.jsonl --out {TE}', 'transcribe the TTS set')
sync('round17')
print(open(f'{TE}/wer.md').read())
from google.colab import files; files.download(f'{TE}/wer.md')


# ===================================================================================================================
# CELL 7 · nb17_tts_gate (H100, ~45-60 min): step 2.2. it12 (12 rules, greedy, no time limit) on the 400 requests,
#   three times: text (perfect transcript of what was read), syn (the synthetic noise its training data had), real
#   (the recogniser on the recording). Same history, same everything else. loss = text - noisy, per set.
#   Decision: real loss clearly above syn loss (2+ points) = the agent never learned these real errors -> step 2.3
#   (train on the real N-best of the ~10k public / invented recordings). Otherwise step 2 stops here.
#   -> runs/round17/tts_<split>_<cond>/, runs/round17/tts_gate.md  -> SEND tts_gate.md
# ===================================================================================================================
import json
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
CONDS = ('text', 'syn', 'real')
res = {}
for split in ('tts_public_15', 'tts_invented_15'):
    for cond in CONDS:
        out = f'{R17}/{split}_{cond}'
        if not os.path.isfile(f'{out}/report.md'):
            sh(f'python eval/run_eval.py --data {SYN15}/{split} --config {CFG} --ids {TE}/{split}_ids.txt --out {out} '
               f'--asr-cache {TE}/cache_{cond}.jsonl --set {flags(NO_LIMIT + IT12)}', f'eval {split} {cond}')
            sync('round17')
        res[(split, cond)] = {r['id']: r['score'] for r in map(json.loads, open(f'{out}/scores.jsonl'))}
gate = ['# Round 17, step 2.2: it12 on recorded new-app requests (text / synthetic noise / real recogniser)', '',
        '| set | requests | text | syn | real | loss syn (points) | loss real (points) | real - syn | real worse than syn '
        '/ better |', '|---|---|---|---|---|---|---|---|---|']
for split in ('tts_public_15', 'tts_invented_15', 'both'):
    keys = ('tts_public_15', 'tts_invented_15') if split == 'both' else (split,)
    sc = {c: [v for k in keys for v in res[(k, c)].values()] for c in CONDS}
    ids = [(k, i) for k in keys for i in res[(k, 'text')]]
    n = len(ids)
    m = {c: 100 * sum(sc[c]) / n for c in CONDS}
    worse = sum(res[(k, 'real')][i] < res[(k, 'syn')][i] for k, i in ids)
    better = sum(res[(k, 'real')][i] > res[(k, 'syn')][i] for k, i in ids)
    gate.append(f"| {split} | {n} | {m['text']:.2f} | {m['syn']:.2f} | {m['real']:.2f} | {m['text'] - m['syn']:+.2f} | "
                f"{m['text'] - m['real']:+.2f} | {m['syn'] - m['real']:+.2f} | {worse} / {better} |")
gate += ['', '## Requests where real < syn (first 40)', '']
for k in ('tts_public_15', 'tts_invented_15'):
    for i, v in res[(k, 'real')].items():
        if v < res[(k, 'syn')][i] and len(gate) < 60:
            gate.append(f"- {k} {i}: text {res[(k, 'text')][i]:.2f}, syn {res[(k, 'syn')][i]:.2f}, real {v:.2f}")
open(f'{R17}/tts_gate.md', 'w').write('\n'.join(gate) + '\n')
sync('round17')
print('\n'.join(gate))
from google.colab import files; files.download(f'{R17}/tts_gate.md')
