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


# ###################################################################################################################
# STEP 2.3 (cell 7 passed on 09/11: same WER 9.4%, synthetic noise costs it12 0.5 points, real recognition 18.1;
#   93 requests worse with the real N-best, 5 better): the agent learns the real errors. Every recorded FINAL request
#   of the six round-15 scenario splits (public-test apps, invented apps, round-3 hard templates), except the 400 of
#   the measuring set (they stay the test of this step), gets the real 3-best of the submission's recogniser; the gold
#   calls are replayed on it (scripts/build_sft.py); training continues from grpo10_it12 (the sft3 recipe: lr 1e-4,
#   one pass, a third of replay of the data it12 was made from), then soups with it12 (round 7: soup70 +0.6 / +2.2).
# ###################################################################################################################


# ===================================================================================================================
# CELL 8 · nb17_train_set (CPU, ~15-30 min): the training requests, their clips (local disk only, /content/tts_train_clips:
#   a lost runtime extracts them again) and the carrier history of each (scripts/noisy_cache.py --final-text).
#   Prints how many requests and the expected recognition time  -> SEND the printed lines
# ===================================================================================================================
import json, glob
TR = f'{R17}/tts_train'
CLIPS = '/content/tts_train_clips'
ALL15 = list(SPLITS15)   # all six; [n for n in SPLITS15 if 'hard' not in n] keeps only the public / invented apps (~2/3)
SHARDS = sorted(glob.glob(f'{DRIVE_RUNS}/round15/tts/shard_*.tar'))
first_clip = None
if os.path.isfile(f'{TR}/final_text.jsonl'):
    first_clip = json.loads(open(f'{TR}/final_text.jsonl').readline())['clip']
if first_clip is None or not os.path.isfile(first_clip):
    sh(f'python scripts/tts_eval_set.py --tts-text {TT}/tts_text.jsonl --origins {TT}/origins.jsonl --synth {SYN15} '
       f'--splits {" ".join(ALL15)} --shards {" ".join(SHARDS)} --n 0 '
       f'--exclude {TE}/tts_public_15_ids.txt {TE}/tts_invented_15_ids.txt --out {TR} --clips-dir {CLIPS}',
       'tts training set')
if not os.path.isfile(f'{TR}/cache_syn.jsonl'):
    sh(f'python scripts/noisy_cache.py --cache {ASR_CACHE} --base /content/data/train --ids eval/splits/train_fit_seen.txt '
       f'--split {" ".join(f"{SYN15}/{n}" for n in ALL15)} --final-text {TR}/final_text.jsonl '
       f'--out {TR}/cache_syn.jsonl', 'carrier histories of the training set')
sync('round17')
print(open(f'{TR}/report.md').read().split('regions')[0])
n_train = sum(1 for _ in open(f'{TR}/final_text.jsonl'))
sec = [json.loads(l)['seconds'] for l in open(f'{TE}/cache_real.jsonl')]
print(f'{n_train} training requests; recognition ~{n_train * sum(sec) / len(sec) / 3600:.1f} h on this GPU '
      f'({sum(sec) / len(sec):.2f} s per request in cell 6)')


# ===================================================================================================================
# CELL 9 · nb17_train_asr (GPU, the time printed by cell 8): the real 3-best of every training request. A copy goes to
#   Drive every 200 requests (runs/resume/tts_train_cache_real.jsonl): after a lost runtime (or on another account
#   with the same Drive folder) run the notebook-12 setup cells, then cells 1, 5 (fast: everything is on Drive), 8 and
#   this one again and it continues. Progress: tail -f /content/runs/round17/run.log
# ===================================================================================================================
# the copy lives outside round17/ (sync('round17') must never write an older copy over it)
MIRROR = f'{DRIVE_RUNS}/resume/tts_train_cache_real.jsonl'
ensure_drive(); os.makedirs(f'{DRIVE_RUNS}/resume', exist_ok=True)
if not os.path.isfile(f'{TR}/wer.md'):
    sh(f'python scripts/tts_transcribe.py --config {CFG} --set-dir {TR} --synth {SYN15} '
       f'--base-cache {TR}/cache_syn.jsonl --out {TR} --mirror {MIRROR}', 'transcribe the training set')
sync('round17')
print(open(f'{TR}/wer.md').read()[:1200])


# ===================================================================================================================
# CELL 10 · nb17_train_sft (CPU, ~30-60 min): the gold calls replayed on the real 3-best of each training request
#   (one trajectory per request; a replay that does not reach the gold state is dropped)  -> runs/round17/sft/real_<split>.jsonl
# ===================================================================================================================
SFT17 = f'{R17}/sft'
os.makedirs(SFT17, exist_ok=True)
for name in ALL15:
    out = f'{SFT17}/real_{name}.jsonl'
    if not os.path.isfile(out):
        sh(f'python scripts/build_sft.py --data {SYN15}/{name} --config {CFG} --ids {TR}/{name}_ids.txt '
           f'--cache {TR}/cache_real.jsonl --tokenizer {LLM} --out {out} --set {flags()}', f'sft rows {name}')
        sync('round17')
    print(name, sum(1 for _ in open(out)), 'trajectories')


# ===================================================================================================================
# CELL 11 · nb17_train (H100, ~3-5 h): sftR = grpo10_it12 trained one more pass on the new trajectories + a replay of
#   the mixture it12 comes from (sft2 data + the round-3 hard data, same relative weights), the replay being a third of
#   the whole (as sft3). lr 1e-4. Checkpoints on Drive every 100 steps: run the cell again after a lost runtime.
# ===================================================================================================================
REPLAY_SHARE = 1 / 3
S2, S3 = f'{OUT_ROOT}/sft', f'{OUT_ROOT}/round3/sft'
restore('sft')
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round3', exist_ok=True)
subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round3/sft', f'{OUT_ROOT}/round3/'], check=True)
MIX_IT12 = ([(f'{S2}/gold_asr_seen.jsonl', 2), (f'{S2}/gold_ref_seen.jsonl', 1)]
            + [(f'{S2}/synth_w{w:02d}.jsonl', 0.25) for w in range(16)]
            + [(f'{S2}/{n}.jsonl', 0.2) for n in ('scen_public2', 'scen_invented2')]
            + [(f'{S2}/{p}_w{w:02d}.jsonl', 0.04) for p in ('scenpub2', 'sceninv2') for w in range(1, 5)]
            + [(f'{S3}/hard_train.jsonl', 0.5)] + [(f'{S3}/hardw_w{w:02d}.jsonl', 0.2) for w in (1, 2)])
missing = [p for p, _ in MIX_IT12 if not os.path.isfile(p)]
assert not missing, f'not found: {missing}'
rows_of = lambda p: sum(1 for _ in open(p))
NEW = [f'{SFT17}/real_{n}.jsonl' for n in ALL15]
n_new = sum(rows_of(p) for p in NEW)
n_mix = sum(rows_of(p) * w for p, w in MIX_IT12)
scale = REPLAY_SHARE / (1 - REPLAY_SHARE) * n_new / n_mix
DATA17 = NEW + [f'{p}:{w * scale:.4f}' for p, w in MIX_IT12]
print(f'new {n_new} + replay {n_mix * scale:.0f} trajectories (replay {REPLAY_SHARE:.0%}; scale {scale:.3f} of the it12 mixture)')
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
for name in ('sftR', 'soupR70', 'soupR50'):   # finished on another runtime or account: take it from Drive
    if not os.path.isdir(f'{ADAPTERS}/{name}') and os.path.isfile(f'{DRIVE_RUNS}/adapters/{name}/adapter_config.json'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{name}', ADAPTERS + '/'], check=True)
if not os.path.isfile(f'{ADAPTERS}/sftR/train_info.json'):
    sh('python -m pytest -q -p no:cacheprovider tests/test_init_adapter.py', 'init-adapter check')
    # a stopped run continues from runs/resume/sftR (checkpoint every 100 steps), on this account or another one
    sh(f'python scripts/train_lora.py --model {LLM} --data {" ".join(DATA17)} --epochs 1 --lr 1e-4 '
       f'--init-adapter {ADAPTERS}/grpo10_it12 --out {ADAPTERS}/sftR --resume-dir {DRIVE_RUNS}/resume/sftR', 'train sftR')
    sync('adapters')
print(open(f'{ADAPTERS}/sftR/train_info.json').read()[:800])


# ===================================================================================================================
# CELL 12 · nb17_eval (H100, ~1.5 h): it12, sftR and two soups (soupR70 = 0.7 it12 + 0.3 sftR, soupR50 = half each,
#   exact: scripts/soup_adapters.py) on: the measuring set with the real recogniser (meas_public, meas_invented: never
#   trained on), dev, unseen (real speech, the public estimate 0.43 dev + 0.57 unseen) and the round-4 gate of 8 apps
#   no adapter was trained on (v4_gate). 12 rules, greedy, no time limit.  -> runs/round17/eval.md  -> SEND eval.md
# ===================================================================================================================
R17 = f'{OUT_ROOT}/round17'; SYN15 = '/content/synth15'; TE = f'{R17}/tts_eval'   # as cell 5, for a fresh runtime
restore('round17')
if not os.path.isdir(f'{SYN15}/tts_public_15'):
    os.makedirs(SYN15, exist_ok=True); subprocess.run(['tar', 'xzf', f'{R17}/synth15.tgz', '-C', SYN15], check=True)
for name in ('sftR', 'soupR70', 'soupR50'):
    if not os.path.isdir(f'{ADAPTERS}/{name}') and os.path.isfile(f'{DRIVE_RUNS}/adapters/{name}/adapter_config.json'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{name}', ADAPTERS + '/'], check=True)
assert os.path.isfile(f'{ADAPTERS}/sftR/train_info.json'), 'sftR is not trained yet (cell 11)'
for a in (0.7, 0.5):
    name = f'soupR{int(a * 100)}'
    if not os.path.isfile(f'{ADAPTERS}/{name}/soup_info.json'):
        sh(f'python scripts/soup_adapters.py --adapters {ADAPTERS}/grpo10_it12 {ADAPTERS}/sftR --weights {a} {1 - a:.1f} '
           f'--out {ADAPTERS}/{name}', f'soup {name}')
        sync('adapters')
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True)
    subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
EVAL17 = {'meas_public': (f'{SYN15}/tts_public_15', f'--ids {TE}/tts_public_15_ids.txt', f'{TE}/cache_real.jsonl'),
          'meas_invented': (f'{SYN15}/tts_invented_15', f'--ids {TE}/tts_invented_15_ids.txt', f'{TE}/cache_real.jsonl'),
          'dev': ('/content/data/train', f'--ids {SETS["dev"]}', ASR_CACHE),
          'unseen': ('/content/data/train', f'--ids {SETS["unseen"]}', ASR_CACHE),
          'v4_gate': (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl')}
MODELS17 = {k: adapter_flags(f'{ADAPTERS}/{f}') for k, f in
            (('it12', 'grpo10_it12'), ('sftR', 'sftR'), ('soupR70', 'soupR70'), ('soupR50', 'soupR50'))}
KNOWN = {('meas_public', 'it12'): f'{R17}/tts_public_15_real', ('meas_invented', 'it12'): f'{R17}/tts_invented_15_real'}
score = {}
for key, (data, ids, cache) in EVAL17.items():
    runs = []
    for name, extra in MODELS17.items():
        out = KNOWN.get((key, name), f'{R17}/{key}_{name}')
        if not os.path.isfile(f'{out}/report.md'):
            sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
               f'--set {flags(NO_LIMIT + extra)}', f'eval {key} {name}')
            sync('round17')
        runs.append(out)
        rows = [json.loads(l) for l in open(f'{out}/scores.jsonl')]
        score[(key, name)] = 100 * sum(r['score'] for r in rows) / len(rows)
    subprocess.run(f'python eval/compare_runs.py {" ".join(runs)} --base {runs[0]} --out {R17}/cmp17_{key}.md > /dev/null',
                   shell=True, check=True, cwd=REPO)
lines = ['# Round 17, step 2.3: it12 vs sftR and its soups', '',
         '| model | meas_public | meas_invented | dev | unseen | v4_gate | public estimate | vs it12 |',
         '|---|---|---|---|---|---|---|---|']
est = {m: 0.43 * score[('dev', m)] + 0.57 * score[('unseen', m)] for m in MODELS17}
for m in MODELS17:
    lines.append(f'| {m} | ' + ' | '.join(f"{score[(k, m)]:.2f}" for k in EVAL17) +
                 f" | {est[m]:.2f} | {est[m] - est['it12']:+.2f} |")
for key in EVAL17:
    lines += ['', f'## {key} (first row is it12)', open(f'{R17}/cmp17_{key}.md').read()]
open(f'{R17}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync('round17')
print('\n'.join(lines[:9]))
from google.colab import files; files.download(f'{R17}/eval.md')


# ===================================================================================================================
# CELL 13 · nb17_public (H100, ~20-40 min per model; after the go on cell 12): the public-test file of PICK with the
#   submission settings (time limits on, 12 rules, the public transcript cache) -> runs/submission/public_r17_<name>.jsonl
# ===================================================================================================================
PICK = []   # e.g. ['soupR70'] after reading eval.md
assert PICK, 'set PICK from the cell 12 table'
restore('submission')
SUB = f'{OUT_ROOT}/submission'
assert os.path.isfile(f'{SUB}/public_asr_cache.jsonl'), 'submission/public_asr_cache.jsonl not found on Drive'
for name in PICK:
    ensure_drive(); subprocess.run(['rsync', '-a', f'{ADAPTERS}/{name}', f'{DRIVE_RUNS}/adapters/'], check=True)
    target = f'{SUB}/public_r17_{name}.jsonl'
    if not os.path.isfile(target):
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
           f'--asr-cache {SUB}/public_asr_cache.jsonl --out {target} --set {flags(adapter_flags(f"{ADAPTERS}/{name}"))}',
           f'public {name}')
    print(sum(1 for _ in open(target)), 'lines in', target)
    sync('submission')
    from google.colab import files; files.download(target)


# ===================================================================================================================
# CELL 14 · nb17_rules_patch (any GPU that runs the agent, ~5-10 min; NOT on the runtime while cell 11 trains): the
#   round-17 rules that need the model to decide again (wallet_branch: after the bill is paid, the follow-up of the
#   other branch is blocked and the model told which branch the payment took) on the requests where they fire,
#   with it12 and the submission settings; their lines replace those of BASE (the 69.17 file, days_hours included).
#   Also the 2 dev requests where it fires (score 0 with it12 r14), as a check.
#   -> runs/submission/public_r17_rules.jsonl  -> SEND the printed table, then submit the file
# ===================================================================================================================
import json
# round 2 (09/11 12:10): meeting_no_join, known_email and threshold_hint -> public 68.98 (-0.51): threshold_hint then
#   blocked ANY first write and the model stopped on 6 requests it had right. Fixed (only a write of the case that does
#   not hold is blocked); public_r17_rules3.jsonl = 69.49 + the 4 requests the fixed rules change (built offline). BASE = the 69.49 file (public_r17_rules.jsonl, made by the
#   first run of this cell: days_hours + wallet_branch). Round 1 was BASE public_it12_r14_eventend_days.jsonl,
#   PUBLIC_IDS public_0038 public_0110, DEV_IDS train_0203 train_0236, OUT public_r17_rules.jsonl.
BASE = f'{OUT_ROOT}/submission/public_r17_rules.jsonl'
PUBLIC_IDS = ['public_0301',                    # known_email
              # threshold_hint (the rule fires on these 14; the answer was the wrong case on 0068 0419 0470 0546 0575)
              'public_0044', 'public_0068', 'public_0109', 'public_0111', 'public_0125', 'public_0161', 'public_0395',
              'public_0419', 'public_0470', 'public_0497', 'public_0546', 'public_0571', 'public_0575', 'public_0627']
DEV_IDS = ['train_0516', 'train_0539', 'train_0801', 'train_0472', 'train_0203', 'train_0236',   # score 0 with it12 r14
           'train_0272', 'train_1184']           # threshold_hint: 0272 took the wrong case, 1184 the right one
OUT_NAME = 'public_r17_rules2.jsonl'
restore('submission'); restore('round17'); os.makedirs(R17, exist_ok=True)
assert os.path.isfile(BASE), f'{BASE} not found on Drive (runs/submission/)'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
open(f'{R17}/rules_public_ids.txt', 'w').write('\n'.join(PUBLIC_IDS) + '\n')
open(f'{R17}/rules_dev_ids.txt', 'w').write('\n'.join(DEV_IDS) + '\n')
part = f'{R17}/public_rules_part_{OUT_NAME}'
import shutil; shutil.rmtree(f'{R17}/dev_rules', ignore_errors=True)
sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --ids {R17}/rules_public_ids.txt '
   f'--asr-cache {OUT_ROOT}/submission/public_asr_cache.jsonl --out {part} --set {flags(IT12)} '
   f'runtime.log_dir={R17}/public_rules_logs', 'public rules part')
sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {R17}/rules_dev_ids.txt '
   f'--out {R17}/dev_rules --asr-cache {ASR_CACHE} --set {flags(NO_LIMIT + IT12)}', 'dev rules check')
new = {r['id']: r for r in map(json.loads, open(part))}
base = [json.loads(l) for l in open(BASE)]
out = f'{OUT_ROOT}/submission/{OUT_NAME}'
with open(out, 'w') as f:
    for r in base:
        f.write(json.dumps(new.get(r['id'], r), ensure_ascii=False) + '\n')
old = {r['id']: r for r in base}
for i in PUBLIC_IDS:
    log = json.load(open(f'{R17}/public_rules_logs/{i}.json'))
    print(i, 'rules fired:', [s.get('rule', {}).get('rule') for s in log['trace']['steps'] if s.get('rule')],
          '' if old[i]['state_hash'] != new[i]['state_hash'] else '(same state as before)')
    print('   before:', [(c['name'], c.get('arguments')) for c in old[i]['tool_calls'] if '.get' not in c['name']
                         and 'list' not in c['name'] and 'search' not in c['name']])
    print('   after: ', [(c['name'], c.get('arguments')) for c in new[i]['tool_calls'] if '.get' not in c['name']
                         and 'list' not in c['name'] and 'search' not in c['name']])
print(open(f'{R17}/dev_rules/report.md').read()[:600])
print(sum(1 for _ in open(out)), 'lines in', out)
sync('round17'); sync('submission')
from google.colab import files; files.download(out)


# ===================================================================================================================
# CELL 15 · nb17_rules18 (any GPU that runs the agent, ~5-10 min; NOT on the runtime while another cell trains): the
#   round-18 rules (weather_pick + "cứ để", failed_relist, capacity_check, already_done, checkout_empty; on by
#   default) on the public requests where they fire, with it12 and the submission settings; their lines replace
#   those of BASE (the 69.61 file). Also the 2 dev / unseen requests where weather_pick fires (score 0 with it12
#   r15), as a check.
#   -> runs/submission/public_r18_rules5.jsonl  -> SEND the printed output, then submit the file
# ===================================================================================================================
import json, shutil
R17 = f'{OUT_ROOT}/round17'   # also set by cell 2; here so this cell runs right after the setup + cell 1
BASE = f'{OUT_ROOT}/submission/public_r17_rules3.jsonl'
PUBLIC_IDS = ['public_0102',                                                                  # "cứ để" branch
              'public_0429', 'public_0477', 'public_0502', 'public_0530', 'public_0665', 'public_0674',  # failed_relist
              'public_0346', 'public_0492', 'public_0509', 'public_0520', 'public_0601',                # capacity_check
              'public_0428', 'public_0198']                                     # already_done, checkout_empty
DEV_IDS = ['train_1340', 'train_1646']   # weather_pick
OUT_NAME = 'public_r18_rules5.jsonl'
restore('submission'); restore('round17'); os.makedirs(R17, exist_ok=True)
assert os.path.isfile(BASE), f'{BASE} not found: copy the 69.61 file (public_r17_rules3.jsonl) to runs/submission/'
assert 'capacity_check' in open(f'{REPO}/lifemate/config.py').read(), 'run cell 1 (pull) first: round-18 rules missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
open(f'{R17}/r18_public_ids.txt', 'w').write('\n'.join(PUBLIC_IDS) + '\n')
open(f'{R17}/r18_dev_ids.txt', 'w').write('\n'.join(DEV_IDS) + '\n')
part = f'{R17}/public_r18_part.jsonl'
for d in ('dev_r18', 'public_r18_logs'):
    shutil.rmtree(f'{R17}/{d}', ignore_errors=True)
sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --ids {R17}/r18_public_ids.txt '
   f'--asr-cache {OUT_ROOT}/submission/public_asr_cache.jsonl --out {part} --set {flags(IT12)} '
   f'runtime.log_dir={R17}/public_r18_logs', 'public r18 part')
sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {R17}/r18_dev_ids.txt '
   f'--out {R17}/dev_r18 --asr-cache {ASR_CACHE} --set {flags(NO_LIMIT + IT12)}', 'dev r18 check')
new = {r['id']: r for r in map(json.loads, open(part))}
base = [json.loads(l) for l in open(BASE)]
out = f'{OUT_ROOT}/submission/{OUT_NAME}'
with open(out, 'w') as f:
    for r in base:
        f.write(json.dumps(new.get(r['id'], r), ensure_ascii=False) + '\n')
old = {r['id']: r for r in base}
for i in PUBLIC_IDS:
    log = json.load(open(f'{R17}/public_r18_logs/{i}.json'))
    print(i, 'rules fired:', [s.get('rule', {}).get('rule') for s in log['trace']['steps'] if s.get('rule')],
          '' if old[i]['state_hash'] != new[i]['state_hash'] else '(same state as before)')
    print('   before:', [c['name'] for c in old[i]['tool_calls']])
    print('   after: ', [c['name'] for c in new[i]['tool_calls']])
print(open(f'{R17}/dev_r18/report.md').read()[:600])
print(sum(1 for _ in open(out)), 'lines in', out)
sync('round17'); sync('submission')
from google.colab import files; files.download(out)
