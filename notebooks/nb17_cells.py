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
# CELL 4 · nb17_public (H100 ~20-40 min; only after the go from cell 3): the public-test file with the submission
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
