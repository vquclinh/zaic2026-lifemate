# Round 18 cells: a speech denoiser before the recogniser (lifemate/asr/audio.py, preprocess denoise=...). The
# recogniser itself is not changed. Measured in two steps: the word error rate of the final request first (cell 1),
# then the agent only on the requests whose transcript changes (cell 2), as in round 17's gate.
# Run them in notebook 12 (its setup cells first: Drive, repo clone, data, pip install, cuDNN, config cell 7), then nb17
# cell 1 (pull), on an H100 or an A100. Progress: grep "=====" on run.log (Terminal).
# Competition rule 4.5: only open-source code and models under an OSI licence with no limit on commercial use. The
# denoiser is SepFormer trained on DNS-4 (SpeechBrain toolkit and checkpoint, both Apache-2.0; Subakan et al., IEEE/ACM
# TASLP 2023), about 26M parameters (the system stays under 6B). Facebook's Demucs denoiser (CC BY-NC) and DeepFilterNet
# (no Python 3.12 build of its DeepFilterLib) are not used.


# ===================================================================================================================
# CELL 1 · nb18_denoise_wer (H100 ~25-35 min): dev and unseen transcribed three times with the system's recogniser and
#   settings (CFG): base (no denoiser, this session), dn (SepFormer DNS-4), dn_dry30 (70% denoised + 30% original).
#   eval/denoise_report.py adds the selective versions (denoised only when the file's noise floor is above -60 / -50 /
#   -40 dB). -> runs/round18/denoise_{dev,unseen}.md  -> SEND both
#   Note: unseen requests were in the recogniser's fine-tuning data, so dev is the clean measurement.
# ===================================================================================================================
import json, shlex
# ruamel.yaml 0.18.6: newer versions break hyperpyyaml ('Loader' object has no attribute 'max_depth')
subprocess.run('pip install -q --no-deps speechbrain==1.1.1 hyperpyyaml "ruamel.yaml==0.18.6"', shell=True, check=True)
os.environ['LIFEMATE_MODELS'] = '/content/models'   # where the SepFormer checkpoint is saved (and kept for the image)
R18 = f'{OUT_ROOT}/round18'
restore('round18'); os.makedirs(R18, exist_ok=True)
assert 'denoise_above_db' in open(f'{REPO}/lifemate/asr/audio.py').read(), 'run nb17 cell 1 (pull) first'
FT = '/content/models/PhoWhisper-large-ft'   # the system's recogniser (not copied by notebook 12's setup)
if not os.path.isfile(f'{FT}/.download_complete'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{MODELS}/PhoWhisper-large-ft', '/content/models/'], check=True)
assert os.path.isfile(f'{FT}/.download_complete'), 'models/PhoWhisper-large-ft not found on Drive'
SIZE = {'dev': 232, 'unseen': 142}
VARIANTS18 = {'base': [],
              'dn': ['asr.args.preprocess.denoise=sepformer_dns4'],
              'dn_dry30': ['asr.args.preprocess.denoise=sepformer_dns4', 'asr.args.preprocess.denoise_dry=0.3']}
done = lambda p: os.path.isfile(p) and sum(1 for _ in open(p)) >= SIZE[key]
for key in ('dev', 'unseen'):
    for name, extra in VARIANTS18.items():
        cache = f'{R18}/asr_{name}_{key}.jsonl'
        if not done(cache):
            sets = (' --set ' + ' '.join(shlex.quote(x) for x in extra)) if extra else ''
            sh(f'python eval/cache_asr.py --data /content/data/train --config {CFG} --ids {SETS[key]} --out {cache}{sets}',
               f'transcribe {key} {name}')
            sync('round18')
    sh(f'python eval/denoise_report.py --data /content/data/train --ids {SETS[key]} --base {R18}/asr_base_{key}.jsonl '
       f'--variant dn={R18}/asr_dn_{key}.jsonl dn_dry30={R18}/asr_dn_dry30_{key}.jsonl --floors -60 -50 -40 '
       f'--out {R18}/denoise_{key}.md --merged {R18}/merged_{key}', f'denoise report {key}')
    print(open(f'{R18}/denoise_{key}.md').read())
sync('round18')
from google.colab import files
for key in ('dev', 'unseen'):
    files.download(f'{R18}/denoise_{key}.md')


# ===================================================================================================================
# CELL 2 · nb18_denoise_gate (H100 ~10-20 min; after the go on cell 1's tables): the agent (it12, all rules, greedy, no
#   time limit) ONLY on the requests whose final 1-best changes with VARIANT (the others get the very same input), once
#   with the base transcripts and once with VARIANT's. Change = (sum of variant - base scores) / size of the set.
#   -> runs/round18/gate_<VARIANT>.md  -> SEND it
# ===================================================================================================================
VARIANT = ''   # a row of cell 1's tables, as its file tag: 'dn', 'dn_f50', 'dn_dry30_f40', ...
assert VARIANT, 'set VARIANT from the cell 1 tables'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
gate = [f'# Round 18 gate: denoiser {VARIANT} (it12, all rules)', '',
        '| set | changed requests | base (their mean) | denoised (their mean) | better | worse | change on the set (points) |',
        '|---|---|---|---|---|---|---|']
delta, rows = {}, []
for key in ('dev', 'unseen'):
    ids = f'{R18}/merged_{key}/changed_{VARIANT}.txt'
    n = sum(1 for x in open(ids) if x.strip())
    if n == 0:
        delta[key] = 0.0; gate.append(f'| {key} | 0 | - | - | 0 | 0 | +0.00 |'); continue
    sc = {}
    for name, cache in (('base', f'{R18}/asr_base_{key}.jsonl'), ('dn', f'{R18}/merged_{key}/cache_{VARIANT}.jsonl')):
        out = f'{R18}/{key}_{name}_{VARIANT}'
        if not os.path.isfile(f'{out}/report.md'):
            sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {ids} --out {out} '
               f'--asr-cache {cache} --set {flags(NO_LIMIT + IT12)}', f'gate {key} {name} {VARIANT}')
            sync('round18')
        sc[name] = {r['id']: r['score'] for r in map(json.loads, open(f'{out}/scores.jsonl'))}
    d = [sc['dn'][i] - sc['base'][i] for i in sc['base']]
    delta[key] = 100 * sum(d) / SIZE[key]
    gate.append(f"| {key} | {n} | {sum(sc['base'].values()) / n:.3f} | {sum(sc['dn'].values()) / n:.3f} | "
                f"{sum(x > 0 for x in d)} | {sum(x < 0 for x in d)} | {delta[key]:+.2f} |")
    rows += [f'- {key} {i}: {sc["base"][i]:.2f} -> {sc["dn"][i]:.2f}' for i in sc['base'] if sc['dn'][i] != sc['base'][i]]
gate += ['', f"public estimate (0.43 dev + 0.57 unseen): {0.43 * delta['dev'] + 0.57 * delta['unseen']:+.2f} points",
         '', '## Requests whose score changed', ''] + rows
open(f'{R18}/gate_{VARIANT}.md', 'w').write('\n'.join(gate) + '\n')
sync('round18')
print('\n'.join(gate))
from google.colab import files; files.download(f'{R18}/gate_{VARIANT}.md')


# ===================================================================================================================
# CELL 3 · nb18_rules19 (any GPU that runs the agent, ~3-5 min; NOT while another cell uses the GPU): the round-19
#   rules asked when the model answers stop (stop_retry: a turned-down read run again with the value of the one listed
#   item the request names; order_checkout: one reminder when the request says to order and the cart is unpaid; on
#   by default) and pm_hour (a written hour 1-11 when every clock time
#   of the request is "chiều" / "tối") on the 5 public requests where they fire, with it12 and the submission settings. Their lines replace
#   those of BASE (the 70.24 file, public_r18_rules5.jsonl from nb17 cell 15). public_0665 also gets alert_offset,
#   which BASE was made without.
#   -> runs/submission/public_r19_rules7.jsonl  -> SEND the printed output (do not submit yet: more rules are batched)
# ===================================================================================================================
import json, shutil
R18 = f'{OUT_ROOT}/round18'
BASE = f'{OUT_ROOT}/submission/public_r18_rules5.jsonl'
PUBLIC_IDS = ['public_0392',                                  # order_checkout
              'public_0429', 'public_0516', 'public_0665',    # stop_retry (0665: also alert_offset)
              'public_0303']                                  # pm_hour
OUT_NAME = 'public_r19_rules7.jsonl'
restore('submission'); restore('round18'); os.makedirs(R18, exist_ok=True)
assert os.path.isfile(BASE), f'{BASE} not found: it is the 70.24 file written by nb17 cell 15'
assert 'order_checkout' in open(f'{REPO}/lifemate/config.py').read(), 'run nb17 cell 1 (pull) first: round-19 rules missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
open(f'{R18}/r19_public_ids.txt', 'w').write('\n'.join(PUBLIC_IDS) + '\n')
part = f'{R18}/public_r19_part.jsonl'
shutil.rmtree(f'{R18}/public_r19_logs', ignore_errors=True)
sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --ids {R18}/r19_public_ids.txt '
   f'--asr-cache {OUT_ROOT}/submission/public_asr_cache.jsonl --out {part} --set {flags(IT12)} '
   f'runtime.log_dir={R18}/public_r19_logs', 'public r19 part')
new = {r['id']: r for r in map(json.loads, open(part))}
base = [json.loads(l) for l in open(BASE)]
out = f'{OUT_ROOT}/submission/{OUT_NAME}'
with open(out, 'w') as f:
    for r in base:
        f.write(json.dumps(new.get(r['id'], r), ensure_ascii=False) + '\n')
old = {r['id']: r for r in base}
for i in PUBLIC_IDS:
    log = json.load(open(f'{R18}/public_r19_logs/{i}.json'))
    print(i, 'rules fired:', [s.get('rule', {}).get('rule') for s in log['trace']['steps'] if s.get('rule')],
          '' if old[i]['state_hash'] != new[i]['state_hash'] else '(same state as before)')
    print('   before:', [(c['name'], c.get('arguments')) for c in old[i]['tool_calls']])
    print('   after: ', [(c['name'], c.get('arguments')) for c in new[i]['tool_calls']])
print(sum(1 for _ in open(out)), 'lines in', out)
sync('round18'); sync('submission')
from google.colab import files; files.download(out)


# ===================================================================================================================
# CELL 4 · nb18_rules20 (any GPU that runs the agent, ~3-5 min; NOT while another cell uses the GPU): the round-20 rules
#   on the 5 public requests where they fire, with it12 and the submission settings (all rules on by default):
#   threshold_stop (stopping while the numeric condition is decided and its case was not done: told once; also
#   one-case conditions "dưới N thì A"), already_done reading the status a write result shows (ending a parking
#   session the history already ended), ask_after_done (no ask for a tool this turn already called with those
#   parameters). Only the 5 answers are written; they are merged into the 70.66 file offline.
#   -> runs/round18/public_r20_part.jsonl  -> SEND it and the printed output
# ===================================================================================================================
import json, shutil
R18 = f'{OUT_ROOT}/round18'
PUBLIC_IDS = ['public_0043', 'public_0333',     # threshold_stop
              'public_0662', 'public_0674',     # already_done (a session the history ended)
              'public_0652']                    # ask_after_done
restore('submission'); restore('round18'); os.makedirs(R18, exist_ok=True)
assert 'threshold_stop' in open(f'{REPO}/lifemate/config.py').read(), 'run nb17 cell 1 (pull) first: round-20 rules missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
open(f'{R18}/r20_public_ids.txt', 'w').write('\n'.join(PUBLIC_IDS) + '\n')
part = f'{R18}/public_r20_part.jsonl'
shutil.rmtree(f'{R18}/public_r20_logs', ignore_errors=True)
sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --ids {R18}/r20_public_ids.txt '
   f'--asr-cache {OUT_ROOT}/submission/public_asr_cache.jsonl --out {part} --set {flags(IT12)} '
   f'runtime.log_dir={R18}/public_r20_logs', 'public r20 part')
new = {r['id']: r for r in map(json.loads, open(part))}
for i in PUBLIC_IDS:
    log = json.load(open(f'{R18}/public_r20_logs/{i}.json'))
    print(i, 'rules fired:', [s.get('rule', {}).get('rule') for s in log['trace']['steps'] if s.get('rule')])
    print('   after: ', [(c['name'], c.get('arguments')) for c in new[i]['tool_calls']])
sync('round18')
from google.colab import files; files.download(part)


# ===================================================================================================================
# CELL 5 · nb18_rules21 (any GPU that runs the agent, ~3-5 min; NOT while another cell uses the GPU): the round-21 rules
#   on the 5 public requests where they fire, with it12 and the submission settings (all rules on by default):
#   symbol_first (the portfolio is read before a stock symbol the model made up), draft_no_send (no email.send when
#   the person asked for a draft), twelve_twin (no second alarm 12 hours from the first when one time was said).
#   Only the 5 answers are written; they are merged into the 71.29 file offline.
#   -> runs/round18/public_r21_part.jsonl  -> SEND it and the printed output
# ===================================================================================================================
import json, shutil
R18 = f'{OUT_ROOT}/round18'
PUBLIC_IDS = ['public_0477', 'public_0530', 'public_0665',     # symbol_first
              'public_0197',                                   # draft_no_send
              'public_0532']                                   # twelve_twin
restore('submission'); restore('round18'); os.makedirs(R18, exist_ok=True)
assert 'twelve_twin' in open(f'{REPO}/lifemate/config.py').read(), 'run nb17 cell 1 (pull) first: round-21 rules missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
open(f'{R18}/r21_public_ids.txt', 'w').write('\n'.join(PUBLIC_IDS) + '\n')
part = f'{R18}/public_r21_part.jsonl'
shutil.rmtree(f'{R18}/public_r21_logs', ignore_errors=True)
sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --ids {R18}/r21_public_ids.txt '
   f'--asr-cache {OUT_ROOT}/submission/public_asr_cache.jsonl --out {part} --set {flags(IT12)} '
   f'runtime.log_dir={R18}/public_r21_logs', 'public r21 part')
new = {r['id']: r for r in map(json.loads, open(part))}
for i in PUBLIC_IDS:
    log = json.load(open(f'{R18}/public_r21_logs/{i}.json'))
    print(i, 'rules fired:', [s.get('rule', {}).get('rule') for s in log['trace']['steps'] if s.get('rule')])
    print('   after: ', [(c['name'], c.get('arguments')) for c in new[i]['tool_calls']])
sync('round18')
from google.colab import files; files.download(part)


# ===================================================================================================================
# CELL 6 · nb18_rules21b (any GPU that runs the agent, ~3-5 min; NOT while another cell uses the GPU): the round-21 rules
#   (fixed symbol_first) on the 2 public requests where cell 5 lost the asked quote: after the portfolio, the quote
#   the model wanted now runs at once with the symbol of the one holding the request names. Only the 2 answers are
#   written; they are merged into the 71.36 file (public_r21_rules10) offline.
#   -> runs/round18/public_r21b_part.jsonl  -> SEND it and the printed output
# ===================================================================================================================
import json, shutil
R18 = f'{OUT_ROOT}/round18'
PUBLIC_IDS = ['public_0477', 'public_0665']                    # symbol_first + its follow-up quote
restore('submission'); restore('round18'); os.makedirs(R18, exist_ok=True)
assert '_symbol_follow' in open(f'{REPO}/lifemate/agent/rules.py').read(), 'run nb17 cell 1 (pull) first: fixed symbol_first missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
open(f'{R18}/r21b_public_ids.txt', 'w').write('\n'.join(PUBLIC_IDS) + '\n')
part = f'{R18}/public_r21b_part.jsonl'
shutil.rmtree(f'{R18}/public_r21b_logs', ignore_errors=True)
sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --ids {R18}/r21b_public_ids.txt '
   f'--asr-cache {OUT_ROOT}/submission/public_asr_cache.jsonl --out {part} --set {flags(IT12)} '
   f'runtime.log_dir={R18}/public_r21b_logs', 'public r21b part')
new = {r['id']: r for r in map(json.loads, open(part))}
for i in PUBLIC_IDS:
    log = json.load(open(f'{R18}/public_r21b_logs/{i}.json'))
    print(i, 'rules fired:', [s.get('rule', {}).get('rule') for s in log['trace']['steps'] if s.get('rule')])
    print('   after: ', [(c['name'], c.get('arguments')) for c in new[i]['tool_calls']])
sync('round18')
from google.colab import files; files.download(part)


# ===================================================================================================================
# CELL 7 · nb18_errors_now (H100 ~20-30 min; NOT while another cell uses the GPU): the current system (it12, all rules
#   of round 21, submission settings) on all of dev (232) and unseen (142), with the base transcripts of cell 1, for a
#   fresh error breakdown (the dev / unseen runs we have predate most rules). Writes scores.jsonl, submission.jsonl and
#   the logs of both sets into one zip.
#   -> runs/round18/errors_now.zip  -> SEND it (analysis only; nothing in it is trained on)
# ===================================================================================================================
import json, shutil
R18 = f'{OUT_ROOT}/round18'
restore('round18'); os.makedirs(R18, exist_ok=True)
assert '_symbol_follow' in open(f'{REPO}/lifemate/agent/rules.py').read(), 'run nb17 cell 1 (pull) first: round-21 rules missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
SIZE = {'dev': 232, 'unseen': 142}
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}
for key in ('dev', 'unseen'):
    cache = f'{R18}/asr_base_{key}.jsonl'
    assert os.path.isfile(cache) and sum(1 for _ in open(cache)) >= SIZE[key], f'{cache} missing: run cell 1 first'
    out = f'{R18}/now_{key}'
    if not os.path.isfile(f'{out}/report.md'):
        shutil.rmtree(out, ignore_errors=True)
        sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {SETS[key]} --out {out} '
           f'--asr-cache {cache} --set {flags(IT12)}', f'errors now {key}')
        sync('round18')
    rows = [json.loads(l) for l in open(f'{out}/scores.jsonl')]
    print(key, len(rows), 'score', round(100 * sum(r['score'] for r in rows) / len(rows), 2))
pack = f'{R18}/errors_now'
shutil.rmtree(pack, ignore_errors=True); os.makedirs(pack)
for key in ('dev', 'unseen'):
    shutil.copytree(f'{R18}/now_{key}', f'{pack}/now_{key}')
shutil.make_archive(pack, 'zip', pack)
sync('round18')
from google.colab import files; files.download(f'{pack}.zip')


# ===================================================================================================================
# CELL 8 · nb18_rules22 (any GPU that runs the agent, ~3-5 min; NOT while another cell uses the GPU): the round-21 rules
#   + vehicle_ask (round 22) on the 2 public requests where it fires: a ride booking whose vehicle nothing in the
#   conversation names asks for the vehicle instead of guessing car4. Only the 2 answers are written; they are merged
#   into public_r21_rules12 offline.
#   -> runs/round18/public_r22_part.jsonl  -> SEND it and the printed output
# ===================================================================================================================
import json, shutil
R18 = f'{OUT_ROOT}/round18'
PUBLIC_IDS = ['public_0175', 'public_0668']                    # vehicle_ask
restore('submission'); restore('round18'); os.makedirs(R18, exist_ok=True)
assert 'vehicle_ask' in open(f'{REPO}/lifemate/config.py').read(), 'run nb17 cell 1 (pull) first: vehicle_ask missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
open(f'{R18}/r22_public_ids.txt', 'w').write('\n'.join(PUBLIC_IDS) + '\n')
part = f'{R18}/public_r22_part.jsonl'
shutil.rmtree(f'{R18}/public_r22_logs', ignore_errors=True)
sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --ids {R18}/r22_public_ids.txt '
   f'--asr-cache {OUT_ROOT}/submission/public_asr_cache.jsonl --out {part} --set {flags(IT12)} '
   f'runtime.log_dir={R18}/public_r22_logs', 'public r22 part')
new = {r['id']: r for r in map(json.loads, open(part))}
for i in PUBLIC_IDS:
    log = json.load(open(f'{R18}/public_r22_logs/{i}.json'))
    print(i, 'rules fired:', [s.get('rule', {}).get('rule') for s in log['trace']['steps'] if s.get('rule')])
    print('   after: ', [(c['name'], c.get('arguments')) for c in new[i]['tool_calls']])
sync('round18')
from google.colab import files; files.download(part)


# ===================================================================================================================
# CELL 9 · nb18_errors_r22 (H100 ~20-30 min; NOT while another cell uses the GPU): cell 7 again with the round-22 rules
#   for train-only apps (12 new rules; offline replay: dev +4 / unseen +5 answers better, none worse, public 0 changed).
#   Replay cannot show what the model does after a blocked call, so this live run measures it.
#   -> runs/round18/errors_r22.zip  -> SEND it and the printed scores (cell 7: dev 77.48, unseen 73.41)
# ===================================================================================================================
import json, shutil
R18 = f'{OUT_ROOT}/round18'
restore('round18'); os.makedirs(R18, exist_ok=True)
assert 'calc_clock' in open(f'{REPO}/lifemate/config.py').read(), 'run nb17 cell 1 (pull) first: round-22 rules missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
SIZE = {'dev': 232, 'unseen': 142}
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}
for key in ('dev', 'unseen'):
    cache = f'{R18}/asr_base_{key}.jsonl'
    assert os.path.isfile(cache) and sum(1 for _ in open(cache)) >= SIZE[key], f'{cache} missing: run cell 1 first'
    out = f'{R18}/r22_{key}'
    if not os.path.isfile(f'{out}/report.md'):
        shutil.rmtree(out, ignore_errors=True)
        sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {SETS[key]} --out {out} '
           f'--asr-cache {cache} --set {flags(IT12)}', f'errors r22 {key}')
        sync('round18')
    rows = [json.loads(l) for l in open(f'{out}/scores.jsonl')]
    print(key, len(rows), 'score', round(100 * sum(r['score'] for r in rows) / len(rows), 2))
pack = f'{R18}/errors_r22'
shutil.rmtree(pack, ignore_errors=True); os.makedirs(pack)
for key in ('dev', 'unseen'):
    shutil.copytree(f'{R18}/r22_{key}', f'{pack}/r22_{key}')
shutil.make_archive(pack, 'zip', pack)
sync('round18')
from google.colab import files; files.download(f'{pack}.zip')


# ===================================================================================================================
# CELL 10 · nb18_final_check (A100 / H100 ~30-45 min; NOT while another cell uses the GPU): the checks the official
#   rules ask for, before the Docker image is built.
#   1. Parameters (safetensors headers, nothing loaded): Qwen3.5-4B without the vision tower + the it12 LoRA, and the
#      fine-tuned PhoWhisper. Limits: LLM < 5B, whole system < 6B.
#   2. The whole public split as the image will run it: LIVE speech recognition (no transcript cache), it12, all rules,
#      submission time limits. Per-sample seconds (recognition + agent), samples cut by the deadline, the slowest ones.
#      The scoring GPU is an A30 (slower than this one): the report gives the margin to 30 s.
#   3. Same answers as the cached-transcript file? Lines that differ show what live recognition / a re-run changes.
#      Upload public_r22_rules13.jsonl (the last submitted file) to /content first.
#   -> runs/round18/final_check.md and public_live.jsonl  -> SEND final_check.md
# ===================================================================================================================
import json, glob, shutil, statistics, yaml, torch
R18 = f'{OUT_ROOT}/round18'
restore('round18'); restore('submission'); os.makedirs(R18, exist_ok=True)
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
asr_model = yaml.safe_load(open(CFG))['asr']['args']['model']
if asr_model.endswith('-ft') and not os.path.isdir(asr_model):
    FT = '/content/models/PhoWhisper-large-ft'
    if not os.path.isfile(f'{FT}/.download_complete'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{MODELS}/PhoWhisper-large-ft', '/content/models/'], check=True)
    asr_model = FT
report = ['# Final checks (round 18, cell 10)', '', f'GPU: {torch.cuda.get_device_name(0)}', '', '## 1. Parameters', '']
def count(folder, exclude=()):
    out = subprocess.run(['python', 'scripts/param_count.py', folder, '--exclude', *exclude] if exclude else
                         ['python', 'scripts/param_count.py', folder], cwd=REPO, capture_output=True, text=True)
    report.append(f'### {folder}\n```\n{out.stdout.strip() or out.stderr.strip()}\n```')
    first = (out.stdout.split('counted: ')[1].split(' ')[0]) if 'counted: ' in out.stdout else '0'
    return int(first.replace(',', ''))
n_llm = count(LLM, ('visual.', 'model.visual.', 'vision'))
n_lora = count(f'{ADAPTERS}/grpo10_it12')
n_asr = count(asr_model)
report += ['', f'LLM + LoRA: {(n_llm + n_lora) / 1e9:.3f}B (limit < 5B) · ASR: {n_asr / 1e9:.3f}B · '
               f'whole system: {(n_llm + n_lora + n_asr) / 1e9:.3f}B (limit < 6B)', '']
live = f'{R18}/public_live.jsonl'
logs = f'{R18}/public_live_logs'
if not os.path.isfile(live):
    shutil.rmtree(logs, ignore_errors=True)
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --out {live} '
       f'--set {flags(IT12)} runtime.log_dir={logs}', 'public live')
    sync('round18')
rows = []
for f in glob.glob(f'{logs}/*.json'):
    d = json.load(open(f))
    asr_s = (d.get('transcripts') or {}).get('seconds', 0.0)
    trace = d.get('trace') or {}
    rows.append((asr_s + trace.get('seconds', 0.0), asr_s, trace.get('seconds', 0.0), trace.get('stop_reason'), d['id']))
rows.sort(reverse=True)
tot = [r[0] for r in rows]
report += ['## 2. Time per sample (recognition + agent, this GPU)', '',
           f'samples {len(rows)} · mean {statistics.mean(tot):.2f}s · median {statistics.median(tot):.2f}s · '
           f'p99 {tot[max(0, len(tot) // 100 - 1)]:.2f}s · max {tot[0]:.2f}s',
           f'over 10 s: {sum(t > 10 for t in tot)} · over 15 s: {sum(t > 15 for t in tot)} · over 20 s: {sum(t > 20 for t in tot)}'
           f' · stopped by the deadline: {sum(r[3] == "deadline" for r in rows)}', '',
           '| id | total s | asr s | agent s | stop |', '|---|---|---|---|---|']
report += [f'| {r[4]} | {r[0]:.2f} | {r[1]:.2f} | {r[2]:.2f} | {r[3]} |' for r in rows[:15]]
ref = [p for p in ['/content/public_r22_rules13.jsonl'] if os.path.isfile(p)]
report += ['', '## 3. Live vs the cached-transcript file', '']
if ref:
    a = {r['id']: r for r in map(json.loads, open(live))}
    b = {r['id']: r for r in map(json.loads, open(ref[-1]))}
    diff = [i for i in a if i in b and (a[i]['tool_calls'] != b[i]['tool_calls'] or a[i]['state_hash'] != b[i]['state_hash'])]
    report.append(f'reference {os.path.basename(ref[-1])}: {len(diff)} of {len(a)} answers differ')
    report.append('ids: ' + ' '.join(diff[:60]))
else:
    report.append('/content/public_r22_rules13.jsonl not uploaded: skipped')
open(f'{R18}/final_check.md', 'w').write('\n'.join(report) + '\n')
print('\n'.join(report))
sync('round18')
from google.colab import files; files.download(f'{R18}/final_check.md')


# ===================================================================================================================
# CELL 11 · nb18_asr_second (any runtime, CPU is enough, ~10-20 min; after cell 1): step 0 of round 23 (research doc,
#   rank 2): a second recogniser of another family, gipformer1.5-68M-rnnt (Zipformer transducer, MIT, 68,625,511
#   parameters, weights uploaded 21 Aug 2026), through sherpa-onnx 1.13.8 (Apache-2.0, 10 Sep 2026; 2.0.x came out
#   after the 26 Oct cut-off). Only the ONNX files are downloaded (no pickled .pt). Dev and unseen are transcribed
#   (1-best), then eval/asr_second.py compares with the system's PhoWhisper 3-best of cell 1: WER, requests heard right
#   only by gipformer, PhoWhisper error spans that gipformer gets right. Dev is the clean measurement (unseen was in
#   PhoWhisper's fine-tuning data). The gate line says whether the agent run (cell 12) is worth it.
#   -> runs/round23/second_dev.md, second_unseen.md  -> SEND both
# ===================================================================================================================
import json, shlex, time
subprocess.run('pip install -q "sherpa-onnx==1.13.8"', shell=True, check=True)
R18, R23 = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round23'
restore('round18'); restore('round23'); os.makedirs(R23, exist_ok=True)
assert os.path.isfile(f'{REPO}/eval/asr_second.py'), 'run nb17 cell 1 (pull) first: round-23 code missing'
GIP_REPO = 'g-group-ai-lab/gipformer1.5-68M-rnnt'
GIP = '/content/models/gipformer1.5-68M-rnnt'
if not os.path.isfile(f'{GIP}/.download_complete'):
    ensure_drive()
    if os.path.isfile(f'{MODELS}/gipformer1.5-68M-rnnt/.download_complete'):
        subprocess.run(['rsync', '-a', f'{MODELS}/gipformer1.5-68M-rnnt', '/content/models/'], check=True)
    else:
        from huggingface_hub import HfApi, snapshot_download
        sha = HfApi().model_info(GIP_REPO).sha
        snapshot_download(GIP_REPO, revision=sha, local_dir=GIP,
                          allow_patterns=['*.onnx', 'tokens.txt', 'bpe.model', 'config.json', 'README.md', 'LICENSE*'])
        open(f'{GIP}/REVISION', 'w').write(sha + '\n')
        open(f'{GIP}/.download_complete', 'w').write('ok\n')
        subprocess.run(['rsync', '-a', GIP, f'{MODELS}/'], check=True)
print('gipformer revision', open(f'{GIP}/REVISION').read().strip() if os.path.isfile(f'{GIP}/REVISION') else '?')
SIZE = {'dev': 232, 'unseen': 142}
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}
GIP_SET = ['asr.kind=gipformer', f'asr.args={{model_dir: {GIP}, quantize: fp32, num_threads: {os.cpu_count()}}}',
           'asr.nbest=1', 'asr.bias_terms=0', 'asr.history_bias=false', 'asr.lm={}']
for key in ('dev', 'unseen'):
    base = f'{R18}/asr_base_{key}.jsonl'
    assert os.path.isfile(base) and sum(1 for _ in open(base)) >= SIZE[key], f'{base} missing: run cell 1 first'
    cache = f'{R23}/asr_gip_{key}.jsonl'
    if not (os.path.isfile(cache) and sum(1 for _ in open(cache)) >= SIZE[key]):
        t0 = time.time()
        sh(f'python eval/cache_asr.py --data /content/data/train --config {CFG} --ids {SETS[key]} --out {cache} '
           f'--set ' + ' '.join(shlex.quote(x) for x in GIP_SET), f'gipformer {key}')
        print(key, 'transcribed in', round(time.time() - t0), 's')
        sync('round23')
    secs = [json.loads(l).get('seconds', 0.0) for l in open(cache)]
    print(key, 'gipformer seconds per sample (all turns): mean', round(sum(secs) / len(secs), 3), 'max', round(max(secs), 3))
    sh(f'python eval/asr_second.py --data /content/data/train --ids {SETS[key]} --base {base} --second {cache} '
       f'--slot 3 --out {R23}/second_{key}.md --merged {R23}/asr_merged_{key}.jsonl', f'second report {key}')
    print(open(f'{R23}/second_{key}.md').read())
sync('round23')
from google.colab import files
for key in ('dev', 'unseen'):
    files.download(f'{R23}/second_{key}.md')


# ===================================================================================================================
# CELL 12 · nb18_asr_second_agent (H100 ~20-30 min; NOT while another cell uses the GPU; only if cell 11's dev gate
#   passes, or if you want the number anyway; 11 Nov 2026: the gate FAILED on dev and unseen, so this cell is skipped): the agent (it12, all rules, submission settings) on dev and unseen with
#   gipformer's hypothesis in slot 3 of the 3-best (the prompt keeps its form), compared sample by sample with cell 9
#   (same agent, PhoWhisper 3-best). -> runs/round23/second_agent.md  -> SEND it
# ===================================================================================================================
import json, shutil
R18, R23 = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round23'
restore('round18'); restore('round23')
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}
parts = []
for key in ('dev', 'unseen'):
    merged = f'{R23}/asr_merged_{key}.jsonl'
    assert os.path.isfile(merged), f'{merged} missing: run cell 11 first'
    assert os.path.isfile(f'{R18}/r22_{key}/report.md'), f'run cell 9 first (base run r22_{key})'
    out = f'{R23}/gip3_{key}'
    if not os.path.isfile(f'{out}/report.md'):
        shutil.rmtree(out, ignore_errors=True)
        sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {SETS[key]} --out {out} '
           f'--asr-cache {merged} --set {flags(IT12)}', f'gipformer slot 3 {key}')
        sync('round23')
    sh(f'python eval/compare_runs.py {R18}/r22_{key} {out} --base {R18}/r22_{key} --out {R23}/cmp_{key}.md',
       f'compare {key}')
    parts.append(f'## {key}\n\n' + open(f'{R23}/cmp_{key}.md').read())
open(f'{R23}/second_agent.md', 'w').write('# Agent with gipformer in slot 3 vs PhoWhisper 3-best\n\n' + '\n'.join(parts))
print(open(f'{R23}/second_agent.md').read())
sync('round23')
from google.colab import files; files.download(f'{R23}/second_agent.md')


# ===================================================================================================================
# CELL 13 · nb18_errors_r24 (H100 ~20-30 min; NOT while another cell uses the GPU): cell 9 again with the round-24
#   rules (note_list_first, note_tie_ask, arm_mode_ask, lottery_number_ask, package_tie_ask asked last; unit_dimension;
#   robot_stop_quiet on a condition about something else). Offline replay: gold train 0 changed, dev +1.78 (7 better),
#   unseen +1.41 (2 better), none worse, public 0 fired. Replay cannot show what the model does after a turned-down
#   call (the ask comes last), so this live run measures it, compared sample by sample with cell 9.
#   -> runs/round18/errors_r24.zip  -> SEND it and the printed scores (cell 9: dev 78.81, unseen 75.29)
# ===================================================================================================================
import json, shutil
R18 = f'{OUT_ROOT}/round18'
restore('round18'); os.makedirs(R18, exist_ok=True)
assert 'package_tie_ask' in open(f'{REPO}/lifemate/config.py').read(), 'run nb17 cell 1 (pull) first: round-24 rules missing'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12 = adapter_flags(f'{ADAPTERS}/grpo10_it12')
SIZE = {'dev': 232, 'unseen': 142}
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}
pack = f'{R18}/errors_r24'
shutil.rmtree(pack, ignore_errors=True); os.makedirs(pack)
for key in ('dev', 'unseen'):
    cache = f'{R18}/asr_base_{key}.jsonl'
    assert os.path.isfile(cache) and sum(1 for _ in open(cache)) >= SIZE[key], f'{cache} missing: run cell 1 first'
    out = f'{R18}/r24_{key}'
    if not os.path.isfile(f'{out}/report.md'):
        shutil.rmtree(out, ignore_errors=True)
        sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {SETS[key]} --out {out} '
           f'--asr-cache {cache} --set {flags(IT12)}', f'errors r24 {key}')
        sync('round18')
    rows = [json.loads(l) for l in open(f'{out}/scores.jsonl')]
    print(key, len(rows), 'score', round(100 * sum(r['score'] for r in rows) / len(rows), 2))
    if os.path.isfile(f'{R18}/r22_{key}/report.md'):
        sh(f'python eval/compare_runs.py {R18}/r22_{key} {out} --base {R18}/r22_{key} --out {pack}/cmp_{key}.md',
           f'compare {key} with cell 9')
        print(open(f'{pack}/cmp_{key}.md').read()[:3000])
    shutil.copytree(out, f'{pack}/r24_{key}')
shutil.make_archive(pack, 'zip', pack)
sync('round18')
from google.colab import files; files.download(f'{pack}.zip')


# ===================================================================================================================
# CELL 14 · nb18_grpo_val_pool (any runtime, CPU, ~5 min; rebuilt identically in every session, nothing of it is
#   synced): rank 3 of the research doc, step 1. Train requests (train_fit_seen only: no dev, no unseen) whose names
#   (contacts, notes, songs, places, ...) the recogniser heard right get other names of the same kind, swapped at once
#   in the cached 3-best transcripts, the history, the gold calls and results and the app state
#   (lifemate/synth/value_swap.py); each copy is replayed in the organisers' runtime and dropped when a result differs.
#   World 0 keeps the tool names, world 401 renames them. -> prints the counts per world (no need to send unless asked)
# ===================================================================================================================
import json
R24, SYN24 = f'{OUT_ROOT}/round24', '/content/synth24'
restore('round24'); os.makedirs(R24, exist_ok=True)
assert os.path.isfile(ASR_CACHE), f'{ASR_CACHE} missing: run the config cell of notebook 12 first'
r = subprocess.run('LIFEMATE_DATA_ROOT=/content/data python -m pytest -q -rfE -p no:cacheprovider '
                   'tests/test_value_swap.py tests/test_synth.py', shell=True, stdout=subprocess.PIPE,
                   stderr=subprocess.STDOUT, text=True, cwd=REPO)
print('\n'.join(r.stdout.splitlines()[-15:]))
assert r.returncode == 0, 'the value-swap tests failed on this runtime: send the output above'
MERGED24 = f'{SYN24}/cache_train_and_grpoval.jsonl'
if not os.path.isfile(MERGED24):
    sh(f'python scripts/make_value_swap.py --base /content/data/train --ids eval/splits/train_fit_seen.txt '
       f'--holdout eval/splits/holdout_apps.txt --cache {ASR_CACHE} --worlds 0,401 --copies 2 --out {SYN24} '
       f'--prefix grpoval --merged-cache {MERGED24}', 'value-swapped pool')
STATS24 = json.load(open(f'{SYN24}/grpoval_stats.json'))
for name, s in STATS24.items():
    print(name, s)
SOURCES24 = sorted({json.loads(l)['source_id'] for n in STATS24 for l in open(f'{SYN24}/{n}/{n}.jsonl')})
with open(f'{R24}/gate_source_ids.txt', 'w') as f:
    f.write('\n'.join(SOURCES24) + '\n')
print(len(SOURCES24), 'source requests with a swapped copy')


# ===================================================================================================================
# CELL 15 · nb18_grpo_val_gate (H100 ~30-40 min; NOT while another cell uses the GPU; after cell 14): gate 1 of rank 3.
#   it12 answers each request 4 times (temperature 1, no rules: GRPO trains the policy itself) on the source requests
#   as they are AND on their swapped copies. GRPO learns only from requests whose answers score differently ("mixed").
#   PASS when the swapped copies have at least 150 mixed requests and a mixed share at least 1.5 times the sources'.
#   -> runs/round24/gate/report.md  -> SEND the printed report
# ===================================================================================================================
import json
R24, SYN24 = f'{OUT_ROOT}/round24', '/content/synth24'
MERGED24 = f'{SYN24}/cache_train_and_grpoval.jsonl'
assert os.path.isfile(MERGED24) and os.path.isfile(f'{R24}/gate_source_ids.txt'), 'run cell 14 first'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
IT12_DIR = f'{ADAPTERS}/grpo10_it12'
POLICY_ONLY = ['runtime.sample_seconds=null', 'runtime.asr_and_agent_seconds=null', 'llm.args.top_p=1.0',
               'llm.args.top_k=0', 'agent.rules=[]']
IDS24 = f'{R24}/gate_source_ids.txt'
GATE24 = f'{R24}/gate_rollouts.jsonl'
SPLITS24 = ['/content/data/train', f'{SYN24}/grpoval_w00', f'{SYN24}/grpoval_w401']
if not os.path.isfile(GATE24):
    sh(f"python scripts/rollouts.py --data {' '.join(SPLITS24)} --ids {' '.join([IDS24] * len(SPLITS24))} "
       f"--config {CFG} --cache {MERGED24} --k 4 --temperature 1.0 --seed 24 --measure --out {GATE24}.partial "
       f"--set {flags(adapter_flags(IT12_DIR) + POLICY_ONLY)}", 'gate rollouts (it12, k=4)')
    os.replace(f'{GATE24}.partial', GATE24)
    sync('round24')
sh(f'python scripts/grpo_gate.py --rollouts {GATE24} --min-mixed 150 --pool mixed --out {R24}/gate', 'gate report')
report = open(f'{R24}/gate/report.md').read()
summary = json.load(open(f'{R24}/gate/pool.json'))['summary']
src = summary.get('train', {})
swp = {k: v for k, v in summary.items() if k.startswith('grpoval')}
mixed_swp = sum(v['mixed'] for v in swp.values())
share_src = src.get('mixed', 0) / max(1, src.get('requests', 0))
share_swp = mixed_swp / max(1, sum(v['requests'] for v in swp.values()))
ok = mixed_swp >= 150 and share_swp >= 1.5 * max(share_src, 1e-9)
report += (f"\nsources: mixed {src.get('mixed', 0)}/{src.get('requests', 0)} ({share_src:.1%}); swapped copies: mixed "
           f"{mixed_swp} ({share_swp:.1%})\nRANK-3 GATE {'PASS' if ok else 'FAIL'} (need >= 150 mixed swapped requests "
           f"and a mixed share >= 1.5x the sources')\n")
open(f'{R24}/gate/report.md', 'w').write(report)
print(report)
sync('round24')


# ===================================================================================================================
# CELL 16 · nb18_grpo_val_pool2 (H100 ~45-60 min; NOT while another cell uses the GPU; after cells 14-15): cell 15
#   found what GRPO needs (swapped copies are mixed twice as often as their sources: 16.4% vs 8.8%; it12's mean drops
#   from 0.974 to about 0.93 when names change) but only 130 mixed copies. Three more sets of copies (other draws,
#   worlds 0, 402, 403, 3 copies each; new ids "u...") are made and gated the same way. The training pool is every
#   mixed request of both gates. -> SEND the printed table and the pool size
# ===================================================================================================================
import json
R24, SYN24 = f'{OUT_ROOT}/round24', '/content/synth24'
MERGED24 = f'{SYN24}/cache_train_and_grpoval.jsonl'
assert os.path.isfile(f'{R24}/gate/pool.json') and os.path.isfile(MERGED24), 'run cells 14 and 15 first'
IT12_DIR = f'{ADAPTERS}/grpo10_it12'
if not os.path.isfile(f'{IT12_DIR}/adapter_config.json'):   # a new session: the adapter is only on Drive
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
POLICY_ONLY = ['runtime.sample_seconds=null', 'runtime.asr_and_agent_seconds=null', 'llm.args.top_p=1.0',
               'llm.args.top_k=0', 'agent.rules=[]']
MERGED24B = f'{SYN24}/cache_all24.jsonl'   # train + grpoval + grpoval2 transcripts
if not os.path.isfile(MERGED24B):
    sh(f'python scripts/make_value_swap.py --base /content/data/train --ids eval/splits/train_fit_seen.txt '
       f'--holdout eval/splits/holdout_apps.txt --cache {ASR_CACHE} --worlds 0,402,403 --copies 3 --seed 2525 '
       f'--id-tag u --out {SYN24} --prefix grpoval2', 'value-swapped pool, second draw')
    with open(f'{MERGED24B}.partial', 'w') as out:
        for path in [MERGED24] + [f'{SYN24}/grpoval2_w{w:02d}/transcripts.jsonl' for w in (0, 402, 403)]:
            out.write(open(path).read())
    os.replace(f'{MERGED24B}.partial', MERGED24B)
for name, s in json.load(open(f'{SYN24}/grpoval2_stats.json')).items():
    print(name, s)
SPLITS24B = [f'{SYN24}/grpoval2_w{w:02d}' for w in (0, 402, 403)]
SRC24B = sorted({json.loads(l)['source_id'] for d in SPLITS24B for l in open(f'{d}/{os.path.basename(d)}.jsonl')})
IDS24B = f'{R24}/gate2_source_ids.txt'
with open(IDS24B, 'w') as f:
    f.write('\n'.join(SRC24B) + '\n')
GATE24B = f'{R24}/gate2_rollouts.jsonl'
if not os.path.isfile(GATE24B):
    sh(f"python scripts/rollouts.py --data {' '.join(SPLITS24B)} --ids {' '.join([IDS24B] * len(SPLITS24B))} "
       f"--config {CFG} --cache {MERGED24B} --k 4 --temperature 1.0 --seed 25 --measure --out {GATE24B}.partial "
       f"--set {flags(adapter_flags(IT12_DIR) + POLICY_ONLY)}", 'gate 2 rollouts (it12, k=4)')
    os.replace(f'{GATE24B}.partial', GATE24B)
    sync('round24')
sh(f'python scripts/grpo_gate.py --rollouts {GATE24B} --min-mixed 150 --pool mixed --out {R24}/gate2', 'gate 2 report')
print(open(f'{R24}/gate2/report.md').read())
POOL24 = {}
for g in ('gate', 'gate2'):
    for split, ids in json.load(open(f'{R24}/{g}/pool.json'))['splits'].items():
        POOL24[split] = sorted(set(POOL24.get(split, [])) | set(ids))
json.dump(POOL24, open(f'{R24}/pool24.json', 'w'), indent=1)
print({k: len(v) for k, v in POOL24.items()}, 'mixed requests per split;', sum(map(len, POOL24.values())), 'in all')
sync('round24')


# ===================================================================================================================
# CELL 16B · nb18_grpo_val_pool3 (H100 ~45-60 min; NOT while another cell uses the GPU; after cell 16, same session):
#   more kinds of requests in the pool. Cells 14-16 change only item names (238 of 1,171 source requests). Here the
#   free text a person says and a call copies (a reminder's content, a new note's title, a search query, a province,
#   ...; value_swap.ARG_FIELDS) is swapped instead, and the rest of the request varies as in make_synth (unused apps
#   dropped, apps of other groups installed, app order shuffled). Worlds 0, 404, 405, 3 copies each, new ids "t...".
#   Gated like cell 16; the training pool becomes every mixed request of the three gates (pool24b.json).
#   -> SEND the printed stats, the gate-3 table and the pool size
# ===================================================================================================================
import json
R24, SYN24 = f'{OUT_ROOT}/round24', '/content/synth24'
MERGED24B = f'{SYN24}/cache_all24.jsonl'
assert os.path.isfile(f'{R24}/pool24.json') and os.path.isfile(MERGED24B), 'run cells 14 and 16 first (in this session)'
r = subprocess.run('LIFEMATE_DATA_ROOT=/content/data python -m pytest -q -rfE -p no:cacheprovider tests/test_value_swap.py',
                   shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=REPO)
print('\n'.join(r.stdout.splitlines()[-8:]))
assert r.returncode == 0, 'the value-swap tests failed on this runtime: send the output above'
IT12_DIR = f'{ADAPTERS}/grpo10_it12'
if not os.path.isfile(f'{IT12_DIR}/adapter_config.json'):   # a new session: the adapter is only on Drive
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
POLICY_ONLY = ['runtime.sample_seconds=null', 'runtime.asr_and_agent_seconds=null', 'llm.args.top_p=1.0',
               'llm.args.top_k=0', 'agent.rules=[]']
W3 = (0, 404, 405)
MERGED24C = f'{SYN24}/cache_all24c.jsonl'   # train + grpoval + grpoval2 + grpoval3 transcripts
if not os.path.isfile(MERGED24C):
    sh(f'python scripts/make_value_swap.py --base /content/data/train --ids eval/splits/train_fit_seen.txt '
       f'--holdout eval/splits/holdout_apps.txt --cache {ASR_CACHE} --worlds {",".join(map(str, W3))} --copies 3 '
       f'--seed 2626 --id-tag t --out {SYN24} --prefix grpoval3 --kinds args --drop 0.5 --distract 0.35 --shuffle 0.5',
       'value-swapped pool, free-text arguments')
    with open(f'{MERGED24C}.partial', 'w') as out:
        for path in [MERGED24B] + [f'{SYN24}/grpoval3_w{w:02d}/transcripts.jsonl' for w in W3]:
            out.write(open(path).read())
    os.replace(f'{MERGED24C}.partial', MERGED24C)
for name, s in json.load(open(f'{SYN24}/grpoval3_stats.json')).items():
    print(name, s)
SPLITS24C = [f'{SYN24}/grpoval3_w{w:02d}' for w in W3]
SRC24C = sorted({json.loads(l)['source_id'] for d in SPLITS24C for l in open(f'{d}/{os.path.basename(d)}.jsonl')})
OLD_SRC = set(open(f'{R24}/gate_source_ids.txt').read().split()) | set(open(f'{R24}/gate2_source_ids.txt').read().split())
print(len(SRC24C), 'source requests with a copy here;', len(set(SRC24C) - OLD_SRC), 'not in cells 14-16; all sources:',
      len(set(SRC24C) | OLD_SRC))
IDS24C = f'{R24}/gate3_source_ids.txt'
with open(IDS24C, 'w') as f:
    f.write('\n'.join(SRC24C) + '\n')
GATE24C = f'{R24}/gate3_rollouts.jsonl'
if not os.path.isfile(GATE24C):
    sh(f"python scripts/rollouts.py --data {' '.join(SPLITS24C)} --ids {' '.join([IDS24C] * len(SPLITS24C))} "
       f"--config {CFG} --cache {MERGED24C} --k 4 --temperature 1.0 --seed 26 --measure --out {GATE24C}.partial "
       f"--set {flags(adapter_flags(IT12_DIR) + POLICY_ONLY)}", 'gate 3 rollouts (it12, k=4)')
    os.replace(f'{GATE24C}.partial', GATE24C)
    sync('round24')
sh(f'python scripts/grpo_gate.py --rollouts {GATE24C} --min-mixed 150 --pool mixed --out {R24}/gate3', 'gate 3 report')
print(open(f'{R24}/gate3/report.md').read())
POOL24B = {}
for g in ('gate', 'gate2', 'gate3'):
    for split, ids in json.load(open(f'{R24}/{g}/pool.json'))['splits'].items():
        POOL24B[split] = sorted(set(POOL24B.get(split, [])) | set(ids))
json.dump(POOL24B, open(f'{R24}/pool24b.json', 'w'), indent=1)
SRC_MIXED = set(POOL24B.get('train', []))
for g, splits in (('gate', ['grpoval_w00', 'grpoval_w401']), ('gate2', [f'grpoval2_w{w:02d}' for w in (0, 402, 403)]),
                  ('gate3', [f'grpoval3_w{w:02d}' for w in W3])):
    for split in splits:
        for l in open(f'{SYN24}/{split}/{split}.jsonl'):
            s = json.loads(l)
            if s['id'] in set(POOL24B.get(split, [])):
                SRC_MIXED.add(s['source_id'])
print({k: len(v) for k, v in POOL24B.items()}, 'mixed requests per split;', sum(map(len, POOL24B.values())),
      'in all, from', len(SRC_MIXED), 'source requests')


# data checks: is the pool as noisy as real speech, and does it hold the kinds of requests dev gets wrong?
def words(text):
    return re.sub(r'[^\w\s]', ' ', (text or '').lower()).split()


def wer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, x in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(hyp)] / max(1, len(ref))


import re
TRAIN_ROWS = {json.loads(l)['id']: json.loads(l) for l in open('/content/data/train/train.jsonl')}
CACHE = {json.loads(l)['id']: json.loads(l) for l in open(ASR_CACHE)}
FIT = open('eval/splits/train_fit_seen.txt').read().split()


def mean_wer(ids):
    vals = [wer(words(TRAIN_ROWS[i]['audio_text']), words(CACHE[i]['final_nbest'][0])) for i in ids if i in CACHE]
    return sum(vals) / max(1, len(vals))


def kinds(ids):
    calls = [TRAIN_ROWS[i]['label']['tool_calls'] for i in ids]
    n = max(1, len(calls))
    return (f"ask {sum(any(c['name'] == 'sys.ask_missing_info' for c in cs) for cs in calls) / n:.0%}, "
            f"2+ calls {sum(len(cs) >= 2 for cs in calls) / n:.0%}, "
            f"history {sum(bool(TRAIN_ROWS[i].get('history')) for i in ids) / n:.0%}")


for x in ('r24_dev', 'r24_unseen', 'asr_base_dev.jsonl', 'asr_base_unseen.jsonl'):  # only what cell 13 left
    if not os.path.exists(f'{OUT_ROOT}/round18/{x}'):              # (all of round18 is many GB on Drive)
        ensure_drive(); os.makedirs(f'{OUT_ROOT}/round18', exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{OUT_ROOT}/round18/'], check=True)
DEV_FAIL = [json.loads(l)['id'] for l in open(f'{OUT_ROOT}/round18/r24_dev/scores.jsonl')
            if l.strip() and json.loads(l)['score'] < 0.999]
print(f"1-best WER (cross-fit transcripts): all train_fit {mean_wer(FIT):.3f}, mixed pool sources "
      f"{mean_wer(SRC_MIXED):.3f}  (dev with the shipped ASR: about 0.08)")
print(f"request kinds: train_fit {kinds(FIT)} | mixed pool sources {kinds(sorted(SRC_MIXED))} | "
      f"dev answers it12 gets wrong {kinds(DEV_FAIL)}")
sync('round24')


# ===================================================================================================================
# CELL 16C · nb18_swap_measure (H100 ~10-15 min; NOT while another cell uses the GPU; any time after cell 13): a
#   measuring set for what rank 3 trains. dev and unseen requests (measuring only, never a training pool) get names
#   that NO training request has (scripts/make_value_swap.py --measure: the measured requests' own names and mixed
#   people's names, minus every training name), in the cell-13 transcripts. it12 with all rules answers them and is
#   compared with its own answers on the source requests: the drop is how much it12 leans on names it has seen
#   (dev shares 62% of its state names with training, the public test 50%). Cell 17 measures every kept candidate
#   on the same sets. -> SEND the printed table
# ===================================================================================================================
import json, shutil
R18, R24, SYNM = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round24', '/content/synth24m'
restore('round24'); os.makedirs(f'{R24}/swapmeasure', exist_ok=True)
for x in ('r24_dev', 'r24_unseen', 'asr_base_dev.jsonl', 'asr_base_unseen.jsonl'):  # only what cell 13 left
    if not os.path.exists(f'{OUT_ROOT}/round18/{x}'):              # (all of round18 is many GB on Drive)
        ensure_drive(); os.makedirs(f'{OUT_ROOT}/round18', exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{OUT_ROOT}/round18/'], check=True)
for key in ('dev', 'unseen'):
    assert os.path.isfile(f'{R18}/r24_{key}/report.md'), 'run cell 13 first (the it12 baseline with all rules)'
IT12_DIR = f'{ADAPTERS}/grpo10_it12'
if not os.path.isfile(f'{IT12_DIR}/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
MSETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}


def swap_measure_set(key):
    """(split dir, ids file, cache) of the measuring copies of `key`, built once per session."""
    name = f'{key}swap_w00'
    split, cache, ids = f'{SYNM}/{name}', f'{R24}/swapmeasure/cache_{key}.jsonl', f'{R24}/swapmeasure/ids_{key}.txt'
    if not os.path.isfile(f'{split}/{name}.jsonl'):
        sh(f'python scripts/make_value_swap.py --base /content/data/train --ids {MSETS[key]} '
           f'--cache {R18}/asr_base_{key}.jsonl --worlds 0 --copies 4 --seed 2727 --id-tag m --prefix {key}swap '
           f'--kinds both --measure --out {SYNM}', f'measuring copies ({key})')
    rows = [json.loads(l) for l in open(f'{split}/{name}.jsonl')]
    with open(ids, 'w') as f:
        f.write('\n'.join(r['id'] for r in rows) + '\n')
    if not os.path.isfile(cache):   # run_eval rewrites its cache: each run gets a copy
        with open(cache, 'w') as out:
            out.write(open(f'{split}/transcripts.jsonl').read())
    return split, ids, cache, sorted({r['source_id'] for r in rows})


def swap_measure(key, adapter, out):
    """Mean score of `adapter` (all rules) on the measuring copies of `key`."""
    split, ids, cache, _ = swap_measure_set(key)
    if not os.path.isfile(f'{out}/report.md'):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy(cache, f'{out}.cache.jsonl')
        sh(f'python eval/run_eval.py --data {split} --config {CFG} --ids {ids} --out {out} '
           f'--asr-cache {out}.cache.jsonl --set {flags(adapter_flags(adapter))}', f'measure {key} {os.path.basename(out)}')
        sync('round24')
    rows = [json.loads(l) for l in open(f'{out}/scores.jsonl') if l.strip()]
    return sum(r['score'] for r in rows) / len(rows), len(rows)


for key in MSETS:
    _, _, _, sources = swap_measure_set(key)
    base_rows = {json.loads(l)['id']: json.loads(l)['score'] for l in open(f'{R18}/r24_{key}/scores.jsonl') if l.strip()}
    src = sum(base_rows[s] for s in sources) / len(sources)
    score, n = swap_measure(key, IT12_DIR, f'{R24}/swapmeasure/it12_{key}')
    print(f'{key}: it12 on {len(sources)} source requests {100 * src:.2f}; on their {n} copies with unseen names '
          f'{100 * score:.2f} ({100 * (score - src):+.2f})')
sync('round24')


# ===================================================================================================================
# CELL 16D · nb18_grpo_val_pool4 (H100 ~45-75 min; NOT while another cell uses the GPU; after cells 16B and 16C, same
#   session): misheard requests in the pool. A name can be swapped only where the recogniser heard it right, so the
#   pool of cells 14-16B leans clean (1-best WER of its sources 0.072 vs 0.095 for all train_fit), while 52 of the 64
#   dev answers it12 gets wrong come with recognition errors. Here every train_fit request whose cross-fit 1-best has
#   at least one wrong word gets copies that change only the app state and the tool names (make_value_swap.py
#   --kinds none: unused apps dropped, apps of other groups installed, order shuffled, world 406 renames the tools;
#   the transcript stays as the recogniser heard it). The requests as they are and their copies are gated like
#   cell 16B. The training pool (pool24c.json) is every mixed request of the four gates; when it is still cleaner
#   than train_fit by more than 0.02 WER, the copies per source request are capped (largest cap that reaches it while
#   the pool keeps 600 requests). -> SEND everything printed
# ===================================================================================================================
import glob, json, random
assert 'wer' in globals() and 'DEV_FAIL' in globals() and 'swap_measure' in globals(), \
    'run cells 16B and 16C first (in this session)'
assert os.path.isfile(f'{R24}/pool24b.json') and os.path.isfile(MERGED24C), 'run cell 16B first (in this session)'
W4 = (0, 406)
# the data-check helpers of cell 16B, on the train rows (a session that ran an older 16B has them on another name)
TRAIN_ROWS = {json.loads(l)['id']: json.loads(l) for l in open('/content/data/train/train.jsonl')}


def mean_wer(ids):
    vals = [wer(words(TRAIN_ROWS[i]['audio_text']), words(CACHE[i]['final_nbest'][0])) for i in ids if i in CACHE]
    return sum(vals) / max(1, len(vals))


def kinds(ids):
    calls = [TRAIN_ROWS[i]['label']['tool_calls'] for i in ids]
    n = max(1, len(calls))
    return (f"ask {sum(any(c['name'] == 'sys.ask_missing_info' for c in cs) for cs in calls) / n:.0%}, "
            f"2+ calls {sum(len(cs) >= 2 for cs in calls) / n:.0%}, "
            f"history {sum(bool(TRAIN_ROWS[i].get('history')) for i in ids) / n:.0%}")


WER_SRC = {i: wer(words(TRAIN_ROWS[i]['audio_text']), words(CACHE[i]['final_nbest'][0])) for i in FIT if i in CACHE}
NOISY = sorted(i for i, v in WER_SRC.items() if v > 0)
print(f'{len(NOISY)} of {len(WER_SRC)} train_fit requests have a wrong word in the cross-fit 1-best '
      f'(their mean WER {sum(WER_SRC[i] for i in NOISY) / max(1, len(NOISY)):.3f})')
IDS_NOISY = f'{R24}/noisy_ids.txt'
with open(IDS_NOISY, 'w') as f:
    f.write('\n'.join(NOISY) + '\n')
MERGED24D = f'{SYN24}/cache_all24d.jsonl'   # train + grpoval + grpoval2 + grpoval3 + grpoval4 transcripts
if not os.path.isfile(MERGED24D):
    sh(f'python scripts/make_value_swap.py --base /content/data/train --ids {IDS_NOISY} '
       f'--holdout eval/splits/holdout_apps.txt --cache {ASR_CACHE} --worlds {",".join(map(str, W4))} --copies 1 '
       f'--seed 2828 --id-tag n --out {SYN24} --prefix grpoval4 --kinds none --drop 0.5 --distract 0.35 --shuffle 0.5',
       'state-only copies of the misheard requests')
    with open(f'{MERGED24D}.partial', 'w') as out:
        for path in [MERGED24C] + [f'{SYN24}/grpoval4_w{w:02d}/transcripts.jsonl' for w in W4]:
            out.write(open(path).read())
    os.replace(f'{MERGED24D}.partial', MERGED24D)
for name, s in json.load(open(f'{SYN24}/grpoval4_stats.json')).items():
    print(name, s)
SPLITS24D = [f'{SYN24}/grpoval4_w{w:02d}' for w in W4]
SRC24D = sorted({json.loads(l)['source_id'] for d in SPLITS24D for l in open(f'{d}/{os.path.basename(d)}.jsonl')})
GATE1_SRC = set(open(f'{R24}/gate_source_ids.txt').read().split())   # gate 1 already answered these as they are
AS_IS = sorted(set(SRC24D) - GATE1_SRC)
print(len(SRC24D), 'misheard source requests with a copy;', len(AS_IS), 'of them also gated as they are')
IDS24D, IDS24D_SRC = f'{R24}/gate4_copy_source_ids.txt', f'{R24}/gate4_as_is_ids.txt'
open(IDS24D, 'w').write('\n'.join(SRC24D) + '\n')
open(IDS24D_SRC, 'w').write('\n'.join(AS_IS) + '\n')
GATE24D = f'{R24}/gate4_rollouts.jsonl'
if not os.path.isfile(GATE24D):
    sh(f"python scripts/rollouts.py --data /content/data/train {' '.join(SPLITS24D)} "
       f"--ids {IDS24D_SRC} {' '.join([IDS24D] * len(SPLITS24D))} --config {CFG} --cache {MERGED24D} --k 4 "
       f"--temperature 1.0 --seed 27 --measure --out {GATE24D}.partial "
       f"--set {flags(adapter_flags(IT12_DIR) + POLICY_ONLY)}", 'gate 4 rollouts (it12, k=4)')
    os.replace(f'{GATE24D}.partial', GATE24D)
    sync('round24')
sh(f'python scripts/grpo_gate.py --rollouts {GATE24D} --min-mixed 100 --pool mixed --out {R24}/gate4', 'gate 4 report')
print(open(f'{R24}/gate4/report.md').read())

# the pool of the four gates, each request with its source request (whose transcript noise it keeps)
SOURCE_OF = {}
for split in glob.glob(f'{SYN24}/grpoval*_w*'):
    name = os.path.basename(split)
    for l in open(f'{split}/{name}.jsonl'):
        s = json.loads(l)
        SOURCE_OF[(name, s['id'])] = s['source_id']
ITEMS = set()
for g in ('gate', 'gate2', 'gate3', 'gate4'):
    for split, ids in json.load(open(f'{R24}/{g}/pool.json'))['splits'].items():
        ITEMS |= {(split, i) for i in ids}
ITEMS = sorted(ITEMS)
src_of = lambda item: item[1] if item[0] == 'train' else SOURCE_OF[item]
assert all(src_of(x) in WER_SRC for x in ITEMS), 'a pool request has no cross-fit transcript'
TARGET_WER = mean_wer(FIT) - 0.02


def capped(items, cap):
    """At most `cap` pool requests per source request (a fixed random choice; None keeps all)."""
    if cap is None:
        return list(items)
    by_src = {}
    for x in items:
        by_src.setdefault(src_of(x), []).append(x)
    out = []
    for src, xs in sorted(by_src.items()):
        random.Random(f'cap:{src}').shuffle(xs)
        out += xs[:cap]
    return sorted(out)


def pool_wer(items):
    return sum(WER_SRC[src_of(x)] for x in items) / max(1, len(items))


print(f'target: pool WER (each pool request counts once, as GRPO draws them) >= {TARGET_WER:.3f} '
      f'(train_fit {mean_wer(FIT):.3f} - 0.02); pool size >= 600')
CHOSEN = None
for cap in (None, 8, 6, 5, 4, 3, 2):
    items = capped(ITEMS, cap)
    print(f'  cap {cap}: {len(items)} requests from {len({src_of(x) for x in items})} sources, WER {pool_wer(items):.3f}')
    if CHOSEN is None and len(items) >= 600 and pool_wer(items) >= TARGET_WER:
        CHOSEN = cap, items
if CHOSEN is None:
    print('NO CAP REACHES THE TARGET: send this output before running cell 17')
else:
    cap, items = CHOSEN
    POOL24C = {}
    for split, i in items:
        POOL24C.setdefault(split, []).append(i)
    json.dump({k: sorted(v) for k, v in sorted(POOL24C.items())}, open(f'{R24}/pool24c.json', 'w'), indent=1)
    srcs = [src_of(x) for x in items]
    print(f'pool24c.json: cap {cap}, {len(items)} requests from {len(set(srcs))} sources, WER {pool_wer(items):.3f}')
    print(f'request kinds: pool24c {kinds(srcs)} | dev answers it12 gets wrong {kinds(DEV_FAIL)}')
sync('round24')


# ===================================================================================================================
# CELL 17 · nb18_grpo24 (H100, several hours, resumable: run it again after a disconnect and it continues; NOT while
#   another cell uses the GPU; after cell 16D, same session): GRPO from it12 on the mixed pool of cells 15-16D
#   (pool24c.json; the run lives in runs/round24/grpo_c, apart from earlier starts on smaller pools), round 10's trainer and
#   settings (lr 5e-6, KL 0.04 to it12, 8 optimizer steps per iteration, 8 answers per request, no rules while
#   sampling) with 128 requests per iteration (the pool is smaller than round 10's). After iterations 4, 8 and 12 the
#   adapter answers dev and unseen as a submission (all rules on, the cell-13 transcripts) and is compared sample by
#   sample with cell 13 (it12: dev 80.59, unseen 76.69). An iteration is kept only if above it12 on BOTH. All 12
#   iterations run (no early stop by default: EARLY_STOP24). -> SEND the printed lines and tables
# ===================================================================================================================
import glob, json, shutil
from lifemate.training.grpo import iteration_prompts
assert 'swap_measure' in globals(), 'run cell 16C first (in this session): cell 17 uses its helpers'
R18, R24, SYN24 = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round24', '/content/synth24'
restore('round24')
for x in ('r24_dev', 'r24_unseen', 'asr_base_dev.jsonl', 'asr_base_unseen.jsonl'):  # only what cell 13 left
    if not os.path.exists(f'{OUT_ROOT}/round18/{x}'):              # (all of round18 is many GB on Drive)
        ensure_drive(); os.makedirs(f'{OUT_ROOT}/round18', exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{OUT_ROOT}/round18/'], check=True)
MERGED24D = f'{SYN24}/cache_all24d.jsonl'
assert os.path.isfile(f'{R24}/pool24c.json') and os.path.isfile(MERGED24D), 'run cell 16D first (in this session)'
RG = f'{R24}/grpo_c'   # a run folder of its own: starts on smaller pools (runs/round24/it1, grpo_b) are left aside
for key in ('dev', 'unseen'):
    assert os.path.isfile(f'{R18}/r24_{key}/report.md'), 'run cell 13 first (the it12 baseline with all rules)'
IT12_DIR = f'{ADAPTERS}/grpo10_it12'
if not os.path.isfile(f'{IT12_DIR}/adapter_config.json'):   # a new session: the adapter is only on Drive
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
POLICY_ONLY = ['runtime.sample_seconds=null', 'runtime.asr_and_agent_seconds=null', 'llm.args.top_p=1.0',
               'llm.args.top_k=0', 'agent.rules=[]']
SPLIT_DIRS = {'train': '/content/data/train', **{os.path.basename(d): d for d in glob.glob(f'{SYN24}/grpoval*_w*')
                                                  if os.path.isdir(d)}}
POOL24 = json.load(open(f'{R24}/pool24c.json'))
pool = [(name, sid) for name, ids in POOL24.items() for sid in ids]
assert all(name in SPLIT_DIRS for name, _ in pool), 'a pool split is missing: run cells 14-16D in this session'
ITERS24, BATCH24, G24, SEED24, EVAL24 = 12, 128, 8, 24, (4, 8, 12)
# a small pool can dip early and recover later: by default every iteration runs and 4, 8 and 12 are all measured;
# set True to stop after iteration 4 when it is more than 1 point below it12 on average (round 10's rule)
EARLY_STOP24 = False
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}


def score_of(run):
    rows = [json.loads(l) for l in open(f'{run}/scores.jsonl') if l.strip()]
    return sum(r['score'] for r in rows) / len(rows)


BASE24 = {key: score_of(f'{R18}/r24_{key}') for key in SETS}
print(len(pool), 'pool requests; it12 with all rules:', {k: round(100 * v, 2) for k, v in BASE24.items()})
DELTA24 = {}
for it in range(1, ITERS24 + 1):
    d = f'{RG}/it{it}'
    os.makedirs(d, exist_ok=True)
    prev = IT12_DIR if it == 1 else f'{RG}/it{it - 1}/trained/adapter'
    state = None if it == 1 else f'{RG}/it{it - 1}/trained/optimizer.pt'
    if not os.path.isfile(f'{d}/trained/train_info.json'):
        assert it == 1 or os.path.isfile(state), f'{state} missing: the run cannot continue the optimizer state'
        by_split = {}
        for name, sid in iteration_prompts(pool, BATCH24, it, SEED24):
            by_split.setdefault(name, []).append(sid)
        for name, ids in by_split.items():
            with open(f'{d}/ids_{name}.txt', 'w') as f:
                f.write('\n'.join(ids) + '\n')
        if not os.path.isfile(f'{d}/rollouts.jsonl'):
            sh(f"python scripts/rollouts.py --data {' '.join(SPLIT_DIRS[n] for n in by_split)} "
               f"--ids {' '.join(f'{d}/ids_{n}.txt' for n in by_split)} --config {CFG} --cache {MERGED24D} "
               f"--k {G24} --temperature 1.0 --seed {SEED24 * 100 + it} --sampled --out {d}/rollouts.jsonl.partial "
               f"--set {flags(adapter_flags(prev) + POLICY_ONLY)}", f'it{it} rollouts')
            os.replace(f'{d}/rollouts.jsonl.partial', f'{d}/rollouts.jsonl')
        more = (f' --policy-adapter {prev}' if it > 1 else '') + (f' --state {state}' if state else '')
        sh(f'python scripts/grpo_train.py --model {LLM} --ref-adapter {IT12_DIR} --rollouts {d}/rollouts.jsonl '
           f'--out {d}/trained --allowed-ids eval/splits/train_fit_seen.txt --lr 5e-6 --kl 0.04 --minibatches 8 '
           f'--temperature 1.0 --seed {SEED24}{more}', f'it{it} GRPO update')
        sync('round24')
        if it > 1 and os.path.isfile(state):   # keep only the latest optimizer state (local and Drive)
            os.remove(state)
            ensure_drive()
            old = f'{DRIVE_RUNS}/round24/grpo_c/it{it - 1}/trained/optimizer.pt'
            if os.path.isfile(old):
                os.remove(old)
    info = json.load(open(f'{d}/trained/train_info.json'))
    last = info['history'][-1]
    print(f"it{it}: answers mean score {info['groups']['mean reward']:.4f}, mixed {info['groups'].get('mixed', 0)}"
          f"/{info['groups']['groups']}, trained answers {info['answers']}, engine gap "
          f"{info.get('engine gap', {}).get('mean', float('nan')):+.4f}, KL {last['kl']:.5f}, "
          f"{info['seconds'] / 60:.0f} min training", flush=True)
    if it in EVAL24:
        DELTA24[it] = {}
        for key in SETS:
            out = f'{RG}/{key}_it{it}'
            if not os.path.isfile(f'{out}/report.md'):
                sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {SETS[key]} --out {out} '
                   f'--asr-cache {R18}/asr_base_{key}.jsonl --set {flags(adapter_flags(f"{d}/trained/adapter"))}',
                   f'eval {key} it{it}')
                sync('round24')
            DELTA24[it][key] = score_of(out) - BASE24[key]
        print(f"  it{it} with all rules: dev {100 * DELTA24[it]['dev']:+.2f}, unseen {100 * DELTA24[it]['unseen']:+.2f} "
              f"points vs it12", flush=True)
        for key in SETS:   # the cell-16C copies with names no training request has (a diagnostic, not the keep rule)
            if os.path.isfile(f'{R24}/swapmeasure/it12_{key}/report.md'):
                new_s, _ = swap_measure(key, f'{d}/trained/adapter', f'{RG}/swap_{key}_it{it}')
                old_s, n = swap_measure(key, IT12_DIR, f'{R24}/swapmeasure/it12_{key}')
                DELTA24[it][f'{key}_swap'] = new_s - old_s
                print(f"    unseen-name copies of {key} ({n}): {100 * (new_s - old_s):+.2f} points vs it12", flush=True)
        if EARLY_STOP24 and it == EVAL24[0] and (DELTA24[it]['dev'] + DELTA24[it]['unseen']) / 2 < -0.01:
            print('early stop: the first measured iteration is more than 1 point below it12 on average')
            break
for key in SETS:
    runs = ' '.join(f'{RG}/{key}_it{it}' for it in DELTA24)
    sh(f'python eval/compare_runs.py {R18}/r24_{key} {runs} --base {R18}/r24_{key} --out {RG}/cmp_{key}.md',
       f'compare {key}')
    print(f'## {key}: it12 (first row) vs GRPO iterations'); print(open(f'{RG}/cmp_{key}.md').read())
kept = [it for it in DELTA24 if DELTA24[it]['dev'] > 0 and DELTA24[it]['unseen'] > 0]
CHOICE24 = max(kept, key=lambda it: DELTA24[it]['dev'] + DELTA24[it]['unseen']) if kept else None
json.dump({'delta': DELTA24, 'choice': CHOICE24}, open(f'{RG}/choice.json', 'w'), indent=1)
if CHOICE24:
    dest = f'{ADAPTERS}/grpo24_it{CHOICE24}'
    if not os.path.isfile(f'{dest}/adapter_config.json'):
        shutil.copytree(f'{RG}/it{CHOICE24}/trained/adapter', dest)
    ensure_drive(); subprocess.run(['rsync', '-a', dest, f'{DRIVE_RUNS}/adapters/'], check=True)
    print(f'kept: grpo24_it{CHOICE24} (saved to Drive adapters/)')
else:
    print('no iteration is above it12 on both dev and unseen: it12 stays')
sync('round24')


# ===================================================================================================================
# CELL 18 · nb18_grpo24_public (H100 ~15-20 min; NOT while another cell uses the GPU; after cell 17): cell 17 kept it12
#   (iteration 12: dev +0.24, unseen -0.12), but every GRPO result also gets a public file (the user's rule), so the
#   iteration-12 adapter answers the whole public split with the submission settings (all rules, the cached public
#   transcripts). The count of answers that differ from the best submitted file (public_r22_rules13.jsonl = 71.38,
#   looked for in runs/submission and /content) says how much the public score can move; that file was merged from
#   partial reruns, so a few differences are run-to-run drift of it12 itself.
#   -> runs/submission/public_r24_grpo24_it12.jsonl (downloaded)  -> SEND the printed lines
# ===================================================================================================================
import json
SUB, AD24 = f'{OUT_ROOT}/submission', f'{OUT_ROOT}/round24/grpo_c/it12/trained/adapter'
restore('submission')
if not os.path.isfile(f'{AD24}/adapter_config.json'):   # a new session: the run is only on Drive
    ensure_drive(); os.makedirs(os.path.dirname(AD24), exist_ok=True)
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round24/grpo_c/it12/trained/adapter', os.path.dirname(AD24) + '/'],
                   check=True)
assert os.path.isfile(f'{AD24}/adapter_config.json'), f'{AD24} not found: cell 17 has not finished iteration 12'
assert os.path.isfile(f'{SUB}/public_asr_cache.jsonl'), 'submission/public_asr_cache.jsonl not found on Drive'
OUT24 = f'{SUB}/public_r24_grpo24_it12.jsonl'
if not os.path.isfile(OUT24):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {OUT24}.partial --set {flags(adapter_flags(AD24))}',
       'public grpo24 it12')
    os.replace(f'{OUT24}.partial', OUT24)
    sync('submission')
new = {r['id']: r for r in map(json.loads, open(OUT24))}
print(len(new), 'lines in', OUT24)
best = next((p for p in (f'{SUB}/public_r22_rules13.jsonl', '/content/public_r22_rules13.jsonl') if os.path.isfile(p)), None)
if best:
    old = {r['id']: r for r in map(json.loads, open(best))}
    diff = sorted(i for i in new if i in old and (new[i]['tool_calls'] != old[i]['tool_calls']
                                                   or new[i]['state_hash'] != old[i]['state_hash']))
    asks = lambda rows: sum(any(c['name'] == 'sys.ask_missing_info' for c in r['tool_calls']) for r in rows.values())
    print(f'{len(diff)} of {len(new)} answers differ from {os.path.basename(best)}; asks {asks(old)} -> {asks(new)}; '
          f'mean calls {sum(len(r["tool_calls"]) for r in old.values()) / len(old):.2f} -> '
          f'{sum(len(r["tool_calls"]) for r in new.values()) / len(new):.2f}')
    print('ids:', ' '.join(diff[:80]))
else:
    print('public_r22_rules13.jsonl not found in runs/submission or /content: upload it to see what changed')
from google.colab import files; files.download(OUT24)


# ###################################################################################################################
# Round 25, proposal A1: training data for the 11 public-test apps in the shape of the real requests.
# The text EDA of round 25 (scripts/text_eda.py) compared the public-app data it12 was trained on (scen_public2) with
# the 291 public requests that use these apps: 13 words against 23, 8% on two apps against 50%, 1.6 calls against 2.5.
# lifemate/synth/scenarios/public_real.py (make_scenarios.py --set real) writes requests of the real shape: a main part
# on a public app and, for half of them, one or two follow-ups on the apps the real requests go on to. States follow
# the simulator code only; no public state, label or request text is used to write a sample (the public transcripts
# and the system's own answers are read once, by text_eda.py, to print the comparison table below).
# dev and unseen have none of these apps, so they can only show "no harm"; the gain can only be seen on public.
# Cells 19-21 run in notebook 12 (setup cells through config cell 7, then nb17 cell 1 to pull this commit).
# ###################################################################################################################


# ===================================================================================================================
# CELL 19 · nb18_real25_set (any runtime, CPU, ~10-20 min): the training set real25 (N_REAL25 requests, seed 25) and a
#   measuring set meas_real25 (300 requests, another seed, never trained on), their synthetic N-best (the error model
#   of the real train transcripts, scripts/noisy_cache.py), the label lint, the comparison with the real public
#   requests, and the gold calls replayed on the N-best (scripts/build_sft.py: a replay that does not reach the gold
#   state is dropped). -> runs/round25/real25_vs_public.md, runs/round25/sft/real25.jsonl  -> SEND the printed lines
# ===================================================================================================================
import json, shutil
R25, SYN25 = f'{OUT_ROOT}/round25', '/content/synth25'
restore('round25'); os.makedirs(f'{R25}/sft', exist_ok=True); os.makedirs(SYN25, exist_ok=True)
LOG = f'{R25}/run.log'
assert os.path.isfile(f'{REPO}/lifemate/synth/scenarios/public_real.py'), 'run nb17 cell 1 (pull) first'
PUBLIC_TOOLS = next((p for p in (f'{DRIVE}/public_tools', '/content/data/public_test') if os.path.isdir(f'{p}/zaic_tools')), None)
assert PUBLIC_TOOLS, 'the public tool definitions were not found (Drive public_tools or /content/data/public_test)'
N_REAL25 = 3000
MAKE25 = (f'python scripts/make_scenarios.py --base /content/data/train --ids eval/splits/train_fit_clean.txt '
          f'--holdout eval/splits/holdout_apps.txt --public-tools {PUBLIC_TOOLS} --set real --disfluent 0.1 --withdraw 0.006 '
          f'--out {SYN25}')
SETS25 = {'real25': (N_REAL25, 25), 'meas_real25': (300, 2526)}
for name, (n, seed) in SETS25.items():
    if not os.path.isfile(f'{SYN25}/{name}/{name}.jsonl'):   # the same seed gives the same set in every session
        sh(f'{MAKE25} --n {n} --seed {seed} --name {name}', f'make {name}')
    if not os.path.isfile(f'{R25}/{name}_noisy_cache.jsonl'):
        sh(f'python scripts/noisy_cache.py --cache {ASR_CACHE} --base /content/data/train --ids eval/splits/train_fit_seen.txt '
           f'--split {SYN25}/{name} --out {R25}/{name}_noisy_cache.jsonl', f'synthetic N-best {name}')
    print(name, open(f'{SYN25}/{name}_stats.json').read()[:300].replace('\n', ' '))
train_text = {json.loads(l)['audio_text'] for l in open(f'{SYN25}/real25/real25.jsonl')}
again = sum(json.loads(l)['audio_text'] in train_text for l in open(f'{SYN25}/meas_real25/meas_real25.jsonl'))
print(f'measuring requests also written in the training set: {again} of 300')
sh(f'python scripts/lint_labels.py --split {SYN25}/real25 {SYN25}/meas_real25 --out {R25}/lint.json --strict', 'label lint')
# the comparison with the real requests of these apps: the public transcripts of the submission and the answers of the
# best submitted file (only to know which requests use a public app and how many calls they take)
SUB = f'{OUT_ROOT}/submission'
restore('submission')
best = next((p for p in (f'{SUB}/public_r22_rules13.jsonl', '/content/public_r22_rules13.jsonl') if os.path.isfile(p)), None)
if best and os.path.isfile(f'{SUB}/public_asr_cache.jsonl'):
    apps11 = 'stocks translator grocery recipes public_transit parking train_bus_tickets ecommerce event_tickets habit_tracker pantry'
    sh(f'python scripts/text_eda.py --real {SUB}/public_asr_cache.jsonl --real-calls {best} --only-apps {apps11} '
       f'--catalog /content/data/public_test/public_test_tools_catalog.json /content/data/train/train_tools_catalog.json '
       f'--new {SYN25}/real25/real25.jsonl --out {R25}/real25_vs_public.md', 'real25 vs the real public requests')
    print(open(f'{R25}/real25_vs_public.md').read())
else:
    print('public_asr_cache.jsonl or public_r22_rules13.jsonl not found: the comparison table is skipped '
          '(upload public_r22_rules13.jsonl to /content to get it)')
if not os.path.isfile(f'{R25}/sft/real25.jsonl'):
    sh(f'python scripts/build_sft.py --data {SYN25}/real25 --config {CFG} --cache {R25}/real25_noisy_cache.jsonl '
       f'--tokenizer {LLM} --out {R25}/sft/real25.jsonl.partial --set {flags()}', 'sft rows real25')
    os.replace(f'{R25}/sft/real25.jsonl.partial', f'{R25}/sft/real25.jsonl')
print('real25 trajectories:', sum(1 for _ in open(f'{R25}/sft/real25.jsonl')), 'of', N_REAL25)
shutil.make_archive(f'{R25}/synth25', 'gztar', SYN25)   # the sets go to Drive with the round (a later session needs them)
sync('round25')


# ===================================================================================================================
# CELL 20 · nb18_real25_train (H100, ~2-4 h training + ~1.5 h measuring, resumable; NOT while another cell uses the
#   GPU; after cell 19): sftA = grpo10_it12 trained one more pass on real25 + a replay of the mixture it12 comes from
#   (same files and relative weights as nb17 cell 11). real25 is NEW_SHARE25 of the pass (a quarter: the pass of round
#   17 that was two thirds new data lost 4.5 points on real speech). lr LR25. Two soups with it12 (scripts/soup_adapters.py).
#   Then it12, sftA and the soups answer meas_real25 (did the training take?), dev and unseen (no harm? the it12
#   baseline is cell 13: dev 80.59, unseen 76.69, same transcripts and rules).
#   Run it twice (the user's plan): BASE25 = 'it12' first, then BASE25 = 'grpo24' (round 24's iteration 12, public
#   71.67; its dev/unseen baseline is cell 17's run): models sftA_g24, soupA70_g24, soupA50_g24.
#   -> runs/round25/eval.md (eval_g24.md for grpo24)  -> SEND the printed table
# ===================================================================================================================
import json, shutil
R18, R25, SYN25 = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round25', '/content/synth25'
restore('round25'); LOG = f'{R25}/run.log'
assert os.path.isfile(f'{R25}/sft/real25.jsonl'), 'run cell 19 first'
if not os.path.isdir(f'{SYN25}/meas_real25'):   # a new session: the sets are in the round's archive
    os.makedirs(SYN25, exist_ok=True); subprocess.run(['tar', 'xzf', f'{R25}/synth25.tar.gz', '-C', SYN25], check=True)
NEW_SHARE25, LR25 = 0.25, 5e-5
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
n_new = rows_of(f'{R25}/sft/real25.jsonl')
n_mix = sum(rows_of(p) * w for p, w in MIX_IT12)
scale = (1 - NEW_SHARE25) / NEW_SHARE25 * n_new / n_mix
DATA25 = [f'{R25}/sft/real25.jsonl'] + [f'{p}:{w * scale:.4f}' for p, w in MIX_IT12]
print(f'new {n_new} + replay {n_mix * scale:.0f} trajectories (new {NEW_SHARE25:.0%}; scale {scale:.3f} of the it12 mixture)')
# the model trained from: 'it12' (grpo10_it12, first run) or 'grpo24' (round 24's GRPO iteration 12, public 71.67;
# second run, the user's choice: both are tried). Each base has its own model names, tables and choice file.
BASE25 = 'it12'
TAG25 = '' if BASE25 == 'it12' else '_g24'
BASE_DIR = {'it12': f'{ADAPTERS}/grpo10_it12', 'grpo24': f'{OUT_ROOT}/round24/grpo_c/it12/trained/adapter'}[BASE25]
if not os.path.isfile(f'{BASE_DIR}/adapter_config.json'):   # only on Drive in a new session
    src = {'it12': f'{DRIVE_RUNS}/adapters/grpo10_it12', 'grpo24': f'{DRIVE_RUNS}/round24/grpo_c/it12/trained/adapter'}[BASE25]
    ensure_drive(); os.makedirs(os.path.dirname(BASE_DIR), exist_ok=True)
    subprocess.run(['rsync', '-a', src, os.path.dirname(BASE_DIR) + '/'], check=True)
assert os.path.isfile(f'{BASE_DIR}/adapter_config.json'), f'{BASE_DIR} not found'
SFT25, SOUP70, SOUP50 = f'sftA{TAG25}', f'soupA70{TAG25}', f'soupA50{TAG25}'
MODELS25 = {BASE25: BASE_DIR, SFT25: f'{ADAPTERS}/{SFT25}', SOUP70: f'{ADAPTERS}/{SOUP70}', SOUP50: f'{ADAPTERS}/{SOUP50}'}
for name in (SFT25, SOUP70, SOUP50):   # trained in another session or on another account: take it from Drive
    if not os.path.isfile(f'{ADAPTERS}/{name}/adapter_config.json') and os.path.isfile(f'{DRIVE_RUNS}/adapters/{name}/adapter_config.json'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{name}', ADAPTERS + '/'], check=True)
if not os.path.isfile(f'{ADAPTERS}/{SFT25}/train_info.json'):
    sh('python -m pytest -q -p no:cacheprovider tests/test_init_adapter.py', 'init-adapter check')
    # a stopped run continues from runs/resume/<name> (checkpoint every 100 steps), on this account or another one
    sh(f'python scripts/train_lora.py --model {LLM} --data {" ".join(DATA25)} --epochs 1 --lr {LR25} '
       f'--init-adapter {BASE_DIR} --out {ADAPTERS}/{SFT25} --resume-dir {DRIVE_RUNS}/resume/{SFT25}', f'train {SFT25}')
    sync('adapters')
print(open(f'{ADAPTERS}/{SFT25}/train_info.json').read()[:600])
for a, name in ((0.7, SOUP70), (0.5, SOUP50)):
    if not os.path.isfile(f'{ADAPTERS}/{name}/soup_info.json'):
        sh(f'python scripts/soup_adapters.py --adapters {BASE_DIR} {ADAPTERS}/{SFT25} --weights {a} {1 - a:.1f} '
           f'--out {ADAPTERS}/{name}', f'soup {name}')
        sync('adapters')
R24 = f'{OUT_ROOT}/round24'
for x in ('r24_dev', 'r24_unseen', 'asr_base_dev.jsonl', 'asr_base_unseen.jsonl'):   # cell 13: the it12 baseline
    if not os.path.exists(f'{R18}/{x}'):
        ensure_drive(); os.makedirs(R18, exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{R18}/'], check=True)
if BASE25 == 'grpo24':   # cell 17 measured grpo24 it12 on dev and unseen with the same transcripts and rules
    for key in ('dev', 'unseen'):
        if not os.path.isfile(f'{R24}/grpo_c/{key}_it12/report.md'):
            ensure_drive(); os.makedirs(f'{R24}/grpo_c', exist_ok=True)
            subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round24/grpo_c/{key}_it12', f'{R24}/grpo_c/'], check=True)
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}
EVAL25 = {'meas_real25': (f'{SYN25}/meas_real25', '', f'{R25}/meas_real25_noisy_cache.jsonl'),
          'dev': ('/content/data/train', f'--ids {SETS["dev"]}', f'{R18}/asr_base_dev.jsonl'),
          'unseen': ('/content/data/train', f'--ids {SETS["unseen"]}', f'{R18}/asr_base_unseen.jsonl')}
KNOWN25 = ({('dev', 'it12'): f'{R18}/r24_dev', ('unseen', 'it12'): f'{R18}/r24_unseen'} if BASE25 == 'it12' else
           {('dev', 'grpo24'): f'{R24}/grpo_c/dev_it12', ('unseen', 'grpo24'): f'{R24}/grpo_c/unseen_it12'})
score25 = {}
for key, (data, ids, cache) in EVAL25.items():
    runs = []
    for name, path in MODELS25.items():
        out = KNOWN25.get((key, name), f'{R25}/{key}_{name}')
        if not os.path.isfile(f'{out}/report.md'):
            sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
               f'--set {flags(adapter_flags(path))}', f'eval {key} {name}')
            sync('round25')
        runs.append(out)
        rows = [json.loads(l) for l in open(f'{out}/scores.jsonl') if l.strip()]
        score25[(key, name)] = 100 * sum(r['score'] for r in rows) / len(rows)
    subprocess.run(f'python eval/compare_runs.py {" ".join(runs)} --base {runs[0]} --out {R25}/cmp25_{key}{TAG25}.md > /dev/null',
                   shell=True, check=True, cwd=REPO)
lines = [f'# Round 25, A1: {BASE25} vs {SFT25} (real-shaped public-app data) and its soups', '',
         f'| model | meas_real25 | dev | unseen | dev vs {BASE25} | unseen vs {BASE25} |', '|---|---|---|---|---|---|']
for m in MODELS25:
    lines.append(f'| {m} | ' + ' | '.join(f"{score25[(k, m)]:.2f}" for k in EVAL25) +
                 f" | {score25[('dev', m)] - score25[('dev', BASE25)]:+.2f} | {score25[('unseen', m)] - score25[('unseen', BASE25)]:+.2f} |")
lines += ['', 'dev (232) and unseen (142) have none of the 11 public-only apps: they show harm, not the gain. One request is',
          '0.43 points on dev and 0.70 on unseen; the interval of either set is about +-2.6 points.']
for key in EVAL25:
    lines += ['', f'## {key} (first row is {BASE25})', open(f'{R25}/cmp25_{key}{TAG25}.md').read()]
open(f'{R25}/eval{TAG25}.md', 'w').write('\n'.join(lines) + '\n')
# a public file for every model that stays within one point of the base on dev and on unseen (cell 21)
NO_HARM25 = [m for m in MODELS25 if m != BASE25 and all(score25[(k, m)] >= score25[(k, BASE25)] - 1.0 for k in ('dev', 'unseen'))]
json.dump({'base': BASE25, 'score': {f'{k}/{m}': v for (k, m), v in score25.items()}, 'no_harm': NO_HARM25},
          open(f'{R25}/choice{TAG25}.json', 'w'), indent=1)
sync('round25')
print('\n'.join(lines[:8])); print(f'within one point of {BASE25} on dev and unseen:', NO_HARM25 or 'none')
from google.colab import files; files.download(f'{R25}/eval{TAG25}.md')


# ===================================================================================================================
# CELL 21 · nb18_real25_public (H100 ~15-20 min per model; NOT while another cell uses the GPU; after cell 20): the
#   public file of each model in PUBLIC25 with the submission settings (all rules, the cached public transcripts).
#   By default the models cell 20 found within one point of it12 on dev and unseen; set PUBLIC25 by hand to choose.
#   For each file: how many answers differ from the public file of its base (it12: public_r22_rules13.jsonl = 71.38;
#   grpo24: public_r24_grpo24_it12.jsonl = 71.67, cell 18), split
#   into the requests that use one of the 11 public-only apps (where A1 should act) and the others (where it should not).
#   -> runs/submission/public_r25_<model>.jsonl (downloaded)  -> SEND the printed lines, then submit the files
# ===================================================================================================================
import json
R25, SUB = f'{OUT_ROOT}/round25', f'{OUT_ROOT}/submission'
restore('round25'); restore('submission'); LOG = f'{R25}/run.log'
BASE25 = 'it12'   # as in cell 20: 'it12', then 'grpo24'
TAG25 = '' if BASE25 == 'it12' else '_g24'
PUBLIC25 = None   # None = cell 20's list; or e.g. ['soupA70', 'sftA']
if PUBLIC25 is None:
    PUBLIC25 = json.load(open(f'{R25}/choice{TAG25}.json'))['no_harm']
assert PUBLIC25, f'cell 20 found no model within one point of {BASE25}: set PUBLIC25 by hand to make a file anyway'
assert os.path.isfile(f'{SUB}/public_asr_cache.jsonl'), 'submission/public_asr_cache.jsonl not found on Drive'
APPS11 = {'stocks', 'translator', 'grocery', 'recipes', 'public_transit', 'parking', 'train_bus_tickets', 'ecommerce',
          'event_tickets', 'habit_tracker', 'pantry'}
BASE_FILE = 'public_r22_rules13.jsonl' if BASE25 == 'it12' else 'public_r24_grpo24_it12.jsonl'
best = next((p for p in (f'{SUB}/{BASE_FILE}', f'/content/{BASE_FILE}') if os.path.isfile(p)), None)
old = {r['id']: r for r in map(json.loads, open(best))} if best else {}
uses11 = lambda r: any(c['name'].split('.')[0] in APPS11 for c in r['tool_calls'])
for name in PUBLIC25:
    path = f'{ADAPTERS}/{name}'
    if not os.path.isfile(f'{path}/adapter_config.json'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{name}', ADAPTERS + '/'], check=True)
    out = f'{SUB}/public_r25_{name}.jsonl'
    if not os.path.isfile(out):
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
           f'--asr-cache {SUB}/public_asr_cache.jsonl --out {out}.partial --set {flags(adapter_flags(path))}', f'public {name}')
        os.replace(f'{out}.partial', out)
        sync('submission')
    new = {r['id']: r for r in map(json.loads, open(out))}
    print(name, len(new), 'lines in', out)
    if old:
        diff = [i for i in new if i in old and (new[i]['tool_calls'] != old[i]['tool_calls'] or new[i]['state_hash'] != old[i]['state_hash'])]
        on11 = [i for i in diff if uses11(old[i]) or uses11(new[i])]
        n11 = sum(uses11(old[i]) or uses11(new[i]) for i in new if i in old)
        calls = lambda rows, ids: sum(len(rows[i]['tool_calls']) for i in ids) / max(1, len(ids))
        ids11 = [i for i in new if i in old and (uses11(old[i]) or uses11(new[i]))]
        print(f'  {len(diff)} of {len(new)} answers differ from {os.path.basename(best)}: {len(on11)} of the {n11} public-app requests, '
              f'{len(diff) - len(on11)} of the {len(new) - n11} others; mean calls on public-app requests '
              f'{calls(old, ids11):.2f} -> {calls(new, ids11):.2f}')
    else:
        print(f'  {BASE_FILE} not found in runs/submission or /content: upload it to see what changed')
from google.colab import files
for name in PUBLIC25:
    files.download(f'{SUB}/public_r25_{name}.jsonl')


# ===================================================================================================================
# CELL 21B · nb18_real25_newapps (H100 ~20-40 min; NOT while another cell uses the GPU; after cell 20, for each
#   BASE25): the private test has apps no one trained on (about 11-15% of it, as far as the organisers said), which
#   the public score cannot show. unseen (4 train apps held out) is in cell 20; this cell adds round 4's gate of 8
#   invented apps no adapter was trained on (v4_gate, synthetic N-best), all models of cell 20 with today's rules.
#   -> runs/round25/newapps<TAG>.md  -> SEND the printed table
# ===================================================================================================================
import json
R25 = f'{OUT_ROOT}/round25'
restore('round25'); LOG = f'{R25}/run.log'
BASE25 = 'it12'   # as in cell 20
TAG25 = '' if BASE25 == 'it12' else '_g24'
BASE_DIR = {'it12': f'{ADAPTERS}/grpo10_it12', 'grpo24': f'{OUT_ROOT}/round24/grpo_c/it12/trained/adapter'}[BASE25]
MODELS25 = {BASE25: BASE_DIR, **{n: f'{ADAPTERS}/{n}' for n in (f'sftA{TAG25}', f'soupA70{TAG25}', f'soupA50{TAG25}')}}
for name, path in MODELS25.items():
    assert os.path.isfile(f'{path}/adapter_config.json'), f'{path} missing: run cell 20 with BASE25 = {BASE25!r} first'
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True)
    subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
score21b, runs = {}, []
for name, path in MODELS25.items():
    out = f'{R25}/v4_gate_{name}'
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data {SYN}/v4_gate --config {CFG} --out {out} '
           f'--asr-cache {OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl --set {flags(adapter_flags(path))}', f'eval v4_gate {name}')
        sync('round25')
    runs.append(out)
    rows = [json.loads(l) for l in open(f'{out}/scores.jsonl') if l.strip()]
    score21b[name] = (100 * sum(r['score'] for r in rows) / len(rows), len(rows))
subprocess.run(f'python eval/compare_runs.py {" ".join(runs)} --base {runs[0]} --out {R25}/cmp_v4_gate{TAG25}.md > /dev/null',
               shell=True, check=True, cwd=REPO)
choice = json.load(open(f'{R25}/choice{TAG25}.json'))
lines = [f'# Round 25, A1 on apps no one trained on (base {BASE25})', '',
         '| model | v4_gate (8 invented apps) | vs base | unseen (cell 20) | vs base |', '|---|---|---|---|---|']
for m in MODELS25:
    u = choice['score'].get(f'unseen/{m}')
    lines.append(f'| {m} | {score21b[m][0]:.2f} | {score21b[m][0] - score21b[BASE25][0]:+.2f} | '
                 f"{u:.2f} | {u - choice['score'][f'unseen/{BASE25}']:+.2f} |")
lines += ['', f'v4_gate has {score21b[BASE25][1]} requests.', '', open(f'{R25}/cmp_v4_gate{TAG25}.md').read()]
open(f'{R25}/newapps{TAG25}.md', 'w').write('\n'.join(lines) + '\n')
sync('round25')
print('\n'.join(lines[:8 + len(MODELS25)]))
from google.colab import files; files.download(f'{R25}/newapps{TAG25}.md')

# ###################################################################################################################
# Round 25, proposal A2: pseudo labels on the public test (the user: training on the model's own predictions on the
# public test is allowed). scripts/pseudo_labels.py: the greedy answer and K22 sampled answers of one model per request;
# a request is kept when the greedy answer agrees with the answer most samples agree with (agreement = the competition
# metric between two answers) and that answer has enough votes. The vote threshold is set where the kept answers are
# right at least 95% of the time on dev and unseen (round 27: one threshold for both groups; meas_real25 no longer
# vouches for the public-only apps). No threshold reaching 95% means no pseudo label.
# Needs only the greedy runs of MODEL22 on dev and unseen (it12: cell 13's).
# ###################################################################################################################


# ===================================================================================================================
# CELL 22 · nb18_pseudo_label (H100 ~1.5-2 h; NOT while another cell uses the GPU): MODEL22's sampled answers on dev
#   and unseen (measurement rows: scores only, no conversation, never training data), the gate table, then the public
#   greedy file of MODEL22 and its sampled answers on the 634 public requests, and the pseudo-labelled trajectories.
#   Sampling uses the submission settings (all rules on, same transcripts) at T22.
#   Round 27: ONE filter, chosen on dev and unseen (real speech), holds for both groups (pseudo_labels.py --one-filter).
#   meas_real25 is no longer a gate set: it comes from the templates of A1's training data, and A1 scored +6 to +15
#   on it while losing about 2 points on public.
#   GROUPS22: the groups that get pseudo labels (both by default; set ('train_apps',) to label only train-app requests).
#   -> runs/round25/pseudo/gate.md, runs/round25/pseudo/pseudo_public.jsonl  -> SEND gate.md and the printed lines
# ===================================================================================================================
import json
R18, R25, SYN25, SUB = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round25', '/content/synth25', f'{OUT_ROOT}/submission'
restore('round25'); restore('submission'); LOG = f'{R25}/run.log'
assert os.path.isfile(f'{REPO}/scripts/pseudo_labels.py'), 'run nb17 cell 1 (pull) first'
MODEL22 = 'it12'   # the model whose answers become labels: 'it12', 'grpo24' or an A1 model (round 25's A1 lost about 2
                   # points on public: soupA70 69.54, soupA50 69.44 vs 71.38, so A2 starts from it12)
GROUPS22 = ('train_apps', 'public_apps')
K22, T22 = 8, 0.8
P22 = f'{R25}/pseudo_{MODEL22}'
os.makedirs(P22, exist_ok=True)
G24 = f'{OUT_ROOT}/round24/grpo_c/it12/trained/adapter'
path22 = {'it12': f'{ADAPTERS}/grpo10_it12', 'grpo24': G24}.get(MODEL22, f'{ADAPTERS}/{MODEL22}')
if not os.path.isfile(f'{path22}/adapter_config.json'):
    src = f'{DRIVE_RUNS}/round24/grpo_c/it12/trained/adapter' if MODEL22 == 'grpo24' else f'{DRIVE_RUNS}/adapters/{os.path.basename(path22)}'
    ensure_drive(); os.makedirs(os.path.dirname(path22), exist_ok=True)
    subprocess.run(['rsync', '-a', src, os.path.dirname(path22) + '/'], check=True)
for x in ('r24_dev', 'r24_unseen', 'asr_base_dev.jsonl', 'asr_base_unseen.jsonl'):
    if not os.path.exists(f'{R18}/{x}'):
        ensure_drive(); os.makedirs(R18, exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{R18}/'], check=True)
R24 = f'{OUT_ROOT}/round24'
greedy_run = lambda key: (f'{R18}/r24_{key}' if MODEL22 == 'it12' and key in ('dev', 'unseen') else
                          f'{R24}/grpo_c/{key}_it12' if MODEL22 == 'grpo24' and key in ('dev', 'unseen') else
                          f'{R25}/{key}_{MODEL22}')
GATE22 = {'dev': ('/content/data/train', 'eval/splits/train_dev.txt', f'{R18}/asr_base_dev.jsonl'),
          'unseen': ('/content/data/train', 'eval/splits/train_dev_unseen.txt', f'{R18}/asr_base_unseen.jsonl')}
SAMPLE22 = f'--k {K22} --temperature {T22} --seed 25 --keep-rules'
specs = []
for key, (data, ids, cache) in GATE22.items():
    assert os.path.isfile(f'{greedy_run(key)}/submission.jsonl'), f'{greedy_run(key)} missing: the greedy run of {MODEL22} on {key}'
    out = f'{P22}/measure_{key}.jsonl'
    if not os.path.isfile(out):
        sh(f'python scripts/rollouts.py --data {data} --ids {ids} --config {CFG} --cache {cache} {SAMPLE22} --measure '
           f'--out {out}.partial --set {flags(NO_LIMIT + adapter_flags(path22))}', f'sampled answers {key}')
        os.replace(f'{out}.partial', out)
        sync('round25')
    specs.append(f'{key}={data}:{out}:{greedy_run(key)}/submission.jsonl')
sh(f'python scripts/pseudo_labels.py gate --set {" ".join(specs)} --one-filter --out {P22}/gate.md --choice {P22}/choice.json',
   'pseudo-label gate')
print(open(f'{P22}/gate.md').read())
used22 = json.load(open(f'{P22}/choice.json'))
used22['share'] = {g: (c if g in GROUPS22 else None) for g, c in used22['share'].items()}
json.dump(used22, open(f'{P22}/choice_used.json', 'w'), indent=1)
choice22 = used22['share']
if not any(choice22.values()):
    print(f'no group of {GROUPS22} reaches the gate: A2 stops here (no pseudo label is precise enough)')
else:
    GREEDY22 = {'grpo24': f'{SUB}/public_r24_grpo24_it12.jsonl',   # it12: the submitted file (71.38), same settings
                'it12': f'{SUB}/public_r22_rules13.jsonl'}.get(MODEL22, f'{SUB}/public_r25_{MODEL22}.jsonl')
    if not os.path.isfile(GREEDY22):
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
           f'--asr-cache {SUB}/public_asr_cache.jsonl --out {GREEDY22}.partial --set {flags(adapter_flags(path22))}',
           f'public {MODEL22}')
        os.replace(f'{GREEDY22}.partial', GREEDY22)
        sync('submission')
    with open(f'{P22}/public_ids.txt', 'w') as f:
        f.write('\n'.join(json.loads(l)['id'] for l in open(GREEDY22)) + '\n')
    ROLL22 = f'{P22}/public_rollouts.jsonl'
    if not os.path.isfile(ROLL22):
        sh(f'python scripts/rollouts.py --data /content/data/public_test --ids {P22}/public_ids.txt --config {CFG} '
           f'--cache {SUB}/public_asr_cache.jsonl {SAMPLE22} --unlabelled --out {ROLL22}.partial '
           f'--set {flags(NO_LIMIT + adapter_flags(path22))}', 'sampled answers public')
        os.replace(f'{ROLL22}.partial', ROLL22)
        sync('round25')
    sh(f'python scripts/pseudo_labels.py select --data /content/data/public_test --rollouts {ROLL22} --greedy {GREEDY22} '
       f'--choice {P22}/choice_used.json --out {P22}/pseudo_public.jsonl', 'select pseudo labels')
    print(''.join(open(LOG).readlines()[-4:]))
    print('pseudo-labelled trajectories:', sum(1 for _ in open(f'{P22}/pseudo_public.jsonl')))
sync('round25')
from google.colab import files; files.download(f'{P22}/gate.md')


# ===================================================================================================================
# CELL 23 · nb18_pseudo_train (H100 ~1-2 h training + ~1.5 h measuring + ~20 min per public file, resumable; NOT
#   while another cell uses the GPU; after cell 22 kept pseudo labels): sftP = MODEL22 trained one more pass on the
#   pseudo-labelled trajectories + the replay of the mixture MODEL22 comes from (the it12 mixture; for an A1 model also
#   real25 at its cell-20 share), the pseudo labels being NEW_SHARE23 of the pass, lr LR23; two soups with MODEL22.
#   They answer dev, unseen and v4_gate. Round 27 (meas_real25 dropped): the gain over MODEL22 on dev and unseen pooled
#   by request decides, given for the hard tier (ids from 500 on) as well (eval/real_gain.py); v4_gate (generated, 8
#   invented apps) is a check only. Each model with a pooled gain above zero gets a public file, which judges.
#   -> runs/round25/pseudo_<MODEL22>/eval.md, runs/submission/public_r25_<model>.jsonl
#   -> SEND the printed lines, then submit the files
# ===================================================================================================================
import json
R18, R25, SYN25, SUB = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round25', '/content/synth25', f'{OUT_ROOT}/submission'
restore('round25'); restore('submission'); LOG = f'{R25}/run.log'
MODEL22 = 'it12'   # as in cell 22
NEW_SHARE23, LR23 = 0.25, 5e-5
P22 = f'{R25}/pseudo_{MODEL22}'
PSEUDO = f'{P22}/pseudo_public.jsonl'
assert os.path.isfile(PSEUDO) and os.path.getsize(PSEUDO) > 0, 'cell 22 kept no pseudo label: nothing to train'
path22 = {'it12': f'{ADAPTERS}/grpo10_it12', 'grpo24': f'{OUT_ROOT}/round24/grpo_c/it12/trained/adapter'}.get(MODEL22, f'{ADAPTERS}/{MODEL22}')
assert os.path.isfile(f'{path22}/adapter_config.json'), f'{path22} missing: run cell 22 first in this session'
S2, S3 = f'{OUT_ROOT}/sft', f'{OUT_ROOT}/round3/sft'
restore('sft')
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round3', exist_ok=True)
subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round3/sft', f'{OUT_ROOT}/round3/'], check=True)
MIX_IT12 = ([(f'{S2}/gold_asr_seen.jsonl', 2), (f'{S2}/gold_ref_seen.jsonl', 1)]
            + [(f'{S2}/synth_w{w:02d}.jsonl', 0.25) for w in range(16)]
            + [(f'{S2}/{n}.jsonl', 0.2) for n in ('scen_public2', 'scen_invented2')]
            + [(f'{S2}/{p}_w{w:02d}.jsonl', 0.04) for p in ('scenpub2', 'sceninv2') for w in range(1, 5)]
            + [(f'{S3}/hard_train.jsonl', 0.5)] + [(f'{S3}/hardw_w{w:02d}.jsonl', 0.2) for w in (1, 2)])
rows_of = lambda p: sum(1 for _ in open(p))
n_mix = sum(rows_of(p) * w for p, w in MIX_IT12)
MIX23 = list(MIX_IT12)
if MODEL22 not in ('it12', 'grpo24'):   # an A1 model: real25 keeps the share it had in cell 20 inside the replay
    real25 = f'{R25}/sft/real25.jsonl'
    MIX23.append((real25, 0.25 / 0.75 * n_mix / rows_of(real25)))
missing = [p for p, _ in MIX23 if not os.path.isfile(p)]
assert not missing, f'not found: {missing}'
n_new = rows_of(PSEUDO)
n_mix23 = sum(rows_of(p) * w for p, w in MIX23)
scale = (1 - NEW_SHARE23) / NEW_SHARE23 * n_new / n_mix23
DATA23 = [PSEUDO] + [f'{p}:{w * scale:.4f}' for p, w in MIX23]
print(f'pseudo {n_new} + replay {n_mix23 * scale:.0f} trajectories (pseudo {NEW_SHARE23:.0%}; scale {scale:.3f})')
NAME23 = f'sftP_{MODEL22}'
MODELS23 = {MODEL22: path22, NAME23: f'{ADAPTERS}/{NAME23}', f'soupP70_{MODEL22}': f'{ADAPTERS}/soupP70_{MODEL22}',
            f'soupP50_{MODEL22}': f'{ADAPTERS}/soupP50_{MODEL22}'}
for name, path in MODELS23.items():
    if not os.path.isfile(f'{path}/adapter_config.json') and os.path.isfile(f'{DRIVE_RUNS}/adapters/{os.path.basename(path)}/adapter_config.json'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{os.path.basename(path)}', ADAPTERS + '/'], check=True)
if not os.path.isfile(f'{ADAPTERS}/{NAME23}/train_info.json'):
    sh(f'python scripts/train_lora.py --model {LLM} --data {" ".join(DATA23)} --epochs 1 --lr {LR23} '
       f'--init-adapter {path22} --out {ADAPTERS}/{NAME23} --resume-dir {DRIVE_RUNS}/resume/{NAME23}', f'train {NAME23}')
    sync('adapters')
print(open(f'{ADAPTERS}/{NAME23}/train_info.json').read()[:600])
for a in (0.7, 0.5):
    name = f'soupP{int(a * 100)}_{MODEL22}'
    if not os.path.isfile(f'{ADAPTERS}/{name}/soup_info.json'):
        sh(f'python scripts/soup_adapters.py --adapters {path22} {ADAPTERS}/{NAME23} --weights {a} {1 - a:.1f} '
           f'--out {ADAPTERS}/{name}', f'soup {name}')
        sync('adapters')
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}
EVAL23 = {'dev': ('/content/data/train', f'--ids {SETS["dev"]}', f'{R18}/asr_base_dev.jsonl'),
          'unseen': ('/content/data/train', f'--ids {SETS["unseen"]}', f'{R18}/asr_base_unseen.jsonl'),
          'v4_gate': (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl')}
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)   # v4_gate, as in cell 21B
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True); subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
known = lambda key, name: (f'{R18}/r24_{key}' if name == 'it12' and key in ('dev', 'unseen') else
                           f'{OUT_ROOT}/round24/grpo_c/{key}_it12' if name == 'grpo24' and key in ('dev', 'unseen') else
                           f'{R25}/{key}_{name}' if name == MODEL22 else f'{P22}/{key}_{name}')
runs23 = {}
score23 = {}
for key, (data, ids, cache) in EVAL23.items():
    runs = []
    for name, path in MODELS23.items():
        out = known(key, name)
        if not os.path.isfile(f'{out}/report.md'):
            sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
               f'--set {flags(adapter_flags(path))}', f'eval {key} {name}')
            sync('round25')
        runs.append(out)
        runs23[(key, name)] = out
        rows = [json.loads(l) for l in open(f'{out}/scores.jsonl') if l.strip()]
        score23[(key, name)] = 100 * sum(r['score'] for r in rows) / len(rows)
    subprocess.run(f'python eval/compare_runs.py {" ".join(runs)} --base {runs[0]} --out {P22}/cmp_{key}.md > /dev/null',
                   shell=True, check=True, cwd=REPO)
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
real23 = {m: real_gain.gain(real_gain.pooled([runs23[('dev', MODEL22)], runs23[('unseen', MODEL22)]]),
                            real_gain.pooled([runs23[('dev', m)], runs23[('unseen', m)]])) for m in MODELS23}
lines = [f'# Round 27, A2: {MODEL22} vs {NAME23} (pseudo labels on public) and its soups', '',
         f'dev + unseen pooled by request ({real23[MODEL22]["all"]["n"]}), gains over {MODEL22}:', ''] + real_gain.HEADER
lines += [real_gain.line(m, real23[m]) for m in MODELS23]
lines += ['', '| model | v4_gate (check only) | vs base |', '|---|---|---|']
lines += [f"| {m} | {score23[('v4_gate', m)]:.2f} | {score23[('v4_gate', m)] - score23[('v4_gate', MODEL22)]:+.2f} |" for m in MODELS23]
lines += ['', 'Hard tier = organiser ids from 500 on (the kinds the public and private tests are made of). A pooled gain '
          'whose interval spans zero is a tie; the public score judges.']
for key in EVAL23:
    lines += ['', f'## {key} (first row is {MODEL22})', open(f'{P22}/cmp_{key}.md').read()]
open(f'{P22}/eval.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines[:14 + 2 * len(MODELS23)]))
NO_HARM23 = [m for m in MODELS23 if m != MODEL22 and real23[m]['all']['gain'] > 0]
print(f'above {MODEL22} on dev + unseen pooled:', NO_HARM23 or 'none')
APPS11 = {'stocks', 'translator', 'grocery', 'recipes', 'public_transit', 'parking', 'train_bus_tickets', 'ecommerce',
          'event_tickets', 'habit_tracker', 'pantry'}
uses11 = lambda r: any(c['name'].split('.')[0] in APPS11 for c in r['tool_calls'])
base_pub = {r['id']: r for r in map(json.loads, open({'grpo24': f'{SUB}/public_r24_grpo24_it12.jsonl',
                                                      'it12': f'{SUB}/public_r22_rules13.jsonl'}.get(
                                                          MODEL22, f'{SUB}/public_r25_{MODEL22}.jsonl')))}
from google.colab import files
for name in NO_HARM23:
    out = f'{SUB}/public_r25_{name}.jsonl'
    if not os.path.isfile(out):
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
           f'--asr-cache {SUB}/public_asr_cache.jsonl --out {out}.partial --set {flags(adapter_flags(MODELS23[name]))}',
           f'public {name}')
        os.replace(f'{out}.partial', out)
        sync('submission')
    new = {r['id']: r for r in map(json.loads, open(out))}
    diff = [i for i in new if i in base_pub and (new[i]['tool_calls'] != base_pub[i]['tool_calls'] or new[i]['state_hash'] != base_pub[i]['state_hash'])]
    on11 = [i for i in diff if uses11(base_pub[i]) or uses11(new[i])]
    print(f'{name}: {len(diff)} of {len(new)} answers differ from {MODEL22} ({len(on11)} on public-app requests)')
    files.download(out)
sync('round25')
files.download(f'{P22}/eval.md')

# ###################################################################################################################
# Round 26, proposal A3: GRPO again, on a pool at the proportions of the real requests (scripts/grpo_pool.py). Round
# 24's pool followed what its gates happened to find (contacts in 53% of it, one weather-branch family 24%, travel 2%)
# and its reward went 0.75 -> 0.94 with no change on dev and unseen. Here the candidates are the real train requests
# as they are, fresh swapped copies of them, a fresh public-app set in the shape of the real requests (A1's templates,
# another seed: never trained on) and a fresh set on the invented apps (not the v4_gate apps, not the three held out);
# the starting adapter answers each 4 times, and the pool takes the mixed ones in two parts, as the user frames the
# private test (the proportions of the public test; its apps the train requests never use are brand-new apps there):
# 54% on train apps at the group shares of the real train requests and of the public answers on train apps, 46% on
# other apps at the group shares of the public answers on them, with caps per family, per source request and on asks.
# START26 is the best model after the earlier steps by the gain on dev and unseen pooled (round 27, eval/real_gain.py).
# ###################################################################################################################


# ===================================================================================================================
# CELL 24 · nb18_a3_pool (H100 ~2-3 h, resumable; NOT while another cell uses the GPU; after A1 / A2 chose START26):
#   the candidates (CPU, ~15 min, rebuilt identically in every session), the gate rollouts of START26 (k=4,
#   temperature 1, no rules, ~4,600 requests), the group targets and the pool.
#   -> runs/round26/pool26.json, runs/round26/pool_report.md  -> SEND the printed tables
# ===================================================================================================================
import json, shutil
R25, R26, SYN25, SYN26 = f'{OUT_ROOT}/round25', f'{OUT_ROOT}/round26', '/content/synth25', '/content/synth26'
restore('round25'); restore('round26'); os.makedirs(R26, exist_ok=True); os.makedirs(SYN26, exist_ok=True)
LOG = f'{R26}/run.log'
START26 = 'it12'   # the winner after A1 and A2: an adapter name in ADAPTERS ('it12' = grpo10_it12)
assert os.path.isfile(f'{REPO}/scripts/grpo_pool.py'), 'run nb17 cell 1 (pull) first'
r = subprocess.run('python -m pytest -q -p no:cacheprovider tests/test_grpo_pool.py', shell=True, stdout=subprocess.PIPE,
                   stderr=subprocess.STDOUT, text=True, cwd=REPO)
print('\n'.join(r.stdout.splitlines()[-3:]))
assert r.returncode == 0, 'the pool tests failed on this runtime: send the output above'
START_DIR = f'{ADAPTERS}/grpo10_it12' if START26 == 'it12' else f'{ADAPTERS}/{START26}'
if not os.path.isfile(f'{START_DIR}/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{os.path.basename(START_DIR)}', ADAPTERS + '/'], check=True)
assert os.path.isfile(f'{START_DIR}/adapter_config.json'), f'{START_DIR} not found'
json.dump({'start': START26, 'dir': START_DIR}, open(f'{R26}/start.json', 'w'))
POLICY_ONLY = ['runtime.sample_seconds=null', 'runtime.asr_and_agent_seconds=null', 'llm.args.top_p=1.0',
               'llm.args.top_k=0', 'agent.rules=[]']
PUBLIC_TOOLS = next((p for p in (f'{DRIVE}/public_tools', '/content/data/public_test') if os.path.isdir(f'{p}/zaic_tools')), None)
assert PUBLIC_TOOLS, 'the public tool definitions were not found (Drive public_tools or /content/data/public_test)'
# 1. a fresh public-app set (A1's templates, seed 2600: neither real25 nor meas_real25)
if not os.path.isfile(f'{SYN26}/pool_real26/pool_real26.jsonl'):
    sh(f'python scripts/make_scenarios.py --base /content/data/train --ids eval/splits/train_fit_clean.txt '
       f'--holdout eval/splits/holdout_apps.txt --public-tools {PUBLIC_TOOLS} --set real --disfluent 0.1 --withdraw 0.006 '
       f'--n 1200 --seed 2600 --name pool_real26 --out {SYN26}', 'make pool_real26')
if not os.path.isfile(f'{R26}/pool_real26_noisy_cache.jsonl'):
    sh(f'python scripts/noisy_cache.py --cache {ASR_CACHE} --base /content/data/train --ids eval/splits/train_fit_seen.txt '
       f'--split {SYN26}/pool_real26 --out {R26}/pool_real26_noisy_cache.jsonl', 'synthetic N-best pool_real26')
if not os.path.isdir(f'{SYN25}/meas_real25'):
    os.makedirs(SYN25, exist_ok=True); subprocess.run(['tar', 'xzf', f'{R25}/synth25.tar.gz', '-C', SYN25], check=True)
measured_text = {json.loads(l)['audio_text'] for l in open(f'{SYN25}/meas_real25/meas_real25.jsonl')}
real26 = [json.loads(l) for l in open(f'{SYN26}/pool_real26/pool_real26.jsonl')]
IDS_REAL26 = f'{R26}/pool_real26_ids.txt'   # a request also written in meas_real25 stays out of the pool
open(IDS_REAL26, 'w').write('\n'.join(s['id'] for s in real26 if s['audio_text'] not in measured_text) + '\n')
print(f"pool_real26: {len(real26)} requests, {sum(s['audio_text'] in measured_text for s in real26)} also in meas_real25 (left out)")
# 1b. a fresh set on the invented apps (seed 2700); the three apps of evalscen_invented stay out, and the v4_gate apps
#     are another catalog (lifemate/synth/v4_catalog.py) no template of this set uses
if not os.path.isfile(f'{SYN26}/pool_inv26/pool_inv26.jsonl'):
    sh(f'python scripts/make_scenarios.py --base /content/data/train --ids eval/splits/train_fit_clean.txt '
       f'--holdout eval/splits/holdout_apps.txt --set invented --exclude-apps clinic_booking school_portal traffic_fines '
       f'--disfluent 0.1 --withdraw 0.006 --n 1200 --seed 2700 --name pool_inv26 --out {SYN26}', 'make pool_inv26')
if not os.path.isfile(f'{R26}/pool_inv26_noisy_cache.jsonl'):
    sh(f'python scripts/noisy_cache.py --cache {ASR_CACHE} --base /content/data/train --ids eval/splits/train_fit_seen.txt '
       f'--split {SYN26}/pool_inv26 --out {R26}/pool_inv26_noisy_cache.jsonl', 'synthetic N-best pool_inv26')
IDS_INV26 = f'{R26}/pool_inv26_ids.txt'
open(IDS_INV26, 'w').write('\n'.join(json.loads(l)['id'] for l in open(f'{SYN26}/pool_inv26/pool_inv26.jsonl')) + '\n')
open(f'{R26}/synthetic_ids.txt', 'w').write(open(IDS_REAL26).read() + open(IDS_INV26).read())   # GRPO's allowed ids
sh(f'python scripts/lint_labels.py --split {SYN26}/pool_real26 {SYN26}/pool_inv26 --out {R26}/lint.json --strict', 'label lint')
# 2. swapped copies of the real train requests (names and free-text arguments, worlds 0 and 407; round 24's recipe)
W26 = (0, 407)
if not os.path.isfile(f'{SYN26}/a3swap_stats.json'):
    sh(f'python scripts/make_value_swap.py --base /content/data/train --ids eval/splits/train_fit_clean.txt '
       f'--holdout eval/splits/holdout_apps.txt --cache {ASR_CACHE} --worlds {",".join(map(str, W26))} --copies 2 '
       f'--seed 2929 --id-tag w --out {SYN26} --prefix a3swap --kinds both --drop 0.5 --distract 0.35 --shuffle 0.5',
       'swapped copies a3swap')
for name, s in json.load(open(f'{SYN26}/a3swap_stats.json')).items():
    print(name, s)
SWAP26 = [f'{SYN26}/a3swap_w{w:02d}' for w in W26]
SRC26 = sorted({json.loads(l)['source_id'] for d in SWAP26 for l in open(f'{d}/{os.path.basename(d)}.jsonl')})
IDS_SWAP26 = f'{R26}/a3swap_source_ids.txt'
open(IDS_SWAP26, 'w').write('\n'.join(SRC26) + '\n')
MERGED26 = f'{SYN26}/cache_a3.jsonl'   # train (cross-fit) + copies + pool_real26 + pool_inv26 transcripts
if not os.path.isfile(MERGED26):
    with open(f'{MERGED26}.partial', 'w') as out:
        for path in [ASR_CACHE, f'{R26}/pool_real26_noisy_cache.jsonl', f'{R26}/pool_inv26_noisy_cache.jsonl'] + \
                    [f'{d}/transcripts.jsonl' for d in SWAP26]:
            out.write(open(path).read())
    os.replace(f'{MERGED26}.partial', MERGED26)
# 3. the gate: START26 answers every candidate 4 times (no rules: GRPO trains the policy itself)
GATE26 = f'{R26}/gate_rollouts.jsonl'
DATA26 = ['/content/data/train', f'{SYN26}/pool_real26', f'{SYN26}/pool_inv26'] + SWAP26
IDS26 = ['eval/splits/train_fit_clean.txt', IDS_REAL26, IDS_INV26] + [IDS_SWAP26] * len(SWAP26)
if not os.path.isfile(GATE26):
    sh(f"python scripts/rollouts.py --data {' '.join(DATA26)} --ids {' '.join(IDS26)} --config {CFG} --cache {MERGED26} "
       f"--k 4 --temperature 1.0 --seed 2601 --measure --out {GATE26}.partial "
       f"--set {flags(adapter_flags(START_DIR) + POLICY_ONLY)}", f'gate rollouts ({START26}, k=4)')
    os.replace(f'{GATE26}.partial', GATE26)
    sync('round26')
# 4. the group targets: the real train requests and START26's (or the best) public answers, counted per group only
SUB = f'{OUT_ROOT}/submission'
restore('submission')
ANSWERS26 = next(p for p in (f'{SUB}/public_r25_{START26}.jsonl', f'{SUB}/public_r24_grpo24_it12.jsonl',
                             f'{SUB}/public_r22_rules13.jsonl') if os.path.isfile(p))
CATALOGS26 = '/content/data/public_test/public_test_tools_catalog.json /content/data/train/train_tools_catalog.json'
sh(f'python scripts/grpo_pool.py targets --real /content/data/train:eval/splits/train_fit_clean.txt --answers {ANSWERS26} '
   f'--catalog {CATALOGS26} --out {R26}/targets.json > {R26}/targets.md', 'group targets')
print(f'## group targets (public answers: {os.path.basename(ANSWERS26)})'); print(open(f'{R26}/targets.md').read())
# 5. the pool
POOL_SIZE26 = 1024
sh(f"python scripts/grpo_pool.py select --rollouts {GATE26} --split {' '.join(DATA26[1:])} --base /content/data/train "
   f"--catalog {CATALOGS26} --targets {R26}/targets.json --size {POOL_SIZE26} --family-cap 0.03 --source-cap 3 "
   f"--max-over 1.5 --out {R26}/pool26.json --report {R26}/pool_report.md", 'pool26')
print(open(f'{R26}/pool_report.md').read())
sync('round26')


# ===================================================================================================================
# CELL 25 · nb18_grpo26 (H100, ~6-8 h, resumable: run it again after a disconnect and it continues; NOT while another
#   cell uses the GPU; after cell 24, same session or a new one that ran cell 24 again): GRPO from START26 on pool26
#   with round 24's trainer and settings (lr 5e-6, KL 0.04 to START26, 8 optimizer steps per iteration, 8 answers per
#   request, 128 requests per iteration, no rules while sampling). After iterations 4, 8 and 12 the adapter answers
#   dev, unseen and v4_gate (8 invented apps no one trained on) with all rules (the submission settings).
#   Round 27: the kept iteration is the one with the best gain over START26 on dev and unseen pooled by request
#   (eval/real_gain.py, with the hard tier, ids from 500 on, shown beside it); v4_gate is a check only and
#   meas_real25 is not measured (generated by the templates of A1's training data). The kept iteration gets a public
#   file (the user's rule: every GRPO result gets a public run).
#   -> runs/round26/grpo/eval.md, runs/submission/public_r26_grpo_it<N>.jsonl  -> SEND the printed lines and tables
# ===================================================================================================================
import glob, json, shutil
from lifemate.training.grpo import iteration_prompts
R18, R24, R25, R26 = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round24', f'{OUT_ROOT}/round25', f'{OUT_ROOT}/round26'
SYN25, SYN26, SUB = '/content/synth25', '/content/synth26', f'{OUT_ROOT}/submission'
restore('round26'); restore('submission'); LOG = f'{R26}/run.log'
assert os.path.isfile(f'{R26}/pool26.json') and os.path.isfile(f'{SYN26}/cache_a3.jsonl'), 'run cell 24 first (in this session)'
START26, START_DIR = (lambda s: (s['start'], s['dir']))(json.load(open(f'{R26}/start.json')))
if not os.path.isfile(f'{START_DIR}/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{os.path.basename(START_DIR)}', ADAPTERS + '/'], check=True)
MERGED26 = f'{SYN26}/cache_a3.jsonl'
RG26 = f'{R26}/grpo'
POLICY_ONLY = ['runtime.sample_seconds=null', 'runtime.asr_and_agent_seconds=null', 'llm.args.top_p=1.0',
               'llm.args.top_k=0', 'agent.rules=[]']
SPLIT_DIRS = {'train': '/content/data/train', 'pool_real26': f'{SYN26}/pool_real26', 'pool_inv26': f'{SYN26}/pool_inv26',
              **{os.path.basename(d): d for d in glob.glob(f'{SYN26}/a3swap_w*') if os.path.isdir(d)}}
POOL26 = json.load(open(f'{R26}/pool26.json'))
pool = [(name, sid) for name, ids in POOL26.items() for sid in ids]
assert all(name in SPLIT_DIRS for name, _ in pool), 'a pool split is missing: run cell 24 in this session'
ITERS26, BATCH26, G26, SEED26, EVAL26 = 12, 128, 8, 26, (4, 8, 12)
SETS = {'dev': 'eval/splits/train_dev.txt', 'unseen': 'eval/splits/train_dev_unseen.txt'}
for x in ('r24_dev', 'r24_unseen', 'asr_base_dev.jsonl', 'asr_base_unseen.jsonl'):   # cell 13's runs and transcripts
    if not os.path.exists(f'{R18}/{x}'):
        ensure_drive(); os.makedirs(R18, exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{R18}/'], check=True)
EVAL26 = {'dev': ('/content/data/train', f'--ids {SETS["dev"]}', f'{R18}/asr_base_dev.jsonl'),
          'unseen': ('/content/data/train', f'--ids {SETS["unseen"]}', f'{R18}/asr_base_unseen.jsonl'),
          'v4_gate': (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl')}
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)   # v4_gate, as in cell 21B
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True); subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)


import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
REAL26 = {}   # iteration -> real_gain.gain over START26 on dev + unseen pooled


def score_of(run):
    rows = [json.loads(l) for l in open(f'{run}/scores.jsonl') if l.strip()]
    return 100 * sum(r['score'] for r in rows) / len(rows)


def measure26(key, adapter, out):
    data, ids, cache = EVAL26[key]
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
           f'--set {flags(adapter_flags(adapter))}', f'eval {key} {os.path.basename(out)}')
        sync('round26')
    return score_of(out)


def start_run(key):
    """START26's run of `key` with all rules: cell 13 (it12), cells 20-21B (A1 models), cell 23 (A2 models), else
    measured here."""
    known = ([f'{R18}/r24_{key}'] if START26 == 'it12' and key in ('dev', 'unseen') else []) + \
            [f'{R25}/{key}_{START26}'] + sorted(glob.glob(f'{R25}/pseudo_*/{key}_{START26}'))
    for run in known:
        if os.path.isfile(f'{run}/report.md'):
            return run
    out = f'{R26}/start_{key}'
    measure26(key, START_DIR, out)
    return out


BASE26 = {key: start_run(key) for key in EVAL26}
BASE_SCORE26 = {key: score_of(run) for key, run in BASE26.items()}
BASE_REAL26 = real_gain.pooled([BASE26['dev'], BASE26['unseen']])
print(len(pool), f'pool requests; {START26} with all rules:', {k: round(v, 2) for k, v in BASE_SCORE26.items()})
DELTA26 = {}
for it in range(1, ITERS26 + 1):
    d = f'{RG26}/it{it}'
    os.makedirs(d, exist_ok=True)
    prev = START_DIR if it == 1 else f'{RG26}/it{it - 1}/trained/adapter'
    state = None if it == 1 else f'{RG26}/it{it - 1}/trained/optimizer.pt'
    if not os.path.isfile(f'{d}/trained/train_info.json'):
        assert it == 1 or os.path.isfile(state), f'{state} missing: the run cannot continue the optimizer state'
        by_split = {}
        for name, sid in iteration_prompts(pool, BATCH26, it, SEED26):
            by_split.setdefault(name, []).append(sid)
        for name, ids in by_split.items():
            with open(f'{d}/ids_{name}.txt', 'w') as f:
                f.write('\n'.join(ids) + '\n')
        if not os.path.isfile(f'{d}/rollouts.jsonl'):
            sh(f"python scripts/rollouts.py --data {' '.join(SPLIT_DIRS[n] for n in by_split)} "
               f"--ids {' '.join(f'{d}/ids_{n}.txt' for n in by_split)} --config {CFG} --cache {MERGED26} "
               f"--k {G26} --temperature 1.0 --seed {SEED26 * 100 + it} --sampled --out {d}/rollouts.jsonl.partial "
               f"--set {flags(adapter_flags(prev) + POLICY_ONLY)}", f'it{it} rollouts')
            os.replace(f'{d}/rollouts.jsonl.partial', f'{d}/rollouts.jsonl')
        more = (f' --policy-adapter {prev}' if it > 1 else '') + (f' --state {state}' if state else '')
        sh(f'python scripts/grpo_train.py --model {LLM} --ref-adapter {START_DIR} --rollouts {d}/rollouts.jsonl '
           f'--out {d}/trained --allowed-ids eval/splits/train_fit_seen.txt {R26}/synthetic_ids.txt --lr 5e-6 '
           f'--kl 0.04 --minibatches 8 --temperature 1.0 --seed {SEED26}{more}', f'it{it} GRPO update')
        sync('round26')
        if it > 1 and os.path.isfile(state):   # keep only the latest optimizer state (local and Drive)
            os.remove(state)
            ensure_drive()
            old = f'{DRIVE_RUNS}/round26/grpo/it{it - 1}/trained/optimizer.pt'
            if os.path.isfile(old):
                os.remove(old)
    info = json.load(open(f'{d}/trained/train_info.json'))
    last = info['history'][-1]
    print(f"it{it}: answers mean score {info['groups']['mean reward']:.4f}, mixed {info['groups'].get('mixed', 0)}"
          f"/{info['groups']['groups']}, trained answers {info['answers']}, engine gap "
          f"{info.get('engine gap', {}).get('mean', float('nan')):+.4f}, KL {last['kl']:.5f}, "
          f"{info['seconds'] / 60:.0f} min training", flush=True)
    if it in EVAL26:
        DELTA26[it] = {key: measure26(key, f'{d}/trained/adapter', f'{RG26}/{key}_it{it}') - BASE_SCORE26[key] for key in EVAL26}
        REAL26[it] = real_gain.gain(BASE_REAL26, real_gain.pooled([f'{RG26}/dev_it{it}', f'{RG26}/unseen_it{it}']))
        print(f'  it{it} with all rules vs {START26}: ' + ', '.join(f'{k} {v:+.2f}' for k, v in DELTA26[it].items())
              + f"; dev + unseen pooled {REAL26[it]['all']['gain']:+.2f}, hard tier {REAL26[it]['hard']['gain']:+.2f}", flush=True)
lines = [f'# Round 26, A3: GRPO from {START26} on the pool at real proportions (gains over {START26})', '',
         f"{START26}: " + ', '.join(f'{k} {v:.2f}' for k, v in BASE_SCORE26.items()), '',
         'dev + unseen pooled by request (decides):', ''] + real_gain.HEADER
lines += [real_gain.line(f'it{it}', g) for it, g in REAL26.items()]
lines += ['', '| iteration | dev | unseen | v4_gate (check only) |', '|---|---|---|---|']
lines += [f"| {it} | {dl['dev']:+.2f} | {dl['unseen']:+.2f} | {dl['v4_gate']:+.2f} |" for it, dl in DELTA26.items()]
lines += ['', 'Hard tier = organiser ids from 500 on. A pooled gain whose interval spans zero is a tie; the public score judges.']
for key in EVAL26:
    runs = ' '.join(f'{RG26}/{key}_it{it}' for it in DELTA26)
    sh(f'python eval/compare_runs.py {BASE26[key]} {runs} --base {BASE26[key]} --out {RG26}/cmp_{key}.md', f'compare {key}')
    lines += ['', f'## {key} ({START26} first)', open(f'{RG26}/cmp_{key}.md').read()]
CHOICE26 = max(REAL26, key=lambda it: REAL26[it]['all']['gain'])
best26 = REAL26[CHOICE26]['all']['gain']
lines += ['', f'kept: iteration {CHOICE26} (dev + unseen pooled {best26:+.2f} over {START26}' +
          ('' if best26 > 0 else f'; NOT above {START26}: it stays the main model, this file is only the public run') + ')']
dest = f'{ADAPTERS}/grpo26_it{CHOICE26}'
if not os.path.isfile(f'{dest}/adapter_config.json'):
    shutil.copytree(f'{RG26}/it{CHOICE26}/trained/adapter', dest)
ensure_drive(); subprocess.run(['rsync', '-a', dest, f'{DRIVE_RUNS}/adapters/'], check=True)
open(f'{RG26}/eval.md', 'w').write('\n'.join(lines) + '\n')
# the public file of the kept iteration
out = f'{SUB}/public_r26_grpo_it{CHOICE26}.jsonl'
if not os.path.isfile(out):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {out}.partial --set {flags(adapter_flags(dest))}', f'public grpo26_it{CHOICE26}')
    os.replace(f'{out}.partial', out)
    sync('submission')
base_pub = next((p for p in (f'{SUB}/public_r25_{START26}.jsonl', f'{SUB}/public_r22_rules13.jsonl') if os.path.isfile(p)), None)
if base_pub:
    old = {r['id']: r for r in map(json.loads, open(base_pub))}
    new = {r['id']: r for r in map(json.loads, open(out))}
    diff = [i for i in new if i in old and (new[i]['tool_calls'] != old[i]['tool_calls'] or new[i]['state_hash'] != old[i]['state_hash'])]
    lines += [f'public: {len(diff)} of {len(new)} answers differ from {os.path.basename(base_pub)}']
    open(f'{RG26}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync('round26')
print('\n'.join(lines[:6 + len(DELTA26)] + lines[-2:]))
from google.colab import files; files.download(f'{RG26}/eval.md'); files.download(out)


# ###################################################################################################################
# Round 27, proposal A7 (the user's choice of 12/11: try it on it12 now, do the real merge as the LAST step on the
# model that is kept): the fit on all labelled real requests. dev (232) and unseen (142) are real requests no adapter
# was trained on; 291 of them are of the hard kinds (ids from 500 on), 37% more than the 785 hard ones in training.
# One short pass from START27 on their gold trajectories (heard transcripts x2, reference transcripts x1, as the train
# gold in the it12 mixture) with a replay of that mixture. dev and unseen cannot judge the result: only the public
# score can (and v4_gate, as a check that nothing broke on apps no one trained on). Never start a run that is judged
# on dev or unseen from this adapter.
# ###################################################################################################################


# ===================================================================================================================
# CELL 26 · nb18_allreal_try (H100 ~1-1.5 h training + ~20 min public file + ~30 min v4_gate, resumable; NOT while
#   another cell uses the GPU): allreal_<START27> = START27 + one pass on dev and unseen (NEW_SHARE27 of the pass) with
#   the it12 mixture as replay, lr LR27 (the recipe of cell 20, real requests in place of the generated ones).
#   -> runs/submission/public_r27_allreal_<START27>.jsonl (downloaded), runs/round27/eval.md
#   -> SEND the printed lines, then submit the file
# ===================================================================================================================
import json
R18, R25, R27, SUB = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round25', f'{OUT_ROOT}/round27', f'{OUT_ROOT}/submission'
restore('round27'); restore('submission'); restore('sft'); LOG = f'{R27}/run.log'
os.makedirs(f'{R27}/sft', exist_ok=True)
START27 = 'it12'   # the adapter the pass starts from; at the end: the model that is kept
NEW_SHARE27, LR27 = 0.25, 5e-5
START_DIRS27 = {'it12': (f'{ADAPTERS}/grpo10_it12', f'{DRIVE_RUNS}/adapters/grpo10_it12')}
START_DIR, START_SRC = START_DIRS27.get(START27, (f'{ADAPTERS}/{START27}', f'{DRIVE_RUNS}/adapters/{START27}'))
if not os.path.isfile(f'{START_DIR}/adapter_config.json'):   # only on Drive in a new session
    ensure_drive(); os.makedirs(ADAPTERS, exist_ok=True)
    subprocess.run(['rsync', '-a', START_SRC, ADAPTERS + '/'], check=True)
assert os.path.isfile(f'{START_DIR}/adapter_config.json'), f'{START_DIR} not found'
NAME27 = f'allreal_{START27}'
# 1. the requests and their transcripts (the caches every dev / unseen measurement of this notebook reads)
for x in ('asr_base_dev.jsonl', 'asr_base_unseen.jsonl'):
    if not os.path.exists(f'{R18}/{x}'):
        ensure_drive(); os.makedirs(R18, exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{R18}/'], check=True)
ids27 = [x.strip() for f in ('eval/splits/train_dev.txt', 'eval/splits/train_dev_unseen.txt')
         for x in open(f'{REPO}/{f}') if x.strip()]
assert len(ids27) == len(set(ids27)) == 374, len(ids27)
open(f'{R27}/allreal_ids.txt', 'w').write('\n'.join(ids27) + '\n')
heard27 = [json.loads(l) for x in ('asr_base_dev.jsonl', 'asr_base_unseen.jsonl') for l in open(f'{R18}/{x}') if l.strip()]
heard27 = [r for r in heard27 if r['id'] in set(ids27)]
assert {r['id'] for r in heard27} == set(ids27), 'the dev / unseen transcript caches of round 18 do not cover the 374 requests'
assert all('final_nbest' in r and 'history' in r for r in heard27), 'a cache row lacks final_nbest or history'
with open(f'{R27}/asr_allreal.jsonl', 'w') as f:
    f.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in heard27))
# 2. gold trajectories: on the heard transcripts and on the reference ones (--final-fit lifts the dev guard)
SFT27 = {'asr': (f'{R27}/sft/gold_asr_allreal.jsonl', f'--cache {R27}/asr_allreal.jsonl', 2),
         'ref': (f'{R27}/sft/gold_ref_allreal.jsonl', '', 1)}
for key, (out, cache, _) in SFT27.items():
    if not os.path.isfile(out):
        sh(f'python scripts/build_sft.py --data /content/data/train --config {CFG} --ids {R27}/allreal_ids.txt {cache} '
           f'--final-fit --tokenizer {LLM} --out {out}.partial --set {flags()}', f'sft rows {key} (dev + unseen)')
        os.replace(f'{out}.partial', out)
rows_of = lambda p: sum(1 for _ in open(p))
print({key: rows_of(out) for key, (out, _, _) in SFT27.items()}, 'trajectories of 374 requests')
# 3. the pass: the new rows are NEW_SHARE27 of it, the rest replays the mixture it12 comes from (cell 20)
S2, S3 = f'{OUT_ROOT}/sft', f'{OUT_ROOT}/round3/sft'
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round3', exist_ok=True)
subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round3/sft', f'{OUT_ROOT}/round3/'], check=True)
MIX_IT12 = ([(f'{S2}/gold_asr_seen.jsonl', 2), (f'{S2}/gold_ref_seen.jsonl', 1)]
            + [(f'{S2}/synth_w{w:02d}.jsonl', 0.25) for w in range(16)]
            + [(f'{S2}/{n}.jsonl', 0.2) for n in ('scen_public2', 'scen_invented2')]
            + [(f'{S2}/{p}_w{w:02d}.jsonl', 0.04) for p in ('scenpub2', 'sceninv2') for w in range(1, 5)]
            + [(f'{S3}/hard_train.jsonl', 0.5)] + [(f'{S3}/hardw_w{w:02d}.jsonl', 0.2) for w in (1, 2)])
missing = [p for p, _ in MIX_IT12 if not os.path.isfile(p)]
assert not missing, f'not found: {missing}'
n_new = sum(rows_of(out) * w for out, _, w in SFT27.values())
n_mix = sum(rows_of(p) * w for p, w in MIX_IT12)
scale = (1 - NEW_SHARE27) / NEW_SHARE27 * n_new / n_mix
DATA27 = [f'{out}:{w}' for out, _, w in SFT27.values()] + [f'{p}:{w * scale:.4f}' for p, w in MIX_IT12]
print(f'new {n_new} + replay {n_mix * scale:.0f} trajectories (new {NEW_SHARE27:.0%}; scale {scale:.3f} of the it12 mixture)')
if not os.path.isfile(f'{ADAPTERS}/{NAME27}/adapter_config.json') and os.path.isfile(f'{DRIVE_RUNS}/adapters/{NAME27}/adapter_config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{NAME27}', ADAPTERS + '/'], check=True)
if not os.path.isfile(f'{ADAPTERS}/{NAME27}/train_info.json'):
    sh('python -m pytest -q -p no:cacheprovider tests/test_init_adapter.py tests/test_final_fit.py', 'init-adapter and guard checks')
    sh(f'python scripts/train_lora.py --model {LLM} --data {" ".join(DATA27)} --epochs 1 --lr {LR27} '
       f'--init-adapter {START_DIR} --out {ADAPTERS}/{NAME27} --resume-dir {DRIVE_RUNS}/resume/{NAME27}', f'train {NAME27}')
    sync('adapters')
print(open(f'{ADAPTERS}/{NAME27}/train_info.json').read()[:600])
sync('round27')
# 4. the public file (submission settings: all rules, the cached public transcripts) and what changed
assert os.path.isfile(f'{SUB}/public_asr_cache.jsonl'), 'submission/public_asr_cache.jsonl not found on Drive'
out27 = f'{SUB}/public_r27_{NAME27}.jsonl'
if not os.path.isfile(out27):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {out27}.partial --set {flags(adapter_flags(f"{ADAPTERS}/{NAME27}"))}',
       f'public {NAME27}')
    os.replace(f'{out27}.partial', out27)
    sync('submission')
lines = [f'# Round 27, A7: {START27} + one pass on dev and unseen ({NAME27})', '',
         f'new {n_new} + replay {n_mix * scale:.0f} trajectories, lr {LR27}. dev and unseen cannot judge this adapter.', '']
APPS11 = {'stocks', 'translator', 'grocery', 'recipes', 'public_transit', 'parking', 'train_bus_tickets', 'ecommerce',
          'event_tickets', 'habit_tracker', 'pantry'}
ASK = 'sys.ask_missing_info'
base_pub = next((p for p in (f'{SUB}/public_r22_rules13.jsonl', '/content/public_r22_rules13.jsonl') if os.path.isfile(p)), None)
new = {r['id']: r for r in map(json.loads, open(out27))}
asks = lambda rows: sum(bool(r['tool_calls']) and r['tool_calls'][-1]['name'] == ASK for r in rows.values())
if base_pub and START27 == 'it12':
    old = {r['id']: r for r in map(json.loads, open(base_pub))}
    uses11 = lambda r: any(c['name'].split('.')[0] in APPS11 for c in r['tool_calls'])
    diff = [i for i in new if i in old and (new[i]['tool_calls'] != old[i]['tool_calls'] or new[i]['state_hash'] != old[i]['state_hash'])]
    on11 = [i for i in diff if uses11(old[i]) or uses11(new[i])]
    n11 = sum(uses11(old[i]) or uses11(new[i]) for i in new if i in old)
    lines += [f'public: {len(diff)} of {len(new)} answers differ from {os.path.basename(base_pub)} (71.38): {len(on11)} of the '
              f'{n11} public-app requests, {len(diff) - len(on11)} of the {len(new) - n11} others; asks {asks(old)} -> {asks(new)}']
else:
    lines += [f'public: {len(new)} answers, {asks(new)} asks (public_r22_rules13.jsonl not found, or another start: no comparison)']
# 5. nothing broke on apps no one trained on: v4_gate (8 invented apps, synthetic N-best), START27 and the new adapter
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True)
    subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
restore('round25')
V4_27 = {START27: f'{R25}/v4_gate_{START27}' if os.path.isfile(f'{R25}/v4_gate_{START27}/report.md') else f'{R27}/v4_gate_{START27}',
         NAME27: f'{R27}/v4_gate_{NAME27}'}
score27 = {}
for name, out in V4_27.items():
    if not os.path.isfile(f'{out}/report.md'):
        path = START_DIR if name == START27 else f'{ADAPTERS}/{NAME27}'
        sh(f'python eval/run_eval.py --data {SYN}/v4_gate --config {CFG} --out {out} '
           f'--asr-cache {OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl --set {flags(adapter_flags(path))}', f'eval v4_gate {name}')
        sync('round27')
    rows = [json.loads(l) for l in open(f'{out}/scores.jsonl') if l.strip()]
    score27[name] = 100 * sum(r['score'] for r in rows) / len(rows)
lines += [f'v4_gate (check only, generated requests): {START27} {score27[START27]:.2f} -> {NAME27} {score27[NAME27]:.2f} '
          f'({score27[NAME27] - score27[START27]:+.2f}; one request is 0.31 points)', '',
          'Judge: the public score. A change under about 1.5 points (10 requests) is a tie.']
open(f'{R27}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync('round27')
print('\n'.join(lines))
from google.colab import files; files.download(out27)


# ###################################################################################################################
# Round 27, S1: the recogniser trained again with TTS audio that looks like the organisers' recordings. Round 15 mixed
# the TTS clips in as they came out of VieNeu (public 68.85 -> 68.34, dropped); round 24's audio EDA then found them
# far from the real audio on what augmentation does not touch: speech level, silence before the speech, band edge,
# noise floor (lifemate/asr/match.py). Here each clip takes one real recording's measurements first
# (scripts/train_asr.py --extra-match), the round-15 recipe otherwise (lr 5e-6 from the shipped recogniser, 3 epochs,
# TTS 2x the real turns). Only dev can judge a recogniser (unseen's audio is in its training ids), and the LLM (it12)
# is not retrained: it was trained on the old recogniser's errors, which is why round 15 lost on public even with a
# lower WER. A new recogniser is kept only when it12 scores higher with it on dev and then on public.
# ###################################################################################################################


# ===================================================================================================================
# CELL 27 · nb18_s1_match (CPU or GPU runtime, ~20-40 min; can run while another cell uses the GPU): the check BEFORE
#   any training. Features of 3,000 real recordings (train ids only, never dev), of 2,000 TTS clips as recorded and of
#   2,000 after matching (scripts/tts_match.py), and both compared with the real ones (KS distance; > 0.2 = DIFFERENT).
#   Speaking rate (words per second of speech) is measured from the transcripts / TTS labels and matched too.
#   The spectral balance is matched with an equaliser fitted on these two samples, one curve per real recording
#   (audio_eda.py eq -> s1/eq_donors.md); a clip takes the curve of the recording it is matched to.
#   The cell stops when level, lead, floor, snr, cutoff, rate, centroid or hf still differ after matching. Files made
#   by an earlier version of this cell (no rate, no equaliser) are made again.
#   -> runs/round27/s1/match_vs_real.md, raw_vs_real.md  -> SEND both tables
# ===================================================================================================================
import glob, json, random, shutil, tarfile
R27, S1 = f'{OUT_ROOT}/round27', f'{OUT_ROOT}/round27/s1'
restore('round27'); os.makedirs(S1, exist_ok=True); LOG = f'{R27}/run.log'
TTS15 = '/content/tts15'
SHARDS27 = sorted(glob.glob(f'{DRIVE_RUNS}/round15/tts/shard_*.tar'))
assert SHARDS27, 'no TTS shards on Drive (runs/round15/tts/shard_*.tar)'
for shard in SHARDS27:   # each shard into its own folder (its manifest names its clips relative to itself)
    dest = f'{TTS15}/{os.path.basename(shard)[:-4]}'
    if not os.path.isdir(dest):
        os.makedirs(dest, exist_ok=True)
        with tarfile.open(shard) as t:
            t.extractall(dest)
# only the folders of the Drive shards: anything else under /content/tts15 (an older unpack) is not read
MANIFESTS27 = sorted(m for shard in SHARDS27
                     for m in glob.glob(f'{TTS15}/{os.path.basename(shard)[:-4]}/**/manifest.jsonl', recursive=True))
assert MANIFESTS27, f'no manifest.jsonl inside the shards: look at {TTS15} and send what is there'
for m in MANIFESTS27:
    print(f'  {m}: {sum(1 for _ in open(m))} clips')
print(len(MANIFESTS27), 'manifests,', sum(sum(1 for _ in open(m)) for m in MANIFESTS27), 'clips')
open(f'{S1}/manifests.txt', 'w').write('\n'.join(MANIFESTS27) + '\n')
fit27 = [x.strip() for x in open(f'{REPO}/eval/splits/train_fit.txt') if x.strip()]
dev27 = {x.strip() for x in open(f'{REPO}/eval/splits/train_dev.txt') if x.strip()}
assert not dev27 & set(fit27)
def rated27(path):   # made by this version of the cell: its rows carry a speaking rate
    return os.path.isfile(path) and any('rate' in json.loads(l) for l in open(path) if l.strip())
TEXTS_REAL27, TEXTS_RAW27 = f'{S1}/texts_real.jsonl', f'{S1}/texts_tts_raw.jsonl'
if not os.path.isfile(TEXTS_REAL27):
    sh(f'python scripts/audio_eda.py texts --split /content/data/train --ids eval/splits/train_fit.txt --out {TEXTS_REAL27}', 'texts real')
if not os.path.isfile(TEXTS_RAW27):
    sh(f'python scripts/audio_eda.py texts --manifest {" ".join(MANIFESTS27)} --out {TEXTS_RAW27}', 'texts tts raw')
REAL_FEAT27 = f'{S1}/audio_real.jsonl'
if not rated27(REAL_FEAT27):
    pats = ' '.join(f'"/content/data/train/audio/{i}/*.wav"' for i in sorted(fit27))
    sh(f'python scripts/audio_eda.py features --audio {pats} --max 3000 --workers 8 --texts {TEXTS_REAL27} '
       f'--out {REAL_FEAT27}', 'features real')
RAW_FEAT27 = f'{S1}/audio_tts_raw.jsonl'
if not rated27(RAW_FEAT27):
    clips = sorted(glob.glob(f'{TTS15}/**/*.wav', recursive=True))
    random.Random(27).shuffle(clips)
    open(f'{S1}/raw_list.txt', 'w').write('\n'.join(clips[:2000]) + '\n')
    sh(f'python scripts/audio_eda.py features --audio $(cat {S1}/raw_list.txt) --workers 8 --texts {TEXTS_RAW27} '
       f'--out {RAW_FEAT27}', 'features tts raw')
EQ27 = f'{S1}/eq_donors.json'   # the equaliser: from the raw clips' spectrum to the real ones (shared + one per recording)
if not os.path.isfile(EQ27):
    sh(f'python scripts/audio_eda.py eq --ref {REAL_FEAT27} --new {RAW_FEAT27} --workers 8 --out {EQ27}', 'equaliser')
print(open(f'{S1}/eq_donors.md').read())
MATCHED27 = '/content/tts_matched27_eqd'
MATCH_FEAT27 = f'{S1}/audio_tts_matched_eqd.jsonl'
if not rated27(MATCH_FEAT27):
    if os.path.isdir(MATCHED27) and not os.path.isfile(f'{MATCHED27}/manifest.jsonl'):
        shutil.rmtree(MATCHED27)   # an earlier sample made without the speaking rate
    if not os.path.isfile(f'{MATCHED27}/manifest.jsonl'):
        sh(f'python scripts/tts_match.py --extra {" ".join(MANIFESTS27)} --donors {REAL_FEAT27} --eq {EQ27} '
           f'--noise-from /content/data/train --n 2000 --out {MATCHED27}', 'tts matched sample')
    sh(f'python scripts/audio_eda.py texts --manifest {MATCHED27}/manifest.jsonl --out {S1}/texts_tts_matched.jsonl', 'texts matched')
    sh(f'python scripts/audio_eda.py features --audio "{MATCHED27}/*.wav" --workers 8 --texts {S1}/texts_tts_matched.jsonl '
       f'--out {MATCH_FEAT27}', 'features tts matched')
for path in (REAL_FEAT27, RAW_FEAT27, MATCH_FEAT27):
    assert rated27(path), f'no speaking rate in {path}: the transcripts did not match the audio paths, send the run log'
for name, feat in (('raw', RAW_FEAT27), ('match', MATCH_FEAT27)):
    sh(f'python scripts/audio_eda.py compare --ref {REAL_FEAT27} --new {feat} --out {S1}/{name}_vs_real.md', f'compare {name}')
sync('round27')
print(open(f'{S1}/raw_vs_real.md').read()); print(open(f'{S1}/match_vs_real.md').read())
bad27 = [l.split('|')[1].strip() for l in open(f'{S1}/match_vs_real.md') if 'DIFFERENT' in l]
must27 = [k for k in ('level', 'lead', 'floor', 'snr', 'cutoff', 'rate', 'centroid', 'hf') if k in bad27]
print('still different after matching:', bad27 or 'none')
assert not must27, f'{must27} still differ from the real recordings: S1 stops here, send both tables'
from google.colab import files
for x in ('match_vs_real.md', 'raw_vs_real.md', 'eq_donors.md'):
    files.download(f'{S1}/{x}')


# ===================================================================================================================
# CELL 28 · nb18_s1_train (H100 ~3-5 h training + ~1 h measuring, resumable per step; NOT while another cell uses the
#   GPU; after cell 27 passed): asr_s1 = the shipped recogniser trained 3 more epochs on the train_fit turns + 2x as many
#   matched TTS clips (lr 5e-6, round 15's recipe). Then dev transcribed with it (WER, exact-argument errors: eval/
#   asr_cache_table.py against the shipped recogniser's dev cache), it12 with all rules on dev with the new transcripts
#   (eval/real_gain.py against cell 13's run), and, only when that is not below it12, the public transcripts and file.
#   -> runs/round27/s1/eval.md (+ runs/submission/public_r27_s1.jsonl)  -> SEND eval.md, then submit the file if made
# ===================================================================================================================
import json, shutil, yaml
R18, R27, S1, SUB = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round27', f'{OUT_ROOT}/round27/s1', f'{OUT_ROOT}/submission'
restore('round27'); restore('submission'); LOG = f'{R27}/run.log'
assert os.path.isfile(f'{S1}/match_vs_real.md') and os.path.isfile(f'{S1}/manifests.txt'), 'run cell 27 first'
assert any('rate' in json.loads(l) for l in open(f'{S1}/audio_real.jsonl') if l.strip()), \
    'audio_real.jsonl has no speaking rate (an earlier cell 27): run cell 27 again'
assert os.path.isfile(f'{S1}/eq_donors.json') and not any('DIFFERENT' in l and l.split('|')[1].strip() in ('cutoff', 'centroid', 'hf')
                                                   for l in open(f'{S1}/match_vs_real.md')), \
    'cell 27 (with the equaliser) has not passed yet: run it again'
MANIFESTS27 = [m for m in open(f'{S1}/manifests.txt').read().split() if m]
assert all(os.path.isfile(m) for m in MANIFESTS27), 'the TTS shards are not unpacked in this session: run cell 27 again'
ASR_BASE27 = yaml.safe_load(open(CFG))['asr']['args']['model']   # the shipped recogniser
if not os.path.isfile(f'{ASR_BASE27}/config.json'):   # not copied by notebook 12's setup: from Drive models/
    ensure_drive(); os.makedirs(os.path.dirname(ASR_BASE27), exist_ok=True)
    subprocess.run(['rsync', '-a', f'{MODELS}/{os.path.basename(ASR_BASE27)}', os.path.dirname(ASR_BASE27) + '/'], check=True)
assert os.path.isdir(ASR_BASE27), f'{ASR_BASE27} (asr.args.model of {CFG}) not found'
ASR_S1 = '/content/models/PhoWhisper-large-ft-s1'
if not os.path.isfile(f'{ASR_S1}/config.json') and os.path.isfile(f'{DRIVE_RUNS}/round27/asr_s1/config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round27/asr_s1/', ASR_S1 + '/'], check=True)
if not os.path.isfile(f'{ASR_S1}/config.json'):
    sh(f'python scripts/train_asr.py --data /content/data/train --model {ASR_BASE27} --out {ASR_S1} '
       f'--ids eval/splits/train_fit.txt --epochs 3 --lr 5e-6 --extra {" ".join(MANIFESTS27)} --extra-ratio 2.0 '
       f'--extra-match {S1}/audio_real.jsonl --extra-eq {S1}/eq_donors.json --aug-reverb 0.3', 'train asr_s1')
    ensure_drive(); subprocess.run(['rsync', '-a', ASR_S1 + '/', f'{DRIVE_RUNS}/round27/asr_s1/'], check=True)
# dev: transcripts of the new recogniser, then the table against the shipped one
for x in ('r24_dev', 'asr_base_dev.jsonl'):
    if not os.path.exists(f'{R18}/{x}'):
        ensure_drive(); os.makedirs(R18, exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{R18}/'], check=True)
CACHE_S1 = f'{S1}/asr_s1_dev.jsonl'
if not os.path.isfile(CACHE_S1):
    sh(f'python eval/cache_asr.py --data /content/data/train --config {CFG} --ids eval/splits/train_dev.txt '
       f'--out {CACHE_S1} --set asr.args.model={ASR_S1}', 'transcribe dev asr_s1')
    sync('round27')
os.makedirs(f'{S1}/tables', exist_ok=True)
for path in (f'{R18}/asr_base_dev.jsonl', CACHE_S1):
    shutil.copy(path, f'{S1}/tables/')
sh(f'python eval/asr_cache_table.py --data /content/data/train --ids eval/splits/train_dev.txt --root {S1}/tables '
   f'--pattern "*.jsonl" --depth 0 --out {S1}/asr_table.md', 'asr table dev')
RUN_S1 = f'{S1}/dev_it12_asr_s1'
if not os.path.isfile(f'{RUN_S1}/report.md'):
    sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids eval/splits/train_dev.txt --out {RUN_S1} '
       f'--asr-cache {CACHE_S1} --set {flags(adapter_flags(f"{ADAPTERS}/grpo10_it12"))}', 'eval dev it12 + asr_s1')
    sync('round27')
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
g27 = real_gain.gain(real_gain.pooled([f'{R18}/r24_dev']), real_gain.pooled([RUN_S1]))
lines = ['# Round 27, S1: the recogniser trained with matched TTS audio (it12 unchanged)', '',
         '## Recognition on dev (asr_base = the shipped recogniser)', '', open(f'{S1}/asr_table.md').read(), '',
         '## it12 with all rules on dev, transcripts of asr_s1 vs the shipped ones', ''] + real_gain.HEADER
lines += [real_gain.line('it12 + asr_s1', g27), '', 'dev only: unseen audio is in the recogniser training ids.']
if g27['all']['gain'] >= 0:   # the public file needs the public transcripts of the new recogniser
    PUB_CACHE_S1 = f'{S1}/public_asr_s1.jsonl'
    if not os.path.isfile(PUB_CACHE_S1):
        sh(f'python eval/cache_asr.py --data /content/data/public_test --config {CFG} --out {PUB_CACHE_S1} '
           f'--set asr.args.model={ASR_S1}', 'transcribe public asr_s1')
        sync('round27')
    out = f'{SUB}/public_r27_s1.jsonl'
    if not os.path.isfile(out):
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --asr-cache {PUB_CACHE_S1} '
           f'--out {out}.partial --set {flags(adapter_flags(f"{ADAPTERS}/grpo10_it12"))}', 'public it12 + asr_s1')
        os.replace(f'{out}.partial', out)
        sync('submission')
    old = {r['id']: r for r in map(json.loads, open(f'{SUB}/public_r22_rules13.jsonl'))} if os.path.isfile(f'{SUB}/public_r22_rules13.jsonl') else {}
    new = {r['id']: r for r in map(json.loads, open(out))}
    if old:
        diff = sum(new[i]['tool_calls'] != old[i]['tool_calls'] or new[i]['state_hash'] != old[i]['state_hash'] for i in new if i in old)
        lines += ['', f'public: {diff} of {len(new)} answers differ from public_r22_rules13.jsonl (71.38)']
else:
    lines += ['', 'it12 scores lower on dev with the new transcripts: no public file (S1 stops here).']
open(f'{S1}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync('round27')
print('\n'.join(lines))
from google.colab import files
files.download(f'{S1}/eval.md')
if os.path.isfile(f'{SUB}/public_r27_s1.jsonl') and g27['all']['gain'] >= 0:
    files.download(f'{SUB}/public_r27_s1.jsonl')


# ###################################################################################################################
# Round 27, S1 redo (12/11, after the method audit): cell 28 trained the synthetic clips WITHOUT a bias prompt (their
# context was empty), so only 1 turn in 6 was trained with a prompt while every turn is prompted when the recogniser
# serves; the result was a flat WER with more misheard arguments. Here the same run with --extra-prompt: a synthetic
# clip gets a prompt as often as a real turn (the term list of a random real request, one proper phrase of its own
# label put in as often as a real turn says one of its terms). Everything else is cell 28's run, so the two can be
# compared. Judged on dev (WER and misheard arguments first, then it12 with the new transcripts) and, unless it12
# loses more than half a point there, on the public test.
# ###################################################################################################################


# ===================================================================================================================
# CELL 29 · nb18_s1b_train (H100 ~1-1.5 h training + ~40 min measuring, resumable per step; NOT while another cell
#   uses the GPU; after cell 27 passed in this session or an earlier one: the TTS shards must be unpacked, so run cell
#   27 again in a new session, it skips what is done).
#   -> runs/round27/s1b/eval.md (+ runs/submission/public_r27_s1b.jsonl)  -> SEND eval.md, then submit the file if made
# ===================================================================================================================
import json, shutil, yaml
R18, R27, S1, S1B, SUB = (f'{OUT_ROOT}/round18', f'{OUT_ROOT}/round27', f'{OUT_ROOT}/round27/s1', f'{OUT_ROOT}/round27/s1b',
                          f'{OUT_ROOT}/submission')
restore('round27'); restore('submission'); LOG = f'{R27}/run.log'; os.makedirs(S1B, exist_ok=True)
assert 'extra-prompt' in open(f'{REPO}/scripts/train_asr.py').read(), 'run nb17 cell 1 (pull) first: the repo is older than r27h'
assert os.path.isfile(f'{S1}/match_vs_real.md') and os.path.isfile(f'{S1}/manifests.txt'), 'run cell 27 first'
assert os.path.isfile(f'{S1}/eq_donors.json'), 'cell 27 (with the equaliser) has not passed yet: run it again'
MANIFESTS27 = [m for m in open(f'{S1}/manifests.txt').read().split() if m]
assert all(os.path.isfile(m) for m in MANIFESTS27), 'the TTS shards are not unpacked in this session: run cell 27 again'
ASR_BASE27 = yaml.safe_load(open(CFG))['asr']['args']['model']   # the shipped recogniser
if not os.path.isfile(f'{ASR_BASE27}/config.json'):
    ensure_drive(); os.makedirs(os.path.dirname(ASR_BASE27), exist_ok=True)
    subprocess.run(['rsync', '-a', f'{MODELS}/{os.path.basename(ASR_BASE27)}', os.path.dirname(ASR_BASE27) + '/'], check=True)
assert os.path.isdir(ASR_BASE27), f'{ASR_BASE27} (asr.args.model of {CFG}) not found'
if not os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'):   # it12, for the runs after the training
    ensure_drive(); os.makedirs(ADAPTERS, exist_ok=True)
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12', ADAPTERS + '/'], check=True)
assert os.path.isfile(f'{ADAPTERS}/grpo10_it12/adapter_config.json'), 'adapter grpo10_it12 not found on Drive'
for x in ('r24_dev', 'asr_base_dev.jsonl'):   # checked before the training, not after it
    assert os.path.exists(f'{R18}/{x}') or os.path.exists(f'{DRIVE_RUNS}/round18/{x}'), f'round18/{x} not found on Drive'
ASR_S1B = '/content/models/PhoWhisper-large-ft-s1b'
if not os.path.isfile(f'{ASR_S1B}/config.json') and os.path.isfile(f'{DRIVE_RUNS}/round27/asr_s1b/config.json'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round27/asr_s1b/', ASR_S1B + '/'], check=True)
if not os.path.isfile(f'{ASR_S1B}/config.json'):
    sh(f'python scripts/train_asr.py --data /content/data/train --model {ASR_BASE27} --out {ASR_S1B} '
       f'--ids eval/splits/train_fit.txt --epochs 3 --lr 5e-6 --extra {" ".join(MANIFESTS27)} --extra-ratio 2.0 '
       f'--extra-match {S1}/audio_real.jsonl --extra-eq {S1}/eq_donors.json --aug-reverb 0.3 --extra-prompt', 'train asr_s1b')
    ensure_drive(); subprocess.run(['rsync', '-a', ASR_S1B + '/', f'{DRIVE_RUNS}/round27/asr_s1b/'], check=True)
assert json.load(open(f'{ASR_S1B}/train_info.json')).get('extra_prompt'), f'{ASR_S1B} was trained without --extra-prompt'
print(''.join(l for l in open(LOG) if 'borrowed bias prompt' in l)[-400:])
for x in ('r24_dev', 'asr_base_dev.jsonl'):
    if not os.path.exists(f'{R18}/{x}'):
        ensure_drive(); os.makedirs(R18, exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{R18}/'], check=True)
CACHE_S1B = f'{S1B}/asr_s1b_dev.jsonl'
if not os.path.isfile(CACHE_S1B):
    sh(f'python eval/cache_asr.py --data /content/data/train --config {CFG} --ids eval/splits/train_dev.txt '
       f'--out {CACHE_S1B} --set asr.args.model={ASR_S1B}', 'transcribe dev asr_s1b')
    sync('round27')
os.makedirs(f'{S1B}/tables', exist_ok=True)
for path in (f'{R18}/asr_base_dev.jsonl', f'{S1}/asr_s1_dev.jsonl', CACHE_S1B):   # shipped, cell 28's, this one
    if os.path.isfile(path):
        shutil.copy(path, f'{S1B}/tables/')
sh(f'python eval/asr_cache_table.py --data /content/data/train --ids eval/splits/train_dev.txt --root {S1B}/tables '
   f'--pattern "*.jsonl" --depth 0 --out {S1B}/asr_table.md', 'asr table dev')
RUN_S1B = f'{S1B}/dev_it12_asr_s1b'
if not os.path.isfile(f'{RUN_S1B}/report.md'):
    sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids eval/splits/train_dev.txt --out {RUN_S1B} '
       f'--asr-cache {CACHE_S1B} --set {flags(adapter_flags(f"{ADAPTERS}/grpo10_it12"))}', 'eval dev it12 + asr_s1b')
    sync('round27')
# the base: it12 on dev with the shipped transcripts, measured by THIS code (cell 13's run r24_dev predates three rules
# added on 11/11, worth about +0.4 on dev: against it every new run looks that much better than it is)
RUN_BASE29 = f'{S1B}/dev_it12_base'
if not os.path.isfile(f'{RUN_BASE29}/report.md'):
    sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids eval/splits/train_dev.txt --out {RUN_BASE29} '
       f'--asr-cache {R18}/asr_base_dev.jsonl --set {flags(adapter_flags(f"{ADAPTERS}/grpo10_it12"))}', 'eval dev it12 base (this code)')
    sync('round27')
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
g29 = real_gain.gain(real_gain.pooled([RUN_BASE29]), real_gain.pooled([RUN_S1B]))
old29 = real_gain.gain(real_gain.pooled([f'{R18}/r24_dev']), real_gain.pooled([RUN_BASE29]))['all']
lines = ['# Round 27, S1 redo: matched TTS audio WITH bias prompts (it12 unchanged)', '',
         '## Recognition on dev (asr_base = the shipped recogniser, asr_s1 = cell 28 without prompts on TTS clips)', '',
         open(f'{S1B}/asr_table.md').read(), '',
         '## it12 with all rules on dev, transcripts of asr_s1b vs the shipped ones', ''] + real_gain.HEADER
lines += [real_gain.line('it12 + asr_s1b', g29), '', 'dev only: unseen audio is in the recogniser training ids.',
          f"The base is it12 with the shipped transcripts run by this code: {old29['new']:.2f} (cell 13's run of 11/11, "
          f"before three later rules: {old29['base']:.2f}). Cell 28 reported asr_s1 at -0.24 against the older run."]
PUBLIC29 = g29['all']['gain'] >= -0.5   # a tie on dev (+-3.6) still gets a public run: the public test judges
out = f'{SUB}/public_r27_s1b.jsonl'
if PUBLIC29:
    PUB_CACHE_S1B = f'{S1B}/public_asr_s1b.jsonl'
    if not os.path.isfile(PUB_CACHE_S1B):
        sh(f'python eval/cache_asr.py --data /content/data/public_test --config {CFG} --out {PUB_CACHE_S1B} '
           f'--set asr.args.model={ASR_S1B}', 'transcribe public asr_s1b')
        sync('round27')
    if not os.path.isfile(out):
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} --asr-cache {PUB_CACHE_S1B} '
           f'--out {out}.partial --set {flags(adapter_flags(f"{ADAPTERS}/grpo10_it12"))}', 'public it12 + asr_s1b')
        os.replace(f'{out}.partial', out)
        sync('submission')
    old = {r['id']: r for r in map(json.loads, open(f'{SUB}/public_r22_rules13.jsonl'))} if os.path.isfile(f'{SUB}/public_r22_rules13.jsonl') else {}
    new = {r['id']: r for r in map(json.loads, open(out))}
    if old:
        diff = sum(new[i]['tool_calls'] != old[i]['tool_calls'] or new[i]['state_hash'] != old[i]['state_hash'] for i in new if i in old)
        lines += ['', f'public: {diff} of {len(new)} answers differ from public_r22_rules13.jsonl (71.38)']
else:
    lines += ['', 'it12 loses more than half a point on dev with the new transcripts: no public file.']
open(f'{S1B}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync('round27')
print('\n'.join(lines))
from google.colab import files
files.download(f'{S1B}/eval.md')
if PUBLIC29:
    files.download(out)


# ###################################################################################################################
# Round 28, A3 (decided 12/11 after the method audit): GRPO from it12 on REAL requests the model never trained on.
# dev (232) and unseen (142) are cut into two halves of 187 (eval/splits/real_half_{a,b}.txt, scripts/real_halves.py:
# same make-up by set, tier, asks and app group; it12 scores 79.9 and 78.3 on them). A run trains on one half (its
# real requests and their copies: swapped names, renamed worlds) and is measured on the other half, then the halves
# swap, so every real request is answered once by a model that never trained on it. The procedure is the one that
# made it12 from soup70 (lr 5e-6, KL 0.04 to the start, 8 answers per request, 12 iterations); only the pool is new.
# Checks, in this order: (1) cell 30 counts the requests with a learning signal BEFORE any training and stops when
# they are too few; (2) v4_gate (8 invented apps): a model more than 1 point below it12 there is not kept; (3) the
# held-out half; (4) the public test. On the held-out half the "unseen" requests are no longer on unseen apps (the
# other half holds requests on the same apps): v4_gate is the unseen-app check here.
# After this round a model trained on a half must never be measured on that half.
# ###################################################################################################################


# ===================================================================================================================
# CELL 30 · nb18_a3_gate (H100 ~1.5-2 h, resumable; NOT while another cell uses the GPU): the copies of both halves
#   (CPU, ~5 min), then START28 answers every real request 8 times and every copy 4 times (temperature 1, no rules),
#   START28 with all rules on the 374 real requests and on the public test (the base of this round, run by this
#   code), and the pool of each half.
#   -> runs/round28/pool_a.md, pool_b.md  -> SEND the printed lines and both tables (the cell stops when a half has
#      too little signal); submit public_r28_it12_base.jsonl once if the cell says it differs from rules13
# ===================================================================================================================
import json, shutil
START28 = 'it12'   # the model GRPO starts from: 'it12' or 'grpo24_it12' (the same value in cells 30, 31 and 32)
RN28 = 'round28' if START28 == 'it12' else f'round28_{START28}'   # each start keeps its own gate, pools and base runs
R18, R28, SYN28 = f'{OUT_ROOT}/round18', f'{OUT_ROOT}/{RN28}', '/content/synth28'
restore(RN28); os.makedirs(R28, exist_ok=True); os.makedirs(SYN28, exist_ok=True)
LOG = f'{R28}/run.log'
assert os.path.isfile(f'{REPO}/eval/splits/real_half_a.txt'), 'run nb17 cell 1 (pull) first: the repo is older than r28a'
r = subprocess.run('python -m pytest -q -p no:cacheprovider tests/test_real_halves.py', shell=True, stdout=subprocess.PIPE,
                   stderr=subprocess.STDOUT, text=True, cwd=REPO)
print('\n'.join(r.stdout.splitlines()[-3:]))
assert r.returncode == 0, 'the tests of the two halves failed on this runtime: send the output above'


def adapter28(name):
    """Local folder of a named adapter ('it12', 'grpo24_it12' or a folder of Drive's adapters/), fetched when missing."""
    dest = f'{ADAPTERS}/' + {'it12': 'grpo10_it12'}.get(name, name)
    if not os.path.isfile(f'{dest}/adapter_config.json'):
        ensure_drive()
        src = f'{DRIVE_RUNS}/adapters/{os.path.basename(dest)}'
        if name == 'grpo24_it12' and not os.path.isdir(src):   # cell 17 kept it12: iteration 12 only lives in its run
            src = f'{DRIVE_RUNS}/round24/grpo_c/it12/trained/adapter'
        assert os.path.isfile(f'{src}/adapter_config.json'), f'adapter {name} not found on Drive ({src})'
        os.makedirs(dest, exist_ok=True); subprocess.run(['rsync', '-a', src + '/', dest + '/'], check=True)
    return dest


START_DIR28 = adapter28(START28)
json.dump({'start': START28, 'dir': START_DIR28}, open(f'{R28}/start.json', 'w'))
for x in ('asr_base_dev.jsonl', 'asr_base_unseen.jsonl'):   # cell 13's transcripts of dev and unseen (shipped recogniser)
    if not os.path.exists(f'{R18}/{x}'):
        ensure_drive(); os.makedirs(R18, exist_ok=True)
        subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{R18}/'], check=True)
HALF_IDS28 = {h: [x.strip() for x in open(f'{REPO}/eval/splits/real_half_{h}.txt') if x.strip()] for h in 'ab'}
REAL_CACHE28 = f'{R28}/asr_real.jsonl'
if not os.path.isfile(REAL_CACHE28):
    rows = [l for x in ('asr_base_dev.jsonl', 'asr_base_unseen.jsonl') for l in open(f'{R18}/{x}') if l.strip()]
    heard = {json.loads(l)['id'] for l in rows}
    missing = [i for h in 'ab' for i in HALF_IDS28[h] if i not in heard]
    assert not missing, f'{len(missing)} dev / unseen requests have no transcript in round18, e.g. {missing[:3]}'
    open(REAL_CACHE28, 'w').write(''.join(l if l.endswith('\n') else l + '\n' for l in rows))
# 1. copies of each half: names and free-text arguments swapped (worlds 0 and 428; new values also from the training
#    requests), and copies that only change the world, the installed apps and the tool names (worlds 429 and 430)
COPIES28 = {}
for h in 'ab':
    for tag, opts in (('s', f'--worlds 0,428 --copies 2 --seed 2828 --id-tag s --kinds both --pool-ids eval/splits/train_fit_seen.txt'),
                      ('n', '--worlds 429,430 --copies 1 --seed 2829 --id-tag n --kinds none')):
        prefix = f'half{h}{tag}'
        if not os.path.isfile(f'{SYN28}/{prefix}_stats.json'):
            sh(f'python scripts/make_value_swap.py --base /content/data/train --ids eval/splits/real_half_{h}.txt '
               f'--real-half {h} --cache {REAL_CACHE28} {opts} --out {SYN28} --prefix {prefix} '
               f'--drop 0.5 --distract 0.35 --shuffle 0.5', f'copies {prefix}')
        for name, s in json.load(open(f'{SYN28}/{prefix}_stats.json')).items():
            print(name, s)
            COPIES28[name] = h
COPY_DIRS28 = {name: f'{SYN28}/{name}' for name in COPIES28}
for name, h in COPIES28.items():   # every copy comes from a request of its own half
    src = {json.loads(l)['source_id'] for l in open(f'{COPY_DIRS28[name]}/{name}.jsonl')}
    assert src <= set(HALF_IDS28[h]), f'{name}: a copy of a request outside half {h}'
MERGED28 = f'{R28}/cache_real28.jsonl'   # dev + unseen transcripts, then the copies'
if not os.path.isfile(MERGED28):
    with open(f'{MERGED28}.partial', 'w') as out:
        for path in [REAL_CACHE28] + [f'{d}/transcripts.jsonl' for d in COPY_DIRS28.values()]:
            out.write(open(path).read())
    os.replace(f'{MERGED28}.partial', MERGED28)
if not os.path.isfile(f'{R28}/synth28.tar.gz'):   # cell 31 in another session unpacks the same copies
    subprocess.run(['tar', 'czf', f'{R28}/synth28.tar.gz.partial', '-C', SYN28, '.'], check=True)
    os.replace(f'{R28}/synth28.tar.gz.partial', f'{R28}/synth28.tar.gz')
# 2. the gate: START28 answers every candidate (no rules: GRPO trains the policy itself)
POLICY_ONLY = ['runtime.sample_seconds=null', 'runtime.asr_and_agent_seconds=null', 'llm.args.top_p=1.0',
               'llm.args.top_k=0', 'agent.rules=[]']
open(f'{R28}/real_ids.txt', 'w').write('\n'.join(HALF_IDS28['a'] + HALF_IDS28['b']) + '\n')
GATE_REAL28, GATE_COPY28 = f'{R28}/gate_real.jsonl', f'{R28}/gate_copies.jsonl'
if not os.path.isfile(GATE_REAL28):
    sh(f"python scripts/rollouts.py --data /content/data/train --ids {R28}/real_ids.txt --config {CFG} --cache {MERGED28} "
       f"--k 8 --temperature 1.0 --seed 2801 --measure --out {GATE_REAL28}.partial "
       f"--set {flags(adapter_flags(START_DIR28) + POLICY_ONLY)}", f'gate real ({START28}, k=8)')
    os.replace(f'{GATE_REAL28}.partial', GATE_REAL28)
    sync(RN28)
if not os.path.isfile(GATE_COPY28):
    sh(f"python scripts/rollouts.py --data {' '.join(COPY_DIRS28.values())} --ids {' '.join([f'{R28}/real_ids.txt'] * len(COPY_DIRS28))} "
       f"--config {CFG} --cache {MERGED28} --k 4 --temperature 1.0 --seed 2802 --measure --out {GATE_COPY28}.partial "
       f"--set {flags(adapter_flags(START_DIR28) + POLICY_ONLY)}", f'gate copies ({START28}, k=4)')
    os.replace(f'{GATE_COPY28}.partial', GATE_COPY28)
    sync(RN28)
# 3. the base of every comparison of this round: START28 with all rules on the 374 real requests and on the public
#    test, run by THIS code (cell 13's runs r24_dev / r24_unseen predate three rules added on 11/11, and
#    public_r22_rules13 predates the rules of rounds 22 to 24)
BASE_RUN28 = f'{R28}/base_real'
if not os.path.isfile(f'{BASE_RUN28}/report.md'):
    sh(f'python eval/run_eval.py --data /content/data/train --config {CFG} --ids {R28}/real_ids.txt --out {BASE_RUN28} '
       f'--asr-cache {REAL_CACHE28} --set {flags(adapter_flags(START_DIR28))}', f'eval real {START28} (this code)')
    sync(RN28)
SUB = f'{OUT_ROOT}/submission'; restore('submission')
BASE_PUB28 = f'{SUB}/public_r28_{START28}_base.jsonl'
if not os.path.isfile(BASE_PUB28):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {BASE_PUB28}.partial --set {flags(adapter_flags(START_DIR28))}', f'public {START28} (this code)')
    os.replace(f'{BASE_PUB28}.partial', BASE_PUB28)
    sync('submission')
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
base28 = real_gain.pooled([BASE_RUN28])
for name, ids in (('all 374', sorted(base28)), ('half a', HALF_IDS28['a']), ('half b', HALF_IDS28['b'])):
    print(f'{START28} with all rules, this code, {name}: {100 * sum(base28[i] for i in ids) / len(ids):.2f}')
for x in ('r24_dev', 'r24_unseen'):
    if not os.path.exists(f'{R18}/{x}'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round18/{x}', f'{R18}/'], check=True)
old28 = real_gain.gain(real_gain.pooled([f'{R18}/r24_dev', f'{R18}/r24_unseen']), base28)['all']
print(f"against cell 13's runs of 11/11: {old28['base']:.2f} -> {old28['new']:.2f} ({old28['better']} better / {old28['worse']} worse)")
if os.path.isfile(f'{SUB}/public_r22_rules13.jsonl'):
    old = {r['id']: r for r in map(json.loads, open(f'{SUB}/public_r22_rules13.jsonl'))}
    new = {r['id']: r for r in map(json.loads, open(BASE_PUB28))}
    diff28 = sorted(i for i in new if i in old and (new[i]['tool_calls'] != old[i]['tool_calls'] or new[i]['state_hash'] != old[i]['state_hash']))
    print(f'public, {START28} with this code: {len(diff28)} of {len(new)} answers differ from public_r22_rules13.jsonl (71.38)'
          + (': submit it once, its score is the base of every later public file' if diff28 else ': same file, 71.38 is the base'))
# 4. the pool of each half, and the check before any training
MIN_REAL28, MIN_POOL28 = 30, 90   # mixed real requests, pool size: below these a half cannot teach much
short28 = []
for h in 'ab':
    sh(f'python scripts/half_pool.py --rollouts {GATE_REAL28} {GATE_COPY28} --half {h} --copies-per-source 2 '
       f'--out {R28}/pool_{h}.json --report {R28}/pool_{h}.md', f'pool half {h}')
    print(open(f'{R28}/pool_{h}.md').read())
    pool = json.load(open(f'{R28}/pool_{h}.json'))
    n_real, n_all = len(pool.get('train', [])), sum(len(v) for v in pool.values())
    if n_real < MIN_REAL28 or n_all < MIN_POOL28:
        short28.append(f'half {h}: {n_real} mixed real requests (need {MIN_REAL28}), pool {n_all} (need {MIN_POOL28})')
sync(RN28)
from google.colab import files
for h in 'ab':
    files.download(f'{R28}/pool_{h}.md')
if os.path.isfile(f'{SUB}/public_r22_rules13.jsonl') and diff28:
    files.download(BASE_PUB28)
assert not short28, f'too little signal, do NOT run cell 31, send the tables: {short28}'
print('both halves have enough signal: cell 31 can run (HALF28 = "a", then "b"; two sessions at once are fine)')


# ===================================================================================================================
# CELL 31 · nb18_a3_half (H100 ~4-5 h per half, resumable: run it again after a disconnect and it continues; NOT while
#   another cell uses the GPU of the same session; after cell 30). Set HALF28 = 'a', run; then 'b', run. The two
#   halves write to different folders, so two sessions (two accounts) can run one half each at the same time.
#   GRPO from START28 on the pool of the half; after iterations 4, 8 and 12 the adapter answers the OTHER half and
#   v4_gate with all rules (the submission settings).
#   -> runs/round28/half_<x>/eval.md  -> SEND the printed lines and the table
# ===================================================================================================================
import glob, json, math, shutil
from lifemate.training.grpo import iteration_prompts
HALF28 = 'a'   # 'a', then 'b'
START28 = 'it12'   # the same value as in cell 30
assert HALF28 in ('a', 'b')
OTHER28 = 'b' if HALF28 == 'a' else 'a'
RN28 = 'round28' if START28 == 'it12' else f'round28_{START28}'
NAME28 = f'grpo28{HALF28}' if START28 == 'it12' else f'grpo28{HALF28}_from_{START28}'
R28, SYN28 = f'{OUT_ROOT}/{RN28}', '/content/synth28'
restore(RN28); RH28 = f'{R28}/half_{HALF28}'; os.makedirs(RH28, exist_ok=True); LOG = f'{RH28}/run.log'
assert os.path.isfile(f'{R28}/pool_{HALF28}.json') and os.path.isfile(f'{R28}/cache_real28.jsonl'), \
    f'run cell 30 with START28 = {START28!r} first'
assert json.load(open(f'{R28}/start.json'))['start'] == START28, f'{R28} was made from another start'


def adapter28(name):
    """Local folder of a named adapter ('it12', 'grpo24_it12' or a folder of Drive's adapters/), fetched when missing."""
    dest = f'{ADAPTERS}/' + {'it12': 'grpo10_it12'}.get(name, name)
    if not os.path.isfile(f'{dest}/adapter_config.json'):
        ensure_drive()
        src = f'{DRIVE_RUNS}/adapters/{os.path.basename(dest)}'
        if name == 'grpo24_it12' and not os.path.isdir(src):   # cell 17 kept it12: iteration 12 only lives in its run
            src = f'{DRIVE_RUNS}/round24/grpo_c/it12/trained/adapter'
        assert os.path.isfile(f'{src}/adapter_config.json'), f'adapter {name} not found on Drive ({src})'
        os.makedirs(dest, exist_ok=True); subprocess.run(['rsync', '-a', src + '/', dest + '/'], check=True)
    return dest


START_DIR28 = adapter28(START28)
if not glob.glob(f'{SYN28}/half{HALF28}*_w*'):   # another session made the copies: the same files from Drive
    os.makedirs(SYN28, exist_ok=True); subprocess.run(['tar', 'xzf', f'{R28}/synth28.tar.gz', '-C', SYN28], check=True)
MERGED28 = f'{R28}/cache_real28.jsonl'
POLICY_ONLY = ['runtime.sample_seconds=null', 'runtime.asr_and_agent_seconds=null', 'llm.args.top_p=1.0',
               'llm.args.top_k=0', 'agent.rules=[]']
SPLIT_DIRS28 = {'train': '/content/data/train',
                **{os.path.basename(d): d for d in glob.glob(f'{SYN28}/half{HALF28}*_w*') if os.path.isdir(d)}}
POOL28 = json.load(open(f'{R28}/pool_{HALF28}.json'))
pool28 = [(name, sid) for name, ids in POOL28.items() for sid in ids]
assert all(name in SPLIT_DIRS28 for name, _ in pool28), 'a pool split is missing: run cell 30 again (it skips what is done)'
half_ids = {x.strip() for x in open(f'{REPO}/eval/splits/real_half_{HALF28}.txt') if x.strip()}
other_ids = {x.strip() for x in open(f'{REPO}/eval/splits/real_half_{OTHER28}.txt') if x.strip()}
assert set(POOL28.get('train', [])) <= half_ids and not set(POOL28.get('train', [])) & other_ids
# the settings of round 10 (it12 from soup70), with the requests per iteration scaled to the pool: about four passes
# over it in 12 iterations, as round 10 made over its pool; fewer optimizer steps when an iteration has few answers
ITERS28, G28, SEED28, EVAL_AT28 = 12, 8, 28, (4, 8, 12)
BATCH28 = max(48, min(128, math.ceil(len(pool28) / 3)))
MINIB28 = 8 if BATCH28 >= 96 else 4
assert os.path.isfile(f'{R28}/base_real/report.md'), 'cell 30 did not finish (the base run of START28 is missing)'
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)   # v4_gate, as in cell 21B
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True); subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
EVAL28 = {'held_out': ('/content/data/train', f'--ids eval/splits/real_half_{OTHER28}.txt', f'{R28}/asr_real.jsonl'),
          'v4_gate': (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl')}
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain


def score_of(run):
    rows = [json.loads(l) for l in open(f'{run}/scores.jsonl') if l.strip()]
    return 100 * sum(r['score'] for r in rows) / len(rows)


def measure28(key, adapter, out):
    data, ids, cache = EVAL28[key]
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
           f'--set {flags(adapter_flags(adapter))}', f'eval {key} {os.path.basename(out)}')
        sync(RN28)
    return score_of(out)


# START28 with all rules, run by this code: the other half from cell 30's base run, v4_gate measured here (once for
# both halves: the first session to get there writes runs/round28/v4_gate_<start>)
BASE_REAL28 = {i: s for i, s in real_gain.pooled([f'{R28}/base_real']).items() if i in other_ids}
assert set(BASE_REAL28) == other_ids, 'the base run of cell 30 does not hold every request of the other half'
V4_SCORE28 = measure28('v4_gate', START_DIR28, f'{R28}/v4_gate_{START28}')
base_half = 100 * sum(BASE_REAL28.values()) / len(BASE_REAL28)
print(f'half {HALF28}: {len(pool28)} pool requests ({len(POOL28.get("train", []))} real), {BATCH28} per iteration, '
      f'{MINIB28} optimizer steps per iteration; {START28} with all rules: half {OTHER28} {base_half:.2f}, v4_gate {V4_SCORE28:.2f}')
REAL28, V4D28 = {}, {}
for it in range(1, ITERS28 + 1):
    d = f'{RH28}/it{it}'
    os.makedirs(d, exist_ok=True)
    prev = START_DIR28 if it == 1 else f'{RH28}/it{it - 1}/trained/adapter'
    state = None if it == 1 else f'{RH28}/it{it - 1}/trained/optimizer.pt'
    if not os.path.isfile(f'{d}/trained/train_info.json'):
        assert it == 1 or os.path.isfile(state), f'{state} missing: the run cannot continue the optimizer state'
        by_split = {}
        for name, sid in iteration_prompts(pool28, BATCH28, it, SEED28):
            by_split.setdefault(name, []).append(sid)
        for name, ids in by_split.items():
            with open(f'{d}/ids_{name}.txt', 'w') as f:
                f.write('\n'.join(ids) + '\n')
        if not os.path.isfile(f'{d}/rollouts.jsonl'):
            sh(f"python scripts/rollouts.py --data {' '.join(SPLIT_DIRS28[n] for n in by_split)} "
               f"--ids {' '.join(f'{d}/ids_{n}.txt' for n in by_split)} --config {CFG} --cache {MERGED28} "
               f"--k {G28} --temperature 1.0 --seed {SEED28 * 100 + it} --sampled --real-half {HALF28} "
               f"--out {d}/rollouts.jsonl.partial --set {flags(adapter_flags(prev) + POLICY_ONLY)}", f'it{it} rollouts')
            os.replace(f'{d}/rollouts.jsonl.partial', f'{d}/rollouts.jsonl')
        more = (f' --policy-adapter {prev}' if it > 1 else '') + (f' --state {state}' if state else '')
        sh(f'python scripts/grpo_train.py --model {LLM} --ref-adapter {START_DIR28} --rollouts {d}/rollouts.jsonl '
           f'--out {d}/trained --allowed-ids eval/splits/real_half_{HALF28}.txt --real-half {HALF28} --lr 5e-6 '
           f'--kl 0.04 --minibatches {MINIB28} --temperature 1.0 --seed {SEED28}{more}', f'it{it} GRPO update')
        sync(RN28)
        if it > 1 and os.path.isfile(state):   # keep only the latest optimizer state (local and Drive)
            os.remove(state)
            ensure_drive()
            old = f'{DRIVE_RUNS}/{RN28}/half_{HALF28}/it{it - 1}/trained/optimizer.pt'
            if os.path.isfile(old):
                os.remove(old)
    info = json.load(open(f'{d}/trained/train_info.json'))
    last = info['history'][-1]
    print(f"it{it}: answers mean score {info['groups']['mean reward']:.4f}, mixed {info['groups'].get('mixed', 0)}"
          f"/{info['groups']['groups']}, trained answers {info['answers']}, engine gap "
          f"{info.get('engine gap', {}).get('mean', float('nan')):+.4f}, KL {last['kl']:.5f}, "
          f"{info['seconds'] / 60:.0f} min training", flush=True)
    if it in EVAL_AT28:
        adapter = f'{d}/trained/adapter'
        measure28('held_out', adapter, f'{RH28}/held_out_it{it}')
        REAL28[it] = real_gain.gain(BASE_REAL28, real_gain.pooled([f'{RH28}/held_out_it{it}']))
        V4D28[it] = measure28('v4_gate', adapter, f'{RH28}/v4_gate_it{it}') - V4_SCORE28
        dest = f'{ADAPTERS}/{NAME28}_it{it}'   # cell 32 reads both halves' adapters from Drive
        if not os.path.isfile(f'{dest}/adapter_config.json'):
            shutil.copytree(adapter, dest)
        ensure_drive(); subprocess.run(['rsync', '-a', dest, f'{DRIVE_RUNS}/adapters/'], check=True)
        print(f"  it{it} with all rules vs {START28}: half {OTHER28} {REAL28[it]['all']['gain']:+.2f} "
              f"(hard tier {REAL28[it]['hard']['gain']:+.2f}), v4_gate {V4D28[it]:+.2f}", flush=True)
lines = [f'# Round 28, A3: GRPO from {START28} on half {HALF28} of dev + unseen, measured on half {OTHER28}', '',
         f'pool {len(pool28)} requests ({len(POOL28.get("train", []))} real), {BATCH28} per iteration, {MINIB28} optimizer '
         f'steps per iteration; {START28} with all rules: half {OTHER28} {base_half:.2f}, v4_gate {V4_SCORE28:.2f}', '',
         f'half {OTHER28} (187 real requests this model never trained on):', ''] + real_gain.HEADER
lines += [real_gain.line(f'it{it}', g) for it, g in REAL28.items()]
lines += ['', '| iteration | v4_gate (kept only when not below -1.00) |', '|---|---|']
lines += [f'| {it} | {v:+.2f} |' for it, v in V4D28.items()]
lines += ['', '| iteration | answers mean score while training | mixed groups | trained answers | KL |', '|---|---|---|---|---|']
for it in range(1, ITERS28 + 1):
    info = json.load(open(f'{RH28}/it{it}/trained/train_info.json'))
    lines += [f"| {it} | {info['groups']['mean reward']:.3f} | {info['groups'].get('mixed', 0)}/{info['groups']['groups']} | "
              f"{info['answers']} | {info['history'][-1]['kl']:.5f} |"]
lines += ['', 'One half is 187 requests: a gain inside its interval is a tie. Cell 32 pools both halves (374) and decides.']
open(f'{RH28}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync(RN28)
print('\n'.join(lines))
from google.colab import files; files.download(f'{RH28}/eval.md')


# ===================================================================================================================
# CELL 32 · nb18_a3_decide (H100 ~1.5 h, resumable; after cell 31 ran for BOTH halves): the two halves together. For
#   each measured iteration, the model of half a on half b and the model of half b on half a, pooled: 374 real
#   requests, each answered by a model that never trained on it. The iteration kept is the one with the best pooled
#   gain among those where both models stay within 1 point of START28 on v4_gate. Then the soup of the two models at
#   that iteration (it12 + the mean of their two changes: a model that learned from all 374) is checked on v4_gate,
#   and three public files are written: half a's model, half b's model, the soup.
#   -> runs/round28/eval.md, runs/submission/public_r28_{a,b,soup}_it<N>.jsonl  -> SEND eval.md, submit the files
# ===================================================================================================================
import json, shutil
START28 = 'it12'   # the same value as in cells 30 and 31
RN28 = 'round28' if START28 == 'it12' else f'round28_{START28}'
FROM28 = '' if START28 == 'it12' else f'_from_{START28}'
R28, SUB = f'{OUT_ROOT}/{RN28}', f'{OUT_ROOT}/submission'
restore(RN28); restore('submission'); LOG = f'{R28}/run.log'
assert os.path.isfile(f'{R28}/start.json') and json.load(open(f'{R28}/start.json'))['start'] == START28, \
    f'run cells 30 and 31 with START28 = {START28!r} first'


def adapter28(name):
    """Local folder of a named adapter ('it12', 'grpo24_it12' or a folder of Drive's adapters/), fetched when missing."""
    dest = f'{ADAPTERS}/' + {'it12': 'grpo10_it12'}.get(name, name)
    if not os.path.isfile(f'{dest}/adapter_config.json'):
        ensure_drive()
        src = f'{DRIVE_RUNS}/adapters/{os.path.basename(dest)}'
        if name == 'grpo24_it12' and not os.path.isdir(src):   # cell 17 kept it12: iteration 12 only lives in its run
            src = f'{DRIVE_RUNS}/round24/grpo_c/it12/trained/adapter'
        assert os.path.isfile(f'{src}/adapter_config.json'), f'adapter {name} not found on Drive ({src})'
        os.makedirs(dest, exist_ok=True); subprocess.run(['rsync', '-a', src + '/', dest + '/'], check=True)
    return dest


START_DIR28 = adapter28(START28)
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
EVAL_AT28 = (4, 8, 12)
for h in 'ab':
    for it in EVAL_AT28:
        for key in ('held_out', 'v4_gate'):
            assert os.path.isfile(f'{R28}/half_{h}/{key}_it{it}/report.md'), f'half {h}, iteration {it}: {key} not measured (cell 31)'


def score_of(run):
    rows = [json.loads(l) for l in open(f'{run}/scores.jsonl') if l.strip()]
    return 100 * sum(r['score'] for r in rows) / len(rows)


assert os.path.isfile(f'{R28}/v4_gate_{START28}/report.md') and os.path.isfile(f'{R28}/base_real/report.md'), \
    'the base runs of START28 are missing (cells 30 and 31)'
V4_SCORE32 = score_of(f'{R28}/v4_gate_{START28}')
BASE32 = real_gain.pooled([f'{R28}/base_real'])
CROSS32, V4D32 = {}, {}
for it in EVAL_AT28:
    CROSS32[it] = real_gain.gain(BASE32, real_gain.pooled([f'{R28}/half_a/held_out_it{it}', f'{R28}/half_b/held_out_it{it}']))
    V4D32[it] = {h: score_of(f'{R28}/half_{h}/v4_gate_it{it}') - V4_SCORE32 for h in 'ab'}
lines = [f'# Round 28, A3: the two halves together (gains over {START28} with all rules)', '',
         'dev + unseen, every request answered by the model that did not train on it:', ''] + real_gain.HEADER
lines += [real_gain.line(f'it{it}', g) for it, g in CROSS32.items()]
lines += ['', '| iteration | v4_gate, model of half a | v4_gate, model of half b |', '|---|---|---|']
lines += [f"| {it} | {v['a']:+.2f} | {v['b']:+.2f} |" for it, v in V4D32.items()]
SAFE32 = [it for it in EVAL_AT28 if min(V4D32[it].values()) >= -1.0]
if not SAFE32:
    lines += ['', 'No iteration keeps both models within 1 point of the start on v4_gate: nothing is kept, no public file.']
    open(f'{R28}/eval.md', 'w').write('\n'.join(lines) + '\n'); sync(RN28); print('\n'.join(lines))
    raise SystemExit('A3 stops here: send eval.md')
KEPT32 = max(SAFE32, key=lambda it: CROSS32[it]['all']['gain'])
g32 = CROSS32[KEPT32]['all']
lines += ['', f"kept: iteration {KEPT32} (pooled {g32['gain']:+.2f} +-{g32['half_ci']:.2f}, {g32['better']} better / {g32['worse']} worse)"]
json.dump({'kept': KEPT32}, open(f'{R28}/kept.json', 'w'))   # cell 33 reads it to take these models as candidates
MODELS32 = {}
for h in 'ab':
    name = f'grpo28{h}{FROM28}_it{KEPT32}'
    if not os.path.isfile(f'{ADAPTERS}/{name}/adapter_config.json'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/{name}', ADAPTERS + '/'], check=True)
    assert os.path.isfile(f'{ADAPTERS}/{name}/adapter_config.json'), f'{name} not found (cell 31 of half {h})'
    MODELS32[h] = f'{ADAPTERS}/{name}'
SOUP32 = f'{ADAPTERS}/grpo28soup{FROM28}_it{KEPT32}'
if not os.path.isfile(f'{SOUP32}/adapter_config.json'):
    sh(f'python scripts/soup_adapters.py --adapters {MODELS32["a"]} {MODELS32["b"]} --weights 0.5 0.5 --out {SOUP32}', 'soup of the two halves')
    ensure_drive(); subprocess.run(['rsync', '-a', SOUP32, f'{DRIVE_RUNS}/adapters/'], check=True)
MODELS32['soup'] = SOUP32
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True); subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
if not os.path.isfile(f'{R28}/v4_gate_soup_it{KEPT32}/report.md'):
    sh(f'python eval/run_eval.py --data {SYN}/v4_gate --config {CFG} --out {R28}/v4_gate_soup_it{KEPT32} '
       f'--asr-cache {OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl --set {flags(adapter_flags(SOUP32))}', 'eval v4_gate soup')
    sync(RN28)
v4_soup = score_of(f'{R28}/v4_gate_soup_it{KEPT32}') - V4_SCORE32
lines += [f'soup of the two models at iteration {KEPT32}: v4_gate {v4_soup:+.2f}'
          + ('' if v4_soup >= -1.0 else ' (below -1.00: the soup gets no public file)'),
          'The soup trained on every dev and unseen request: only v4_gate and the public test can judge it.']
OUT32 = {}
base_pub = f'{SUB}/public_r28_{START28}_base.jsonl'   # START28 with this code (cell 30)
old = {r['id']: r for r in map(json.loads, open(base_pub))} if os.path.isfile(base_pub) else {}
for key, path in MODELS32.items():
    if key == 'soup' and v4_soup < -1.0:
        continue
    out = f'{SUB}/public_r28_{key}{FROM28}_it{KEPT32}.jsonl'
    if not os.path.isfile(out):
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
           f'--asr-cache {SUB}/public_asr_cache.jsonl --out {out}.partial --set {flags(adapter_flags(path))}', f'public {key}')
        os.replace(f'{out}.partial', out)
        sync('submission')
    OUT32[key] = out
    new = {r['id']: r for r in map(json.loads, open(out))}
    if old:
        diff = sum(new[i]['tool_calls'] != old[i]['tool_calls'] or new[i]['state_hash'] != old[i]['state_hash'] for i in new if i in old)
        asks = sum(bool(r['tool_calls']) and r['tool_calls'][-1]['name'].startswith('sys.ask') for r in new.values())
        lines += [f'public, {key}: {diff} of {len(new)} answers differ from {os.path.basename(base_pub)}; {asks} end in an ask']
open(f'{R28}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync(RN28)
print('\n'.join(lines))
from google.colab import files
files.download(f'{R28}/eval.md')
for out in OUT32.values():
    files.download(out)


# ###################################################################################################################
# SQUEEZE STAGE (round 28-29): self-consistency, ensemble, soup
# ###################################################################################################################
# The three techniques, and what "done right" means here:
# - The vote. Only the chosen action is executed at each step, so every call made is in the submission (one ToolEnv
#   per request: a vote over whole answers is not allowed). Until round 29 the vote counted the exact text of a call,
#   so candidates that send the same message in other words split their votes; a third of the requests have such a
#   call. agent.vote_key=match votes on the tool and its exactly-scored arguments, then takes the wording closest to
#   the others (agent/select.py). vote5x (the old key) is run once as the control.
# - Ensemble: several adapters each give their greedy plan and their greedy action, same vote (ties: it12). It gains
#   only where members disagree and the majority is right, and a member far below the others pulls it down. So the
#   members are not fixed in advance: every candidate first answers the 374 real requests alone, candidates more than
#   CLOSE33 points below it12 are left out, and eval/ensemble_pick.py keeps the group of three whose simulated vote
#   scores best (rule fixed before any result). The parameter limit (LLM + adapters < 5B, system < 6B) is counted
#   first and a group that does not fit is not considered.
# - Views: it12 reading only the first, or the first two, recogniser hypotheses. The same adapter, another input: no
#   parameters, and its mistakes come from other words. Here they are only measured alone and in the simulated vote
#   (voting over views at each step needs new code, written only if the table says it is worth it).
# - Self-consistency: vote5 = it12's greedy action + 4 sampled ones per step (temperature 0.7). Round 8 measured it
#   on soup70 as a tie with the old key, and found the better answer in the minority 11 times out of 12.
# - Model soup: cell 32 (the two half models). When cell 32 has run, its two models join the candidates, each
#   measured on the half it did not train on.
# Each variant answers the 374 real requests and v4_gate with all rules, against it12 run by the same code (cell 30's
# base_real). A variant gets a public file only when it is above the base on the real requests and within 1 point
# on v4_gate (of the two ensemble variants, the one that gains more). Agent seconds per request are in the table (the limit is 30 s on an A30; it12 alone takes about 1.6).
# ###################################################################################################################


# ===================================================================================================================
# CELL 33 · nb18_squeeze (H100 ~3.5-4.5 h, resumable per run; NOT while another cell uses the GPU; after cell 30, and
#   after cell 32 if its models should be candidates).
#   -> runs/round28/squeeze/eval.md (+ runs/submission/public_r29_<variant>.jsonl)  -> SEND eval.md, submit the files
# ===================================================================================================================
import glob, json, re, shlex, shutil, yaml
R28, SQ, SUB = f'{OUT_ROOT}/round28', f'{OUT_ROOT}/round28/squeeze', f'{OUT_ROOT}/submission'
restore('round28'); restore('submission'); os.makedirs(SQ, exist_ok=True); LOG = f'{SQ}/run.log'
assert os.path.isfile(f'{R28}/base_real/report.md') and os.path.isfile(f'{R28}/asr_real.jsonl'), 'run cell 30 first'
assert os.path.isfile(f'{REPO}/eval/ensemble_pick.py'), 'run nb17 cell 1 (pull) first: the repo is older than r29b'
CLOSE33 = 2.0     # a candidate more than this many points below it12 on the 374 real requests is left out (the
                  # half-width of a paired difference there: closer than that is not measurably weaker)
SIZE33 = 3        # members of the ensemble, it12 included
CONTROL33 = True  # also run vote5 with the old vote key (the control of the round-29 fix)


def adapter33(name):
    """Local folder of a named adapter, fetched from Drive when missing; None when Drive does not have it."""
    dest = f'{ADAPTERS}/' + {'it12': 'grpo10_it12'}.get(name, name)
    if not os.path.isfile(f'{dest}/adapter_config.json'):
        ensure_drive()
        src = f'{DRIVE_RUNS}/adapters/{os.path.basename(dest)}'
        m = re.fullmatch(r'grpo24_it(\d+)', name)
        if m and not os.path.isdir(src):   # round 24 kept it12, so its iterations only live in the run folder
            src = f'{DRIVE_RUNS}/round24/grpo_c/it{m.group(1)}/trained/adapter'
        if not os.path.isfile(f'{src}/adapter_config.json'):
            return None
        os.makedirs(dest, exist_ok=True); subprocess.run(['rsync', '-a', src + '/', dest + '/'], check=True)
    return dest


IT12 = adapter33('it12')
assert IT12, 'adapter grpo10_it12 not found on Drive'
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True); subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
HALF33 = {h: f'{REPO}/eval/splits/real_half_{h}.txt' for h in 'ab'}
EVAL33 = {'real': ('/content/data/train', f'--ids {R28}/real_ids.txt', f'{R28}/asr_real.jsonl'),
          'half_a': ('/content/data/train', f'--ids {HALF33["a"]}', f'{R28}/asr_real.jsonl'),
          'half_b': ('/content/data/train', f'--ids {HALF33["b"]}', f'{R28}/asr_real.jsonl'),
          'v4_gate': (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl')}
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain


def score_of(run):
    rows = [json.loads(l) for l in open(f'{run}/scores.jsonl') if l.strip()]
    return 100 * sum(r['score'] for r in rows) / len(rows)


def seconds_of(runs):
    """(mean, max) agent seconds per request of finished runs, from their logs."""
    s = [(json.load(open(f)).get('trace') or {}).get('seconds', 0.0) for run in runs for f in glob.glob(f'{run}/logs/*.json')]
    return (sum(s) / len(s), max(s)) if s else (0.0, 0.0)


def measure33(key, extra, out):
    data, ids, cache = EVAL33[key]
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
           f'--set {flags(extra)}', f'eval {key} {os.path.basename(out)}')
        sync('round28')
    return score_of(out)


# ---- 0. the parameter limit: what is left for adapters next to it12
def count33(folder, exclude=()):
    cmd = ['python', 'scripts/param_count.py', folder] + (['--exclude', *exclude] if exclude else [])
    out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True).stdout
    assert 'counted: ' in out, f'no parameter count for {folder}'
    return int(out.split('counted: ')[1].split(' ')[0].replace(',', ''))


ASR33 = os.path.basename(yaml.safe_load(open(CFG))['asr']['args']['model'].rstrip('/'))
if not os.path.isfile(f'/content/models/{ASR33}/.download_complete'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{MODELS}/{ASR33}', '/content/models/'], check=True)
N_LLM33 = count33(LLM, ('visual.', 'model.visual.', 'vision'))
N_ASR33 = count33(f'/content/models/{ASR33}')
N_IT12 = count33(IT12)
BUDGET33 = min(5_000_000_000 - N_LLM33 - N_IT12, 6_000_000_000 - N_LLM33 - N_ASR33 - N_IT12) - 1
lines = ['# Squeeze stage (round 29): members chosen by measurement, vote on the matched action', '',
         '## 0. Parameters', '',
         f'LLM without the vision tower {N_LLM33 / 1e9:.3f}B, recogniser {N_ASR33 / 1e9:.3f}B, it12 adapter {N_IT12 / 1e6:.1f}M: '
         f'the system today has {(N_LLM33 + N_ASR33 + N_IT12) / 1e9:.3f}B (limit < 6B; LLM + adapters < 5B). '
         f'Left for more adapters: {BUDGET33 / 1e6:.1f}M.', '']
print('\n'.join(lines[2:]), flush=True)
assert BUDGET33 >= -1, 'the system that ships today is over the parameter limit: send this output'

# ---- 1. every candidate alone on the 374 real requests (greedy, all rules, this code)
V4_BASE33 = measure33('v4_gate', adapter_flags(IT12), f'{R28}/v4_gate_it12')
BASE33 = real_gain.pooled([f'{R28}/base_real'])
CAND33 = {}   # name -> {'runs': [solo run folders], 'dirs': {'real' | 'half_a' | 'half_b': adapter}, 'ship': adapter, 'view': flags}
for name in ('grpo24_it12', 'grpo24_it8', 'soup70'):
    d = adapter33(name)
    if d is None:
        print(f'{name}: not on Drive, left out'); continue
    measure33('real', adapter_flags(d), f'{SQ}/solo_{name}')
    CAND33[name] = {'runs': [f'{SQ}/solo_{name}'], 'dirs': {'real': d}, 'ship': d, 'params': count33(d)}
kept32 = None   # cell 32's models: the model of half a answers half b and the other way round
if os.path.isfile(f'{R28}/kept.json'):
    kept32 = json.load(open(f'{R28}/kept.json'))['kept']
elif os.path.isfile(f'{R28}/eval.md'):
    m = re.search(r'kept: iteration (\d+)', open(f'{R28}/eval.md').read())
    kept32 = int(m.group(1)) if m else None
if kept32:
    da, db, ds = adapter33(f'grpo28a_it{kept32}'), adapter33(f'grpo28b_it{kept32}'), adapter33(f'grpo28soup_it{kept32}')
    runs = [f'{R28}/half_a/held_out_it{kept32}', f'{R28}/half_b/held_out_it{kept32}']   # cell 31's own runs
    if da and db and ds and all(os.path.isfile(f'{r}/scores.jsonl') for r in runs):
        CAND33[f'a3_it{kept32}'] = {'runs': runs, 'dirs': {'half_b': da, 'half_a': db}, 'ship': ds, 'params': count33(ds)}
    else:
        print('cell 32 models: not all found, left out')
else:
    print('cell 32 has not run: its models are not candidates')
VIEW33 = {'view_1best': ['prompt.nbest=1'], 'view_2best': ['prompt.nbest=2']}
for name, extra in VIEW33.items():
    measure33('real', adapter_flags(IT12) + extra, f'{SQ}/solo_{name}')

# ---- 2. the members: close scores, best simulated vote (CPU)
def pick33(names, out, views=()):
    cands = ' '.join(f"--cand {n}={'+'.join(CAND33[n]['runs'])}" for n in names) + ''.join(f' --cand {v}={SQ}/solo_{v}' for v in views)
    params = ' '.join(f"{n}={CAND33[n]['params']}" for n in names) + ''.join(f' {v}=0' for v in views)
    sh(f'python eval/ensemble_pick.py --data /content/data/train --base it12={R28}/base_real {cands} --size {SIZE33} '
       f'--close {CLOSE33} --params {params} --budget {BUDGET33} --out {SQ}/{out}.json --report {SQ}/{out}.md', f'pick {out}')
    return json.load(open(f'{SQ}/{out}.json'))


PICK33 = pick33(list(CAND33), 'pick')
lines += ['## 1. Adapters as members', ''] + open(f'{SQ}/pick.md').read().splitlines()[2:]
VIEWPICK33 = pick33(list(CAND33), 'pick_views', views=list(VIEW33))
lines += ['', '## 2. With the views of it12 as candidates (measured alone and simulated only)', '',
          'view_1best / view_2best = it12 reading only the first / the first two recogniser hypotheses.', ''] \
    + open(f'{SQ}/pick_views.md').read().splitlines()[2:]
print('\n'.join(lines[6:]), flush=True)
MEMBERS33 = PICK33['kept'][1:] if PICK33['kept'] else []


# ---- 3. the votes at every step
def ensemble_flags(dirs, plan_vote):
    """vLLM flags for adapters that vote per step with their greedy actions (and plans); the first one is it12."""
    ranks = [json.load(open(f'{p}/adapter_config.json'))['r'] for p in dirs]
    allowed = (64, 128, 256, 320, 512)
    names = [f'm{i}' for i in range(len(dirs))]
    roles = '[' + ', '.join(names) + ']'
    return ['llm.args.adapters={' + ', '.join(f'{k}: {p}' for k, p in zip(names, dirs)) + '}',
            'llm.args.roles={executor: ' + roles + ', plan: ' + (roles if plan_vote else names[0]) + '}',
            f'llm.args.max_lora_rank={min(r for r in allowed if r >= max(ranks))}', f'agent.candidates={len(dirs)}',
            'agent.vote_key=match'] + ([f'plan.candidates={len(dirs)}'] if plan_vote else [])


def member_dirs(key):
    """it12 + the kept members' adapters for an evaluation set ('ship': the adapters the image would hold)."""
    return [IT12] + [CAND33[m]['ship'] if key == 'ship' else CAND33[m]['dirs'].get(key) or CAND33[m]['dirs'].get('real')
                     for m in MEMBERS33]


CROSS33 = any('real' not in CAND33[m]['dirs'] for m in MEMBERS33)   # a member trained on a half: measured per half
VARIANTS33 = {}   # name -> {'real': [(set key, flags)], 'ship': flags for v4_gate and the public test}
if MEMBERS33:
    for name, plan_vote in (('ens3', True), ('ens3_step', False)):
        VARIANTS33[name] = {'real': [(k, ensemble_flags(member_dirs(k), plan_vote)) for k in (('half_a', 'half_b') if CROSS33 else ('real',))],
                            'ship': ensemble_flags(member_dirs('ship'), plan_vote)}
else:
    lines += ['', 'No group of close candidates fits: no ensemble is run.']
one = lambda extra: {'real': [('real', adapter_flags(IT12) + extra)], 'ship': adapter_flags(IT12) + extra}  # noqa: E731
VARIANTS33['vote5'] = one(['agent.candidates=5', 'agent.vote_key=match'])
if CONTROL33:
    VARIANTS33['vote5x'] = one(['agent.candidates=5', 'agent.vote_key=exact'])
lines += ['', '## 3. Votes at every step, against it12 with all rules run by the same code', '',
          f'it12: real requests {100 * sum(BASE33.values()) / len(BASE33):.2f}, v4_gate {V4_BASE33:.2f}', '',
          (f"ens3 = it12 + {' + '.join(MEMBERS33)}: their greedy plans and greedy actions are voted (ties: it12); ens3_step = "
           'only the actions are voted, the plan is it12\'s. ' if MEMBERS33 else '')
          + 'vote5 = it12\'s greedy action + 4 sampled ones per step; vote5x = the same with the vote key of before round 29.', '']
lines += real_gain.HEADER
GAIN33, V4D33, SEC33 = {}, {}, {}
for name, v in VARIANTS33.items():
    runs = [f'{SQ}/{key}_{name}' for key, _ in v['real']]
    for (key, extra), run in zip(v['real'], runs):
        measure33(key, extra, run)
    GAIN33[name] = real_gain.gain(BASE33, real_gain.pooled(runs))
    SEC33[name] = seconds_of(runs)
    lines.append(real_gain.line(name, GAIN33[name]))
    print(lines[-1], flush=True)
# v4_gate only for what could be kept (vote5x is the control of the key and never ships)
for name, v in VARIANTS33.items():
    if name != 'vote5x' and GAIN33[name]['all']['gain'] > 0:
        V4D33[name] = measure33('v4_gate', v['ship'], f'{SQ}/v4_gate_{name}') - V4_BASE33
base_sec = seconds_of([f'{R28}/base_real'])
lines += ['', '| variant | v4_gate | agent seconds per request (mean, max) |', '|---|---|---|',
          f'| it12 | {V4_BASE33:.2f} | {base_sec[0]:.1f}, {base_sec[1]:.1f} |'] \
    + [f"| {n} | {(format(V4D33[n], '+.2f') if n in V4D33 else 'not run (no gain on the real requests)')} | "
       f"{SEC33[n][0]:.1f}, {SEC33[n][1]:.1f} |" for n in VARIANTS33]
if CROSS33:
    lines += ['', 'A member of the ensemble trained on half of the real requests: the real requests are answered per half with the '
              'model that did not train on that half; v4_gate and the public file use the soup of the two.']

# ---- 4. public files
base_pub = f'{SUB}/public_r28_it12_base.jsonl'
old = {r['id']: r for r in map(json.loads, open(base_pub))} if os.path.isfile(base_pub) else {}
OUT33 = []
lines += ['']
PASS33 = [n for n in VARIANTS33 if n in V4D33 and V4D33[n] >= -1.0]
ENS33 = max((n for n in PASS33 if n.startswith('ens3')), key=lambda n: GAIN33[n]['all']['gain'], default=None)
for name, v in VARIANTS33.items():
    if name == 'vote5x':
        continue
    if name not in PASS33:
        lines += [f'{name}: not above it12 on the real requests or more than 1 point below on v4_gate: no public file']
        continue
    if name.startswith('ens3') and name != ENS33:   # one public file per technique: the better way to vote the plan
        lines += [f'{name}: {ENS33} gains more on the real requests: no public file']
        continue
    out = f'{SUB}/public_r29_{name}.jsonl'
    if not os.path.isfile(out):
        sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
           f'--asr-cache {SUB}/public_asr_cache.jsonl --out {out}.partial --set {flags(v["ship"])}', f'public {name}')
        os.replace(f'{out}.partial', out)
        sync('submission')
    OUT33.append(out)
    new = {r['id']: r for r in map(json.loads, open(out))}
    if old:
        diff = sum(new[i]['tool_calls'] != old[i]['tool_calls'] or new[i]['state_hash'] != old[i]['state_hash'] for i in new if i in old)
        lines += [f'public, {name}: {diff} of {len(new)} answers differ from {os.path.basename(base_pub)} (71.56)']
lines += ['', 'A gain inside its interval is a tie; the public test judges. The members were chosen on the same 374 requests '
          'the ensemble is measured on (a handful of groups: a small bias next to the interval); v4_gate and the public test do not share it.']
open(f'{SQ}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync('round28')
print('\n'.join(lines))
from google.colab import files
files.download(f'{SQ}/eval.md')
for out in OUT33:
    files.download(out)


# ===================================================================================================================
# CELL 33B · nb18_rules30 (A100 / H100 ~40-60 min, resumable; NOT while another cell uses the GPU; ONLY after cell 33 has
#   finished: pulling this commit changes the default rules, so a cell 33 still running would mix two rule sets).
#   it12 with the round-30 rules (agent/rules30.py + transfer_source) against the same model with the round-29 rules
#   (cell 30's base_real, same transcripts): the 374 real requests (paired), the v4_gate set, and the public file.
#   Then the same for vote5 (cell 33's best, 71.74 public): vote5 with the round-30 rules against cell 33's vote5 runs.
#   -> runs/round30/eval.md, runs/submission/public_r30_it12_rules.jsonl + public_r30_vote5_rules.jsonl
#   -> SEND eval.md, submit both files
# ===================================================================================================================
import collections, glob, json
R28, R30, SUB = f'{OUT_ROOT}/round28', f'{OUT_ROOT}/round30', f'{OUT_ROOT}/submission'
restore('round28'); restore('round30'); restore('submission'); os.makedirs(R30, exist_ok=True); LOG = f'{R30}/run.log'
assert os.path.isfile(f'{REPO}/lifemate/agent/rules30.py'), 'run nb17 cell 1 (pull) first: the repo is older than r30'
assert os.path.isfile(f'{R28}/base_real/report.md') and os.path.isfile(f'{R28}/asr_real.jsonl'), 'run cell 30 first'
assert os.path.isfile(f'{R28}/v4_gate_it12/report.md'), 'run cell 33 first (its it12 v4_gate run is the base here)'
ADAPTER30 = f'{ADAPTERS}/grpo10_it12'
if not os.path.isfile(f'{ADAPTER30}/adapter_config.json'):
    ensure_drive(); os.makedirs(ADAPTER30, exist_ok=True)
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12/', ADAPTER30 + '/'], check=True)
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)   # a fresh runtime has no round4 copy
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True); subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
RUNS30 = {'real': ('/content/data/train', f'--ids {R28}/real_ids.txt', f'{R28}/asr_real.jsonl', f'{R30}/real_it12'),
          'v4_gate': (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl', f'{R30}/v4_gate_it12')}
for key, (data, ids, cache, out) in RUNS30.items():
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
           f'--set {flags(adapter_flags(ADAPTER30))}', f'eval {key} it12 (round-30 rules)')
        sync('round30')
PUB30 = f'{SUB}/public_r30_it12_rules.jsonl'
if not os.path.isfile(PUB30):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {PUB30}.partial --set {flags(adapter_flags(ADAPTER30))}',
       'public it12 (round-30 rules)')
    os.replace(f'{PUB30}.partial', PUB30)
    sync('submission')


def fired30(run):
    """Requests where each rule acted, from the run logs."""
    c = collections.Counter()
    for f in glob.glob(f'{run}/logs/*.json'):
        steps = (json.load(open(f)).get('trace') or {}).get('steps') or []
        for r in {x for s in steps if isinstance(s.get('rule'), dict) for x in str(s['rule'].get('rule', '')).split('+')}:
            c[r] += 1
    return c


g = real_gain.gain(real_gain.pooled([f'{R28}/base_real']), real_gain.pooled([RUNS30['real'][3]]))
v4_old = real_gain.pooled([f'{R28}/v4_gate_it12']); v4_new = real_gain.pooled([RUNS30['v4_gate'][3]])
v4 = 100 * (sum(v4_new.values()) - sum(v4_old.values())) / len(v4_old)
base_pub = {json.loads(l)['id']: json.loads(l) for l in open(f'{SUB}/public_r28_it12_base.jsonl')}
new_pub = {json.loads(l)['id']: json.loads(l) for l in open(PUB30)}
key = lambda r: json.dumps(r.get('tool_calls'), sort_keys=True, ensure_ascii=False)
changed = sorted(i for i in new_pub if key(new_pub[i]) != key(base_pub.get(i, {})))
lines = ['# Round 30 rules: it12 with the round-30 rules vs the round-29 rules (same model, same transcripts)', '',
         *real_gain.HEADER, real_gain.line('it12, round-30 rules', g), '',
         f'v4_gate: {v4:+.2f} points ({len(v4_old)} requests)', '',
         f'public: {len(changed)} of {len(new_pub)} answers differ from public_r28_it12_base.jsonl: {", ".join(changed)}', '',
         '| rule | real requests | public requests |', '|---|---|---|']
f_real = fired30(RUNS30['real'][3])
f_pub = collections.Counter(r for row in new_pub.values() for r in set(row.get('rules_fired') or []))
for r in sorted(set(f_real) | set(f_pub)):
    lines.append(f'| {r} | {f_real[r]} | {f_pub[r] if f_pub else "-"} |')
# vote5 (greedy + 4 sampled actions per step) with the round-30 rules, against cell 33's vote5 (round-29 rules).
SQ = f'{R28}/squeeze'
VOTE5 = adapter_flags(ADAPTER30) + ['agent.candidates=5']
for set_name, (data, ids, cache, _) in RUNS30.items():   # not `key`: that name holds the answer key above
    out = f'{R30}/{set_name}_vote5'
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
           f'--set {flags(VOTE5)}', f'eval {set_name} vote5 (round-30 rules)')
        sync('round30')
PUB30V = f'{SUB}/public_r30_vote5_rules.jsonl'
if not os.path.isfile(PUB30V):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {PUB30V}.partial --set {flags(VOTE5)}',
       'public vote5 (round-30 rules)')
    os.replace(f'{PUB30V}.partial', PUB30V)
    sync('submission')


def v4_delta(old_run, new_run):
    old, new = real_gain.pooled([old_run]), real_gain.pooled([new_run])
    return 100 * (sum(new.values()) - sum(old.values())) / len(old)


BASE_REAL = real_gain.pooled([f'{R28}/base_real'])
V5_REAL = real_gain.pooled([f'{R30}/real_vote5'])
lines += ['', '## vote5 with the round-30 rules', '', *real_gain.HEADER,
          real_gain.line('vote5 r30 vs vote5 r29 (cell 33)', real_gain.gain(real_gain.pooled([f'{SQ}/real_vote5']), V5_REAL)),
          real_gain.line('vote5 r30 vs it12 r29 (base)', real_gain.gain(BASE_REAL, V5_REAL)),
          real_gain.line('vote5 r30 vs it12 r30', real_gain.gain(real_gain.pooled([RUNS30['real'][3]]), V5_REAL)), '',
          f'v4_gate: vote5 r30 {v4_delta(f"{SQ}/v4_gate_vote5", f"{R30}/v4_gate_vote5"):+.2f} vs vote5 r29, '
          f'{v4_delta(f"{R28}/v4_gate_it12", f"{R30}/v4_gate_vote5"):+.2f} vs it12 r29', '']
v5_old = {json.loads(l)['id']: json.loads(l) for l in open(f'{SUB}/public_r28_vote5.jsonl')}
v5_new = {json.loads(l)['id']: json.loads(l) for l in open(PUB30V)}
lines += [f'public: {sum(key(v5_new[i]) != key(v5_old.get(i, {})) for i in v5_new)} of {len(v5_new)} answers differ '
          f'from public_r28_vote5.jsonl (71.74), {sum(key(v5_new[i]) != key(new_pub.get(i, {})) for i in v5_new)} '
          f'from public_r30_it12_rules.jsonl']
lines += ['', 'Keep the rules when the real gain is not negative and v4_gate is above -1: submit public_r30_it12_rules.jsonl '
          'and public_r30_vote5_rules.jsonl.']
open(f'{R30}/eval.md', 'w').write('\n'.join(lines) + '\n'); sync('round30')
print('\n'.join(lines))
from google.colab import files; files.download(f'{R30}/eval.md')


# ===================================================================================================================
# CELL 33C · nb18_history (H100 / A100 ~70-100 min, resumable; NOT while another cell uses the GPU; ONLY after cell 33B)
#   Round 32 system = vote5 + the default rules of r32: empty_relax, sell_held and wallet_short OFF (public patches:
#   the two block rules lowered the one answer each changed; D = vote5 r28 + the other round-30 answers = 71.82), and
#   day_filter / servings_unsaid / bus_not_train / meeting_contacts narrowed (near misses, no change on any replay).
#   Part 1: the organisers' history turns answered as requests (eval/history_check.py), it12 greedy with the r32
#   rules, on the 1,299 public turns and the 895 turns of the 374 real (dev + unseen) requests. Diagnosis only.
#   Part 2: vote5 with the r32 rules on real, v4_gate and public, against cell 33 (vote5, round-29 rules: public 71.74)
#   and cell 33B (vote5, round-30 rules).
#   -> runs/round32/eval.md (SEND), runs/round32/history_rows.zip (SEND: per-turn rows, organiser text, keep private),
#      runs/submission/public_r32_vote5.jsonl (the Docker candidate: submit it)
# ===================================================================================================================
import collections, glob, json, zipfile
R28, R30, R32, SUB = f'{OUT_ROOT}/round28', f'{OUT_ROOT}/round30', f'{OUT_ROOT}/round32', f'{OUT_ROOT}/submission'
SQ = f'{R28}/squeeze'
for name in ('round28', 'round30', 'round32', 'submission'):
    restore(name)
os.makedirs(R32, exist_ok=True); LOG = f'{R32}/run.log'
assert os.path.isfile(f'{REPO}/eval/history_check.py'), 'run nb17 cell 1 (pull) first: the repo is older than r31'
assert '"route_number", "sell_held"' not in open(f'{REPO}/lifemate/config.py').read(), \
    'run nb17 cell 1 (pull) first: the repo is older than r32 (sell_held still on by default)'
assert os.path.isfile(f'{R28}/asr_real.jsonl') and os.path.isfile(f'{SUB}/public_asr_cache.jsonl'), 'run cells 30 and 33 first'
assert os.path.isfile(f'{R30}/v4_gate_vote5/report.md') and os.path.isfile(f'{R30}/real_vote5/report.md'), \
    'run cell 33B first (its vote5 runs are a base of part 2)'
ADAPTER32 = f'{ADAPTERS}/grpo10_it12'
if not os.path.isfile(f'{ADAPTER32}/adapter_config.json'):
    ensure_drive(); os.makedirs(ADAPTER32, exist_ok=True)
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12/', ADAPTER32 + '/'], check=True)
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)   # a fresh runtime has no round4 copy
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True); subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)

# -- part 1: history turns ------------------------------------------------------------------------------------------
HIST32 = {'public': ('/content/data/public_test', '', f'{SUB}/public_asr_cache.jsonl',
                     '/content/data/train/train_tools_catalog.json', 'public history turns (it12 greedy, r32 rules)'),
          'real': ('/content/data/train', f'--ids {R28}/real_ids.txt', f'{R28}/asr_real.jsonl',
                   '/content/data/public_test/public_test_tools_catalog.json',
                   'history turns of the 374 dev + unseen requests (it12 greedy, r32 rules)')}
for key, (data, ids, cache, other, title) in HIST32.items():
    out = f'{R32}/hist_{key}'
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/history_check.py --data {data} --config {CFG} {ids} --asr-cache {cache} --out {out} '
           f'--other-catalog {other} --traces --title "{title}" --set {flags(adapter_flags(ADAPTER32))}',
           f'history turns {key}')
        sync('round32')

# -- part 2: vote5 with the r32 rules ---------------------------------------------------------------------------------
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
VOTE32 = adapter_flags(ADAPTER32) + ['agent.candidates=5']
RUN32 = {'real': ('/content/data/train', f'--ids {R28}/real_ids.txt', f'{R28}/asr_real.jsonl'),
         'v4_gate': (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl')}
for set_name, (data, ids, cache) in RUN32.items():
    out = f'{R32}/{set_name}_vote5'
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
           f'--set {flags(VOTE32)}', f'eval {set_name} vote5 (r32 rules)')
        sync('round32')
PUB32 = f'{SUB}/public_r32_vote5.jsonl'
if not os.path.isfile(PUB32):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {PUB32}.partial --set {flags(VOTE32)}', 'public vote5 (r32 rules)')
    os.replace(f'{PUB32}.partial', PUB32)
    sync('submission')


def v4_delta32(old_run, new_run):
    old, new = real_gain.pooled([old_run]), real_gain.pooled([new_run])
    return 100 * (sum(new.values()) - sum(old.values())) / len(old)


def fires32(run):
    n = collections.Counter()
    for f in glob.glob(f'{run}/logs/*.json'):
        steps = (json.load(open(f)).get('trace') or {}).get('steps') or []
        n.update({r for s in steps if isinstance(s.get('rule'), dict) for r in str(s['rule'].get('rule', '')).split('+')})
    return dict(sorted(n.items()))


key32 = lambda r: json.dumps(r.get('tool_calls'), sort_keys=True, ensure_ascii=False)  # noqa: E731
v5_32 = {json.loads(l)['id']: json.loads(l) for l in open(PUB32)}
lines = ['# Round 32: history turns as requests, and vote5 with the r32 rules', '']
for key in HIST32:
    lines += [open(f'{R32}/hist_{key}/report.md').read().replace('\n# ', '\n## ').replace('# ', '## ', 1), '']
V5_32 = real_gain.pooled([f'{R32}/real_vote5'])
lines += ['## vote5 with the r32 rules', '', *real_gain.HEADER,
          real_gain.line('vote5 r32 vs vote5 r29 rules (cell 33)', real_gain.gain(real_gain.pooled([f'{SQ}/real_vote5']), V5_32)),
          real_gain.line('vote5 r32 vs vote5 r30 rules (cell 33B)', real_gain.gain(real_gain.pooled([f'{R30}/real_vote5']), V5_32)),
          '', f'v4_gate: vote5 r32 {v4_delta32(f"{SQ}/v4_gate_vote5", f"{R32}/v4_gate_vote5"):+.2f} vs vote5 r29 rules, '
          f'{v4_delta32(f"{R30}/v4_gate_vote5", f"{R32}/v4_gate_vote5"):+.2f} vs vote5 r30 rules', '',
          f'rules that acted, real: {fires32(f"{R32}/real_vote5")}', f'rules that acted, v4_gate: {fires32(f"{R32}/v4_gate_vote5")}', '']
for ref in ('public_r28_vote5.jsonl', 'public_r30_vote5_rules.jsonl'):
    if os.path.isfile(f'{SUB}/{ref}'):
        old = {json.loads(l)['id']: json.loads(l) for l in open(f'{SUB}/{ref}')}
        changed = sorted(i for i in v5_32 if key32(v5_32[i]) != key32(old.get(i, {})))
        lines += [f'public: {len(changed)} of {len(v5_32)} answers differ from {ref}: {", ".join(changed)}']
open(f'{R32}/eval.md', 'w').write('\n'.join(lines) + '\n')
with zipfile.ZipFile(f'{R32}/history_rows.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for key in HIST32:
        for f in ('rows.jsonl', 'traces.jsonl'):
            if os.path.isfile(f'{R32}/hist_{key}/{f}'):
                z.write(f'{R32}/hist_{key}/{f}', f'{key}_{f}')
sync('round32')
print('\n'.join(lines))
from google.colab import files; files.download(f'{R32}/eval.md'); files.download(f'{R32}/history_rows.zip')


# ===================================================================================================================
# CELL 33D · nb18_relax (H100 / A100 ~40-60 min, resumable; NOT while another cell uses the GPU; ONLY after cell 33C)
#   Round 33 system = round 32 with empty_relax ON again (config.py says why: the history turns that turned it off follow
#   other conventions than the final answers, and the r32 public run lost 0.57 without it). vote5 on real (and v4_gate
#   when the rule acted there in cell 33B) and public, against cell 33C (r32, off) and cell 33B (r30 rules, on).
#   -> runs/round33/eval.md (SEND), runs/submission/public_r33_vote5.jsonl (the Docker candidate: submit it)
# ===================================================================================================================
import collections, glob, json
R28, R30, R32, R33, SUB = (f'{OUT_ROOT}/{d}' for d in ('round28', 'round30', 'round32', 'round33', 'submission'))
for name in ('round28', 'round30', 'round32', 'round33', 'submission'):
    restore(name)
os.makedirs(R33, exist_ok=True); LOG = f'{R33}/run.log'
assert '"no_repeat", "empty_relax"' in open(f'{REPO}/lifemate/config.py').read(), \
    'run nb17 cell 1 (pull) first: the repo is older than r33 (empty_relax still off by default)'
assert os.path.isfile(f'{R32}/real_vote5/report.md'), 'run cell 33C first (its vote5 runs are the base here)'
ADAPTER33 = f'{ADAPTERS}/grpo10_it12'
if not os.path.isfile(f'{ADAPTER33}/adapter_config.json'):
    ensure_drive(); os.makedirs(ADAPTER33, exist_ok=True)
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/adapters/grpo10_it12/', ADAPTER33 + '/'], check=True)
ensure_drive(); os.makedirs(f'{OUT_ROOT}/round4', exist_ok=True)
for f in ('v4_gate_set.tgz', 'v4_gate_noisy_cache.jsonl'):
    subprocess.run(['rsync', '-a', f'{DRIVE_RUNS}/round4/{f}', f'{OUT_ROOT}/round4/'], check=True)
if not os.path.isdir(f'{SYN}/v4_gate'):
    os.makedirs(SYN, exist_ok=True); subprocess.run(['tar', 'xzf', f'{OUT_ROOT}/round4/v4_gate_set.tgz', '-C', SYN], check=True)
import sys; sys.path.insert(0, f'{REPO}/eval'); import real_gain
VOTE33 = adapter_flags(ADAPTER33) + ['agent.candidates=5']


def fires33(run, rule):
    n = 0
    for f in glob.glob(f'{run}/logs/*.json'):
        steps = (json.load(open(f)).get('trace') or {}).get('steps') or []
        n += any(isinstance(s.get('rule'), dict) and rule in str(s['rule'].get('rule', '')).split('+') for s in steps)
    return n


ER_V4 = fires33(f'{R30}/v4_gate_vote5', 'empty_relax')
RUN33 = {'real': ('/content/data/train', f'--ids {R28}/real_ids.txt', f'{R28}/asr_real.jsonl')}
if ER_V4:  # the rule acted on v4_gate in cell 33B: measure it there too
    RUN33['v4_gate'] = (f'{SYN}/v4_gate', '', f'{OUT_ROOT}/round4/v4_gate_noisy_cache.jsonl')
for set_name, (data, ids, cache) in RUN33.items():
    out = f'{R33}/{set_name}_vote5'
    if not os.path.isfile(f'{out}/report.md'):
        sh(f'python eval/run_eval.py --data {data} --config {CFG} {ids} --out {out} --asr-cache {cache} '
           f'--set {flags(VOTE33)}', f'eval {set_name} vote5 (r33 rules)')
        sync('round33')
PUB33 = f'{SUB}/public_r33_vote5.jsonl'
if not os.path.isfile(PUB33):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {CFG} '
       f'--asr-cache {SUB}/public_asr_cache.jsonl --out {PUB33}.partial --set {flags(VOTE33)}', 'public vote5 (r33 rules)')
    os.replace(f'{PUB33}.partial', PUB33)
    sync('submission')

key33 = lambda r: json.dumps(r.get('tool_calls'), sort_keys=True, ensure_ascii=False)  # noqa: E731
V5_33 = real_gain.pooled([f'{R33}/real_vote5'])
lines = ['# Round 33: vote5 with empty_relax on again', '', *real_gain.HEADER,
         real_gain.line('vote5 r33 vs vote5 r32 (cell 33C, empty_relax off)',
                        real_gain.gain(real_gain.pooled([f'{R32}/real_vote5']), V5_33)),
         real_gain.line('vote5 r33 vs vote5 r30 rules (cell 33B)', real_gain.gain(real_gain.pooled([f'{R30}/real_vote5']), V5_33)),
         '', f'empty_relax acted on {fires33(f"{R33}/real_vote5", "empty_relax")} real requests; '
         f'on {ER_V4} v4_gate requests in cell 33B']
if 'v4_gate' in RUN33:
    old, new = real_gain.pooled([f'{R32}/v4_gate_vote5']), real_gain.pooled([f'{R33}/v4_gate_vote5'])
    lines += [f'v4_gate: vote5 r33 {100 * (sum(new.values()) - sum(old.values())) / len(old):+.2f} vs vote5 r32']
v5_33 = {json.loads(l)['id']: json.loads(l) for l in open(PUB33)}
for ref in ('public_r28_vote5.jsonl', 'public_r32_vote5.jsonl'):
    if os.path.isfile(f'{SUB}/{ref}'):
        old = {json.loads(l)['id']: json.loads(l) for l in open(f'{SUB}/{ref}')}
        changed = sorted(i for i in v5_33 if key33(v5_33[i]) != key33(old.get(i, {})))
        lines += [f'public: {len(changed)} of {len(v5_33)} answers differ from {ref}: {", ".join(changed)}']
open(f'{R33}/eval.md', 'w').write('\n'.join(lines) + '\n')
sync('round33')
print('\n'.join(lines))
from google.colab import files; files.download(f'{R33}/eval.md'); files.download(PUB33)


# ===================================================================================================================
# CELL 33E · nb18_route (CPU, a few minutes; no GPU, can run beside anything): would routing requests by kind to another
#   finished run beat r33? eval/route_check.py takes every run folder of cells 30-33D that answered all 374 real
#   requests, chooses per kind (data batch, history length, request length, planner mode, planned apps, first planned
#   app) the run that is clearly better on one half, scores that choice on the other half, and swaps the halves.
#   A feature is worth building only if its cross-checked gain is clearly above 0 on both halves.
#   -> runs/round34/route.md (SEND)
# ===================================================================================================================
import glob, os
R34 = f'{OUT_ROOT}/round34'
for name in ('round28', 'round30', 'round32', 'round33'):
    restore(name)
os.makedirs(R34, exist_ok=True); LOG = f'{R34}/run.log'
BASE34 = f'{OUT_ROOT}/round33/real_vote5'
assert os.path.isfile(f'{BASE34}/scores.jsonl'), 'run cell 33D first (r33 is the base)'
runs34 = []
for d in sorted(glob.glob(f'{OUT_ROOT}/round*/**/scores.jsonl', recursive=True)):
    d = os.path.dirname(d)
    if d == BASE34 or 'v4_gate' in d or sum(1 for _ in open(f'{d}/scores.jsonl')) < 374:
        continue
    runs34.append(f'--run {os.path.relpath(d, OUT_ROOT).replace("/", ":")}={d}')
print(len(runs34), 'candidate runs')
sh(f'python eval/route_check.py --data /content/data/train --base r33={BASE34} {" ".join(runs34)} --out {R34}/route.md',
   'route check')
sync('round34')
print(open(f'{R34}/route.md').read())
from google.colab import files; files.download(f'{R34}/route.md')


# ===================================================================================================================
# CELL 34S · nb18_setup24 (an L4 or any GPU of 22 GB or more, ~5 min; INSTEAD of notebook 12's config cell, which
#   asks for an A100 or an H100): run the first five code cells of notebook 12 (Drive, clone, data, pip install,
#   cuDNN), nb17 cell 1 (pull), then this cell, then cells 34 and 35. It defines only what cells 34 and 35 use, with
#   the same values as notebook 12's config cell. It opens no CUDA context (nvidia-smi only): the runs get the whole GPU.
# ===================================================================================================================
import json, shlex, subprocess, sys, time, yaml
REPO = '/content/zaic2026-lifemate'
sys.path.insert(0, REPO)


def gpu_info():
    """(name, total MiB) of GPU 0, from nvidia-smi (no CUDA context in this process)."""
    row = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    name, mib = row.rsplit(',', 1)
    return name.strip(), int(mib)


GPU_NAME, GPU_MIB = gpu_info()
print(GPU_NAME, GPU_MIB, 'MiB')
assert GPU_MIB > 20 * 1024, 'this needs a GPU with at least 22 GB: Runtime > Change runtime type > L4 GPU'
get_models('Qwen/Qwen3.5-4B')
LLM = '/content/models/Qwen3.5-4B'
restore('asr_choice')
CFG = f'{OUT_ROOT}/asr_choice/system_a_asr.yaml'
assert os.path.isfile(CFG), 'asr_choice/system_a_asr.yaml not found on Drive (notebook 01)'
ADAPTERS = f'{OUT_ROOT}/adapters'
os.makedirs(ADAPTERS, exist_ok=True)
NBEST = 3
TRAIN = [f'llm.args.model={LLM}', 'llm.args.render=incremental', 'plan.enabled=true', f'prompt.nbest={NBEST}']
LOG = f'{OUT_ROOT}/setup24.log'


def adapter_flags(path):
    """vLLM flags serving the adapter folder `path` for the plan and the actions, with the rank limit it needs."""
    rank = json.load(open(f'{path}/adapter_config.json'))['r']
    allowed = (64, 128, 256, 320, 512)
    return ['llm.args.adapters={executor: ' + path + '}', 'llm.args.roles={executor: executor, plan: executor}',
            f'llm.args.max_lora_rank={min(r for r in allowed if r >= rank)}']


def flags(extra=()):
    return ' '.join(shlex.quote(x) for x in TRAIN + list(extra))


def sh(cmd, label, check=True):
    """Runs a shell command in the repo, its output appended to run.log (follow it: tail -f run.log)."""
    with open(LOG, 'a') as f:
        f.write(f"\n===== {time.strftime('%H:%M:%S')} {label}\n")
        f.flush()
        r = subprocess.run(['bash', '-c', cmd], stdout=f, stderr=subprocess.STDOUT, cwd=REPO)
    if check and r.returncode != 0:
        print(''.join(open(LOG).readlines()[-40:]))
        raise RuntimeError(f'{label} failed (exit {r.returncode}); the end of run.log is above')
    return r.returncode


print('ready for cells 34 and 35')


# ===================================================================================================================
# CELL 34 · nb18_docker_bundle (L4 / A100 / H100 ~15-30 min; NOT while another cell uses the GPU; on an L4 or another
#   24 GB GPU run cell 34S first instead of notebook 12's config cell): what the Docker image needs, and a check that it
#   runs the same as the submissions. Round 35: the kept system is r33 = it12 + vote5 (agent.candidates=5) + the default
#   rules of config.py, whose submitted file is public_r33_vote5.jsonl (71.85).
#   1. configs/system_final.yaml (scripts/make_final_config.py): the recogniser config of every submission
#      (asr_choice/system_a_asr.yaml) + the notebook flags every run used (render incremental, plan, 3-best) + the
#      kept adapter(s), with the folders the image uses (/app/models/...). Nothing is given by --set any more.
#   2. Parameters of exactly what ships (LLM without the vision tower + adapters, recogniser): LLM < 5B, system < 6B.
#   3. The same config, pointed at this runtime's folders, runs N34 public requests with LIVE recognition and no flag;
#      their answers are compared with the submitted public file of that system (REF34). Different answers mean the
#      config misses a setting (or live recognition differs from the cached transcripts: the report shows which).
#   -> runs/docker_bundle/ (system_final.yaml, adapters/, MANIFEST.md, check.md)  -> SEND check.md
# ===================================================================================================================
import json, glob, shlex, shutil, yaml
FINAL34 = ['it12']   # the kept adapter(s): one name, or several for an ensemble ('it12', 'grpo24_it12', 'grpo28soup_it8', ...)
REF34 = 'public_r33_vote5.jsonl'   # the submitted public file made by that system (in runs/submission)
VOTE34 = ['agent.candidates=5']   # vote5: five sampled answers per step from the one adapter (cell 33D)
N34 = 40
DB, SUB = f'{OUT_ROOT}/docker_bundle', f'{OUT_ROOT}/submission'
restore('docker_bundle'); restore('submission'); restore('asr_choice'); os.makedirs(DB, exist_ok=True); LOG = f'{DB}/run.log'
assert '"no_repeat", "empty_relax"' in open(f'{REPO}/lifemate/config.py').read(), \
    'run nb17 cell 1 (pull) first: the repo is older than r33 (the rules of the kept system)'
CFG34 = f'{OUT_ROOT}/asr_choice/system_a_asr.yaml'
assert os.path.isfile(CFG34), 'asr_choice/system_a_asr.yaml not found on Drive'
assert os.path.isfile(f'{SUB}/{REF34}'), f'{REF34} not found in runs/submission'


def adapter28(name):
    """Local folder of a named adapter ('it12', 'grpo24_it12' or a folder of Drive's adapters/), fetched when missing."""
    dest = f'{ADAPTERS}/' + {'it12': 'grpo10_it12'}.get(name, name)
    if not os.path.isfile(f'{dest}/adapter_config.json'):
        ensure_drive()
        src = f'{DRIVE_RUNS}/adapters/{os.path.basename(dest)}'
        if name == 'grpo24_it12' and not os.path.isdir(src):   # cell 17 kept it12: iteration 12 only lives in its run
            src = f'{DRIVE_RUNS}/round24/grpo_c/it12/trained/adapter'
        assert os.path.isfile(f'{src}/adapter_config.json'), f'adapter {name} not found on Drive ({src})'
        os.makedirs(dest, exist_ok=True); subprocess.run(['rsync', '-a', src + '/', dest + '/'], check=True)
    return dest


ASR34 = os.path.basename(yaml.safe_load(open(CFG34))['asr']['args']['model'].rstrip('/'))
ASR_DIR34 = f'/content/models/{ASR34}'
if not os.path.isfile(f'{ASR_DIR34}/.download_complete'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{MODELS}/{ASR34}', '/content/models/'], check=True)
assert os.path.isfile(f'{ASR_DIR34}/.download_complete'), f'models/{ASR34} not found on Drive'
# the adapters inside the bundle, under the names the image uses
os.makedirs(f'{DB}/adapters', exist_ok=True)
NAMES34 = []
for name in FINAL34:
    src = adapter28(name)
    dest = f'{DB}/adapters/{os.path.basename(src)}'
    if not os.path.isfile(f'{dest}/adapter_config.json'):
        shutil.copytree(src, dest, dirs_exist_ok=True)
    NAMES34.append(f'adapters/{os.path.basename(src)}')
SAME_AS_RUNS = [x for x in TRAIN if not x.startswith('llm.args.model=')] + VOTE34   # the flags every run added
ad_flags = ' '.join(f'--adapter {n}' for n in NAMES34)
sets = ' '.join(shlex.quote(x) for x in SAME_AS_RUNS)
sh(f'python scripts/make_final_config.py --base {CFG34} --root /app/models --llm Qwen3.5-4B --asr {ASR34} '
   f'{ad_flags} --rank-from {DB} --set {sets} --out {DB}/system_final.yaml', 'final config (image)')
# the same file with this runtime's folders, for the check below
local34 = yaml.safe_load(open(f'{DB}/system_final.yaml'))


def stray_paths(node, key=''):
    """Paths of this runtime ('/content/...') left in a config: files the image would not have."""
    if isinstance(node, dict):
        return [p for k, v in node.items() for p in stray_paths(v, f'{key}.{k}'.lstrip('.'))]
    if isinstance(node, list):
        return [p for v in node for p in stray_paths(v, key)]
    return [f'{key} = {node}'] if isinstance(node, str) and node.startswith('/content') else []


assert not stray_paths(local34), f'the image config still names files of this runtime: {stray_paths(local34)}'
local34['asr']['args']['model'] = ASR_DIR34
local34['llm']['args']['model'] = LLM
local34['llm']['args']['adapters'] = {k: v.replace('/app/models', DB) for k, v in local34['llm']['args'].get('adapters', {}).items()}
open(f'{DB}/system_local.yaml', 'w').write(yaml.safe_dump(local34, allow_unicode=True, sort_keys=False))
GPU34 = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip()
report = ['# Docker bundle check (cell 34)', '', f'GPU: {GPU34}', '',
          f'kept adapters: {FINAL34} + {VOTE34}; reference file: {REF34}', '',
          '## configs/system_final.yaml', '', '```yaml', open(f'{DB}/system_final.yaml').read().strip(), '```', '',
          '## Parameters', '']


def count(folder, exclude=()):
    cmd = ['python', 'scripts/param_count.py', folder] + (['--exclude', *exclude] if exclude else [])
    out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    report.append(f'### {folder}\n```\n{out.stdout.strip() or out.stderr.strip()}\n```')
    return int(out.stdout.split('counted: ')[1].split(' ')[0].replace(',', '')) if 'counted: ' in out.stdout else 0


n_llm = count(LLM, ('visual.', 'model.visual.', 'vision'))
n_lora = sum(count(f'{DB}/{n}') for n in NAMES34)
n_asr = count(ASR_DIR34)
report += ['', f'LLM + LoRA: {(n_llm + n_lora) / 1e9:.3f}B (limit < 5B) · ASR: {n_asr / 1e9:.3f}B · whole system: '
               f'{(n_llm + n_lora + n_asr) / 1e9:.3f}B (limit < 6B)', '']
# 3. N34 public requests, live recognition, the config alone
ref = {r['id']: r for r in map(json.loads, open(f'{SUB}/{REF34}'))}
ids34 = sorted(ref)[:: max(1, len(ref) // N34)][:N34]
open(f'{DB}/check_ids.txt', 'w').write('\n'.join(ids34) + '\n')
live34, logs34 = f'{DB}/check_live.jsonl', f'{DB}/check_logs'
if not os.path.isfile(live34):
    shutil.rmtree(logs34, ignore_errors=True)
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {DB}/system_local.yaml '
       f'--ids {DB}/check_ids.txt --out {live34}.partial --set runtime.log_dir={logs34}', 'check: config alone, live')
    os.replace(f'{live34}.partial', live34)
cached34 = f'{DB}/check_cached.jsonl'   # the same, with the cached transcripts: separates config from recognition
if not os.path.isfile(cached34):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {DB}/system_local.yaml '
       f'--ids {DB}/check_ids.txt --asr-cache {SUB}/public_asr_cache.jsonl --out {cached34}.partial', 'check: config alone, cached')
    os.replace(f'{cached34}.partial', cached34)
same = lambda a, b: a['tool_calls'] == b['tool_calls'] and a['state_hash'] == b['state_hash']
live = {r['id']: r for r in map(json.loads, open(live34))}
cached = {r['id']: r for r in map(json.loads, open(cached34))}
d_cached = [i for i in ids34 if not same(cached[i], ref[i])]
d_live = [i for i in ids34 if not same(live[i], ref[i])]
secs = []
for f in glob.glob(f'{logs34}/*.json'):
    d = json.load(open(f))
    secs.append((d.get('transcripts') or {}).get('seconds', 0.0) + (d.get('trace') or {}).get('seconds', 0.0))
report += ['## The config alone vs the submitted file', '',
           f'- cached transcripts: {len(ids34) - len(d_cached)} of {len(ids34)} answers the same'
           + (f' (differ: {" ".join(d_cached)})' if d_cached else ''),
           f'- live recognition: {len(ids34) - len(d_live)} of {len(ids34)} the same'
           + (f' (differ: {" ".join(d_live)})' if d_live else ''),
           f'- seconds per request, live: mean {sum(secs) / max(1, len(secs)):.1f}, max {max(secs, default=0):.1f} '
           '(limit 30 s on an A30: cell 35 measures the whole split)', '',
           'More than a couple of differences with the cached transcripts means the config is missing a setting: '
           'send this report before building the image. (On another GPU type than the one that made the reference '
           'file, a few differences can also come from its arithmetic: vote5 samples.)']
open(f'{DB}/MANIFEST.md', 'w').write('\n'.join([
    '# What the image needs (docker/Dockerfile)', '',
    '- ./configs/system_final.yaml  <- runs/docker_bundle/system_final.yaml',
    f'- ./models/{ASR34}/  <- Drive models/{ASR34}',
    '- ./models/Qwen3.5-4B/  <- Drive models/Qwen3.5-4B',
] + [f'- ./models/{n}/  <- runs/docker_bundle/{n}' for n in NAMES34]) + '\n')
open(f'{DB}/check.md', 'w').write('\n'.join(report) + '\n')
sync('docker_bundle')
print('\n'.join(report[-12:]))
from google.colab import files
files.download(f'{DB}/check.md')


# ===================================================================================================================
# CELL 35 · nb18_final_l4 (L4 ~2-3 h, resumable per part; NOT while another cell uses the GPU; after cell 34 in the same
#   runtime): the official limits checked on a 24 GB GPU before the image is built. The scoring GPU is an A30 (24 GB,
#   about 930 GB/s of memory bandwidth). An L4 has less usable memory (about 22.5 GiB) and about a third of that
#   bandwidth, and token generation is bound by memory bandwidth: a run that fits and keeps its times on an L4 also
#   fits and is faster on an A30.
#   The whole public split runs with the bundle config ALONE (runs/docker_bundle/system_local.yaml: the image's
#   system_final.yaml with this runtime's folders, no flag), LIVE recognition and the submission time limits, in
#   PARTS35 parts (a finished part is kept after a disconnect; each part loads the models again, the image once).
#   1. GPU memory: nvidia-smi every second during each part (before the run, peak, total).
#   2. Seconds per request (recognition + agent): mean, median, p99, max, over 10 / 15 / 20 / 24 s, deadline stops,
#      the margin to 30 s; wall time per part with the model loading.
#   3. The answers against public_r33_vote5.jsonl (cached transcripts, made on an A100 / H100): how many differ, and
#      how many of those were heard differently by the live recogniser.
#   -> runs/round35/final_check.md (SEND), public_live.jsonl (what the image answers)
# ===================================================================================================================
import glob, json, os, shutil, statistics, subprocess, time, yaml
R35, DB, SUB = f'{OUT_ROOT}/round35', f'{OUT_ROOT}/docker_bundle', f'{OUT_ROOT}/submission'
for name in ('round35', 'docker_bundle', 'submission'):
    restore(name)
os.makedirs(R35, exist_ok=True); LOG = f'{R35}/run.log'
PARTS35 = 4
REF35 = f'{SUB}/public_r33_vote5.jsonl'
LOCAL35 = f'{DB}/system_local.yaml'
assert os.path.isfile(REF35), 'public_r33_vote5.jsonl not found in runs/submission (cell 33D)'
assert os.path.isfile(LOCAL35), 'run cell 34 first: it writes the bundle config'
conf35 = yaml.safe_load(open(LOCAL35))
assert (conf35.get('agent') or {}).get('candidates') == 5, 'the bundle config is not vote5: run cell 34 of round 35 again'
need35 = [conf35['asr']['args']['model'], conf35['llm']['args']['model'], *conf35['llm']['args'].get('adapters', {}).values()]
assert all(os.path.isdir(p) for p in need35), \
    f'not in this runtime: {[p for p in need35 if not os.path.isdir(p)]} (run cell 34 in this runtime first)'
ref35 = [json.loads(l) for l in open(REF35) if l.strip()]
ids35 = [r['id'] for r in ref35]
parts35 = [ids35[k::PARTS35] for k in range(PARTS35)]   # interleaved: every part is a mix of the whole split
for k, part in enumerate(parts35):
    out = f'{R35}/part{k}.jsonl'
    if os.path.isfile(out):
        continue
    open(f'{R35}/ids{k}.txt', 'w').write('\n'.join(part) + '\n')
    shutil.rmtree(f'{R35}/logs{k}', ignore_errors=True)
    before = subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True).stdout.strip()
    with open(f'{R35}/mem{k}.csv', 'w') as mem:
        mon = subprocess.Popen(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits',
                                '-lms', '1000'], stdout=mem)
        t0 = time.time()
        try:
            sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {LOCAL35} '
               f'--ids {R35}/ids{k}.txt --out {out}.partial --set runtime.log_dir={R35}/logs{k}',
               f'part {k + 1} of {PARTS35} ({len(part)} requests)')
        finally:
            mon.terminate(); mon.wait()
    json.dump({'seconds': round(time.time() - t0, 1), 'requests': len(part), 'mib_before': int(before or 0)},
              open(f'{R35}/wall{k}.json', 'w'))
    os.replace(f'{out}.partial', out)
    sync('round35')
    print(f'part {k + 1} of {PARTS35} done in {time.time() - t0:.0f} s')

# what the image answers, in the order of the submitted file
live35 = {}
for k in range(PARTS35):
    live35.update({r['id']: r for r in map(json.loads, open(f'{R35}/part{k}.jsonl'))})
with open(f'{R35}/public_live.jsonl', 'w') as f:
    f.writelines(json.dumps(live35[i], ensure_ascii=False) + '\n' for i in ids35)
GPU35 = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
                       capture_output=True, text=True).stdout.strip()
report = ['# Final check on a 24 GB GPU (round 35, cell 35)', '', f'GPU: {GPU35}', '',
          f'config: runs/docker_bundle/system_local.yaml alone (vote5, it12, default rules), live recognition, '
          f'{len(ids35)} public requests in {PARTS35} parts', '', '## 1. GPU memory (nvidia-smi, every second)', '',
          '| part | MiB used before | peak MiB used | total MiB |', '|---|---|---|---|']
for k in range(PARTS35):
    used = [tuple(map(int, l.split(','))) for l in open(f'{R35}/mem{k}.csv') if l.count(',') == 1]
    w = json.load(open(f'{R35}/wall{k}.json'))
    report.append(f'| {k + 1} | {w["mib_before"]} | {max((u for u, _ in used), default=0)} | '
                  f'{used[0][1] if used else "?"} |')
report += ['', 'Every part finished, so nothing ran out of memory. vLLM takes gpu_memory_utilization (0.80) of the '
           'total; the recogniser is freed before the LLM loads (lifemate/runtime/pipeline.py).', '']
rows = []
for k in range(PARTS35):
    for f in glob.glob(f'{R35}/logs{k}/*.json'):
        d = json.load(open(f))
        asr_s = (d.get('transcripts') or {}).get('seconds', 0.0)
        tr = d.get('trace') or {}
        rows.append((asr_s + tr.get('seconds', 0.0), asr_s, tr.get('seconds', 0.0), tr.get('stop_reason'), d['id']))
rows.sort(reverse=True)
tot = [r[0] for r in rows]
walls = [json.load(open(f'{R35}/wall{k}.json')) for k in range(PARTS35)]
wall_s, wall_n = sum(w['seconds'] for w in walls), sum(w['requests'] for w in walls)
report += ['## 2. Seconds per request (recognition + agent, this GPU)', '',
           f'requests {len(rows)} · mean {statistics.mean(tot):.2f} · median {statistics.median(tot):.2f} · '
           f'p99 {tot[max(0, len(tot) // 100 - 1)]:.2f} · max {tot[0]:.2f} · margin to 30 s at the slowest: '
           f'{30 - tot[0]:.2f}',
           f'over 10 s: {sum(t > 10 for t in tot)} · over 15 s: {sum(t > 15 for t in tot)} · over 20 s: '
           f'{sum(t > 20 for t in tot)} · over 24 s: {sum(t > 24 for t in tot)} · stopped by the deadline: '
           f'{sum(r[3] == "deadline" for r in rows)}',
           f'recognition alone: mean {statistics.mean(r[1] for r in rows):.2f} · max {max(r[1] for r in rows):.2f}',
           f'wall time with the model loading of every part: {wall_s / 60:.1f} min for {wall_n} requests = '
           f'{wall_s / max(1, wall_n):.2f} s per request (the image loads the models once)', '',
           '| id | total s | asr s | agent s | stop |', '|---|---|---|---|---|']
report += [f'| {r[4]} | {r[0]:.2f} | {r[1]:.2f} | {r[2]:.2f} | {r[3]} |' for r in rows[:15]]
key35 = lambda r: (json.dumps(r.get('tool_calls'), sort_keys=True, ensure_ascii=False), r.get('state_hash'))  # noqa: E731
diff35 = [r['id'] for r in ref35 if key35(r) != key35(live35[r['id']])]
cache35 = {}
if os.path.isfile(f'{SUB}/public_asr_cache.jsonl'):
    cache35 = {r['id']: r.get('final_nbest') for r in map(json.loads, open(f'{SUB}/public_asr_cache.jsonl'))}
heard35 = []
for k in range(PARTS35):
    for f in glob.glob(f'{R35}/logs{k}/*.json'):
        d = json.load(open(f))
        if d['id'] in cache35 and (d.get('transcripts') or {}).get('final_nbest') != cache35[d['id']]:
            heard35.append(d['id'])
report += ['', '## 3. Live run vs the submitted public_r33_vote5.jsonl', '',
           f'{len(diff35)} of {len(ids35)} answers differ; the live recogniser heard {len(heard35)} requests differently '
           f'from the cached transcripts, {len(set(diff35) & set(heard35))} of them among the differing answers. '
           'The rest come from this GPU\'s arithmetic (vote5 samples) and the deadline.',
           '', 'differ: ' + ' '.join(diff35[:80])]
open(f'{R35}/final_check.md', 'w').write('\n'.join(report) + '\n')
sync('round35')
print('\n'.join(report))
from google.colab import files; files.download(f'{R35}/final_check.md')
