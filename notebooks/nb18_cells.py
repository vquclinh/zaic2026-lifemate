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
