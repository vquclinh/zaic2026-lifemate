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
subprocess.run('pip install -q --no-deps speechbrain==1.1.1 hyperpyyaml ruamel.yaml', shell=True, check=True)
os.environ['LIFEMATE_MODELS'] = '/content/models'   # where the SepFormer checkpoint is saved (and kept for the image)
R18 = f'{OUT_ROOT}/round18'
restore('round18'); os.makedirs(R18, exist_ok=True)
assert 'denoise_above_db' in open(f'{REPO}/lifemate/asr/audio.py').read(), 'run nb17 cell 1 (pull) first'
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
