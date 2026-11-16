# Final-system cells: the Docker bundle of the kept system and its checks on a 24 GB GPU.
# The kept system (public 71.85): PhoWhisper-large-ft (3-best, 10-term bias prompt on every turn) + Qwen3.5-4B with the
# LoRA adapter grpo10_it12 (notebooks 03 -> 05 -> 09 -> 11 -> 12), the rule families of config.py (DEFAULT_RULES),
# the plan step, five candidates per step voted (agent.candidates=5) and the incremental renderer.
# Run the first five code cells of notebook 12 (Drive, clone, data, pip install, cuDNN), then cell 0 (pull), cell 34S
# (instead of notebook 12's config cell), then cells 34, 35 and 36, one at a time; then cell 37 (the training data
# and weights for the organisers) and cell 38 (the image rebuilt on Colab). Progress: tail -f the run.log the cell names.


# ===================================================================================================================
# CELL 0 · nb18_pull: the latest commit into the cloned repo
# ===================================================================================================================
import os, subprocess
REPO = '/content/zaic2026-lifemate'
git = lambda *a: subprocess.run(['git', '-C', REPO, *a], check=True, capture_output=True, text=True).stdout.strip()
print('before:', git('log', '--oneline', '-1'))
git('fetch', '-q', 'origin')
git('reset', '-q', '--hard', git('rev-parse', '--abbrev-ref', 'origin/HEAD'))
print('after: ', git('log', '--oneline', '-1'))
assert not os.path.isfile(f'{REPO}/lifemate/agent/layers.py'), 'the clean-up commit (round 37) is not on the remote yet'
print('ok')


# ===================================================================================================================
# CELL 34S · nb18_setup24 (an L4 or any GPU of 22 GB or more, ~5 min; INSTEAD of notebook 12's config cell, which
#   asks for an A100 or an H100): run the first five code cells of notebook 12 (Drive, clone, data, pip install,
#   cuDNN), cell 0 (pull), then this cell, then cells 34, 35 and 36. It defines only what they use, with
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
assert os.path.isfile(f'{OUT_ROOT}/asr_choice/system_a_asr.yaml'), 'asr_choice/system_a_asr.yaml not found on Drive (notebook 01)'
# notebook 01's config with the recogniser it chose, on the current configs/system_a.yaml (eval/choose_asr.py --rebase
# stops if the Drive file differs from it anywhere but the recogniser, or switches on a removed feature)
CFG = '/content/system_a_asr.yaml'
subprocess.run(['python', 'eval/choose_asr.py', '--rebase', f'{OUT_ROOT}/asr_choice/system_a_asr.yaml', '--out', CFG],
               cwd=REPO, check=True)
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


print('ready for cells 34, 35 and 36')


# ===================================================================================================================
# CELL 34 · nb18_docker_bundle (L4 / A100 / H100 ~15-30 min; NOT while another cell uses the GPU; on an L4 or another
#   24 GB GPU run cell 34S first instead of notebook 12's config cell): what the Docker image needs, and a check that it
#   runs the same as the submissions. The kept system is r33 = it12 + vote5 (agent.candidates=5) + the default
#   rules of config.py, whose submitted file is public_r33_vote5.jsonl (71.85).
#   1. configs/system_final.yaml (scripts/make_final_config.py): the recogniser config of every submission
#      (asr_choice/system_a_asr.yaml, rebased by cell 34S) + the notebook flags every run used (render incremental,
#      plan, 3-best) + the
#      kept adapter(s), with the folders the image uses (/code/saved_models/...). Nothing is given by --set any more.
#   2. Parameters of exactly what ships (LLM without the vision tower + adapters, recogniser): LLM < 5B, system < 6B.
#   3. The same config, pointed at this runtime's folders, runs N34 public requests with LIVE recognition and no flag;
#      their answers are compared with the submitted public file of that system (REF34). Different answers mean the
#      config misses a setting (or live recognition differs from the cached transcripts: the report shows which).
#   4. Round 37 (the clean-up): the cached-transcript run is also compared with the same run made by the code before
#      the clean-up (check_cached.jsonl of round 35, when it is on Drive). The clean-up removed only code the kept
#      system never ran, so the answers must be the same (a few may differ on another GPU type: vote5 samples).
#   -> runs/docker_bundle/ (system_final.yaml, adapters/, MANIFEST.md, check.md)  -> SEND check.md
# ===================================================================================================================
import json, glob, shlex, shutil, yaml
FINAL34 = ['it12']   # the kept adapter(s): one name, or several for an ensemble ('it12', 'grpo24_it12', 'grpo28soup_it8', ...)
REF34 = 'public_r33_vote5.jsonl'   # the submitted public file made by that system (in runs/submission)
VOTE34 = ['agent.candidates=5']   # vote5: five sampled answers per step from the one adapter (cell 33D)
N34 = 40
DB, SUB = f'{OUT_ROOT}/docker_bundle', f'{OUT_ROOT}/submission'
restore('docker_bundle'); restore('submission'); restore('asr_choice'); os.makedirs(DB, exist_ok=True); LOG = f'{DB}/run.log'
assert not os.path.isfile(f'{REPO}/lifemate/agent/layers.py'), 'run cell 0 (pull) first: the repo is older than round 37'
CFG34 = CFG   # cell 34S: the Drive config rebased on the current configs/system_a.yaml
assert os.path.isfile(CFG34), 'run cell 34S first'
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
sh(f'python scripts/make_final_config.py --base {CFG34} --root /code/saved_models --llm Qwen3.5-4B --asr {ASR34} '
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
local34['llm']['args']['adapters'] = {k: v.replace('/code/saved_models', DB) for k, v in local34['llm']['args'].get('adapters', {}).items()}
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
live34, logs34 = f'{DB}/check_live_r37.jsonl', f'{DB}/check_logs_r37'
if not os.path.isfile(live34):
    shutil.rmtree(logs34, ignore_errors=True)
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {DB}/system_local.yaml '
       f'--ids {DB}/check_ids.txt --out {live34}.partial --set runtime.log_dir={logs34}', 'check: config alone, live')
    os.replace(f'{live34}.partial', live34)
cached34 = f'{DB}/check_cached_r37.jsonl'   # the same, with the cached transcripts: separates config from recognition
if not os.path.isfile(cached34):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {DB}/system_local.yaml '
       f'--ids {DB}/check_ids.txt --asr-cache {SUB}/public_asr_cache.jsonl --out {cached34}.partial', 'check: config alone, cached')
    os.replace(f'{cached34}.partial', cached34)
same = lambda a, b: a['tool_calls'] == b['tool_calls'] and a['state_hash'] == b['state_hash']
live = {r['id']: r for r in map(json.loads, open(live34))}
cached = {r['id']: r for r in map(json.loads, open(cached34))}
d_cached = [i for i in ids34 if not same(cached[i], ref[i])]
d_live = [i for i in ids34 if not same(live[i], ref[i])]
old34 = f'{DB}/check_cached.jsonl'   # round 35: the same run made by the code before the clean-up
old = {r['id']: r for r in map(json.loads, open(old34))} if os.path.isfile(old34) else {}
d_old = [i for i in ids34 if i in old and not same(cached[i], old[i])]
secs = []
for f in glob.glob(f'{logs34}/*.json'):
    d = json.load(open(f))
    secs.append((d.get('transcripts') or {}).get('seconds', 0.0) + (d.get('trace') or {}).get('seconds', 0.0))
report += ['## The config alone vs the submitted file', '',
           f'- cached transcripts: {len(ids34) - len(d_cached)} of {len(ids34)} answers the same'
           + (f' (differ: {" ".join(d_cached)})' if d_cached else ''),
           f'- live recognition: {len(ids34) - len(d_live)} of {len(ids34)} the same'
           + (f' (differ: {" ".join(d_live)})' if d_live else ''),
           (f'- cached transcripts, this code vs the code before the clean-up (round 35): '
            f'{sum(i in old for i in ids34) - len(d_old)} of {sum(i in old for i in ids34)} the same'
            + (f' (differ: {" ".join(d_old)})' if d_old else '')) if old else
           '- no round-35 run of the code before the clean-up on Drive (check_cached.jsonl): not compared',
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


# ===================================================================================================================
# CELL 36 · nb18_strip (L4 ~15-20 min; NOT while another cell uses the GPU; after cell 34, e.g. right after cell 35 in
#   the same runtime): the LLM folder of the image without the parts the system never runs. Cell 34 counted 5.955B
#   parameters with the vision tower left out of the count, but the tower (0.33B) and the multi-token-prediction head
#   (0.12B) are still in the folder: counted with them the system has about 6.29B. scripts/strip_model.py writes
#   models/Qwen3.5-4B-text without them (every kept tensor bit for bit; vLLM never loads either part: the tower is
#   skipped with language_model_only, mtp.* is dropped by its Qwen3.5 loader). Then the 40 requests of cell 34 run
#   again with cached transcripts and the stripped folder, against cell 34's run with the full folder. If at most two
#   answers differ, the image config and MANIFEST.md switch to the stripped folder (the old config is kept as
#   system_final_full.yaml) and the folder is saved to Drive models/Qwen3.5-4B-text.
#   -> runs/docker_bundle/strip.md (SEND)
# ===================================================================================================================
import json, os, shutil, subprocess, yaml
DB, SUB = f'{OUT_ROOT}/docker_bundle', f'{OUT_ROOT}/submission'
restore('docker_bundle'); restore('submission'); LOG = f'{DB}/run.log'
assert not os.path.isfile(f'{REPO}/lifemate/agent/layers.py'), 'run cell 0 (pull) first: the repo is older than round 37'
assert os.path.isfile(f'{DB}/check_cached_r37.jsonl'), 'run cell 34 first (its cached-transcript check is the reference)'
TEXT = '/content/models/Qwen3.5-4B-text'
if not os.path.isfile(f'{TEXT}/.strip_complete') and os.path.isfile(f'{MODELS}/Qwen3.5-4B-text/.strip_complete'):
    ensure_drive(); subprocess.run(['rsync', '-a', f'{MODELS}/Qwen3.5-4B-text', '/content/models/'], check=True)
if not os.path.isfile(f'{TEXT}/.strip_complete'):
    sh(f'python scripts/strip_model.py --src {LLM} --dst {TEXT}', 'strip the vision tower and the mtp head')


def count34b(folder, exclude=()):
    out = subprocess.run(['python', 'scripts/param_count.py', folder, *(['--exclude', *exclude] if exclude else [])],
                         cwd=REPO, capture_output=True, text=True).stdout
    return int(out.split('counted: ')[1].split(' ')[0].replace(',', '')), out.strip()


n_full, _ = count34b(LLM)
n_text, out_text = count34b(TEXT)
n_lora = sum(count34b(f'{DB}/adapters/{d}')[0] for d in os.listdir(f'{DB}/adapters'))
n_asr = count34b(yaml.safe_load(open(f'{DB}/system_local.yaml'))['asr']['args']['model'])[0]
report = ['# The image\'s LLM folder without the vision tower and the mtp head (cell 36)', '',
          f'Qwen3.5-4B folder as downloaded: {n_full / 1e9:.3f}B · stripped folder: {n_text / 1e9:.3f}B', '',
          '```', out_text, '```', '',
          f'whole system counted from the files, full folder: {(n_full + n_lora + n_asr) / 1e9:.3f}B; stripped: '
          f'{(n_text + n_lora + n_asr) / 1e9:.3f}B (limit < 6B) · LLM + LoRA stripped: {(n_text + n_lora) / 1e9:.3f}B '
          '(limit < 5B)', '']
ids34b = f'{DB}/check_ids.txt'
text34b = f'{DB}/check_cached_text_r37.jsonl'
if not os.path.isfile(text34b):
    sh(f'python -m lifemate.runtime.predict --data /content/data/public_test --config {DB}/system_local.yaml '
       f'--ids {ids34b} --asr-cache {SUB}/public_asr_cache.jsonl --out {text34b}.partial --set llm.args.model={TEXT}',
       'check: stripped folder, cached')
    os.replace(f'{text34b}.partial', text34b)
key34b = lambda r: (json.dumps(r['tool_calls'], sort_keys=True, ensure_ascii=False), r['state_hash'])  # noqa: E731
full34b = {r['id']: r for r in map(json.loads, open(f'{DB}/check_cached_r37.jsonl'))}
strip34b = {r['id']: r for r in map(json.loads, open(text34b))}
d34b = [i for i in full34b if key34b(full34b[i]) != key34b(strip34b[i])]
ok34b = len(d34b) <= 2
report += ['## 40 public requests, cached transcripts: stripped folder vs the full folder (cell 34)', '',
           f'{len(full34b) - len(d34b)} of {len(full34b)} answers the same' + (f' (differ: {" ".join(d34b)})' if d34b else ''), '']
if ok34b:
    if '-text' not in yaml.safe_load(open(f'{DB}/system_final.yaml'))['llm']['args']['model']:   # cell 34's file
        shutil.copy(f'{DB}/system_final.yaml', f'{DB}/system_final_full.yaml')
    final = yaml.safe_load(open(f'{DB}/system_final_full.yaml'))
    final['llm']['args']['model'] = final['llm']['args']['model'].rstrip('/') + '-text'
    open(f'{DB}/system_final.yaml', 'w').write(yaml.safe_dump(final, allow_unicode=True, sort_keys=False))
    man = open(f'{DB}/MANIFEST.md').read()
    if 'Qwen3.5-4B-text' not in man:
        man = man.replace('- ./models/Qwen3.5-4B/  <- Drive models/Qwen3.5-4B',
                          '- ./models/Qwen3.5-4B-text/  <- Drive models/Qwen3.5-4B-text (scripts/strip_model.py, cell 36)')
        open(f'{DB}/MANIFEST.md', 'w').write(man)
    if not os.path.isfile(f'{MODELS}/Qwen3.5-4B-text/.strip_complete'):
        ensure_drive(); subprocess.run(['rsync', '-a', TEXT, MODELS + '/'], check=True)
    report += [f'PASSED: configs/system_final.yaml now names {final["llm"]["args"]["model"]}; MANIFEST.md updated; '
               'the folder is on Drive models/Qwen3.5-4B-text.']
else:
    report += ['NOT switched: more than two answers differ. The image keeps the full folder; send this report.']
open(f'{DB}/strip.md', 'w').write('\n'.join(report) + '\n')
sync('docker_bundle')
print('\n'.join(report))
print('report:', f'{DB}/strip.md', '(Drive: runs/docker_bundle/strip.md)')


# ===================================================================================================================
# CELL 37 · nb18_release (any runtime, no GPU needed; after the first five code cells of notebook 12): the training
#   data and the trained weights for the organisers (Docker guide, section 6.2), copied into one Drive folder that is
#   then shared with "Anyone with the link"; that link goes into README.md. The organisers' train and public_test
#   folders (as notebook 12's setup cells unpacked them in /content/data) go in too, as two archives.
#   RUN37 = 'plan': lists what would be copied (files, sizes, missing items) and the folders of runs/ and models/
#     -> SEND release_plan.md
#   RUN37 = 'copy': copies (files already there with the same size are skipped, so it can be run again), then writes
#     MANIFEST.md (path, size and md5 of every file)  -> SEND MANIFEST.md
# ===================================================================================================================
import fnmatch, glob, hashlib, os, shutil, subprocess, time
RUN37 = 'plan'
ensure_drive()
REL = f'{DRIVE}/release_wokeupat3am'   # inside the project folder (MyDrive/PROJECT/ZAIC-LifeMate)
DATA37 = ['*.jsonl', '*.json', '*.txt', '*.md', '*.yaml', '*.csv']   # data folders: text files only (no checkpoints)
SKIP37 = ['*/checkpoint-*/*', '*optimizer*', '*/logs/*', '*.partial', '*/resume/*']
ITEMS37 = [   # (folder in REL, source, patterns kept or None for every file, what it is)
    ('weights/PhoWhisper-large-ft', f'{MODELS}/PhoWhisper-large-ft', None,
     'the recogniser of the image: PhoWhisper-large fine-tuned on the train audio (notebook 01)'),
    *[(f'weights/{os.path.basename(p)}', p, None, 'fold model of the cross-fitted train transcripts (notebook 01)')
      for p in sorted(glob.glob(f'{MODELS}/PhoWhisper-large*fold*'))],
    *[(f'weights/adapters/{n}', f'{DRIVE_RUNS}/adapters/{n}', None, what) for n, what in (
        ('sft2', 'LoRA, SFT on gold replays and synthetic data (notebook 03)'),
        ('sft3', 'LoRA, sft2 trained on hard requests (notebook 05)'),
        ('soup70', 'LoRA, weight soup 0.7 sft2 + 0.3 sft3 (notebook 09)'),
        ('grpo10_it12', 'LoRA of the image: GRPO from soup70, iteration 12 (notebooks 11 and 12)'))],
    ('data/asr_choice', f'{DRIVE_RUNS}/asr_choice', DATA37, 'the recogniser config chosen in notebook 01'),
    ('data/asr_cache', f'{DRIVE_RUNS}/asr_cache', DATA37, 'cross-fitted N-best transcripts of the train requests'),
    ('data/sft', f'{DRIVE_RUNS}/sft', DATA37, 'SFT sequences and noisy transcript caches of notebook 03 (sft2)'),
    ('data/round3', f'{DRIVE_RUNS}/round3', DATA37, 'hard-request SFT data and caches of notebook 05 (sft3)'),
    ('data/round9', f'{DRIVE_RUNS}/round9', DATA37, 'GRPO rollouts, gate and iteration records of notebook 11'),
    ('data/round10', f'{DRIVE_RUNS}/round10', DATA37, 'GRPO rollouts, caches and iteration records of notebook 12'),
]
# the synthetic splits, when this runtime still has them (they are rebuilt by code with fixed seeds): one archive,
# because they are thousands of small files (environment states), which Drive copies slowly
SYN37 = '/content/synth' if os.path.isdir('/content/synth') else None
TAR37 = '/content/synth.tar.gz'
ORG37 = {f'data/organiser/{n}.tar': f'/content/data/{n}' for n in ('train', 'public_test')}   # archive -> folder


def files37(src, patterns):
    """(relative path, size) of the files of `src` to copy; symlinked folders (the synthetic splits' audio) are skipped."""
    out = []
    for root, dirs, names in os.walk(src):
        dirs[:] = [d for d in dirs if not os.path.islink(os.path.join(root, d))]
        for n in names:
            p = os.path.join(root, n)
            rel = os.path.relpath(p, src)
            if os.path.islink(p) or any(fnmatch.fnmatch('/' + rel, s) for s in SKIP37):
                continue
            if patterns is None or any(fnmatch.fnmatch(n, pat) for pat in patterns):
                out.append((rel, os.path.getsize(p)))
    return sorted(out)


gb = lambda n: f'{n / 1e9:.2f} GB'  # noqa: E731
plan37, total37 = ['# Release plan (cell 37)', '', f'destination: {REL}', '',
                   '| folder | source | files | size | what |', '|---|---|---|---|---|'], 0
for dest, src, patterns, what in ITEMS37:
    if not os.path.isdir(src):
        plan37.append(f'| {dest} | {src} | MISSING | - | {what} |')
        continue
    fs = files37(src, patterns)
    size = sum(s for _, s in fs)
    total37 += size
    plan37.append(f'| {dest} | {src} | {len(fs)} | {gb(size)} | {what} |')
plan37.append(f'| data/synth.tar.gz | {SYN37} | archive | - | synthetic splits (lifemate/synth, scripts/make_*.py; '
              'audio links to the train audio left out) |' if SYN37 else
              '| data/synth.tar.gz | /content/synth | MISSING in this runtime | - | rebuilt by notebooks 03, 05, 11, 12 |')
for dest, src in ORG37.items():
    if os.path.isdir(src):
        n = int(subprocess.run(['du', '-sbL', src], capture_output=True, text=True).stdout.split()[0])
        total37 += n
        plan37.append(f'| {dest} | {src} | archive | {gb(n)} | the organisers\' {os.path.basename(src)} split as given |')
    else:
        plan37.append(f'| {dest} | {src} | MISSING (run the setup cells of notebook 12) | - | |')
usage = shutil.disk_usage(DRIVE)
plan37 += ['', f'total to copy: {gb(total37)} · Drive free: {gb(usage.free)}', '', '## Folders on Drive (for the check)', '']
for top in (DRIVE_RUNS, MODELS):
    out = subprocess.run(['du', '-sh', *sorted(glob.glob(f'{top}/*'))], capture_output=True, text=True).stdout
    plan37 += [f'{top}:', '```', out.strip(), '```', '']
os.makedirs(REL, exist_ok=True)
open(f'{REL}/release_plan.md', 'w').write('\n'.join(plan37) + '\n')
print('\n'.join(plan37))

if RUN37 == 'copy':
    assert total37 < usage.free, 'not enough free space on Drive for the copy'
    manifest = ['# Training data and weights of team wokeupat3am (Zalo AI Challenge 2026, LifeMate)', '',
                'Made by notebooks/nb18_cells.py cell 37 from the Drive folders the training notebooks wrote. '
                'Base models (not included): Qwen/Qwen3.5-4B and vinai/PhoWhisper-large on Hugging Face. '
                "data/organiser/ holds the organisers' train and public_test folders as given (eval/splits/ of the "
                'repository lists which train samples each step used).', '',
                '| folder | what |', '|---|---|', *[f'| {d} | {w} |' for d, s, _, w in ITEMS37 if os.path.isdir(s)],
                *[f"| {d} | the organisers' {os.path.basename(s)} folder |" for d, s in ORG37.items() if os.path.isdir(s)],
                '', '## Files', '', '| file | bytes | md5 |', '|---|---|---|']
    t0 = time.time()
    for dest, src, patterns, what in ITEMS37:
        if not os.path.isdir(src):
            continue
        for rel, size in files37(src, patterns):
            target = f'{REL}/{dest}/{rel}'
            if not (os.path.isfile(target) and os.path.getsize(target) == size):
                os.makedirs(os.path.dirname(target), exist_ok=True)
                shutil.copy2(f'{src}/{rel}', target)
            h = hashlib.md5()
            with open(target, 'rb') as f:
                for block in iter(lambda: f.read(1 << 24), b''):
                    h.update(block)
            manifest.append(f'| {dest}/{rel} | {size} | {h.hexdigest()} |')
        print(f'{dest}: done ({time.time() - t0:.0f}s)')
    if SYN37:   # tar skips the symlinked audio folders' content (it stores the links)
        os.makedirs(f'{REL}/data', exist_ok=True)
        subprocess.run(['tar', '-czf', TAR37, '-C', os.path.dirname(SYN37), os.path.basename(SYN37)],
                       check=True)
        shutil.copy2(TAR37, f'{REL}/data/synth.tar.gz')
        h = hashlib.md5(open(TAR37, 'rb').read()).hexdigest()
        manifest.append(f'| data/synth.tar.gz | {os.path.getsize(TAR37)} | {h} |')
        print('data/synth.tar.gz: done')
    for dest, src in ORG37.items():   # tar -h: the files themselves, also where the setup cells linked them
        if not os.path.isdir(src):
            continue
        local = f'/content/{os.path.basename(dest)}'
        if not (os.path.isfile(f'{REL}/{dest}') and os.path.isfile(local)
                and os.path.getsize(f'{REL}/{dest}') == os.path.getsize(local)):
            subprocess.run(['tar', '-chf', local, '-C', os.path.dirname(src), os.path.basename(src)], check=True)
            os.makedirs(os.path.dirname(f'{REL}/{dest}'), exist_ok=True)
            shutil.copy2(local, f'{REL}/{dest}')
        h = hashlib.md5()
        with open(local, 'rb') as f:
            for block in iter(lambda: f.read(1 << 24), b''):
                h.update(block)
        manifest.append(f'| {dest} | {os.path.getsize(local)} | {h.hexdigest()} |')
        print(f'{dest}: done')
    open(f'{REL}/MANIFEST.md', 'w').write('\n'.join(manifest) + '\n')
    print(f'copied {gb(total37)} to {REL}; MANIFEST.md written. Share the folder: right click > Share > '
          '"Anyone with the link" (Viewer), and send the link.')


# ===================================================================================================================
# CELL 38 · nb18_image_sim (L4, ~30-40 min for 40 requests; after cells 34 and 36; NOT while another cell uses the GPU):
#   Colab cannot run Docker, so this cell rebuilds what the image holds and runs it the way the organisers will:
#   Python 3.10 with the image's pip packages (requirements.txt + jupyterlab), the /code layout of docker/Dockerfile,
#   the image's environment variables, the split mounted as /data/public_test (N38 requests of cell 34), then
#     1. bash /code/predict.sh                      -> /result/submission.jsonl
#     2. predict_notebook.ipynb run cell by cell    -> /result/jupyter_submission.jsonl
#   and compares both with each other, with the submitted public file (REF34) and with cell 34's live run.
#   -> runs/docker_bundle/image_sim.md (SEND)
# ===================================================================================================================
import json, os, shutil, subprocess, yaml
DB, SUB = f'{OUT_ROOT}/docker_bundle', f'{OUT_ROOT}/submission'
restore('docker_bundle'); restore('submission'); LOG = f'{DB}/run.log'
REF34 = 'public_r33_vote5.jsonl'
N38 = 40   # None: the whole public test (about 2-3 hours on an L4)
PY310 = '/content/py310'
final38 = yaml.safe_load(open(f'{DB}/system_final.yaml'))
assert final38['llm']['args']['model'] == '/code/saved_models/Qwen3.5-4B-text', 'run cells 34 and 36 of round 37 first'

# 1. Python 3.10 with the image's packages (the image: Ubuntu 22.04 python3 + pip install -r requirements.txt)
if not os.path.isfile(f'{PY310}/.ready'):
    sh('pip install -q uv && uv venv -q -p 3.10 ' + PY310 + ' && uv pip install -q --python ' + PY310 + '/bin/python '
       '-r requirements.txt jupyterlab==4.4.10 nbconvert ipykernel', 'python 3.10 with the image packages')
    open(f'{PY310}/.ready', 'w').write('ok')
print(subprocess.run([f'{PY310}/bin/python', '-c', 'import sys, numpy, torch, vllm, transformers; print(sys.version.split()[0], '
                      '"numpy", numpy.__version__, "torch", torch.__version__, "vllm", vllm.__version__, '
                      '"transformers", transformers.__version__)'], capture_output=True, text=True).stdout.strip())

# 2. the /code layout of docker/Dockerfile (models linked, not copied)
for name in ('Qwen3.5-4B-text', yaml.safe_load(open(f'{DB}/system_final.yaml'))['asr']['args']['model'].rstrip('/').split('/')[-1]):
    if not os.path.isdir(f'/content/models/{name}'):
        ensure_drive(); subprocess.run(['rsync', '-a', f'{MODELS}/{name}', '/content/models/'], check=True)
shutil.rmtree('/code', ignore_errors=True)
os.makedirs('/code/configs'); os.makedirs('/code/saved_models')
for f in ('predict.sh', 'predict.py', 'start_jupyter.sh', 'predict_notebook.ipynb'):
    shutil.copy(f'{REPO}/docker/{f}', f'/code/{f}')
shutil.copytree(f'{REPO}/lifemate', '/code/lifemate')
shutil.copy(f'{DB}/system_final.yaml', '/code/configs/system_final.yaml')
os.symlink('/content/models/Qwen3.5-4B-text', '/code/saved_models/Qwen3.5-4B-text')
asr38 = final38['asr']['args']['model'].rstrip('/').split('/')[-1]
os.symlink(f'/content/models/{asr38}', f'/code/saved_models/{asr38}')
os.symlink(f'{DB}/adapters', '/code/saved_models/adapters')

# 3. /data/public_test with the N38 requests (the other files linked), /result empty
ids38 = [x.strip() for x in open(f'{DB}/check_ids.txt') if x.strip()]
if N38 is None:
    ids38 = [json.loads(l)['id'] for l in open('/content/data/public_test/public_test.jsonl')]
ids38 = ids38[:N38] if N38 else ids38
shutil.rmtree('/data', ignore_errors=True); shutil.rmtree('/result', ignore_errors=True)
os.makedirs('/data/public_test')
for n in os.listdir('/content/data/public_test'):
    if n != 'public_test.jsonl':
        os.symlink(f'/content/data/public_test/{n}', f'/data/public_test/{n}')
keep = set(ids38)
with open('/data/public_test/public_test.jsonl', 'w') as f:
    f.writelines(l for l in open('/content/data/public_test/public_test.jsonl') if json.loads(l)['id'] in keep)

# 4. the image's environment, then the organisers' two runs
env38 = dict(os.environ, PATH=f'{PY310}/bin:' + os.environ['PATH'], PYTHONUNBUFFERED='1', PYTHONHASHSEED='2026',
             HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_ENABLE_V1_MULTIPROCESSING='0', VLLM_NO_USAGE_STATS='1',
             DO_NOT_TRACK='1', TZ='Asia/Ho_Chi_Minh', VIRTUAL_ENV=PY310)
env38.pop('PYTHONPATH', None)


def run38(cmd, label):
    with open(LOG, 'a') as f:
        f.write(f'\n===== {label}\n'); f.flush()
        r = subprocess.run(['bash', '-c', cmd], stdout=f, stderr=subprocess.STDOUT, cwd='/', env=env38)
    return r.returncode


rc_predict = run38('bash /code/predict.sh', 'image sim: bash /code/predict.sh')
rc_nb = run38('cd /code && jupyter nbconvert --to notebook --execute predict_notebook.ipynb --output-dir /result '
              '--output predict_notebook_run.ipynb --ExecutePreprocessor.timeout=-1', 'image sim: predict_notebook.ipynb')

# 5. report
key38 = lambda r: (json.dumps(r['tool_calls'], sort_keys=True, ensure_ascii=False), r['state_hash'])  # noqa: E731
read38 = lambda p: {r['id']: r for r in map(json.loads, open(p))} if os.path.isfile(p) else {}  # noqa: E731
sub = read38('/result/submission.jsonl'); jup = read38('/result/jupyter_submission.jsonl')
ref = read38(f'{SUB}/{REF34}'); live = read38(f'{DB}/check_live_r37.jsonl')
times = sorted(r.get('time', -1) for r in sub.values())
diff = lambda a, b: [i for i in ids38 if i in a and i in b and key38(a[i]) != key38(b[i])]  # noqa: E731
out_lines = open(LOG).read().split('===== image sim: bash /code/predict.sh')[-1].split('=====')[0].strip().splitlines()
report = ['# The image rebuilt on Colab (cell 38)', '', f'GPU: {GPU_NAME}', '',
          subprocess.run([f'{PY310}/bin/python', '-c', 'import sys, numpy, torch, vllm; print("python", sys.version.split()[0], '
                          '"numpy", numpy.__version__, "torch", torch.__version__, "vllm", vllm.__version__)'],
                         capture_output=True, text=True).stdout.strip(), '',
          f'requests: {len(ids38)} · predict.sh exit {rc_predict} · notebook exit {rc_nb}', '',
          f'- submission.jsonl lines: {len(sub)}; keys of a line: {sorted(next(iter(sub.values()), {}))}',
          f'- jupyter_submission.jsonl lines: {len(jup)}; answers different from submission.jsonl: {diff(sub, jup) or "none"}',
          f'- different from the submitted public file {REF34}: {diff(sub, ref) or "none"}',
          f'- different from cell 34 (live, Python 3.12 runtime): {diff(sub, live) or "none"}',
          f'- time per request (ms): median {times[len(times) // 2] if times else "-"}, max {times[-1] if times else "-"}, '
          f'over 30000: {sum(t > 30000 for t in times)}', '',
          'predict.sh stdout (end):', '```', *[l for l in out_lines if not l.startswith(('INFO', 'WARNING', '(', '[')) and
                                              ('load model' in l or 'predict:' in l or 'output' in l or 'split:' in l)], '```']
open(f'{DB}/image_sim.md', 'w').write('\n'.join(report) + '\n')
shutil.copy('/result/submission.jsonl', f'{DB}/image_sim_submission.jsonl') if sub else None
sync('docker_bundle')
print('\n'.join(report))
print('report:', f'{DB}/image_sim.md', '(Drive: runs/docker_bundle/image_sim.md)')


# ===================================================================================================================
# CELL 39 · nb18_release_move (a CPU runtime of the account that keeps the release; run it alone, no other cell): the
#   release folder of cell 37 copied into a NEW folder next to it (PROJECT/ZAIC-LifeMate/release_wokeupat3am_main), so
#   that the files belong to this account and the link given to the organisers outlives the account that made them
#   (PROJECT/ZAIC-LifeMate itself must be owned by this account, or the folder would go with its owner). The source is the
#   release folder as this account sees it (its PROJECT/ZAIC-LifeMate path, or a shortcut to the shared folder). The
#   copy never writes into the source tree. Every copied file is then checked against the md5 of MANIFEST.md.
#   Afterwards: share the new folder with "Anyone with the link" and put its link in README.md.
# ===================================================================================================================
import glob, hashlib, os, re, shutil
from google.colab import drive
drive.mount('/content/drive')
NAME39 = 'release_wokeupat3am'
DST39 = f'/content/drive/MyDrive/PROJECT/ZAIC-LifeMate/{NAME39}_main'   # a new folder, never the source
found39 = [p for p in [f'/content/drive/MyDrive/PROJECT/ZAIC-LifeMate/{NAME39}', f'/content/drive/MyDrive/{NAME39}',
                       *glob.glob(f'/content/drive/.shortcut-targets-by-id/*/{NAME39}'),
                       *glob.glob(f'/content/drive/.shortcut-targets-by-id/*/*/{NAME39}'),
                       *glob.glob(f'/content/drive/.shortcut-targets-by-id/*/*/*/{NAME39}')]
           if os.path.isfile(f'{p}/MANIFEST.md')]
assert found39, 'the release folder is not visible in this Drive: add a shortcut to it in My Drive first'
SRC39 = found39[0]
assert not os.path.exists(f'{DST39}/MANIFEST.md'), f'{DST39} already holds a copy: check it (or delete it) first'
print('copy', SRC39, '->', DST39)
shutil.copytree(SRC39, DST39)
bad39, n39 = [], 0
for line in open(f'{DST39}/MANIFEST.md'):
    m = re.match(r'\| (\S+) \| (\d+) \| ([0-9a-f]{32}) \|', line)
    if not m:
        continue
    n39 += 1
    h = hashlib.md5()
    with open(f'{DST39}/{m[1]}', 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    if h.hexdigest() != m[3]:
        bad39.append(m[1])
print(f'{n39} files checked against MANIFEST.md; different: {bad39 or "none"}')


# ===================================================================================================================
# CELL 40 · nb18_release_check (a CPU runtime of the account that owns the release; run it alone): checks the shared
#   release folder through the Drive API, without downloading it: every file of MANIFEST.md is there with the same
#   size and md5, every file is owned by this account, nothing else is in the folder, and the folder is shared with
#   "Anyone with the link".
# ===================================================================================================================
import io, re
from google.colab import auth
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload
auth.authenticate_user()
svc40 = build('drive', 'v3')
FOLDER40 = '11GacxD2DJSgcqvDjQI_BE_5qJxAwShrH'   # the link in README.md
folder = svc40.files().get(fileId=FOLDER40, fields='name,owners(emailAddress,me),permissions(type,role)').execute()


def walk40(fid, prefix=''):
    token = None
    while True:
        r = svc40.files().list(q=f"'{fid}' in parents and trashed=false", pageSize=1000, pageToken=token,
                               fields='nextPageToken,files(id,name,mimeType,size,md5Checksum,owners(me))').execute()
        for f in r['files']:
            if f['mimeType'] == 'application/vnd.google-apps.folder':
                yield from walk40(f['id'], f'{prefix}{f["name"]}/')
            else:
                yield f'{prefix}{f["name"]}', f
        token = r.get('nextPageToken')
        if not token:
            return


files40 = dict(walk40(FOLDER40))
assert 'MANIFEST.md' in files40, 'MANIFEST.md is not in the folder'
buf = io.BytesIO()
down = MediaIoBaseDownload(buf, svc40.files().get_media(fileId=files40['MANIFEST.md']['id']))
done = False
while not done:
    _, done = down.next_chunk()
rows40 = [m.groups() for m in (re.match(r'\| (\S+) \| (\d+) \| ([0-9a-f]{32}) \|', l)
                               for l in buf.getvalue().decode('utf-8').splitlines()) if m]
missing40 = [p for p, _, _ in rows40 if p not in files40]
wrong40 = [p for p, size, md5 in rows40 if p in files40
           and (int(files40[p].get('size', -1)) != int(size) or files40[p].get('md5Checksum') != md5)]
extra40 = sorted(set(files40) - {p for p, _, _ in rows40} - {'MANIFEST.md', 'release_plan.md'})
not_mine40 = sorted(p for p, f in files40.items() if not all(o.get('me') for o in f.get('owners', [])))
public40 = any(p['type'] == 'anyone' and p['role'] in ('reader', 'commenter', 'writer') for p in folder.get('permissions', []))
total40 = sum(int(f.get('size', 0)) for f in files40.values())
print(f'folder: {folder["name"]} · owner: {[o["emailAddress"] for o in folder["owners"]]} (me: {folder["owners"][0].get("me")})')
print(f'files: {len(files40)} · {total40 / 1e9:.2f} GB · in MANIFEST: {len(rows40)}')
print(f'missing: {missing40 or "none"}')
print(f'size or md5 different: {wrong40 or "none"}')
print(f'not in MANIFEST: {extra40 or "none"}')
print(f'files owned by another account: {not_mine40 or "none"}')
print(f'"Anyone with the link": {"yes" if public40 else "NO"}')
print('ALL OK' if not (missing40 or wrong40 or not_mine40) and public40 and folder['owners'][0].get('me') else 'CHECK THE LINES ABOVE')
