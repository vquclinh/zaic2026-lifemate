"""Fine-tunes PhoWhisper on the organiser's own train audio (every user turn with its reference transcript).

Why: the organiser audio mixes clean and deliberately noisy files and has artificial mid-sentence pauses (28% of train
files pause 0.4 s or more; noise floors range from about -88 dB to -40 dB and above). A recogniser adapted to this
audio and to the transcript style of the references (digits for amounts and times, capitalised names) is the most
direct fix. The dev split (eval/splits/train_dev.txt) is never used here, so notebook 01 can measure the gain.

Training recipe (standard Whisper fine-tuning, plus augmentation for this audio):
- targets: <|startoftranscript|><|vi|><|transcribe|><|notimestamps|> text <|endoftext|>; with probability
  --prompt-prob the 10-term bias text of the sample is put in front as a Whisper prompt (<|startofprev|> ...), so the
  model works with and without the prompt; prompt and prefix tokens are masked out of the loss;
- augmentation on the waveform: gain, speed (0.9 to 1.1), inserted pauses, and noise taken from the non-speech parts
  of other train files (the organiser's own noise types) at 5 to 25 dB SNR; SpecAugment on the features;
- AdamW, linear warm-up then linear decay, bf16 autocast, gradient checkpointing.

Cross-fitting for the LLM training data: with --folds K --fold i the model is trained on the train ids outside fold
i; transcribing fold i with it gives transcripts with realistic errors (a model never transcribes audio it was
trained on). The model shipped in the system is trained on all train ids (no --fold).

Synthetic speech (ASR round 15): --extra takes manifests of TTS audio ({"audio": path, "label": text} per line, from
notebook 13); each epoch takes the next --extra-ratio x (number of real turns) of them (shuffled once, none repeated
before all are used) and mixes them with ALL the real turns (synthetic speech alone degrades recognition, Mizumoto et
al., Interspeech 2025; mixed with real it helps). They get
the same augmentation as the real audio (the organiser's noise, speed, pauses) plus, with --aug-reverb, a room echo.
With --extra-match (round 27, S1) each synthetic clip is first given the measurements of a random real recording
(lifemate/asr/match.py: speaking rate when the donor has one, the real spectral balance with --extra-eq, band edge,
speech level, lead / tail silence, the organisers' noise at its noise floor), and
then only speed and pauses are added (gain and noise would undo the match).
With --extra-prompt (round 27, S1 redo) a synthetic clip also gets a bias prompt as often as a real turn does
(--prompt-prob): the term list of a random real request, with one proper phrase of its own label put in as often as a
real turn says one of its terms (lifemate/asr/biasing.py, borrowed_terms). Without it the synthetic clips have no
prompt at all: at 2x synthetic clips only 1 turn in 6 is trained with a prompt (1 in 2 without synthetic clips),
while every turn is prompted when the recogniser serves.

    python scripts/train_asr.py --data /content/data/train --model /content/models/PhoWhisper-large \
        --out /content/models/PhoWhisper-large-ft
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lifemate.asr.audio import (  # noqa: E402
    FRAME,
    cudnn_check,
    load_audio,
    voiced_frames,
)
from lifemate.asr.biasing import TEMPLATE, bias_terms, borrowed_terms, proper_phrases, said  # noqa: E402
from lifemate.asr.match import match_real, usable, words_of  # noqa: E402
from lifemate.io.dataset import Split, user_turns  # noqa: E402

SR = 16000
MAX_TARGET = 448  # Whisper max_target_positions


def fold_of(sample_id: str, folds: int) -> int:
    return int(sample_id.rsplit("_", 1)[-1]) % folds


def select_ids(path: str, folds: int, fold: int | None) -> list[str]:
    ids = [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    if fold is None:
        return ids
    return [i for i in ids if fold_of(i, folds) != fold]


# -- augmentation -------------------------------------------------------------------------------------
def noise_bank(paths: list[str], limit: int = 400, min_seconds: float = 0.3) -> list[np.ndarray]:
    """Non-speech stretches (leading and trailing parts) of train files: the organiser's own noise."""
    bank = []
    for p in paths[:limit]:
        a = load_audio(p)
        voiced = voiced_frames(a)
        idx = np.where(voiced)[0]
        if len(idx) == 0:
            continue
        for seg in (a[: idx[0] * FRAME], a[(idx[-1] + 1) * FRAME:]):
            if len(seg) >= min_seconds * SR and np.abs(seg).max() > 1e-4:
                bank.append(seg.astype(np.float32))
    return bank


def speech_rms(a: np.ndarray) -> float:
    voiced = voiced_frames(a)
    n = len(voiced)
    if n == 0 or not voiced.any():
        return float(np.sqrt((a ** 2).mean() + 1e-12))
    frames = a[: n * FRAME].reshape(n, FRAME)[voiced]
    return float(np.sqrt((frames ** 2).mean() + 1e-12))


def tile(segment: np.ndarray, length: int, rng: random.Random) -> np.ndarray:
    reps = length // len(segment) + 2
    long = np.tile(segment, reps)
    start = rng.randrange(0, len(long) - length)
    return long[start:start + length]


def reverb(a: np.ndarray, rng: random.Random) -> np.ndarray:
    """A small room: the waveform convolved with exponentially decaying noise (RT60 0.2 to 0.7 s), mixed with the dry
    signal so speech stays clear."""
    from scipy.signal import fftconvolve
    rt60 = rng.uniform(0.2, 0.7)
    n = int(rt60 * SR)
    t = np.arange(n) / SR
    g = np.random.default_rng(rng.randrange(1 << 30))
    ir = (g.standard_normal(n) * np.exp(-6.9 * t / rt60)).astype(np.float32)
    ir[0] = 1.0
    wet = fftconvolve(a, ir)[: len(a)].astype(np.float32)
    wet *= speech_rms(a) / max(speech_rms(wet), 1e-6)
    mix = rng.uniform(0.3, 0.7)
    return ((1 - mix) * a + mix * wet).astype(np.float32)


def read_extra(paths: list[str]) -> list[tuple[str, str, str]]:
    """(audio path, label, no bias context) for each row of the TTS manifests; relative paths are next to the file."""
    items = []
    for m in paths:
        base = Path(m).parent
        for line in Path(m).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                audio = Path(r["audio"])
                items.append((str(audio if audio.is_absolute() else base / audio), r["label"].strip(), ""))
    return items


def hit_chance(real: list[tuple[str, list[str]]], labels: list[str]) -> tuple[float, dict]:
    """The chance that a synthetic clip with a proper phrase gets it in its bias terms, so that the synthetic clips
    say one of their terms as often as the real turns (reference text, bias terms) do; and the shares behind it."""
    with_terms = [(text, terms) for text, terms in real if terms]
    real_hit = sum(said(terms, text) for text, terms in with_terms) / max(1, len(with_terms))
    named = sum(bool(proper_phrases(label)) for label in labels) / max(1, len(labels))
    chance = min(1.0, real_hit / named) if named else 0.0
    return chance, {"real turns that say one of their terms": real_hit, "synthetic labels with a proper phrase": named,
                    "chance for such a label": chance}


def augment(a: np.ndarray, rng: random.Random, bank: list[np.ndarray], p: dict) -> np.ndarray:
    from scipy.signal import resample_poly
    if rng.random() < p["gain"]:
        a = a * 10 ** (rng.uniform(-6, 6) / 20)
    if rng.random() < p["speed"]:
        k = rng.choice([18, 19, 21, 22])  # 20/k: speed 0.91 to 1.11
        a = resample_poly(a, 20, k).astype(np.float32)
    if rng.random() < p["pause"] and len(a) > SR:
        db = 20 * np.log10(np.sqrt((a[: len(a) // FRAME * FRAME].reshape(-1, FRAME) ** 2).mean(1) + 1e-12))
        lo, hi = int(len(db) * 0.15), int(len(db) * 0.85)
        if hi > lo + 2:
            for _ in range(rng.choice([1, 1, 2])):
                f = lo + int(np.argmin(db[lo:hi] + np.random.default_rng(rng.randrange(1 << 30)).uniform(0, 6, hi - lo)))
                gap = int(rng.uniform(0.3, 1.0) * SR)
                fill = tile(rng.choice(bank), gap, rng) if bank else np.zeros(gap, np.float32)
                cut = f * FRAME
                a = np.concatenate([a[:cut], fill * rng.uniform(0.5, 1.0), a[cut:]])
    if rng.random() < p["noise"] and bank:
        noise = tile(rng.choice(bank), len(a), rng)
        n_rms = float(np.sqrt((noise ** 2).mean() + 1e-12))
        snr = rng.uniform(5, 25)
        a = a + noise * (speech_rms(a) / (n_rms * 10 ** (snr / 20)))
    if rng.random() < p.get("reverb", 0.0):
        a = reverb(a, rng)
    a = a[: 30 * SR]
    peak = float(np.abs(a).max())
    return (a / peak * 0.99 if peak > 0.99 else a).astype(np.float32)


# -- data -----------------------------------------------------------------------------------------------
class TurnData:
    def __init__(self, split: Split, ids: list[str], processor, n_terms: int, prompt_prob: float,
                 aug: dict, bank: list[np.ndarray], seed: int, extra: list | None = None, extra_ratio: float = 0.0,
                 donors: list[dict] | None = None, eq: dict | None = None, extra_prompt: bool = False):
        self.real, self.term_lists = [], []
        for s in split.subset(ids):
            terms = bias_terms(s, n_terms) if n_terms > 0 else []
            context = TEMPLATE.format(terms=", ".join(terms)) if terms else None
            for t in user_turns(s):
                if t.reference:
                    self.real.append((str(split.audio_path(t.audio)), t.reference.strip(), context))
                    self.term_lists.append(terms)
        self.extra = extra or []
        self.n_terms = n_terms
        self.extra_prompt = extra_prompt and bool(self.extra)
        self.extra_hit = 0.0
        if self.extra_prompt:
            self.extra_hit, self.prompt_stats = hit_chance([(r[1], terms) for r, terms in zip(self.real, self.term_lists)],
                                                           [x[1] for x in self.extra])
            self.term_lists = [x for x in self.term_lists if x]
            assert self.term_lists, "--extra-prompt needs real turns with bias terms (--bias-terms above 0)"
        self.n_extra = min(len(self.extra), round(extra_ratio * len(self.real)))
        self.processor = processor
        tok = processor.tokenizer
        self.prefix = tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|vi|>", "<|transcribe|>",
                                                 "<|notimestamps|>"])
        self.eot = tok.convert_tokens_to_ids("<|endoftext|>")
        self.prompt_prob = prompt_prob
        self.aug, self.bank, self.seed = aug, bank, seed
        self.donors = donors or []
        self.eq = eq
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        """All real turns plus the next n_extra synthetic ones (same size every epoch): the synthetic turns are
        shuffled once and the epochs walk through them, so none repeats before all have been used."""
        self.epoch = epoch
        drawn = []
        if self.n_extra:
            order = list(range(len(self.extra)))
            random.Random(self.seed + 7919).shuffle(order)
            start = epoch * self.n_extra
            drawn = [self.extra[order[(start + i) % len(order)]] for i in range(self.n_extra)]
        self.items = self.real + drawn

    def __len__(self):
        return len(self.items)

    def extra_context(self, label: str, rng: random.Random) -> str | None:
        """The bias text of a synthetic clip: a real request's term list, sometimes with a name the clip says."""
        terms = borrowed_terms(label, self.term_lists, rng, self.extra_hit, self.n_terms)
        return TEMPLATE.format(terms=", ".join(terms)) if terms else None

    def __getitem__(self, i):
        path, text, context = self.items[i]
        rng = random.Random(self.seed * 1_000_003 + self.epoch * 10_007 + i)
        audio = load_audio(path)
        if self.donors and i >= len(self.real):   # a synthetic clip made to look like a real recording first
            audio = match_real(audio, rng.choice(self.donors), self.bank, rng, words_of(text), self.eq)
            audio = augment(audio, rng, self.bank, {**self.aug, "gain": 0.0, "noise": 0.0, "reverb": 0.0})
        else:
            audio = augment(audio, rng, self.bank, self.aug)
        if self.extra_prompt and i >= len(self.real):   # its own generator: the audio draws stay as without the prompt
            context = self.extra_context(text, random.Random(self.seed * 999_983 + self.epoch * 10_007 + i))
        features = self.processor.feature_extractor(audio, sampling_rate=SR, return_tensors="np").input_features[0]
        prompt = []
        if context and rng.random() < self.prompt_prob:
            prompt = [int(x) for x in self.processor.get_prompt_ids(context, return_tensors="np")]
        body = self.processor.tokenizer.encode(text, add_special_tokens=False)
        head = prompt + self.prefix
        seq = (head + body + [self.eot])[:MAX_TARGET + 1]
        decoder_input = seq[:-1]
        labels = [tok if j + 1 >= len(head) else -100 for j, tok in enumerate(seq[1:])]
        return features, decoder_input, labels


def collate(batch, pad_id: int):
    import torch
    features = torch.tensor(np.stack([b[0] for b in batch]))
    width = max(len(b[1]) for b in batch)
    dec = torch.full((len(batch), width), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), width), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for i, (_, d, l) in enumerate(batch):
        dec[i, :len(d)] = torch.tensor(d)
        lab[i, :len(l)] = torch.tensor(l)
        mask[i, :len(d)] = 1
    return features, dec, lab, mask


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--ids", default=str(Path(__file__).resolve().parents[1] / "eval" / "splits" / "train_fit.txt"))
    parser.add_argument("--folds", type=int, default=2)
    parser.add_argument("--fold", type=int, default=None, help="leave this fold out (cross-fitting)")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accum", type=int, default=2)
    parser.add_argument("--warmup", type=float, default=0.1)
    parser.add_argument("--bias-terms", type=int, default=10)
    parser.add_argument("--prompt-prob", type=float, default=0.5)
    parser.add_argument("--aug-gain", type=float, default=0.5)
    parser.add_argument("--aug-speed", type=float, default=0.3)
    parser.add_argument("--aug-pause", type=float, default=0.3)
    parser.add_argument("--aug-noise", type=float, default=0.4)
    parser.add_argument("--aug-reverb", type=float, default=0.0, help="probability of a room echo (round 15: 0.3)")
    parser.add_argument("--extra", nargs="*", default=[], help="TTS manifests (jsonl: audio, label)")
    parser.add_argument("--extra-ratio", type=float, default=0.0,
                        help="synthetic turns per epoch, as a multiple of the real turns (e.g. 1.0 = as many)")
    parser.add_argument("--extra-match", default=None, metavar="FEATURES_JSONL",
                        help="scripts/audio_eda.py features of real recordings: each synthetic clip takes one's measurements")
    parser.add_argument("--extra-eq", default=None, metavar="EQ_JSON",
                        help="scripts/audio_eda.py eq: matched synthetic clips also get the real spectral balance")
    parser.add_argument("--extra-prompt", action="store_true",
                        help="synthetic clips get a bias prompt shaped like a real turn's (borrowed terms)")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    split = Split.load(args.data)
    dev = set((Path(__file__).resolve().parents[1] / "eval" / "splits" / "train_dev.txt").read_text().split())
    ids = select_ids(args.ids, args.folds, args.fold)
    assert not dev & set(ids), "dev ids must never be used for training"
    processor = AutoProcessor.from_pretrained(args.model)
    bank_paths = [str(split.audio_path(t.audio)) for s in split.subset(ids) for t in user_turns(s)]
    random.Random(args.seed).shuffle(bank_paths)
    bank = noise_bank(bank_paths)
    aug = {"gain": args.aug_gain, "speed": args.aug_speed, "pause": args.aug_pause, "noise": args.aug_noise,
           "reverb": args.aug_reverb}
    extra = read_extra(args.extra)
    donors = []
    if args.extra_match:
        donors = [r for r in map(json.loads, Path(args.extra_match).read_text(encoding="utf-8").splitlines()) if usable(r)]
        assert donors, f"{args.extra_match}: no row with level, floor, lead, tail and cutoff"
        print(f"synthetic clips matched to {len(donors)} real recordings", flush=True)
    eq = json.loads(Path(args.extra_eq).read_text()) if args.extra_eq else None
    assert not eq or donors, "--extra-eq needs --extra-match"
    if eq:
        own = sum(d.get("path") in eq.get("donors", {}) for d in donors)
        assert not eq.get("donors") or own, "no donor has a curve of its own: --extra-eq was fitted on another file"
        print(f"equaliser: {own} of {len(donors)} donors with a curve of their own", flush=True)
    data = TurnData(split, ids, processor, args.bias_terms, args.prompt_prob, aug, bank, args.seed, extra, args.extra_ratio,
                    donors, eq, args.extra_prompt)
    if data.extra_prompt:
        print("synthetic clips get a borrowed bias prompt: " +
              ", ".join(f"{k} {v:.1%}" for k, v in data.prompt_stats.items()), flush=True)
    print(f"{len(ids)} samples, {len(data.real)} real turns + {data.n_extra} of {len(extra)} synthetic per epoch, "
          f"noise bank {len(bank)} segments", flush=True)

    device = torch.device(args.device)
    if device.type == "cuda":
        print("cuDNN", "on" if cudnn_check(torch) else "off (library mismatch on this machine)", flush=True)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.float32).to(device)
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05
    model.config.mask_feature_prob = 0.05
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if args.freeze_encoder:
        for p in model.model.encoder.parameters():
            p.requires_grad = False
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01, fused=device.type == "cuda")
    pad_id = processor.tokenizer.convert_tokens_to_ids("<|endoftext|>")
    loader_gen = torch.Generator().manual_seed(args.seed)
    steps_per_epoch = math.ceil(len(data) / (args.batch * args.accum))
    total = max(1, int(steps_per_epoch * args.epochs))
    warm = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    step, t0, running = 0, time.monotonic(), []
    epoch = 0
    while step < total:
        data.set_epoch(epoch)
        loader = torch.utils.data.DataLoader(data, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                             collate_fn=lambda b: collate(b, pad_id), generator=loader_gen,
                                             drop_last=True, persistent_workers=False)
        for i, (features, dec, lab, mask) in enumerate(loader):
            def forward_backward():
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    out = model(input_features=features.to(device), decoder_input_ids=dec.to(device),
                                decoder_attention_mask=mask.to(device), labels=lab.to(device))
                (out.loss / args.accum).backward()
                return out.loss.item()
            try:
                running.append(forward_backward())
            except RuntimeError as err:  # cuDNN mismatch that the probe missed: drop the partial gradients, retry
                if "CUDNN" not in str(err).upper() or not torch.backends.cudnn.enabled:
                    raise
                print("cuDNN failed during training; continuing without cuDNN", flush=True)
                torch.backends.cudnn.enabled = False
                optim.zero_grad(set_to_none=True)
                running.append(forward_backward())
            if (i + 1) % args.accum:
                continue
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optim.step()
            sched.step()
            optim.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0 or step == total:
                print(f"step {step}/{total} epoch {epoch} loss {np.mean(running):.4f} lr {sched.get_last_lr()[0]:.2e} "
                      f"{time.monotonic() - t0:.0f}s", flush=True)
                running = []
            if step >= total:
                break
        epoch += 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.config.apply_spec_augment = False
    model.half().save_pretrained(out)
    processor.save_pretrained(out)
    info = {**vars(args), "samples": len(ids), "turns": len(data.real), "synthetic_per_epoch": data.n_extra, "steps": total,
            "seconds": round(time.monotonic() - t0)}
    (out / "train_info.json").write_text(json.dumps(info, indent=1))
    (out / ".download_complete").write_text("fine-tuned\n")
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
