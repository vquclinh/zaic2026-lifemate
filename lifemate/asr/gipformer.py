"""A second recogniser: gipformer (Zipformer transducer, 68.6M parameters, MIT, g-group-ai-lab) through sherpa-onnx.

Round 23, rank 2 of the research doc: every earlier ASR change still used PhoWhisper, so its errors stayed the same;
a recogniser of another family can hear right what PhoWhisper hears wrong. Checked before use:
- g-group-ai-lab/gipformer1.5-68M-rnnt: MIT, weights uploaded 21 Aug 2026, last commit 17 Sep 2026 (before the
  26 Oct 2026 cut-off), 68,625,511 parameters; files encoder/decoder/joiner(.int8).onnx and tokens.txt;
- sherpa-onnx (Apache-2.0) is pinned to 1.13.8 (10 Sep 2026); 2.0.0 and later came out after the cut-off;
- the authors' infer_onnx.py builds `sherpa_onnx.OfflineRecognizer.from_transducer` with 16 kHz audio, 80 feature
  bins and modified beam search; this backend does the same.

The output is lower case without punctuation, with numbers as words. Only the 1-best is returned: sherpa-onnx's
offline result has no N-best list. Contexts (bias text) are ignored.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from .audio import load_for_asr
from .base import dedupe

SAMPLE_RATE = 16000
FEATURE_DIM = 80


@dataclass
class GipformerConfig:
    model_dir: str = "models/gipformer1.5-68M-rnnt"
    quantize: str = "fp32"  # fp32 | int8
    num_threads: int = 4
    decoding_method: str = "modified_beam_search"  # or greedy_search
    max_active_paths: int = 4
    provider: str = "cpu"  # cpu | cuda (needs the GPU build of sherpa-onnx)
    batch_size: int = 16
    preprocess: dict = field(default_factory=dict)  # audio front-end, see asr/audio.py preprocess()


def model_files(model_dir: str | Path, quantize: str = "fp32") -> dict[str, str]:
    """encoder / decoder / joiner / tokens paths. The gipformer repo names them encoder.onnx, encoder.int8.onnx ...;
    icefall exports add the epoch (encoder-epoch-99-avg-1.onnx), so a prefix match is accepted too."""
    root = Path(model_dir)
    if quantize not in ("fp32", "int8"):
        raise ValueError(f"quantize must be fp32 or int8, not {quantize!r}")
    out = {}
    for part in ("encoder", "decoder", "joiner"):
        exact = root / (f"{part}.int8.onnx" if quantize == "int8" else f"{part}.onnx")
        if exact.is_file():
            out[part] = str(exact)
            continue
        found = sorted(p for p in root.glob(f"{part}*.onnx") if (".int8." in p.name) == (quantize == "int8"))
        if not found:
            raise FileNotFoundError(f"no {quantize} {part} model in {root}")
        out[part] = str(found[0])
    tokens = root / "tokens.txt"
    if not tokens.is_file():
        raise FileNotFoundError(f"no tokens.txt in {root}")
    out["tokens"] = str(tokens)
    return out


class Gipformer:
    def __init__(self, config: GipformerConfig):
        import sherpa_onnx
        self.config = config
        files = model_files(config.model_dir, config.quantize)
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=files["encoder"], decoder=files["decoder"], joiner=files["joiner"], tokens=files["tokens"],
            num_threads=config.num_threads, sample_rate=SAMPLE_RATE, feature_dim=FEATURE_DIM,
            decoding_method=config.decoding_method, max_active_paths=config.max_active_paths,
            provider=config.provider)

    def _run(self, audios) -> list[list[str]]:
        streams = []
        for audio in audios:
            stream = self.recognizer.create_stream()
            stream.accept_waveform(SAMPLE_RATE, audio)
            streams.append(stream)
        self.recognizer.decode_streams(streams)
        return [dedupe([s.result.text], 1) for s in streams]

    def transcribe(self, paths, nbest=1, contexts=None):
        results: list[list[str]] = []
        for i in range(0, len(paths), self.config.batch_size):
            audios = [load_for_asr(p, self.config.preprocess) for p in paths[i:i + self.config.batch_size]]
            results += self._run(audios)
        return results
