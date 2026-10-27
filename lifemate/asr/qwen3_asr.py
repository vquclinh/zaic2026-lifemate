"""Qwen3-ASR (0.6B / 1.7B) through the native transformers integration (transformers >= 5.10, `-hf` checkpoints).

Follows the official transformers documentation (model_doc/qwen3_asr.md) and the processor source:
- `processor.apply_transcription_request(audio, language=..., prompt=...)` builds the chat template; `prompt` is the
  context / hotword text and becomes the system message; `language` forces the language by prefilling
  "language <NAME><asr_text>", so the model generates only the transcript;
- `model.generate(**inputs.to(model.device, model.dtype), max_new_tokens=256)`, then the prompt part is cut off and
  `processor.decode(..., return_format="transcription_only")` extracts the text;
- the Qwen3-ASR report evaluates with greedy decoding. N-best lists come from beam search (num_beams,
  num_return_sequences), which is generic `generate` behaviour; their value is measured in notebook 01.
The `qwen-asr` package is not used: it pins transformers==4.57.6, which conflicts with vLLM 0.31.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .audio import cudnn_safe, load_for_asr
from .base import dedupe


@dataclass
class Qwen3ASRConfig:
    model: str = "Qwen/Qwen3-ASR-0.6B-hf"
    dtype: str = "bfloat16"
    device: str = "cuda"
    language: str | None = "Vietnamese"  # None = automatic language identification
    max_new_tokens: int = 256
    num_beams: int = 4  # used only when an N-best list is requested
    batch_size: int = 8
    preprocess: dict = field(default_factory=dict)  # audio front-end, see asr/audio.py preprocess()


class Qwen3ASR:
    def __init__(self, config: Qwen3ASRConfig):
        import torch
        from transformers import AutoModelForMultimodalLM, AutoProcessor
        self.config = config
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(config.model)
        self.model = AutoModelForMultimodalLM.from_pretrained(config.model, dtype=getattr(torch, config.dtype),
                                                              device_map=config.device)
        self.model.eval()

    def _run(self, audios, contexts, nbest: int) -> list[list[str]]:
        inputs = self.processor.apply_transcription_request(
            audios, language=[self.config.language] * len(audios) if self.config.language else None,
            prompt=list(contexts))
        inputs = inputs.to(self.model.device, self.model.dtype)
        kwargs = dict(max_new_tokens=self.config.max_new_tokens, do_sample=False)
        if nbest > 1:
            kwargs.update(num_beams=max(self.config.num_beams, nbest), num_return_sequences=nbest)
        with self.torch.inference_mode():
            out = cudnn_safe(self.torch, lambda: self.model.generate(**inputs, **kwargs))
        texts = self.processor.decode(out[:, inputs["input_ids"].shape[1]:], return_format="transcription_only")
        if isinstance(texts, str):
            texts = [texts]
        per = nbest if nbest > 1 else 1
        return [dedupe(texts[i * per:(i + 1) * per], nbest) for i in range(len(audios))]

    def transcribe(self, paths, nbest=1, contexts=None):
        contexts = list(contexts) if contexts is not None else [None] * len(paths)
        results: list[list[str]] = []
        step = self.config.batch_size if nbest == 1 else 1
        for i in range(0, len(paths), step):
            audios = [load_for_asr(p, self.config.preprocess) for p in paths[i:i + step]]
            results += self._run(audios, contexts[i:i + step], nbest)
        return results
