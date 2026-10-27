"""PhoWhisper (VinAI, Whisper fine-tuned on 844 h of Vietnamese) through transformers' Whisper classes.

Following the PhoWhisper README and the transformers Whisper generation code (v5.17):
- audio is 16 kHz and shorter than 30 s, so generation is short-form;
- language "vi", task "transcribe"; N-best through num_beams + num_return_sequences;
- an optional text prompt goes through `processor.get_prompt_ids(text, return_tensors="pt")` and `prompt_ids=`;
  in short-form generation the returned sequences already exclude the decoder prompt (start_idx cut in
  `_postprocess_outputs`). PhoWhisper was fine-tuned without prompts, so prompting is off by default and is only
  enabled if notebook 01 shows a gain.
"""
from __future__ import annotations

from dataclasses import dataclass

from .audio import cudnn_safe, load_audio
from .base import dedupe


@dataclass
class PhoWhisperConfig:
    model: str = "vinai/PhoWhisper-large"
    dtype: str = "float16"
    device: str = "cuda"
    num_beams: int = 5
    max_new_tokens: int = 200
    use_prompt: bool = False
    batch_size: int = 8


class PhoWhisper:
    def __init__(self, config: PhoWhisperConfig):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.config = config
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(config.model)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(config.model, dtype=getattr(torch, config.dtype))
        self.model.to(config.device).eval()

    def _run(self, audios, context: str | None, nbest: int) -> list[list[str]]:
        features = self.processor(audios, sampling_rate=16000, return_tensors="pt")
        input_features = features.input_features.to(self.config.device, self.model.dtype)
        kwargs = dict(language="vi", task="transcribe", max_new_tokens=self.config.max_new_tokens,
                      num_beams=max(self.config.num_beams, nbest), num_return_sequences=nbest)
        if self.config.use_prompt and context:
            kwargs["prompt_ids"] = self.processor.get_prompt_ids(context, return_tensors="pt").to(self.config.device)
        with self.torch.inference_mode():
            out = cudnn_safe(self.torch, lambda: self.model.generate(input_features, **kwargs))
        texts = self.processor.batch_decode(out, skip_special_tokens=True)
        return [dedupe(texts[i * nbest:(i + 1) * nbest], nbest) for i in range(len(audios))]

    def transcribe(self, paths, nbest=1, contexts=None):
        contexts = list(contexts) if contexts is not None else [None] * len(paths)
        results: list[list[str]] = []
        # a prompt is shared by the whole batch, so prompted audio is decoded one by one
        step = 1 if (self.config.use_prompt and any(contexts)) else self.config.batch_size
        for i in range(0, len(paths), step):
            audios = [load_audio(p) for p in paths[i:i + step]]
            results += self._run(audios, contexts[i], nbest)
        return results
