"""PhoWhisper (VinAI, Whisper fine-tuned on 844 h of Vietnamese) through transformers' Whisper classes.

Following the PhoWhisper README and the transformers Whisper generation code (v5.17):
- audio is 16 kHz and shorter than 30 s, so generation is short-form;
- language "vi", task "transcribe";
- N-best: WhisperForConditionalGeneration.generate does not return beam alternatives. With num_return_sequences > 1
  it repeats each input that many times and decodes every copy with num_return_sequences = 1
  (`_expand_variables_for_generation`), so the copies are identical (notebook 01: 232 of 232 final requests had one
  distinct hypothesis). The N-best path therefore calls the plain GenerationMixin.generate with the decoder prefix
  <|startoftranscript|><|vi|><|transcribe|><|notimestamps|> (after the prompt, if any) and cuts that prefix off;
- an optional text prompt goes through `processor.get_prompt_ids(text, return_tensors="pt")` and `prompt_ids=`;
  in short-form generation the returned sequences already exclude the decoder prompt (start_idx cut in
  `_postprocess_outputs`). PhoWhisper was fine-tuned without prompts, so prompting is off by default and is only
  enabled if notebook 01 shows a gain.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .audio import cudnn_safe, load_for_asr
from .base import dedupe

MAX_PROMPT_TOKENS = 200  # with 4 task tokens and max_new_tokens 200, within the 448 decoder positions


@dataclass
class PhoWhisperConfig:
    model: str = "vinai/PhoWhisper-large"
    dtype: str = "float16"
    device: str = "cuda"
    num_beams: int = 5
    nbest_pool: int = 0  # >nbest: decode this many beams, then keep the first `nbest` distinct ones (0: nbest)
    max_new_tokens: int = 200
    use_prompt: bool = False
    batch_size: int = 8
    preprocess: dict = field(default_factory=dict)  # audio front-end, see asr/audio.py preprocess()


class PhoWhisper:
    def __init__(self, config: PhoWhisperConfig):
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.config = config
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(config.model)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(config.model, dtype=getattr(torch, config.dtype))
        self.model.to(config.device).eval()

    def _prompt_ids(self, context: str, return_tensors: str):
        # Whisper's decoder holds 448 positions: the prompt, the 4 task tokens and up to max_new_tokens must fit
        ids = self.processor.get_prompt_ids(context, return_tensors=return_tensors)
        return ids[:MAX_PROMPT_TOKENS] if len(ids) > MAX_PROMPT_TOKENS else ids

    def _prefix(self, context: str | None) -> list[int]:
        tok = self.processor.tokenizer
        prompt = []
        if self.config.use_prompt and context:
            prompt = [int(i) for i in self._prompt_ids(context, "np")]
        return prompt + tok.convert_tokens_to_ids(["<|startoftranscript|>", "<|vi|>", "<|transcribe|>",
                                                   "<|notimestamps|>"])

    def _run(self, audios, context: str | None, nbest: int) -> list[list[str]]:
        features = self.processor(audios, sampling_rate=16000, return_tensors="pt")
        input_features = features.input_features.to(self.config.device, self.model.dtype)
        beams = max(self.config.num_beams, nbest)
        if nbest <= 1:
            kwargs = dict(language="vi", task="transcribe", max_new_tokens=self.config.max_new_tokens,
                          num_beams=beams)
            if self.config.use_prompt and context:
                kwargs["prompt_ids"] = self._prompt_ids(context, "pt").to(self.config.device)
            with self.torch.inference_mode():
                out = cudnn_safe(self.torch, lambda: self.model.generate(input_features, **kwargs))
            texts = self.processor.batch_decode(out, skip_special_tokens=True)
            return [dedupe([t], 1) for t in texts]
        return self._run_nbest(input_features, context, nbest, beams)

    def _run_nbest(self, input_features, context: str | None, nbest: int, beams: int) -> list[list[str]]:
        from transformers.generation.utils import GenerationMixin
        pool = max(nbest, self.config.nbest_pool or nbest)  # beams often differ only in case or spacing
        beams = max(beams, pool)
        prefix = self._prefix(context)
        decoder_input_ids = self.torch.tensor([prefix] * input_features.shape[0], device=input_features.device)
        with self.torch.inference_mode():
            out = cudnn_safe(self.torch, lambda: GenerationMixin.generate(
                self.model, input_features=input_features, decoder_input_ids=decoder_input_ids,
                num_beams=beams, num_return_sequences=pool, max_new_tokens=self.config.max_new_tokens,
                do_sample=False))
        texts = self.processor.batch_decode(out[:, len(prefix):], skip_special_tokens=True)
        return [dedupe(texts[i * pool:(i + 1) * pool], nbest) for i in range(input_features.shape[0])]

    def transcribe(self, paths, nbest=1, contexts=None):
        contexts = list(contexts) if contexts is not None else [None] * len(paths)
        results: list[list[str]] = []
        # a prompt is shared by the whole batch, so prompted audio is decoded one by one
        step = 1 if (self.config.use_prompt and any(contexts)) else self.config.batch_size
        for i in range(0, len(paths), step):
            audios = [load_for_asr(p, self.config.preprocess) for p in paths[i:i + step]]
            results += self._run(audios, contexts[i], nbest)
        return results
