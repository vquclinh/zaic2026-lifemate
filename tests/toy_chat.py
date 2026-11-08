"""A small byte-level tokenizer with a Qwen3-style chat template, for tests of chat rendering and training sequences
without downloading a model. The template keeps what matters here: tool messages grouped into a user turn inside
<tool_response> tags, and the empty think block only on the generation prompt and on the last assistant message
after the last real user message (earlier assistant messages of the turn are rendered without it)."""
from __future__ import annotations

QWEN3_STYLE = """{%- set q = namespace(idx=-1) -%}
{%- for m in messages -%}{%- if m.role == 'user' -%}{%- set q.idx = loop.index0 -%}{%- endif -%}{%- endfor -%}
{%- for m in messages -%}
{%- if m.role == 'system' or m.role == 'user' -%}
{{- '<|im_start|>' + m.role + '\\n' + m.content + '<|im_end|>\\n' -}}
{%- elif m.role == 'assistant' -%}
{%- if loop.index0 > q.idx and loop.last -%}
{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' + m.content + '<|im_end|>\\n' -}}
{%- else -%}
{{- '<|im_start|>assistant\\n' + m.content + '<|im_end|>\\n' -}}
{%- endif -%}
{%- elif m.role == 'tool' -%}
{%- if loop.first or messages[loop.index0 - 1].role != 'tool' -%}{{- '<|im_start|>user' -}}{%- endif -%}
{{- '\\n<tool_response>\\n' + m.content + '\\n</tool_response>' -}}
{%- if loop.last or messages[loop.index0 + 1].role != 'tool' -%}{{- '<|im_end|>\\n' -}}{%- endif -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\\n' -}}
{%- if enable_thinking is defined and enable_thinking is false -%}{{- '<think>\\n\\n</think>\\n\\n' -}}{%- endif -%}
{%- endif -%}"""

SPECIAL = ["<|im_start|>", "<|im_end|>", "<|endoftext|>"]


def toy_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    corpus = ['{"name": "contacts.search", "arguments": {"query": "Sếp Dũng"}}',
              '{"name": "stop", "arguments": {}}', "<think>\n\n</think>\n\n", "<tool_response>\n{}\n</tool_response>",
              "assistant user system tool Kiểm tra lịch ngày mai nhắn tin cho mẹ"] * 20
    trainer = trainers.BpeTrainer(vocab_size=600, special_tokens=SPECIAL,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(corpus, trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>"])
    fast.chat_template = QWEN3_STYLE
    return fast
