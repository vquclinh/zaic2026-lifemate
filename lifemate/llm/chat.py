"""Chat rendering shared by the serving backends and the trainer, so a fine-tuned model sees at inference exactly the
token sequence it was trained on.

Two modes:

- "template": the tokenizer's chat template renders the whole conversation at every step (Phase 1 behaviour);
- "incremental": the prompt of step k+1 is the prompt of step k, followed by the action decoded at step k, the
  end-of-turn text and the rendering of the new tool message. Chat templates of the Qwen3 family render earlier
  assistant messages of a turn without the empty <think></think> block that the generation prompt ends with, so with
  "template" the context of step k+1 is not an extension of step k; with "incremental" it is. The model then reads
  its earlier actions exactly as it wrote them, the serving engine reuses the whole previous prompt from the prefix
  cache, and a training trajectory is one sequence with a loss on every action instead of one sequence per step.

In incremental mode the prompt is built as token ids, one piece at a time: the head (system and user messages with
the generation prompt), then for each later message either an assistant action or the "joint" that follows it (the
end of the assistant turn, the next message and the next generation prompt). Tokenizing piece by piece keeps the
boundary between a prompt and the action that follows it where decoding puts it, and the trainer uses the same
pieces, so its labels are the tokens of each action plus the end-of-turn token.
"""
from __future__ import annotations

from dataclasses import dataclass

PROBE = "LIFEMATE_PROBE_ACTION"
MODES = ("template", "incremental")


@dataclass
class Piece:
    text: str
    action: bool  # an assistant action: decoded at inference, a training target
    index: int = -1  # position of the message in the conversation (actions and joints)


class ChatRenderer:
    def __init__(self, tokenizer, template_kwargs: dict | None = None, template: str | None = None,
                 mode: str = "template"):
        if mode not in MODES:
            raise ValueError(f"render mode must be one of {MODES}, not {mode!r}")
        self.tokenizer = tokenizer
        self.kwargs = dict(template_kwargs or {})
        if template:
            self.kwargs["chat_template"] = template
        self.mode = mode
        self._eot: str | None = None
        self._eos_ids: list[int] | None = None

    # -- plain template -------------------------------------------------------------------------
    def text(self, messages: list[dict], generation_prompt: bool = True) -> str:
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt,
                                                  **self.kwargs)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"] if text else []

    # -- incremental ----------------------------------------------------------------------------
    @staticmethod
    def head_size(messages: list[dict]) -> int:
        """Number of leading messages before the first assistant message."""
        for i, m in enumerate(messages):
            if m.get("role") == "assistant":
                return i
        return len(messages)

    def end_of_turn(self, head: list[dict] | None = None) -> str:
        """Text the template puts after an assistant message (Qwen: "<|im_end|>\\n"), checked to follow the
        generation prompt directly."""
        if self._eot is None:
            head = head or [{"role": "user", "content": "x"}]
            prompt = self.text(head)
            full = self.text(head + [{"role": "assistant", "content": PROBE}], generation_prompt=False)
            if not full.startswith(prompt + PROBE):
                raise ValueError("incremental rendering needs a template where an assistant message directly "
                                 "follows the generation prompt; use render mode 'template'")
            self._eot = full[len(prompt) + len(PROBE):]
        return self._eot

    def generation_prompt(self, head: list[dict]) -> str:
        """Text that opens an assistant turn (Qwen3.5 without thinking: "<|im_start|>assistant\n<think>\n\n</think>\n\n")."""
        with_prompt, without = self.text(head), self.text(head, generation_prompt=False)
        if not with_prompt.startswith(without):
            raise ValueError("the generation prompt does not extend the rendered head")
        return with_prompt[len(without):]

    def joint(self, head: list[dict], action: str, message: dict) -> str:
        """End of the assistant turn holding `action`, then `message`, then the next generation prompt."""
        eot = self.end_of_turn(head)
        full = self.text(head + [{"role": "assistant", "content": action}, message])
        j = full.rfind(action + eot)
        if j < 0:
            raise ValueError("cannot find the assistant message in the rendered conversation")
        return eot + full[j + len(action) + len(eot):]

    def pieces(self, messages: list[dict], prompt: bool = True) -> list[Piece]:
        """The incremental rendering of `messages` as pieces. When the conversation ends with an assistant message,
        the last joint opens the next assistant turn (`prompt`: the plan was just decoded, the first action comes
        next) or only ends the turn (a training trajectory)."""
        n = self.head_size(messages)
        head = messages[:n]
        out = [Piece(self.text(head), False, n - 1)]
        rest = messages[n:]
        for k, m in enumerate(rest):
            i = n + k
            if m.get("role") == "assistant":
                if k and rest[k - 1].get("role") == "assistant":  # plan, then the first action: a new turn
                    out.append(Piece(self.end_of_turn(head) + self.generation_prompt(head), False, i - 1))
                out.append(Piece(m.get("content") or "", True, i))
                if k + 1 == len(rest):
                    tail = self.generation_prompt(head) if prompt else ""
                    out.append(Piece(self.end_of_turn(head) + tail, False, i))
            else:
                prev = rest[k - 1] if k else None
                if prev is None or prev.get("role") != "assistant":
                    raise ValueError("incremental rendering expects assistant and other messages to alternate "
                                     "after the head")
                out.append(Piece(self.joint(head, prev.get("content") or "", m), False, i))
        return out

    def eos_ids(self) -> list[int]:
        """Token ids that end an assistant turn: the leading special token(s) of the end-of-turn text."""
        if self._eos_ids is None:
            ids = self.encode(self.end_of_turn().rstrip("\n")) or [self.tokenizer.eos_token_id]
            self._eos_ids = ids
        return self._eos_ids

    def prompt_ids(self, messages: list[dict]) -> list[int]:
        """Token ids of the prompt that the next action is decoded from."""
        if self.mode == "template":
            return self.encode(self.text(messages))
        ids: list[int] = []
        for piece in self.pieces(messages):
            ids += self.encode(piece.text)
        return ids

    def prompt_text(self, messages: list[dict]) -> str:
        if self.mode == "template":
            return self.text(messages)
        return "".join(p.text for p in self.pieces(messages))

    def count_tokens(self, messages: list[dict]) -> int:
        return len(self.prompt_ids(messages))

    # -- training -------------------------------------------------------------------------------
    def training_ids(self, messages: list[dict], targets: list[int] | None = None) -> tuple[list[int], list[int]]:
        """(input ids, labels) of a conversation that ends with an assistant message. Labels are -100 except on the
        assistant messages listed in `targets` (all assistant messages after the head by default): the action tokens
        and the end-of-turn token that stops decoding.

        In template mode a trajectory with several actions cannot be one sequence (see the module docstring), so
        only the last assistant message is a target and the context is the template rendering before it."""
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError("a training conversation ends with an assistant message")
        n = self.head_size(messages)
        if self.mode == "template":
            prompt = self.encode(self.text(messages[:-1]))
            action = self.encode(messages[-1].get("content") or "")
            eos = self.eos_ids()
            return prompt + action + eos, [-100] * len(prompt) + action + eos
        wanted = set(range(n, len(messages)) if targets is None else targets)
        ids: list[int] = []
        labels: list[int] = []
        pieces = self.pieces(messages, prompt=False)
        eos = self.eos_ids()
        trained_action = False
        for piece in pieces:
            tokens = self.encode(piece.text)
            if piece.action and piece.index in wanted:
                ids += tokens
                labels += tokens
                trained_action = True
                continue
            if not piece.action and trained_action and tokens[:len(eos)] == eos:
                labels += eos + [-100] * (len(tokens) - len(eos))
            else:
                labels += [-100] * len(tokens)
            ids += tokens
            trained_action = False
        return ids, labels
