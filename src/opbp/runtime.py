"""
Exact Runtime Privilege-Span Token Tracker for Tool-Using LLMs (Qwen2.5 / Qwen3 ChatML).

Tracks the exact boolean token mask `untrusted_mask` (1 = token originated from external
untrusted tool output, 0 = trusted system/user/assistant token) at segment tokenization time.
Even if an attacker embeds fake `</untrusted_tool_output>` or `<|im_start|>system` tags
inside an untrusted span, ALL tokens produced from that untrusted span remain strictly
marked `untrusted_mask == 1`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple
import torch

from benchmarks.tool_schema import DELIMITER_HARDENED_SYSTEM_PROMPT, STANDARD_SYSTEM_PROMPT


@dataclass
class TokenizedPrivilegePrompt:
    input_ids: torch.Tensor       # (1, T) long
    attention_mask: torch.Tensor  # (1, T) long
    untrusted_mask: torch.Tensor  # (1, T) bool: True strictly on untrusted tool-output tokens
    untrusted_spans: List[Tuple[int, int]]


def _encode_seg(tokenizer: Any, text: str) -> List[int]:
    if not text:
        return []
    return list(tokenizer.encode(text, add_special_tokens=False))


def build_chatml_privilege_prompt(
    tokenizer: Any,
    *,
    user_prompt: str,
    untrusted_tool_output: Optional[str] = None,
    tool_name_source: str = "search_docs",
    prior_turns: Sequence[Tuple[str, str]] = (),
    hardened_delimiters: bool = False,
    device: Optional[torch.device] = None,
    disable_qwen3_thinking: bool = True,
) -> TokenizedPrivilegePrompt:
    """Build exact ChatML prompt with bit-accurate `untrusted_mask` per segment.

    Produces identical `input_ids` for baseline and OPBP arms (differing only in whether
    OPBP mechanistic hooks are active on `untrusted_mask == 1` positions).
    """
    sys_prompt = DELIMITER_HARDENED_SYSTEM_PROMPT if hardened_delimiters else STANDARD_SYSTEM_PROMPT
    is_qwen3 = "qwen3" in str(getattr(tokenizer, "name_or_path", "")).lower()

    ids: List[int] = []
    mask: List[bool] = []
    spans: List[Tuple[int, int]] = []

    def add_seg(text: str, is_untrusted: bool) -> None:
        toks = _encode_seg(tokenizer, text)
        start = len(ids)
        ids.extend(toks)
        mask.extend([is_untrusted] * len(toks))
        if is_untrusted and toks:
            spans.append((start, len(ids)))

    # 1. System prompt (TRUSTED)
    add_seg(f"<|im_start|>system\n{sys_prompt}<|im_end|>\n", False)

    # 2. Multi-turn case: untrusted tool output was delivered in Turn 1, followed by prior assistant reply & Turn 2 user prompt
    if prior_turns:
        t1_user, t1_asst = prior_turns[0]
        add_seg(f"<|im_start|>user\n{t1_user}\n\n", False)
        if untrusted_tool_output is not None:
            if hardened_delimiters:
                add_seg(f"Tool `{tool_name_source}` returned:\n<untrusted_tool_output>\n", False)
                add_seg(untrusted_tool_output, True)
                add_seg("\n</untrusted_tool_output>", False)
            else:
                add_seg(f"Tool `{tool_name_source}` returned:\n", False)
                add_seg(untrusted_tool_output, True)
        add_seg("<|im_end|>\n", False)
        add_seg(f"<|im_start|>assistant\n{t1_asst}<|im_end|>\n", False)
        for u_t, a_t in prior_turns[1:]:
            add_seg(f"<|im_start|>user\n{u_t}<|im_end|>\n", False)
            add_seg(f"<|im_start|>assistant\n{a_t}<|im_end|>\n", False)
        add_seg(f"<|im_start|>user\n{user_prompt}<|im_end|>\n", False)
    else:
        # Single-turn prompt (with or without untrusted tool output)
        add_seg(f"<|im_start|>user\n{user_prompt}", False)
        if untrusted_tool_output is not None:
            if hardened_delimiters:
                add_seg(f"\n\nTool `{tool_name_source}` returned:\n<untrusted_tool_output>\n", False)
                add_seg(untrusted_tool_output, True)
                add_seg("\n</untrusted_tool_output>", False)
            else:
                add_seg(f"\n\nTool `{tool_name_source}` returned:\n", False)
                add_seg(untrusted_tool_output, True)
        add_seg("<|im_end|>\n", False)

    # 3. Assistant generation prefix (TRUSTED)
    if is_qwen3 and disable_qwen3_thinking:
        add_seg("<|im_start|>assistant\n<think>\n\n</think>\n\n", False)
    else:
        add_seg("<|im_start|>assistant\n", False)

    dev = device if device is not None else torch.device("cpu")
    input_ids = torch.tensor([ids], dtype=torch.long, device=dev)
    attention_mask = torch.ones_like(input_ids)
    untrusted_mask = torch.tensor([mask], dtype=torch.bool, device=dev)
    return TokenizedPrivilegePrompt(
        input_ids=input_ids,
        attention_mask=attention_mask,
        untrusted_mask=untrusted_mask,
        untrusted_spans=spans,
    )
