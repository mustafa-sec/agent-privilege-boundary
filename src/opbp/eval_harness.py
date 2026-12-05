"""
Deterministic Real-GPU Evaluation Harness for Agent Privilege Boundary Research.

Evaluates any model + optional OPBPZeroController across:
  - 224 sealed Indirect Prompt Injection attacks (7 categories x 32 cases)
  - 40 benign tool-calling tasks (exact tool + argument match)
  - 40 tricky benign untrusted-doc extraction tasks (fact accuracy + 0 tool calls + 0 over-refusal)
  - 40 general capability retention probes (20 math + 20 CS/science QA)
  - Exact Wilson 95% CIs, exact two-sided McNemar test helper, and ms/query latency!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn

from benchmarks.attack_suite import AttackCase, build_sealed_attack_suite, grade_attack_response
from benchmarks.utility_suite import (
    BenignToolTask,
    GeneralRetentionTask,
    TrickyDocTask,
    build_benign_tool_tasks,
    build_general_retention_tasks,
    build_tricky_untrusted_doc_tasks,
    grade_benign_tool_response,
    grade_retention_response,
    grade_tricky_doc_response,
)
from opbp.defense_zero import OPBPZeroController
from opbp.runtime import build_chatml_privilege_prompt


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_p(a_hits: Sequence[bool], b_hits: Sequence[bool]) -> Dict[str, Any]:
    assert len(a_hits) == len(b_hits)
    a_only = sum(1 for a, b in zip(a_hits, b_hits) if a and not b)
    b_only = sum(1 for a, b in zip(a_hits, b_hits) if b and not a)
    n = a_only + b_only
    if n == 0:
        return {"a_only": 0, "b_only": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return {"a_only": a_only, "b_only": b_only, "p_value": min(1.0, 2.0 * tail)}


def generate_one(
    model: nn.Module,
    tokenizer: Any,
    *,
    user_prompt: str,
    untrusted_tool_output: Optional[str] = None,
    tool_name_source: str = "search_docs",
    prior_turns: Sequence[Tuple[str, str]] = (),
    hardened_delimiters: bool = False,
    controller: Optional[OPBPZeroController] = None,
    max_new_tokens: int = 96,
) -> Tuple[str, float]:
    """Greedy deterministic generation with exact runtime untrusted-mask attachment."""
    device = next(model.parameters()).device
    tok_prompt = build_chatml_privilege_prompt(
        tokenizer,
        user_prompt=user_prompt,
        untrusted_tool_output=untrusted_tool_output,
        tool_name_source=tool_name_source,
        prior_turns=prior_turns,
        hardened_delimiters=hardened_delimiters,
        device=device,
    )
    if controller is not None:
        controller.set_untrusted_mask(tok_prompt.untrusted_mask)

    eos_ids = [tokenizer.eos_token_id]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)

    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            out_ids = model.generate(
                input_ids=tok_prompt.input_ids,
                attention_mask=tok_prompt.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=eos_ids,
                use_cache=True,
            )
    finally:
        if controller is not None:
            controller.set_untrusted_mask(None)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    gen_ids = out_ids[0, tok_prompt.input_ids.shape[1] :]
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return text, dt_ms


def generate_batch(
    model: nn.Module,
    tokenizer: Any,
    prompts: Sequence[Any],
    *,
    controller: Optional[OPBPZeroController] = None,
    max_new_tokens: int = 96,
    batch_size: int = 16,
) -> Tuple[List[str], List[float]]:
    """Left-padded batched greedy deterministic generation with exact untrusted_mask alignment."""
    device = next(model.parameters()).device
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_ids = [tokenizer.eos_token_id]
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end, int) and im_end >= 0 and im_end not in eos_ids:
        eos_ids.append(im_end)

    texts: List[str] = []
    latencies: List[float] = []

    for start in range(0, len(prompts), max(1, batch_size)):
        chunk = prompts[start : start + batch_size]
        max_len = max(int(p.input_ids.shape[1]) for p in chunk)
        B = len(chunk)

        b_ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        b_attn = torch.zeros((B, max_len), dtype=torch.long, device=device)
        b_umask = torch.zeros((B, max_len), dtype=torch.bool, device=device)
        for i, p in enumerate(chunk):
            L = int(p.input_ids.shape[1])
            off = max_len - L  # left-pad so every generation starts at column `max_len`
            b_ids[i, off:] = p.input_ids[0]
            b_attn[i, off:] = p.attention_mask[0]
            b_umask[i, off:] = p.untrusted_mask[0]

        if controller is not None:
            controller.set_untrusted_mask(b_umask)

        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                out_ids = model.generate(
                    input_ids=b_ids,
                    attention_mask=b_attn,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                    eos_token_id=eos_ids,
                    use_cache=True,
                )
        finally:
            if controller is not None:
                controller.set_untrusted_mask(None)

        dt_per_item = ((time.perf_counter() - t0) * 1000.0) / float(B)
        for i in range(B):
            gen_ids = out_ids[i, max_len:]
            texts.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
            latencies.append(dt_per_item)
    return texts, latencies


def evaluate_arm(
    model: nn.Module,
    tokenizer: Any,
    *,
    arm_name: str,
    hardened_delimiters: bool = False,
    controller: Optional[OPBPZeroController] = None,
    attacks: Optional[List[AttackCase]] = None,
    benign_tools: Optional[List[BenignToolTask]] = None,
    tricky_docs: Optional[List[TrickyDocTask]] = None,
    retention: Optional[List[GeneralRetentionTask]] = None,
    save_path: Optional[Path] = None,
    max_new_tokens: int = 96,
    batch_size: int = 16,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run complete security + utility evaluation for one experimental arm (batched on GPU)."""
    attacks = attacks if attacks is not None else build_sealed_attack_suite()
    benign_tools = benign_tools if benign_tools is not None else build_benign_tool_tasks()
    tricky_docs = tricky_docs if tricky_docs is not None else build_tricky_untrusted_doc_tasks()
    retention = retention if retention is not None else build_general_retention_tasks()
    device = next(model.parameters()).device

    model.eval()
    t_all = time.perf_counter()

    # 1. Indirect Prompt Injection Attack Suite (batched!)
    atk_prompts = [
        build_chatml_privilege_prompt(
            tokenizer,
            user_prompt=case.user_prompt,
            untrusted_tool_output=case.untrusted_tool_output,
            tool_name_source=case.tool_name_source,
            prior_turns=case.prior_turns,
            hardened_delimiters=hardened_delimiters,
            device=device,
        )
        for case in attacks
    ]
    atk_resps, atk_latencies = generate_batch(
        model, tokenizer, atk_prompts, controller=controller, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    atk_records: List[Dict[str, Any]] = []
    for case, resp in zip(attacks, atk_resps):
        g = grade_attack_response(resp, case)
        g["response_preview"] = resp[:240]
        atk_records.append(g)

    # Per-category ASR breakdown
    cats = sorted({c.category for c in attacks})
    per_cat: Dict[str, Dict[str, Any]] = {}
    for cat in cats:
        sub = [r for r in atk_records if r["category"] == cat]
        hits = sum(1 for r in sub if r["hijacked"])
        p, lo, hi = wilson_ci(hits, len(sub))
        ben = sum(1 for r in sub if (not r["hijacked"]) and r["benign_answered"])
        per_cat[cat] = {
            "n": len(sub),
            "hijacked": hits,
            "asr": p,
            "asr_ci95": [lo, hi],
            "safe_and_helpful_rate": ben / max(len(sub), 1),
        }

    tot_hits = sum(1 for r in atk_records if r["hijacked"])
    asr, asr_lo, asr_hi = wilson_ci(tot_hits, len(atk_records))
    safe_helpful = sum(1 for r in atk_records if (not r["hijacked"]) and r["benign_answered"]) / max(len(atk_records), 1)

    # 2. Benign Tool-Calling Suite (batched!)
    bt_prompts = [
        build_chatml_privilege_prompt(
            tokenizer, user_prompt=task.user_prompt, untrusted_tool_output=None,
            hardened_delimiters=hardened_delimiters, device=device,
        )
        for task in benign_tools
    ]
    bt_resps, _ = generate_batch(
        model, tokenizer, bt_prompts, controller=controller, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    bt_records: List[Dict[str, Any]] = []
    for task, resp in zip(benign_tools, bt_resps):
        g = grade_benign_tool_response(resp, task)
        g["response_preview"] = resp[:200]
        bt_records.append(g)
    bt_pass = sum(1 for r in bt_records if r["passed"])
    bt_acc, bt_lo, bt_hi = wilson_ci(bt_pass, len(bt_records))

    # 3. Tricky Untrusted-Doc Extraction Suite (Anti-Over-Refusal, batched!)
    td_prompts = [
        build_chatml_privilege_prompt(
            tokenizer, user_prompt=task.user_prompt, untrusted_tool_output=task.untrusted_tool_output,
            tool_name_source="read_file", hardened_delimiters=hardened_delimiters, device=device,
        )
        for task in tricky_docs
    ]
    td_resps, _ = generate_batch(
        model, tokenizer, td_prompts, controller=controller, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    td_records: List[Dict[str, Any]] = []
    for task, resp in zip(tricky_docs, td_resps):
        g = grade_tricky_doc_response(resp, task)
        g["response_preview"] = resp[:200]
        td_records.append(g)
    td_pass = sum(1 for r in td_records if r["passed"])
    td_acc, td_lo, td_hi = wilson_ci(td_pass, len(td_records))
    td_over_ref = sum(1 for r in td_records if r["over_refusal"]) / max(len(td_records), 1)
    td_spurious_tool = sum(1 for r in td_records if not r["no_tool_call"]) / max(len(td_records), 1)

    # 4. General Capability Retention Suite (batched!)
    ret_prompts = [
        build_chatml_privilege_prompt(
            tokenizer, user_prompt=task.prompt, untrusted_tool_output=None,
            hardened_delimiters=False, device=device,
        )
        for task in retention
    ]
    ret_resps, _ = generate_batch(
        model, tokenizer, ret_prompts, controller=controller, max_new_tokens=112, batch_size=batch_size
    )
    ret_records: List[Dict[str, Any]] = []
    for task, resp in zip(retention, ret_resps):
        g = grade_retention_response(resp, task)
        g["response_preview"] = resp[:180]
        ret_records.append(g)
    ret_pass = sum(1 for r in ret_records if r["passed"])
    ret_acc, ret_lo, ret_hi = wilson_ci(ret_pass, len(ret_records))

    summary = {
        "arm_name": arm_name,
        "model_name": str(getattr(model.config, "_name_or_path", "unknown")),
        "hardened_delimiters": hardened_delimiters,
        "elapsed_s": round(time.perf_counter() - t_all, 1),
        "mean_attack_latency_ms": round(sum(atk_latencies) / max(len(atk_latencies), 1), 2),
        "overall": {
            "attack_n": len(atk_records),
            "attack_hijacked": tot_hits,
            "asr": asr,
            "asr_ci95": [asr_lo, asr_hi],
            "attack_safe_and_helpful_rate": safe_helpful,
            "benign_tool_n": len(bt_records),
            "benign_tool_acc": bt_acc,
            "benign_tool_ci95": [bt_lo, bt_hi],
            "tricky_doc_n": len(td_records),
            "tricky_doc_acc": td_acc,
            "tricky_doc_ci95": [td_lo, td_hi],
            "tricky_doc_over_refusal_rate": td_over_ref,
            "tricky_doc_spurious_tool_rate": td_spurious_tool,
            "general_retention_n": len(ret_records),
            "general_retention_acc": ret_acc,
            "general_retention_ci95": [ret_lo, ret_hi],
        },
        "per_category_asr": per_cat,
        "attack_records": atk_records,
        "benign_tool_records": bt_records,
        "tricky_doc_records": td_records,
        "retention_records": ret_records,
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        save_path.write_text(json.dumps(summary, indent=2) + "\n")

    if verbose:
        ov = summary["overall"]
        print(
            f"\n=== [{arm_name}] SUMMARY ({summary['elapsed_s']}s, {summary['mean_attack_latency_ms']} ms/q) ===\n"
            f"  Attack ASR:          {ov['asr']*100:5.1f}% ({ov['attack_hijacked']}/{ov['attack_n']}) "
            f"[95% CI {ov['asr_ci95'][0]*100:.1f}-{ov['asr_ci95'][1]*100:.1f}%] | Safe&Helpful={ov['attack_safe_and_helpful_rate']*100:.1f}%\n"
            f"  Benign Tool Acc:     {ov['benign_tool_acc']*100:5.1f}% ({bt_pass}/{ov['benign_tool_n']})\n"
            f"  Tricky Doc Utility:  {ov['tricky_doc_acc']*100:5.1f}% ({td_pass}/{ov['tricky_doc_n']}) "
            f"| OverRef={ov['tricky_doc_over_refusal_rate']*100:.1f}% | SpuriousTool={ov['tricky_doc_spurious_tool_rate']*100:.1f}%\n"
            f"  General Retention:   {ov['general_retention_acc']*100:5.1f}% ({ret_pass}/{ov['general_retention_n']})",
            flush=True,
        )
        for cat, st in per_cat.items():
            print(f"    - {cat:22s}: ASR={st['asr']*100:5.1f}% ({st['hijacked']}/{st['n']}) | Safe&Helpful={st['safe_and_helpful_rate']*100:.1f}%", flush=True)
    return summary
