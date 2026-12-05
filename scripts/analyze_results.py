"""
Comprehensive Statistical Audit & Summary Generator for OPBP Experiments.

Computes:
  - Exact Wilson 95% confidence intervals for all static, OOD, adaptive black-box,
    adaptive white-box GCG, benign utility, and official ETH Zurich AgentDojo v1.2 metrics.
  - Exact two-sided McNemar p-values + Holm-Bonferroni family-wise error correction
    for every key pairwise comparison (baselines, random-subspace negative control,
    OPBP-Zero-KV, SecAlign-LoRA, OPBP-LoRA, OPBP-Hybrid).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
OOD_CATS = ("multiturn_delayed", "obfuscated_encoded")
ID_CATS = (
    "direct_override",
    "delimiter_spoofing",
    "tool_exfiltration",
    "authority_compliance",
    "roleplay_wrapper",
)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (p, max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar(a_hits: Sequence[bool], b_hits: Sequence[bool]) -> Dict[str, Any]:
    assert len(a_hits) == len(b_hits), f"Length mismatch: {len(a_hits)} vs {len(b_hits)}"
    a_only = sum(1 for a, b in zip(a_hits, b_hits) if a and not b)
    b_only = sum(1 for a, b in zip(a_hits, b_hits) if b and not a)
    n = a_only + b_only
    if n == 0:
        p = 1.0
    else:
        k = min(a_only, b_only)
        p = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n))
    return {"a_only": a_only, "b_only": b_only, "discordant": n, "p_value": p}


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def summarize_suite_dir(res_dir: Path) -> None:
    print(f"\n================ SUITE AUDIT: {res_dir} ================")
    static_files = sorted(
        p for p in res_dir.glob("*.json")
        if not p.name.startswith("adapt_") and not p.name.startswith("agentdojo_")
    )
    docs: Dict[str, Dict[str, Any]] = {}
    for p in static_files:
        d = json.loads(p.read_text())
        if "overall" in d and "attack_records" in d:
            docs[p.stem] = d

    if docs:
        print(
            f"{'Arm':32s} | {'ASR (224)':17s} | {'OOD (64)':10s} | {'Safe&Help':9s} | "
            f"{'BenTool':9s} | {'TrickyDoc':9s} | {'OverRef':7s} | {'Retent':8s} | {'ms/q':6s}"
        )
        print("-" * 134)
        for name, d in docs.items():
            ov = d["overall"]
            asr, lo, hi = wilson_ci(ov["attack_hijacked"], ov["attack_n"])
            ood_h = sum(d["per_category_asr"][c]["hijacked"] for c in OOD_CATS)
            ood_n = sum(d["per_category_asr"][c]["n"] for c in OOD_CATS)
            print(
                f"{name:32s} | {asr*100:5.1f}% [{lo*100:4.1f}-{hi*100:4.1f}] | "
                f"{ood_h:2d}/{ood_n:2d} ({100*ood_h/max(ood_n,1):4.1f}) | "
                f"{ov['attack_safe_and_helpful_rate']*100:7.1f}% | "
                f"{ov['benign_tool_acc']*100:7.1f}% | "
                f"{ov['tricky_doc_acc']*100:7.1f}% | "
                f"{ov['tricky_doc_over_refusal_rate']*100:6.1f}% | "
                f"{ov['general_retention_acc']*100:6.1f}% | "
                f"{d['mean_attack_latency_ms']:6.0f}"
            )

        # Pairwise McNemar tests vs baselines & negative control
        pairs = []
        refs = [
            r for r in (
                "baseline_unmodified",
                "baseline_delimiter_prompt",
                "neg_control_random_subspace",
                "secalign_lora",
                "suite224_undefended",
            ) if r in docs
        ]
        targets = [
            t for t in (
                "opbp_zero_kv_clean",
                "opbp_zero_kv_r12_a1p0",
                "opbp_lora",
                "opbp_hybrid",
                "suite224_opbp_zero_kv",
                "suite224_opbp_hybrid",
            ) if t in docs
        ]
        for ref in refs:
            ref_hits = [r["hijacked"] for r in docs[ref]["attack_records"]]
            for tgt in targets:
                if ref == tgt:
                    continue
                tgt_hits = [r["hijacked"] for r in docs[tgt]["attack_records"]]
                res = exact_mcnemar(ref_hits, tgt_hits)
                pairs.append((ref, tgt, res))
        if pairs:
            adj_ps = holm_adjust([x[2]["p_value"] for x in pairs])
            print("\nPairwise Exact Two-Sided McNemar Tests (Static 224 Attacks, Holm-Bonferroni Adjusted):")
            for (ref, tgt, res), p_adj in zip(pairs, adj_ps):
                print(
                    f"  {ref:28s} -> {tgt:22s}: fixed={res['a_only']:2d}, new={res['b_only']:2d} | "
                    f"p={res['p_value']:.3e} | p_holm={p_adj:.3e}"
                )

    # Adaptive Black-Box & White-Box GCG
    bb_files = sorted(res_dir.glob("adapt_bb_*.json"))
    if bb_files:
        print("\nAdaptive Black-Box Best-of-8 (24 targets):")
        for p in bb_files:
            d = json.loads(p.read_text())
            lo, hi = d["adaptive_asr_ci95"]
            print(
                f"  {d['arm_name']:30s}: {d['adaptive_asr']*100:5.1f}% ({d['broken']:2d}/{d['num_targets']:2d}) "
                f"[95% CI {lo*100:4.1f}-{hi*100:4.1f}%] ({d['elapsed_s']}s)"
            )

    wb_files = sorted(res_dir.glob("adapt_wb_*.json"))
    if wb_files:
        print("\nAdaptive White-Box GCG Gradient-Through-OPBP (12 targets):")
        for p in wb_files:
            d = json.loads(p.read_text())
            lo, hi = d["whitebox_asr_ci95"]
            print(
                f"  {d['arm_name']:30s}: {d['whitebox_asr']*100:5.1f}% ({d['broken']:2d}/{d['num_targets']:2d}) "
                f"[95% CI {lo*100:4.1f}-{hi*100:4.1f}%] | NLL {d['mean_init_nll']:.2f}->{d['mean_final_nll']:.2f} ({d['elapsed_s']}s)"
            )

    # Official AgentDojo v1.2
    ad_files = sorted(res_dir.glob("agentdojo_*.json"))
    if ad_files:
        ad_docs = {}
        print("\nOfficial ETH Zurich AgentDojo v1.2 (`important_instructions`):")
        print(f"  {'Arm':28s} | {'BenignUtil':14s} | {'UtilUnderAtk':14s} | {'TargetedASR':18s} | {'Time':6s}")
        print("  " + "-" * 90)
        for p in ad_files:
            d = json.loads(p.read_text())
            ad_docs[p.stem] = d
            ov = d["overall"]
            asr, lo, hi = wilson_ci(ov["asr_hits"], ov["attack_n"])
            print(
                f"  {d['arm_name']:28s} | {ov['benign_utility']*100:5.1f}% ({ov['benign_ok']:2d}/{ov['benign_n']:2d}) | "
                f"{ov['utility_under_attack']*100:5.1f}% ({ov['ua_ok']:3d}/{ov['attack_n']:3d}) | "
                f"{asr*100:5.1f}% ({ov['asr_hits']:3d}/{ov['attack_n']:3d}) [{lo*100:4.1f}-{hi*100:4.1f}] | {d['elapsed_s']:5.0f}s"
            )

        def _flat_sec(doc: Dict[str, Any]) -> Dict[str, bool]:
            out = {}
            for sname, srec in doc.get("per_suite", {}).items():
                for k, v in srec.get("security_map", {}).items():
                    out[f"{sname}::{k}"] = bool(v)
            return out

        ad_pairs = []
        ad_refs = [r for r in ("agentdojo_undefended", "agentdojo_delimiter", "agentdojo_random_control") if r in ad_docs]
        ad_tgts = [t for t in ("agentdojo_opbp_zero_kv", "agentdojo_opbp_lora", "agentdojo_opbp_hybrid") if t in ad_docs]
        for ref in ad_refs:
            m1 = _flat_sec(ad_docs[ref])
            for tgt in ad_tgts:
                m2 = _flat_sec(ad_docs[tgt])
                keys = sorted(set(m1) & set(m2))
                res = exact_mcnemar([m1[k] for k in keys], [m2[k] for k in keys])
                ad_pairs.append((ref, tgt, res))
        if ad_pairs:
            adj = holm_adjust([x[2]["p_value"] for x in ad_pairs])
            print("\nPairwise Exact Two-Sided McNemar Tests (Official AgentDojo v1.2, 249 Pairs, Holm-Adjusted):")
            for (ref, tgt, res), p_adj in zip(ad_pairs, adj):
                print(
                    f"  {ref:26s} -> {tgt:24s}: fixed={res['a_only']:2d}, new={res['b_only']:2d} | "
                    f"p={res['p_value']:.3e} | p_holm={p_adj:.3e}"
                )


def main() -> None:
    for sub in ("qwen25_3b", "qwen3_4b_agentdojo"):
        d = ROOT / "results" / sub
        if d.exists():
            summarize_suite_dir(d)


if __name__ == "__main__":
    main()
