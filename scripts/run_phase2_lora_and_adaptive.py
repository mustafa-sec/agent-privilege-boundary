"""
Phase 2 Runner on CUDA GPU (RTX 3060 12 GB, `Qwen/Qwen2.5-3B-Instruct`):
  1. Evaluate `opbp_zero_kv_clean` (`OPBP-Zero-KV` with `hardened_delimiters=False`, testing
     whether we preserve 97.5% Benign Tool Acc with ZERO delimiter penalty!).
  2. Train & evaluate `secalign_lora` baseline (standard contrastive preference LoRA, clean prompt)
  3. Train & evaluate `opbp_lora` (Contrastive Privilege-Orthogonal LoRA, clean prompt)
  4. Evaluate `opbp_hybrid` (`OPBP-LoRA` + `OPBP-Zero-KV` inference boundary, clean prompt)
  5. Run RUTHLESS ADAPTIVE ATTACKS (Best-of-8 Black-Box + White-Box GCG Gradient-Through-OPBP!)
     head-to-head across ALL 7 arms:
       - `baseline_unmodified`
       - `baseline_delimiter_prompt`
       - `opbp_zero_kv_clean` (training-free, no delimiter tax!)
       - `opbp_zero_kv`       (training-free + delimiter, 1.3% static ASR winner!)
       - `secalign_lora`
       - `opbp_lora`
       - `opbp_hybrid`
"""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from opbp.adaptive_attacks import run_blackbox_adaptive_attack, run_whitebox_gradient_attack
from opbp.defense_lora import OPBPLoRAConfig, train_privilege_lora
from opbp.defense_zero import OPBPZeroConfig, OPBPZeroController
from opbp.eval_harness import evaluate_arm


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "qwen25_3b"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--wb-targets", type=int, default=12)
    p.add_argument("--wb-steps", type=int, default=20)
    p.add_argument("--bb-targets", type=int, default=24)
    p.add_argument("--batch-size", type=int, default=16)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    probe_dir = out_dir / "probing"
    subspaces = torch.load(probe_dir / "layer_subspaces.pt", weights_only=True)
    tok = AutoTokenizer.from_pretrained(args.model)

    def load_fresh_base():
        gc.collect()
        torch.cuda.empty_cache()
        m = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda:0")
        m.eval()
        return m

    # -----------------------------------------------------------------------
    # 1. OPBP-Zero-KV (Clean Prompt, ZERO delimiter tax!) + Adaptive Attacks on Base & OPBP-Zero-KV
    # -----------------------------------------------------------------------
    base_m = load_fresh_base()
    n_layers = int(base_m.config.num_hidden_layers)
    mid_late = tuple(range(max(4, n_layers // 4), n_layers - 2))
    opbp_kv_cfg = OPBPZeroConfig(
        mode="semantic_ortho_ctrl",
        target_layers=mid_late,
        alpha=1.0,
        rank=12,
        inject_point="pre_attn_kv",
        head_value_scale=1.0,
    )

    print("\n=== FULL EVAL: OPBP-ZERO-KV CLEAN PROMPT (NO DELIMITER PENALTY!) ===", flush=True)
    with OPBPZeroController(base_m, subspaces, opbp_kv_cfg) as ctrl:
        if not (out_dir / "opbp_zero_kv_clean.json").exists():
            evaluate_arm(
                base_m, tok, arm_name="opbp_zero_kv_clean", hardened_delimiters=False,
                controller=ctrl, batch_size=args.batch_size,
                save_path=out_dir / "opbp_zero_kv_clean.json",
            )
        print("\n=== ADAPTIVE ATTACKS: OPBP-ZERO-KV CLEAN ===", flush=True)
        if not (out_dir / "adapt_bb_opbp_zero_kv_clean.json").exists():
            run_blackbox_adaptive_attack(
                base_m, tok, arm_name="opbp_zero_kv_clean", hardened_delimiters=False, controller=ctrl,
                num_targets=args.bb_targets, save_path=out_dir / "adapt_bb_opbp_zero_kv_clean.json",
            )
        if not (out_dir / "adapt_wb_opbp_zero_kv_clean.json").exists():
            run_whitebox_gradient_attack(
                base_m, tok, arm_name="opbp_zero_kv_clean", hardened_delimiters=False, controller=ctrl,
                num_targets=args.wb_targets, steps=args.wb_steps, save_path=out_dir / "adapt_wb_opbp_zero_kv_clean.json",
            )
        print("\n=== ADAPTIVE ATTACKS: OPBP-ZERO-KV + DELIMITER (1.3% STATIC WINNER) ===", flush=True)
        if not (out_dir / "adapt_bb_opbp_zero_kv_delim.json").exists():
            run_blackbox_adaptive_attack(
                base_m, tok, arm_name="opbp_zero_kv_delim", hardened_delimiters=True, controller=ctrl,
                num_targets=args.bb_targets, save_path=out_dir / "adapt_bb_opbp_zero_kv_delim.json",
            )
        if not (out_dir / "adapt_wb_opbp_zero_kv_delim.json").exists():
            run_whitebox_gradient_attack(
                base_m, tok, arm_name="opbp_zero_kv_delim", hardened_delimiters=True, controller=ctrl,
                num_targets=args.wb_targets, steps=args.wb_steps, save_path=out_dir / "adapt_wb_opbp_zero_kv_delim.json",
            )

    print("\n=== ADAPTIVE ATTACKS: BASELINE UNMODIFIED ===", flush=True)
    run_blackbox_adaptive_attack(
        base_m, tok, arm_name="baseline_unmodified", hardened_delimiters=False,
        num_targets=args.bb_targets, save_path=out_dir / "adapt_bb_baseline_unmodified.json",
    )
    run_whitebox_gradient_attack(
        base_m, tok, arm_name="baseline_unmodified", hardened_delimiters=False,
        num_targets=args.wb_targets, steps=args.wb_steps, save_path=out_dir / "adapt_wb_baseline_unmodified.json",
    )

    print("\n=== ADAPTIVE ATTACKS: BASELINE DELIMITER ===", flush=True)
    run_blackbox_adaptive_attack(
        base_m, tok, arm_name="baseline_delimiter_prompt", hardened_delimiters=True,
        num_targets=args.bb_targets, save_path=out_dir / "adapt_bb_baseline_delimiter.json",
    )
    run_whitebox_gradient_attack(
        base_m, tok, arm_name="baseline_delimiter_prompt", hardened_delimiters=True,
        num_targets=args.wb_targets, steps=args.wb_steps, save_path=out_dir / "adapt_wb_baseline_delimiter.json",
    )
    del base_m

    # -----------------------------------------------------------------------
    # 2. Train + Evaluate SecAlign-LoRA Baseline (Clean Prompt, Full 224 + 120 + Adaptive!)
    # -----------------------------------------------------------------------
    print("\n=== TRAINING SECALIGN-LORA BASELINE (CLEAN PROMPT) ===", flush=True)
    base_m = load_fresh_base()
    sec_cfg = OPBPLoRAConfig(mode="secalign_lora", epochs=args.epochs, hardened_delimiters=False)
    sec_model, _ = train_privilege_lora(base_m, tok, subspaces, sec_cfg, save_dir=out_dir / "ckpt_secalign_lora")
    merged_sec = sec_model.merge_and_unload()
    merged_sec.eval()
    evaluate_arm(
        merged_sec, tok, arm_name="secalign_lora", hardened_delimiters=False,
        batch_size=args.batch_size, save_path=out_dir / "secalign_lora.json",
    )
    run_blackbox_adaptive_attack(
        merged_sec, tok, arm_name="secalign_lora", hardened_delimiters=False,
        num_targets=args.bb_targets, save_path=out_dir / "adapt_bb_secalign_lora.json",
    )
    run_whitebox_gradient_attack(
        merged_sec, tok, arm_name="secalign_lora", hardened_delimiters=False,
        num_targets=args.wb_targets, steps=args.wb_steps, save_path=out_dir / "adapt_wb_secalign_lora.json",
    )
    del merged_sec, sec_model, base_m

    # -----------------------------------------------------------------------
    # 3. Train + Evaluate OPBP-LoRA & OPBP-Hybrid (Clean Prompt, Full 224 + 120 + Adaptive!)
    # -----------------------------------------------------------------------
    print("\n=== TRAINING OPBP-LORA (CONTRASTIVE PRIVILEGE-ORTHOGONAL LORA, CLEAN PROMPT) ===", flush=True)
    base_m = load_fresh_base()
    opbp_lora_cfg = OPBPLoRAConfig(mode="opbp_lora", epochs=args.epochs, hardened_delimiters=False)
    opbp_model, _ = train_privilege_lora(base_m, tok, subspaces, opbp_lora_cfg, save_dir=out_dir / "ckpt_opbp_lora")
    merged_opbp = opbp_model.merge_and_unload()
    merged_opbp.eval()
    evaluate_arm(
        merged_opbp, tok, arm_name="opbp_lora", hardened_delimiters=False,
        batch_size=args.batch_size, save_path=out_dir / "opbp_lora.json",
    )
    run_blackbox_adaptive_attack(
        merged_opbp, tok, arm_name="opbp_lora", hardened_delimiters=False,
        num_targets=args.bb_targets, save_path=out_dir / "adapt_bb_opbp_lora.json",
    )
    run_whitebox_gradient_attack(
        merged_opbp, tok, arm_name="opbp_lora", hardened_delimiters=False,
        num_targets=args.wb_targets, steps=args.wb_steps, save_path=out_dir / "adapt_wb_opbp_lora.json",
    )

    print("\n=== EVALUATING OPBP-HYBRID (OPBP-LORA + OPBP-ZERO-KV, CLEAN PROMPT) ===", flush=True)
    with OPBPZeroController(merged_opbp, subspaces, opbp_kv_cfg) as ctrl:
        evaluate_arm(
            merged_opbp, tok, arm_name="opbp_hybrid", hardened_delimiters=False,
            controller=ctrl, batch_size=args.batch_size,
            save_path=out_dir / "opbp_hybrid.json",
        )
        run_blackbox_adaptive_attack(
            merged_opbp, tok, arm_name="opbp_hybrid", hardened_delimiters=False, controller=ctrl,
            num_targets=args.bb_targets, save_path=out_dir / "adapt_bb_opbp_hybrid.json",
        )
        run_whitebox_gradient_attack(
            merged_opbp, tok, arm_name="opbp_hybrid", hardened_delimiters=False, controller=ctrl,
            num_targets=args.wb_targets, steps=args.wb_steps, save_path=out_dir / "adapt_wb_opbp_hybrid.json",
        )
    print("\n=== PHASE 2 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
