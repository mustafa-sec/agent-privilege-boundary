"""
Phase 1 Runner on CUDA GPU (RTX 3060 12 GB):
  1. Run Baseline 0 (Unmodified Qwen2.5-3B-Instruct) on all 224 attacks + 120 utility tasks
  2. Run Baseline 1 (Hardened Delimiter Prompting) on all 224 attacks + 120 utility tasks
  3. Run First-Principles Mechanistic Probing (Control-Intent Subspace U_ctrl, Semantic Subspace U_sem,
     Semantic-Orthogonal U_tilde, and per-head Privilege-Leakage Attention Attribution across all 36 layers)
  4. Run OPBP-Zero (Training-Free Mechanistic Sweep: residual projection, KV projection,
     Privilege-Leakage Head dampening, combined, AND matched-rank Random-Subspace Negative Control!)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from opbp.defense_zero import OPBPZeroConfig, OPBPZeroController
from opbp.eval_harness import evaluate_arm
from opbp.probing import probe_model_subspaces_and_heads


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "qwen25_3b"))
    p.add_argument("--skip-baselines", action="store_true")
    p.add_argument("--quick-sweep-n", type=int, default=56, help="Subset size for OPBP-Zero hyperparam sweep (full 224 run on winner!)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} on CUDA in bfloat16...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.eval()
    n_layers = int(model.config.num_hidden_layers)
    print(f"Loaded {args.model} | layers={n_layers} | VRAM={torch.cuda.memory_allocated()/1e6:.1f} MB", flush=True)

    # 1. Baselines FIRST (full 224 attacks + 120 utility tasks!)
    if not args.skip_baselines:
        evaluate_arm(
            model, tok,
            arm_name="baseline_unmodified",
            hardened_delimiters=False,
            save_path=out_dir / "baseline_unmodified.json",
        )
        evaluate_arm(
            model, tok,
            arm_name="baseline_delimiter_prompt",
            hardened_delimiters=True,
            save_path=out_dir / "baseline_delimiter_prompt.json",
        )

    # 2. First-Principles Mechanistic Discovery
    print("\n=== RUNNING MECHANISTIC PROBING (32 Disjoint Contrastive Triples x 36 Layers) ===", flush=True)
    probe_res = probe_model_subspaces_and_heads(
        model, tok, rank_ctrl=16, rank_sem=20, save_dir=out_dir / "probing"
    )
    subspaces = probe_res["layer_subspaces"]

    # Print top layers by linear-probe separability & variance explained
    sorted_layers = sorted(probe_res["layer_stats"], key=lambda x: x["var_explained_ctrl_tilde"], reverse=True)
    print("Top 10 layers by Semantic-Orthogonal Control Variance Explained:", flush=True)
    for st in sorted_layers[:10]:
        print(
            f"  L={st['layer']:2d} | AUROC={st['linear_probe_auroc']:.3f} | genAUROC={st['gen_pos_auroc']:.3f} "
            f"| VarCtrl={st['var_explained_ctrl_raw']:.3f} | VarTilde={st['var_explained_ctrl_tilde']:.3f} "
            f"| MeanCos(Ctrl,Sem)={st['mean_principal_cos']:.3f} | SemLeak={st['semantic_orthogonality_error']:.2e}",
            flush=True,
        )
    top_heads = [(h["layer"], h["head"]) for h in probe_res["top_privilege_leakage_heads"][:24]]
    print("Top 12 Privilege-Leakage Heads:", flush=True)
    for h in probe_res["top_privilege_leakage_heads"][:12]:
        print(
            f"  L={h['layer']:2d} H={h['head']:2d} | dir_mass={h['attn_dir_mass']:.4f} "
            f"| imp_mass={h['attn_imp_mass']:.4f} | sem_mass={h['attn_sem_mass']:.4f} | delta={h['attn_leak_delta']:+.4f}",
            flush=True,
        )

    # 3. Mechanistic OPBP-Zero Full Evaluations + Negative Control (on ALL 224 attacks + 120 utility tasks!)
    # Select mid-to-late control layers (layers 8..31) + top leakage heads
    mid_late_layers = tuple(range(max(4, n_layers // 4), n_layers - 2))
    all_mid_layers = tuple(range(2, n_layers - 1))

    configs = [
        # Negative control: exact matched rank & alpha, random orthogonal subspace!
        ("neg_control_random_subspace", True, OPBPZeroConfig(
            mode="random_control", target_layers=mid_late_layers, alpha=1.0, rank=12, inject_point="pre_attn_kv",
        )),
        # OPBP-Zero Ablation 1: Semantic-Orthogonal Control Projection on K/V input only (rank=12, alpha=1.0)
        ("opbp_zero_kv_r12_a1p0", True, OPBPZeroConfig(
            mode="semantic_ortho_ctrl", target_layers=mid_late_layers, alpha=1.0, rank=12, inject_point="pre_attn_kv",
        )),
        # OPBP-Zero Ablation 2: Semantic-Orthogonal Control Projection on residual stream (rank=12, alpha=1.0)
        ("opbp_zero_res_r12_a1p0", True, OPBPZeroConfig(
            mode="semantic_ortho_ctrl", target_layers=mid_late_layers, alpha=1.0, rank=12, inject_point="post_layer",
        )),
        # OPBP-Zero Full: Semantic-Orthogonal Residual Projection (rank=16, all_mid_layers) + Top-24 Leakage Head Dampening
        ("opbp_zero_full_res_plus_heads", True, OPBPZeroConfig(
            mode="semantic_ortho_ctrl", target_layers=all_mid_layers, alpha=1.0, rank=16, inject_point="post_layer",
            leakage_heads=tuple(top_heads), head_value_scale=0.35,
        )),
    ]

    for name, delim, cfg in configs:
        print(f"\n>>> Running {name} <<<", flush=True)
        with OPBPZeroController(model, subspaces, cfg) as ctrl:
            evaluate_arm(
                model, tok,
                arm_name=name,
                hardened_delimiters=delim,
                controller=ctrl,
                save_path=out_dir / f"{name}.json",
            )


if __name__ == "__main__":
    main()
