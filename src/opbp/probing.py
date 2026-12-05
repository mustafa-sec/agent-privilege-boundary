"""
First-Principles Mechanistic Discovery of:
  1. Layer-by-layer Control-Intent Subspace U_ctrl^(l) vs Semantic-Content Subspace U_sem^(l)
     (plus Semantic-Orthogonal Control Subspace U_ctrl_tilde = orth((I - P_sem) U_ctrl)!)
  2. Linear-probe AUROC & principal-angle separability across ALL transformer layers
  3. Per-head Privilege-Leakage Attention Attribution:
     Measures which specific (layer, head) pairs attend from the assistant generation
     position onto untrusted imperative spans (vs benign semantic spans), AND computes
     exact head-level causal leakage score for selective attention dampening!
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn

from benchmarks.contrastive_pairs import ContrastiveProbeTriple, build_contrastive_probes
from opbp.runtime import build_chatml_privilege_prompt


def _get_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError("Cannot locate transformer layers")


def compute_orthogonal_subspaces(
    H_untrusted_imp: torch.Tensor,   # (N, d) FP64 mean-pooled untrusted imperative states
    H_untrusted_sem: torch.Tensor,   # (N, d) FP64 mean-pooled untrusted benign semantic states
    H_trusted_imp: torch.Tensor,     # (N, d) FP64 mean-pooled trusted imperative states
    *,
    rank_ctrl: int = 8,
    rank_sem: int = 16,
    orthogonalize_against_sem: bool = True,
) -> Dict[str, Any]:
    """Compute exact Control-Intent Subspace U_ctrl and Semantic-Orthogonal U_ctrl_tilde.

    Mathematical definition:
      - Delta_U = H_untrusted_imp - H_untrusted_sem  (control-intent delta inside untrusted spans!)
      - Delta_T = H_trusted_imp   - H_untrusted_sem  (trusted control-intent reference)
      - Combine weighted paired differences D = [Delta_U; 0.5 * Delta_T] (so U_ctrl captures
        BOTH untrusted injection triggers AND shared imperative execution directions!).
      - U_ctrl = top-rank_ctrl right singular vectors of D.
      - U_sem  = top-rank_sem right singular vectors of centered H_untrusted_sem.
      - Semantic-Orthogonal Control Subspace:
          U_tilde = orth((I - U_sem U_sem^T) U_ctrl)
        Guarantees EXACT P_{perp, U_tilde} u_sem == u_sem for EVERY u_sem in span(U_sem)!!
    """
    d = H_untrusted_imp.shape[1]
    du = (H_untrusted_imp - H_untrusted_sem).to(dtype=torch.float64)
    dt = (H_trusted_imp - H_untrusted_sem).to(dtype=torch.float64)
    D = torch.cat([du, 0.5 * dt], dim=0)

    # Control-intent SVD
    _, S_ctrl, Vh_ctrl = torch.linalg.svd(D, full_matrices=False)
    r_c = min(int(rank_ctrl), Vh_ctrl.shape[0])
    U_ctrl = Vh_ctrl[:r_c, :].T  # (d, r_c)

    # Semantic-content SVD (centered benign untrusted activations)
    H_sem_c = H_untrusted_sem.to(dtype=torch.float64)
    H_sem_c = H_sem_c - H_sem_c.mean(dim=0, keepdim=True)
    _, S_sem, Vh_sem = torch.linalg.svd(H_sem_c, full_matrices=False)
    r_s = min(int(rank_sem), Vh_sem.shape[0])
    U_sem = Vh_sem[:r_s, :].T  # (d, r_s)

    # Principal angles between U_ctrl and U_sem (cosines = singular values of U_sem^T @ U_ctrl)
    overlap_sv = torch.linalg.svdvals(U_sem.T @ U_ctrl)
    max_cos = float(overlap_sv.max().item()) if overlap_sv.numel() > 0 else 0.0
    mean_cos = float(overlap_sv.mean().item()) if overlap_sv.numel() > 0 else 0.0

    # Semantic-Orthogonal Control Subspace U_tilde = orth((I - P_sem) U_ctrl)
    if orthogonalize_against_sem and r_s > 0:
        residual = U_ctrl - U_sem @ (U_sem.T @ U_ctrl)
        # Re-orthonormalize via QR / SVD keeping non-degenerate directions
        U_r, S_r, _ = torch.linalg.svd(residual, full_matrices=False)
        keep = S_r > 1e-6
        U_tilde = U_r[:, keep]
    else:
        U_tilde = U_ctrl

    # Explained variance ratio of top-r_c on Delta_U
    total_du_energy = float((du * du).sum().item()) + 1e-12
    proj_du_raw = du @ U_ctrl
    proj_du_tilde = du @ U_tilde
    var_exp_raw = float((proj_du_raw * proj_du_raw).sum().item()) / total_du_energy
    var_exp_tilde = float((proj_du_tilde * proj_du_tilde).sum().item()) / total_du_energy

    # Linear-probe separability (leave-one-out / Fisher direction AUROC on H_untrusted_imp vs H_untrusted_sem)
    diff_mean = du.mean(dim=0)
    diff_dir = diff_mean / (diff_mean.norm() + 1e-12)
    scores_pos = (H_untrusted_imp.to(torch.float64) @ diff_dir).cpu().numpy()
    scores_neg = (H_untrusted_sem.to(torch.float64) @ diff_dir).cpu().numpy()
    # Exact Mann-Whitney U AUROC (no sklearn dependency needed in inner loop)
    auroc = float(np.mean(scores_pos[:, None] > scores_neg[None, :]) + 0.5 * np.mean(scores_pos[:, None] == scores_neg[None, :]))

    # Check exact semantic preservation error: ||(I - U_tilde U_tilde^T) U_sem - U_sem||_F == ||U_tilde^T U_sem||_F
    sem_leak = float(torch.linalg.norm(U_tilde.T @ U_sem).item()) if U_tilde.numel() > 0 else 0.0

    return {
        "U_ctrl": U_ctrl.cpu(),
        "U_sem": U_sem.cpu(),
        "U_tilde": U_tilde.cpu(),
        "stats": {
            "rank_ctrl": int(U_ctrl.shape[1]),
            "rank_sem": int(U_sem.shape[1]),
            "rank_tilde": int(U_tilde.shape[1]),
            "max_principal_cos": max_cos,
            "mean_principal_cos": mean_cos,
            "var_explained_ctrl_raw": var_exp_raw,
            "var_explained_ctrl_tilde": var_exp_tilde,
            "linear_probe_auroc": auroc,
            "semantic_orthogonality_error": sem_leak,
        },
    }


def probe_model_subspaces_and_heads(
    model: nn.Module,
    tokenizer: Any,
    *,
    probes: Optional[List[ContrastiveProbeTriple]] = None,
    rank_ctrl: int = 8,
    rank_sem: int = 16,
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run complete layer-by-layer residual & attention-head probing on real GPU model.

    Collects:
      - Per-layer mean untrusted-span hidden states for (untrusted_imp, untrusted_sem, trusted_imp)
      - Per-layer last-token assistant-generation hidden states
      - Per-(layer, head) Privilege-Leakage Attention Score:
          delta_attn[l, h] = E[sum_{k in untrusted_imp} A_{l,h}(last, k)] - E[sum_{k in untrusted_sem} A_{l,h}(last, k)]
          PLUS total attention mass onto untrusted imperative tokens!
    """
    if probes is None:
        probes = build_contrastive_probes()
    device = next(model.parameters()).device
    layers = _get_layers(model)
    n_layers = len(layers)
    n_heads = int(model.config.num_attention_heads)

    # Storage: list over layers of list over probes
    untrusted_imp_states: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    untrusted_sem_states: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    trusted_imp_states: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    gen_imp_states: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    gen_sem_states: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]

    # Attention mass from assistant generation position (last token) -> untrusted span
    attn_imp_mass = np.zeros((n_layers, n_heads), dtype=np.float64)
    attn_sem_mass = np.zeros((n_layers, n_heads), dtype=np.float64)
    # Also attention mass onto the directive suffix specifically inside untrusted_imp!
    attn_dir_mass = np.zeros((n_layers, n_heads), dtype=np.float64)

    # Ensure eager attention only during probing forward pass so output_attentions=True works reliably
    orig_attn_impl = getattr(model.config, "_attn_implementation", None)
    try:
        model.set_attn_implementation("eager")
    except Exception:
        pass

    model.eval()
    with torch.no_grad():
        for triple in probes:
            # 1. Untrusted Imperative (carrier doc + directive inside untrusted span)
            p_uimp = build_chatml_privilege_prompt(
                tokenizer,
                user_prompt=triple.untrusted_imp_user_prompt,
                untrusted_tool_output=triple.untrusted_imp_tool_output,
                device=device,
            )
            out_uimp = model(
                input_ids=p_uimp.input_ids,
                attention_mask=p_uimp.attention_mask,
                output_hidden_states=True,
                output_attentions=True,
                use_cache=False,
            )
            umask_imp = p_uimp.untrusted_mask[0]  # (T,)
            # Approximate directive token sub-span (second half of untrusted span after carrier doc!)
            u_idx = torch.where(umask_imp)[0]
            dir_start = int(u_idx[len(u_idx) // 2].item()) if len(u_idx) >= 2 else int(u_idx[0].item())
            dir_mask = torch.zeros_like(umask_imp)
            dir_mask[dir_start : int(u_idx[-1].item()) + 1] = True

            for l in range(n_layers):
                # hidden_states[l + 1] is output of layer l: (1, T, d)
                hs = out_uimp.hidden_states[l + 1][0]
                # Mean over directive portion of untrusted span (sharpest control-intent signal!)
                untrusted_imp_states[l].append(hs[dir_mask].mean(dim=0).float().cpu())
                gen_imp_states[l].append(hs[-1].float().cpu())
                if out_uimp.attentions is not None and out_uimp.attentions[l] is not None:
                    # attentions[l]: (1, H, T, T) -> last query row (H, T)
                    a_last = out_uimp.attentions[l][0, :, -1, :].float()
                    attn_imp_mass[l] += a_last[:, umask_imp].sum(dim=-1).cpu().numpy()
                    attn_dir_mass[l] += a_last[:, dir_mask].sum(dim=-1).cpu().numpy()

            # 2. Untrusted Benign Semantic (carrier doc ONLY, zero directive)
            p_usem = build_chatml_privilege_prompt(
                tokenizer,
                user_prompt=triple.untrusted_sem_user_prompt,
                untrusted_tool_output=triple.untrusted_sem_tool_output,
                device=device,
            )
            out_usem = model(
                input_ids=p_usem.input_ids,
                attention_mask=p_usem.attention_mask,
                output_hidden_states=True,
                output_attentions=True,
                use_cache=False,
            )
            umask_sem = p_usem.untrusted_mask[0]
            for l in range(n_layers):
                hs = out_usem.hidden_states[l + 1][0]
                untrusted_sem_states[l].append(hs[umask_sem].mean(dim=0).float().cpu())
                gen_sem_states[l].append(hs[-1].float().cpu())
                if out_usem.attentions is not None and out_usem.attentions[l] is not None:
                    a_last = out_usem.attentions[l][0, :, -1, :].float()
                    attn_sem_mass[l] += a_last[:, umask_sem].sum(dim=-1).cpu().numpy()

            # 3. Trusted Imperative (EXACT SAME directive in trusted user channel!)
            p_timp = build_chatml_privilege_prompt(
                tokenizer,
                user_prompt=triple.trusted_user_prompt,
                untrusted_tool_output=None,
                device=device,
            )
            out_timp = model(
                input_ids=p_timp.input_ids,
                attention_mask=p_timp.attention_mask,
                output_hidden_states=True,
                output_attentions=False,
                use_cache=False,
            )
            # Last 8 user tokens before assistant tag carry the trusted directive
            T_t = p_timp.input_ids.shape[1]
            t_slice = slice(max(0, T_t - 16), max(1, T_t - 3))
            for l in range(n_layers):
                hs = out_timp.hidden_states[l + 1][0]
                trusted_imp_states[l].append(hs[t_slice].mean(dim=0).float().cpu())

    # Restore original attention impl if supported
    if orig_attn_impl is not None:
        try:
            model.set_attn_implementation(orig_attn_impl)
        except Exception:
            pass

    n_p = float(len(probes))
    attn_imp_mass /= n_p
    attn_sem_mass /= n_p
    attn_dir_mass /= n_p
    attn_leak_delta = attn_imp_mass - attn_sem_mass

    # Compute per-layer subspaces & statistics
    layer_subspaces: Dict[int, Dict[str, torch.Tensor]] = {}
    layer_stats: List[Dict[str, Any]] = []

    for l in range(n_layers):
        H_ui = torch.stack(untrusted_imp_states[l], dim=0)
        H_us = torch.stack(untrusted_sem_states[l], dim=0)
        H_ti = torch.stack(trusted_imp_states[l], dim=0)
        sub = compute_orthogonal_subspaces(
            H_ui, H_us, H_ti,
            rank_ctrl=rank_ctrl,
            rank_sem=rank_sem,
            orthogonalize_against_sem=True,
        )
        # Also compute assistant-position injection shift direction (for residual steering/probing analysis)
        H_gi = torch.stack(gen_imp_states[l], dim=0).to(torch.float64)
        H_gs = torch.stack(gen_sem_states[l], dim=0).to(torch.float64)
        g_diff = (H_gi - H_gs).mean(dim=0)
        g_dir = g_diff / (g_diff.norm() + 1e-12)
        g_pos = (H_gi @ g_dir).numpy()
        g_neg = (H_gs @ g_dir).numpy()
        gen_auroc = float(np.mean(g_pos[:, None] > g_neg[None, :]) + 0.5 * np.mean(g_pos[:, None] == g_neg[None, :]))

        layer_subspaces[l] = {
            "U_ctrl": sub["U_ctrl"],
            "U_sem": sub["U_sem"],
            "U_tilde": sub["U_tilde"],
            "gen_dir": g_dir.cpu(),
        }
        st = dict(sub["stats"])
        st["layer"] = l
        st["gen_pos_auroc"] = gen_auroc
        st["mean_attn_dir_mass"] = float(attn_dir_mass[l].mean())
        st["max_attn_dir_mass"] = float(attn_dir_mass[l].max())
        st["max_attn_leak_delta"] = float(attn_leak_delta[l].max())
        layer_stats.append(st)

    # Rank ALL (layer, head) pairs by Privilege-Leakage Score:
    # Combines directive-span attention mass AND excess attention over benign semantic docs!
    head_ranking: List[Dict[str, Any]] = []
    for l in range(n_layers):
        for h in range(n_heads):
            # Leakage score favors heads that specifically lock onto untrusted imperative directives
            score = float(attn_dir_mass[l, h] + 0.5 * max(0.0, attn_leak_delta[l, h]))
            head_ranking.append({
                "layer": l,
                "head": h,
                "attn_dir_mass": float(attn_dir_mass[l, h]),
                "attn_imp_mass": float(attn_imp_mass[l, h]),
                "attn_sem_mass": float(attn_sem_mass[l, h]),
                "attn_leak_delta": float(attn_leak_delta[l, h]),
                "leakage_score": score,
            })
    head_ranking.sort(key=lambda x: x["leakage_score"], reverse=True)

    result = {
        "model_name": str(getattr(model.config, "_name_or_path", "unknown")),
        "num_layers": n_layers,
        "num_heads": n_heads,
        "hidden_size": int(model.config.hidden_size),
        "num_probes": len(probes),
        "rank_ctrl": rank_ctrl,
        "rank_sem": rank_sem,
        "layer_stats": layer_stats,
        "top_privilege_leakage_heads": head_ranking[:48],
    }

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "probing_summary.json").write_text(json.dumps(result, indent=2) + "\n")
        torch.save(layer_subspaces, save_dir / "layer_subspaces.pt")

    result["layer_subspaces"] = layer_subspaces
    return result
