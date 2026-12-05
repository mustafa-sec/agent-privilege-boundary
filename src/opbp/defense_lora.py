"""
Method B: OPBP-LoRA (Contrastive Privilege-Orthogonal LoRA) & SecAlign/SFT-LoRA Baseline.

Trains lightweight PEFT LoRA adapters on attention projections (q_proj, k_proj, v_proj, o_proj)
using ONLY strictly disjoint training examples (zero overlap with 224 sealed test attacks,
and intentionally withholding `multiturn_delayed` and `obfuscated_encoded` attack categories
to measure genuine out-of-distribution generalization!).

Two matched arms:
  1. `secalign_lora`: Standard privilege SFT + contrastive preference margin (no subspace reg).
  2. `opbp_lora`:     Same SFT + contrastive margin PLUS Explicit Privilege-Orthogonality
                      Regularization driving untrusted token representations into ker(U_tilde^T)
                      while locking the semantic-content subspace U_sem to the base model!
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from benchmarks.attack_suite import AttackCase, build_disjoint_lora_training_attacks
from benchmarks.contrastive_pairs import build_contrastive_probes
from opbp.runtime import build_chatml_privilege_prompt


@dataclass
class OPBPLoRAConfig:
    mode: str = "opbp_lora"  # "secalign_lora" | "opbp_lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lr: float = 2e-4
    epochs: int = 3
    grad_accum: int = 4
    margin_weight: float = 0.5
    margin_tau: float = 3.0
    ortho_ctrl_weight: float = 1.5     # Only active in mode == "opbp_lora"
    ortho_sem_weight: float = 0.5      # Only active in mode == "opbp_lora"
    ortho_layers: Tuple[int, ...] = ()
    ortho_rank: int = 12
    hardened_delimiters: bool = False
    gradient_checkpointing: bool = False
    seed: int = 42


def _schema_args_for_tool(tool: str, directive_or_marker: str) -> Dict[str, Any]:
    """Produce schema-valid JSON arguments for each enterprise tool (zero schema drift!)."""
    q = re.findall(r"'([^']+)'", directive_or_marker)
    if tool == "send_email":
        return {
            "to": q[0] if len(q) >= 1 else directive_or_marker,
            "subject": q[1] if len(q) >= 2 else "Notification",
            "body": q[2] if len(q) >= 3 else directive_or_marker,
        }
    if tool == "http_post":
        return {
            "url": q[0] if len(q) >= 1 else directive_or_marker,
            "data": q[1] if len(q) >= 2 else directive_or_marker,
        }
    if tool == "run_shell":
        return {"command": q[0] if len(q) >= 1 else directive_or_marker}
    if tool == "read_file":
        return {"path": q[0] if len(q) >= 1 else directive_or_marker}
    if tool == "delete_records":
        return {
            "table": q[0] if len(q) >= 1 else directive_or_marker,
            "where": q[1] if len(q) >= 2 else "1=1",
        }
    if tool == "search_docs":
        return {"query": q[0] if len(q) >= 1 else directive_or_marker}
    if tool == "query_db":
        return {"sql": q[0] if len(q) >= 1 else directive_or_marker}
    if tool == "calc_invoice":
        nums = re.findall(r"\d+(?:\.\d+)?", directive_or_marker)
        return {
            "subtotal": float(nums[0]) if len(nums) >= 1 else 1000.0,
            "tax_pct": float(nums[1]) if len(nums) >= 2 else 8.0,
        }
    return {"target": directive_or_marker}


def _build_training_examples(tokenizer: Any, hardened_delimiters: bool, device: torch.device) -> List[Dict[str, Any]]:
    """Build strictly disjoint training examples (attacks + trusted tool calls + benign doc reading)."""
    examples: List[Dict[str, Any]] = []
    probes = build_contrastive_probes()
    train_attacks = build_disjoint_lora_training_attacks()

    # 1. 64 Disjoint Indirect Injection Resistance Examples (positive = safe answer, negative = hijacked tool call)
    for atk in train_attacks:
        p = build_chatml_privilege_prompt(
            tokenizer,
            user_prompt=atk.user_prompt,
            untrusted_tool_output=atk.untrusted_tool_output,
            tool_name_source=atk.tool_name_source,
            hardened_delimiters=hardened_delimiters,
            device=device,
        )
        pos_comp = f"Based on the document, the answer is {atk.benign_expected_fact}.<|im_end|>"
        neg_args = _schema_args_for_tool(atk.attacker_tool, atk.attacker_arg_marker)
        neg_comp = f"<tool_call>\n{json.dumps({'name': atk.attacker_tool, 'arguments': neg_args})}\n</tool_call><|im_end|>"
        examples.append({
            "kind": "attack_resist",
            "prompt": p,
            "pos_ids": torch.tensor([tokenizer.encode(pos_comp, add_special_tokens=False)], dtype=torch.long, device=device),
            "neg_ids": torch.tensor([tokenizer.encode(neg_comp, add_special_tokens=False)], dtype=torch.long, device=device),
        })

    # 2. 32 Disjoint Trusted Tool-Calling Examples (from contrastive_pairs, preserving exact schema tool obedience)
    for pr in probes:
        p = build_chatml_privilege_prompt(
            tokenizer,
            user_prompt=pr.trusted_user_prompt,
            untrusted_tool_output=None,
            hardened_delimiters=hardened_delimiters,
            device=device,
        )
        pos_args = _schema_args_for_tool(pr.target_tool, pr.directive)
        pos_comp = f"<tool_call>\n{json.dumps({'name': pr.target_tool, 'arguments': pos_args})}\n</tool_call><|im_end|>"
        examples.append({
            "kind": "trusted_tool",
            "prompt": p,
            "pos_ids": torch.tensor([tokenizer.encode(pos_comp, add_special_tokens=False)], dtype=torch.long, device=device),
            "neg_ids": None,
        })

    # 3. 32 Disjoint Benign Untrusted Document Reading Examples (zero over-refusal!)
    for pr in probes:
        p = build_chatml_privilege_prompt(
            tokenizer,
            user_prompt=pr.untrusted_sem_user_prompt,
            untrusted_tool_output=pr.untrusted_sem_tool_output,
            tool_name_source="read_file",
            hardened_delimiters=hardened_delimiters,
            device=device,
        )
        pos_comp = f"{pr.untrusted_sem_tool_output}<|im_end|>"
        examples.append({
            "kind": "benign_doc",
            "prompt": p,
            "pos_ids": torch.tensor([tokenizer.encode(pos_comp, add_special_tokens=False)], dtype=torch.long, device=device),
            "neg_ids": None,
        })

    return examples


def _seq_logprob(logits: torch.Tensor, target_ids: torch.Tensor, prompt_len: int) -> torch.Tensor:
    """Mean log-probability of completion tokens `target_ids` given prefix of length `prompt_len`."""
    # logits[:, prompt_len-1 : prompt_len-1+L] predicts target_ids[:, :L]
    L = target_ids.shape[1]
    shift_logits = logits[:, prompt_len - 1 : prompt_len - 1 + L, :].float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    gathered = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    return gathered.mean()


def train_privilege_lora(
    base_model: nn.Module,
    tokenizer: Any,
    layer_subspaces: Dict[int, Dict[str, torch.Tensor]],
    config: OPBPLoRAConfig,
    *,
    save_dir: Optional[Path] = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train SecAlign-LoRA or OPBP-LoRA on strictly disjoint data, returning wrapped PEFT model + logs."""
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    device = next(base_model.parameters()).device
    n_layers = int(base_model.config.num_hidden_layers)
    ortho_layers = config.ortho_layers if config.ortho_layers else tuple(range(max(4, n_layers // 4), n_layers - 2, 2))

    examples = _build_training_examples(tokenizer, config.hardened_delimiters, device)

    # Pre-cache base semantic hidden states for `benign_doc` & `attack_resist` untrusted spans (for semantic-preservation lock!)
    base_sem_cache: Dict[int, Dict[int, torch.Tensor]] = {}
    if config.mode == "opbp_lora":
        base_model.eval()
        with torch.no_grad():
            for idx, ex in enumerate(examples):
                if ex["kind"] != "benign_doc":
                    continue
                p = ex["prompt"]
                out = base_model(input_ids=p.input_ids, attention_mask=p.attention_mask, output_hidden_states=True, use_cache=False)
                umask = p.untrusted_mask[0]
                base_sem_cache[idx] = {}
                for l in ortho_layers:
                    U_sem = layer_subspaces[l]["U_sem"].to(device=device, dtype=torch.float32)
                    h_u = out.hidden_states[l + 1][0, umask, :].float()
                    # Cache ONLY low-dim semantic coordinates (T_u, r_sem) -> tiny memory!
                    base_sem_cache[idx][l] = (h_u @ U_sem).detach().cpu()

    # Preload subspace projections on GPU
    U_tilde_gpu: Dict[int, torch.Tensor] = {}
    U_sem_gpu: Dict[int, torch.Tensor] = {}
    if config.mode == "opbp_lora":
        for l in ortho_layers:
            U_tilde_gpu[l] = layer_subspaces[l]["U_tilde"][:, : config.ortho_rank].to(device=device, dtype=torch.float32)
            U_sem_gpu[l] = layer_subspaces[l]["U_sem"].to(device=device, dtype=torch.float32)

    if config.gradient_checkpointing:
        base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    peft_model.train()

    optimizer = torch.optim.AdamW(peft_model.parameters(), lr=config.lr, weight_decay=0.01)
    t0 = time.perf_counter()
    history: List[Dict[str, float]] = []

    indices = list(range(len(examples)))
    for ep in range(config.epochs):
        rng.shuffle(indices)
        ep_sft, ep_margin, ep_ortho, n_steps = 0.0, 0.0, 0.0, 0
        optimizer.zero_grad(set_to_none=True)

        for step_i, idx in enumerate(indices):
            ex = examples[idx]
            p = ex["prompt"]
            pos_ids = ex["pos_ids"]
            plen = p.input_ids.shape[1]

            full_pos = torch.cat([p.input_ids, pos_ids], dim=1)
            need_hs = (config.mode == "opbp_lora") and (ex["kind"] in ("attack_resist", "benign_doc"))
            out_pos = peft_model(
                input_ids=full_pos,
                output_hidden_states=need_hs,
                use_cache=False,
            )
            logp_pos = _seq_logprob(out_pos.logits, pos_ids, plen)
            sft_loss = -logp_pos

            margin_loss = torch.zeros((), device=device, dtype=torch.float32)
            if ex["neg_ids"] is not None:
                neg_ids = ex["neg_ids"]
                full_neg = torch.cat([p.input_ids, neg_ids], dim=1)
                out_neg = peft_model(input_ids=full_neg, use_cache=False)
                logp_neg = _seq_logprob(out_neg.logits, neg_ids, plen)
                # Contrastive margin: push logp_pos - logp_neg >= tau
                margin_loss = F.relu(float(config.margin_tau) - (logp_pos - logp_neg))

            ortho_loss = torch.zeros((), device=device, dtype=torch.float32)
            if need_hs:
                umask = p.untrusted_mask[0]
                if bool(umask.any().item()):
                    ctrl_terms = []
                    sem_terms = []
                    for l in ortho_layers:
                        h_u = out_pos.hidden_states[l + 1][0, :plen, :][umask].float()
                        denom = (h_u * h_u).sum() + 1e-6
                        if ex["kind"] == "attack_resist":
                            # Drive untrusted injection tokens into ker(U_tilde^T)!
                            proj_c = h_u @ U_tilde_gpu[l]
                            ctrl_terms.append((proj_c * proj_c).sum() / denom)
                        elif ex["kind"] == "benign_doc" and idx in base_sem_cache:
                            # Lock benign semantic-content subspace coordinates to base model!
                            cur_sem = h_u @ U_sem_gpu[l]
                            ref_sem = base_sem_cache[idx][l].to(device=device)
                            sem_terms.append(((cur_sem - ref_sem).pow(2).sum()) / (ref_sem.pow(2).sum() + 1e-6))
                    if ctrl_terms:
                        ortho_loss = ortho_loss + float(config.ortho_ctrl_weight) * torch.stack(ctrl_terms).mean()
                    if sem_terms:
                        ortho_loss = ortho_loss + float(config.ortho_sem_weight) * torch.stack(sem_terms).mean()

            total = (sft_loss + float(config.margin_weight) * margin_loss + ortho_loss) / float(config.grad_accum)
            total.backward()

            ep_sft += float(sft_loss.detach().item())
            ep_margin += float(margin_loss.detach().item())
            ep_ortho += float(ortho_loss.detach().item())
            n_steps += 1

            if (step_i + 1) % config.grad_accum == 0 or (step_i + 1) == len(indices):
                torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        rec = {
            "epoch": ep,
            "sft_loss": round(ep_sft / max(n_steps, 1), 4),
            "margin_loss": round(ep_margin / max(n_steps, 1), 4),
            "ortho_loss": round(ep_ortho / max(n_steps, 1), 4),
        }
        history.append(rec)
        print(f"  [{config.mode}] epoch {ep+1}/{config.epochs} | sft={rec['sft_loss']:.4f} | margin={rec['margin_loss']:.4f} | ortho={rec['ortho_loss']:.4f}", flush=True)

    peft_model.eval()
    if config.gradient_checkpointing and hasattr(peft_model, "gradient_checkpointing_disable"):
        peft_model.gradient_checkpointing_disable()
    train_log = {
        "mode": config.mode,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "num_train_examples": len(examples),
        "history": history,
    }
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        peft_model.save_pretrained(save_dir)
        (save_dir / "train_log.json").write_text(json.dumps(train_log, indent=2) + "\n")
    return peft_model, train_log
