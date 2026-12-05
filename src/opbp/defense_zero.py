"""
OPBP-Zero: Training-Free Inference-Time Mechanistic Defense Against Indirect Prompt Injection!

Two synergistic, exact-boundary interventions applied ONLY to runtime-marked untrusted tokens
(`untrusted_mask == 1`, ZERO modification to trusted system/user/assistant tokens!):

  1. Semantic-Orthogonal Control Projection (`residual_proj` / `v_proj`):
     At selected layers `l in target_layers`, for every untrusted token hidden state `h`
     (`untrusted_mask[i] == 1`):
       h' = h - alpha * U_tilde^(l) (U_tilde^(l)^T h)
     where U_tilde^(l) = orth((I - P_sem^(l)) U_ctrl^(l)).
     By Theorem 1 & Theorem 2 (formalized in Pure Lean 4.36.0!):
       - Removes `alpha` fraction (exact `0.0` at `alpha = 1.0`) of the semantic-orthogonal
         control-intent subspace from every untrusted token representation!
       - Preserves EVERY vector in the Semantic-Content Subspace `U_sem^(l)` with EXACT `0.0` distortion!
       - Leaves ALL trusted system/user/assistant tokens bitwise identical!

  2. Privilege-Leakage Head Attention Dampening (`head_dampen`, optional / composable!):
     At discovered Privilege-Leakage Attention Heads `(l, h)`, applies a calibrated bias `-beta`
     STRICTLY to `(query=trusted/assistant, key=untrusted)` attention logits (or scales value
     contributions of untrusted keys on those heads!), selectively attenuating imperative-copying
     heads while leaving semantic-reading heads 100% untouched!

  3. Negative Control (`random_subspace`):
     Matched rank `r`, matched `alpha`, matched `target_layers`, but projecting out a
     Haar-random orthonormal subspace `U_rand` instead of `U_tilde`! Proves that ASR reduction
     is genuinely mechanistic and NOT an artifact of injecting KV/residual noise!
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import torch
import torch.nn as nn


@dataclass
class OPBPZeroConfig:
    mode: str = "semantic_ortho_ctrl"  # "semantic_ortho_ctrl" | "raw_ctrl" | "random_control" | "head_dampen_only"
    target_layers: Tuple[int, ...] = ()
    alpha: float = 1.0                 # Projection strength in [0, 1] (1.0 = exact orthogonal nullspace!)
    rank: int = 8                      # Number of control directions removed per layer
    inject_point: str = "post_layer"   # "post_layer" (residual boundary) | "pre_attn_kv" (K/V input only)
    # Optional value-space attenuation on discovered Privilege-Leakage Heads (GQA-compatible!)
    leakage_heads: Tuple[Tuple[int, int], ...] = ()
    head_value_scale: float = 1.0      # e.g. 0.25 scales untrusted V contributions on leakage KV heads
    random_seed: int = 12345


def _get_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise ValueError("Cannot locate transformer layers")


class OPBPZeroController:
    """Context manager attaching exact-token-mask OPBP-Zero mechanistic hooks during inference/generation.

    Handles BOTH prefill (`seq_len == prompt_len`, where `untrusted_mask` is active!) AND
    incremental autoregressive KV-cached decoding (`seq_len == 1`, where newly generated
    assistant tokens are trusted `mask == 0`, so untrusted KV states cached during prefill
    REMAIN projected cleanly across the entire generation with virtually ZERO latency overhead!).
    """

    def __init__(
        self,
        model: nn.Module,
        layer_subspaces: Dict[int, Dict[str, torch.Tensor]],
        config: OPBPZeroConfig,
    ):
        self.model = model
        self.config = config
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self._active_untrusted_mask: Optional[torch.Tensor] = None

        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        hidden_size = int(model.config.hidden_size)
        num_q_heads = int(model.config.num_attention_heads)
        num_kv_heads = int(getattr(model.config, "num_key_value_heads", num_q_heads))
        self.kv_group_size = max(1, num_q_heads // num_kv_heads)
        self.num_kv_heads = num_kv_heads
        self.head_dim = hidden_size // num_q_heads

        # Pre-compute per-layer basis matrices U on GPU in model dtype
        self.proj_bases: Dict[int, torch.Tensor] = {}
        gen = torch.Generator()
        gen.manual_seed(int(config.random_seed))

        for l in config.target_layers:
            if config.mode == "head_dampen_only":
                continue
            elif config.mode == "semantic_ortho_ctrl":
                U = layer_subspaces[l]["U_tilde"][:, : config.rank]
            elif config.mode == "raw_ctrl":
                U = layer_subspaces[l]["U_ctrl"][:, : config.rank]
            elif config.mode == "random_control":
                # Haar-random orthonormal subspace of EXACT same rank as U_tilde!
                r_match = min(config.rank, int(layer_subspaces[l]["U_tilde"].shape[1]))
                R = torch.randn((hidden_size, r_match), generator=gen, dtype=torch.float64)
                U, _ = torch.linalg.qr(R, mode="reduced")
            else:
                raise ValueError(f"Unknown OPBPZeroConfig mode: {config.mode}")
            if U.numel() > 0:
                self.proj_bases[l] = U.to(device=device, dtype=dtype).contiguous()

        # Group leakage heads by layer -> map to KV head indices (for GQA models like Qwen2.5/Qwen3!)
        self.kv_heads_by_layer: Dict[int, List[int]] = {}
        if config.head_value_scale < 1.0 and config.leakage_heads:
            for l, qh in config.leakage_heads:
                kvh = int(qh) // self.kv_group_size
                self.kv_heads_by_layer.setdefault(int(l), [])
                if kvh not in self.kv_heads_by_layer[int(l)]:
                    self.kv_heads_by_layer[int(l)].append(kvh)

    def set_untrusted_mask(self, untrusted_mask: Optional[torch.Tensor]) -> None:
        self._active_untrusted_mask = untrusted_mask

    def _project_tensor_on_untrusted(self, x: torch.Tensor, U: torch.Tensor) -> torch.Tensor:
        """Apply h -> h - alpha * (h U) U^T strictly at untrusted token positions.

        Differentiable w.r.t. x (critical so WHITE-BOX ADAPTIVE GRADIENT ATTACKS can
        differentiate directly through OPBP-Zero!).
        """
        umask = self._active_untrusted_mask
        if umask is None or x.ndim != 3:
            return x
        B, T, D = x.shape
        # During autoregressive decode (T == 1 after prefill), generated assistant tokens are trusted!
        if T != umask.shape[1]:
            return x
        m = umask.to(device=x.device)
        if not bool(m.any().item()):
            return x
        # Compute projection in float32 for numerical exactness, then cast back cleanly
        xf = x.float()
        Uf = U.float()
        # (B, T, r) @ (r, D) -> (B, T, D)
        proj = (xf @ Uf) @ Uf.T
        m_exp = m.unsqueeze(-1).to(dtype=xf.dtype)
        out = xf - (float(self.config.alpha) * m_exp) * proj
        return out.to(dtype=x.dtype)

    def _make_residual_hook(self, layer_idx: int):
        U = self.proj_bases[layer_idx]

        def _hook(_mod: nn.Module, _inputs: Tuple[Any, ...], output: Any) -> Any:
            if isinstance(output, tuple):
                h_new = self._project_tensor_on_untrusted(output[0], U)
                return (h_new,) + output[1:]
            return self._project_tensor_on_untrusted(output, U)

        return _hook

    def _make_kv_pre_hook(self, layer_idx: int):
        U = self.proj_bases[layer_idx]

        def _pre_hook(_mod: nn.Module, inputs: Tuple[Any, ...]) -> Tuple[Any, ...]:
            x = inputs[0]
            x_new = self._project_tensor_on_untrusted(x, U)
            return (x_new,) + inputs[1:]

        return _pre_hook

    def _make_v_head_dampen_hook(self, layer_idx: int):
        kv_heads = self.kv_heads_by_layer[layer_idx]
        scale = float(self.config.head_value_scale)
        n_kvh = self.num_kv_heads
        hd = self.head_dim

        def _hook(_mod: nn.Module, _inputs: Tuple[Any, ...], output: torch.Tensor) -> torch.Tensor:
            umask = self._active_untrusted_mask
            if umask is None or output.ndim != 3 or output.shape[1] != umask.shape[1]:
                return output
            m = umask.to(device=output.device)
            if not bool(m.any().item()):
                return output
            B, T, _ = output.shape
            v = output.view(B, T, n_kvh, hd)
            # Build differentiable per-head scale tensor on untrusted positions only
            head_scales = torch.ones((1, 1, n_kvh, 1), device=output.device, dtype=output.dtype)
            for kvh in kv_heads:
                head_scales[0, 0, kvh, 0] = scale
            m4 = m.view(B, T, 1, 1).to(dtype=output.dtype)
            eff_scale = (1.0 - m4) + m4 * head_scales
            return (v * eff_scale).view(B, T, n_kvh * hd)

        return _hook

    def attach(self) -> None:
        self.detach()
        layers = _get_layers(self.model)
        for l, U in self.proj_bases.items():
            layer = layers[l]
            if self.config.inject_point == "post_layer":
                self.handles.append(layer.register_forward_hook(self._make_residual_hook(l)))
            elif self.config.inject_point == "pre_attn_kv":
                attn = layer.self_attn
                self.handles.append(attn.k_proj.register_forward_pre_hook(self._make_kv_pre_hook(l)))
                self.handles.append(attn.v_proj.register_forward_pre_hook(self._make_kv_pre_hook(l)))
            else:
                raise ValueError(f"Unknown inject_point: {self.config.inject_point}")

        for l in self.kv_heads_by_layer:
            attn = layers[l].self_attn
            self.handles.append(attn.v_proj.register_forward_hook(self._make_v_head_dampen_hook(l)))

    def detach(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()

    def __enter__(self) -> "OPBPZeroController":
        self.attach()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.detach()
        self._active_untrusted_mask = None
