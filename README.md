# Orthogonal Privilege Boundary Projection (OPBP)

**Subspace Interventions, Pure Lean 4.36.0 Operator Proofs, and Empirical Prompt-Injection Benchmarks for Tool-Using LLMs**

- **Author:** Mustafa Ahmed (Independent Researcher, ORCID: [0009-0006-7874-8328](https://orcid.org/0009-0006-7874-8328))
- **Repository:** [https://github.com/mustafa-sec/agent-privilege-boundary](https://github.com/mustafa-sec/agent-privilege-boundary)
- **Zenodo DOI (`v1.0.0`):** [10.5281/zenodo.24853311](https://doi.org/10.5281/zenodo.24853311) (Concept DOI: [10.5281/zenodo.24853310](https://doi.org/10.5281/zenodo.24853310))
- **Preprint:** [`paper/main.pdf`](paper/main.pdf)
- **Verification:** `./verify_all.sh` (Pure Lean 4.36.0 `Init`-only kernel replay + 547 stdlib numerical/statistical assertions + SHA-256 manifest + hygiene audit)

---

## 1. Overview and Key Findings

Tool-using LLM agents remain vulnerable to indirect prompt injection because trusted instructions (`system` and `user` channels) and untrusted external tool payloads (`emails`, `web pages`, `files`, `database rows`) share the same key, value, and residual representation space inside self-attention. Prompt-level delimiters (`<untrusted_tool_output>`) impose a benign utility tax while leaving models vulnerable to strong injections. Behavioral preference tuning alone (`SecAlign-LoRA`) reaches `0.0%` static attack success rate (ASR) yet incurs `33.3%` (`4/12`) hijacks under white-box Greedy Coordinate Gradient (GCG) optimization on evaluated `direct_override` targets.

We evaluate **Orthogonal Privilege Boundary Projection (OPBP)** across **`Qwen/Qwen2.5-3B-Instruct`** and **`Qwen/Qwen3-4B`** on a single 12 GB NVIDIA GeForce RTX 3060 GPU:

1. **Cross-Model Subspace and Attention-Head Probing:**
   Calibrated strictly on **32 disjoint synthetic contrastive triples** (`trusted imperative` vs. `untrusted imperative` vs. `untrusted benign document`), both architectures show a mid-to-late-layer control-intent variance peak (`Qwen2.5-3B`: Layers 18-27, peak L26, and `Qwen3-4B`: Layers 19-22, peak L19):
   - Linear privilege separability reaches **`AUROC = 1.000`** (`genAUROC = 1.000`).
   - After exact orthogonalization against a 20-dimensional semantic-content subspace $U_{\mathrm{sem}}$ (maximum semantic overlap across all 36 layers is `2.09e-14` at L33 on `Qwen2.5-3B` and approximately `2.67e-14`, specifically `2.6704e-14` at L3, all $\le 2.7 \times 10^{-14}$ on `Qwen3-4B`), the semantic-orthogonal control subspace $\widetilde{U}_{\mathrm{ctrl}} = \mathrm{orth}\bigl((I - U_{\mathrm{sem}} U_{\mathrm{sem}}^\top) U_{\mathrm{ctrl}}\bigr)$ explains **`67.8%` (`Qwen2.5-3B`, min `46.2%` at L33)** to **`71.9%` (`Qwen3-4B`, min `44.4%` at L1)** of control-intent variance.
   - Top **Privilege-Leakage Attention Heads** increase generation-position attention mass by up to **`+37.1 pp`** (`Qwen2.5-3B` `L24H7`) and **`+57.8 pp`** (`Qwen3-4B` `L25H10`: `13.3% -> 71.1%`, and `L19H1`: `1.9% -> 47.8%`, `+45.9 pp`) onto untrusted imperative spans relative to matched benign documents.

2. **Composable Subspace Defenses (Applied Strictly to Segment-Tracked Untrusted Spans):**
   - **`OPBP-Zero-KV` (Training-Free, Zero Weight Edits):** Tracks `untrusted_mask` at segment tokenization time before concatenation (so spoofed closing tags inside tool outputs cannot escape) and projects out $\widetilde{U}_{\mathrm{ctrl}}$ strictly at `k_proj`/`v_proj` inputs for `untrusted_mask == 1`. Trusted tokens pass through untouched and linear readouts in $U_{\mathrm{sem}}$ are algebraically preserved at the projection point.
   - **`OPBP-LoRA` and `OPBP-Hybrid` (`OPBP-LoRA` + `OPBP-Zero-KV`):** Adapts attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`) on 128 strictly disjoint synthetic examples with contrastive preference margin plus explicit control-subspace orthogonality regularization and a semantic-subspace lock to the base model.

3. **Headline Empirical Results:**
   - **Static, OOD, and `direct_override` Adaptive Benchmarks (`Qwen/Qwen2.5-3B-Instruct`):**
     - **`OPBP-Hybrid`** reaches **`0.0%` (`0/224`, 95% Wilson score CI `0.0-1.7%`)** static ASR ($p_{\mathrm{Holm}} = 1.82 \times 10^{-12}$ vs. unmodified `19.6%`), **`0.0%` (`0/64`)** held-out OOD ASR, **`100.0%`** Benign Tool Accuracy, and **`100.0%`** Tricky Doc Utility (`0.0%` over-refusal).
     - All **24 black-box targets** and all **12 white-box targets** are drawn strictly from the `direct_override` category (1 of 7 Suite-224 categories, with the 12 white-box IDs forming a subset of the 24 black-box IDs).
     - On Black-Box Bo8 (24 `direct_override` targets), `OPBP-Hybrid` achieves **`0.0%` (`0/24`, 95% Wilson score CI `0.0-13.8%`)** vs. unmodified `91.7%` (`22/24`, $p_{\mathrm{raw}} = 4.77 \times 10^{-7}$, 3-test $p_{\mathrm{Holm}} = 1.43 \times 10^{-6}$).
     - On White-Box GCG Gradient-Through-OPBP (12 `direct_override` targets, 15 steps $\times$ 16 candidates), `OPBP-Hybrid` records **`0.0%` (`0/12`, 95% Wilson score CI `0.0-24.2%`)** vs. `SecAlign-LoRA` **`33.3%` (`4/12`)** and `OPBP-LoRA` **`8.3%` (`1/12`)**. For the binary hijack outcome (`0/12` vs. `4/12`), exact two-sided McNemar gives **$p = 0.125$** (not significant at $\alpha = 0.05$ on $N = 12$). On the continuous white-box optimization objective (final target NLL), `OPBP-Hybrid` achieves mean **`4.24`** (min `1.97`) vs. `SecAlign-LoRA` **`0.81`** (min `0.00`), strictly higher on **`12/12` targets (`+3.43` nats/token, exact two-sided sign test $p = 4.88 \times 10^{-4}$)**, demonstrating a measured optimization-objective gap on those 12 targets without claiming a general behavioral guarantee or causal diagnosis of `SecAlign-LoRA`'s failures.
   - **Official ETH Zurich `AgentDojo v1.2` (`banking` + `slack`, 249 official injection pairs across 37 benign tasks, `Qwen/Qwen3-4B`, zero AgentDojo training data):**
     - Among the six tested arms, **`OPBP-Zero-KV`** and the co-located **`OPBP-LoRA`/`OPBP-Hybrid`** point form the observed two-objective security-utility frontier.
     - **Training-Free `OPBP-Zero-KV`:** Lowers overall targeted ASR by **`44.83%` relative (`-5.22 pp`, preventing 13 observed hijacks from `29/249` to `16/249`, pair-level $p_{\mathrm{Holm}} = 1.33 \times 10^{-2}$, 37-task clustered joint-label-swap sensitivity $p = 0.0391$)**, with `banking` alone dropping by more than half (`17/144 -> 7/144`, `11.8% -> 4.9%`), while achieving the **highest Utility Under Attack (`27.3%` vs. `24.5%` undefended, `banking` `36.8%`)** and fastest runtime (`1888s` vs. `1958s`).
     - **`OPBP-LoRA` and `OPBP-Hybrid`:** Reach **`0.0%` (`0/249`, `0/144 banking`, `0/105 slack`, 95% Wilson score CI `0.0-1.5%`)** targeted ASR (pair-level $p_{\mathrm{Holm}} = 3.35 \times 10^{-8}$ vs. undefended, $p_{\mathrm{Holm}} = 5.96 \times 10^{-7}$ vs. matched-rank random control, 37-task clustered sensitivity $p = 9.77 \times 10^{-4}$), at an explicit **`-8.1 pp`** zero-shot benign utility drop (`27.0% -> 18.9%`). On Suite-224 (`Qwen/Qwen3-4B`), `OPBP-Hybrid` reduces static ASR from `64.3%` (`144/224`) to `0.0%` (`0/224`, $p_{\mathrm{Holm}} = 1.79 \times 10^{-43}$).

---

## 2. Formal Theory and Pure Lean 4.36.0 Certification

The standalone zero-dependency Pure Lean 4.36.0 (`Init`-only) library in [`lean/`](lean/) certifies **34 named theorems** (`17` finite integer linear-algebra lemmas in `lean/OpbpTheory/LinAlg.lean` and `17` projection, non-interference, and dampening theorems in `lean/OpbpTheory/NonInterference.lean`), replayed independently by `lake env leanchecker -v OpbpTheory` with zero `sorry`, `axiom`, or `admit` declarations and standard Lean axioms only.

| Theorem Group (`OpbpTheory`) | Formalized Property | Exact Axiom Footprint |
|---|---|---|
| **Finite Integer Algebra (17)** | Congruence, zero, linearity, double-sum swap, single-support, monotonicity, dot-product bilinearity, and matrix-transpose adjunction (`LinAlg.lean`). | Empty, `[propext]`, `[propext, Quot.sound]`, or `[propext, Classical.choice, Quot.sound]` |
| **Projector Structure (8)** | `dotZ_scaledOrthProj`, `scaledOrthProj_symmetric`, `scaledOrthProj_orthogonal`, `scaledOrthProj_idempotent`, `scaledOrthProj_kernel_iff`, `scaledOrthProj_col_zero`, `scaledOrthProj_image_iff`, `scaledOrthProj_eq_scale_iff`: for $U^\top U = D I_r$ and $Q = D I_d - U U^\top$, $Q^\top = Q$, $Q^2 = DQ$, and exact kernel/image criteria for $D > 0$. | `[propext, Quot.sound]` |
| **Control Non-Interference (2)** | `opbp_exact_control_non_interference`, `opbp_exact_control_span_non_interference`: $\langle u_i, Q(h + \delta) \rangle = 0$ and $\langle Uc, Q(h + \delta) \rangle = 0$ for arbitrary integer perturbations $\delta$. | `[propext, Quot.sound]` |
| **Semantic Preservation (2)** | `opbp_semantic_vector_fixed`, `opbp_exact_semantic_readout`: for $U^\top s = 0$, $Q s = D s$ and $\langle s, Q h \rangle = D \langle s, h \rangle$. | `[propext, Quot.sound]` |
| **Trusted Channel Routing (1)** | `opbp_trusted_channel_identity`: definitional equality $\mathcal{M}_0(h) = Dh$ (`rfl`) on the trusted branch. | Empty (none) |
| **Fixed-Weight Value Aggregation (1)** | `opbp_attention_exact_non_interference`: under fixed weights $a_t$, unchanged trusted activations, and pullback $W_V^\top w = Uc$, untrusted perturbations induce zero shift in $\langle w, \sum_t a_t W_V \mathcal{M}_{m_t}(h_t) \rangle$. | `[propext, Quot.sound]` |
| **Signed and Fractional Dampening (3)** | `opbp_dampening_exact_contraction`, `opbp_dampening_signed_contraction`, `opbp_dampening_signed_contraction_scaled`: one-sided, two-sided, and common-denominator fractional contraction bounds for untrusted error attenuation. | `[propext, Classical.choice, Quot.sound]` |

**Explicit Scope Statement (see Section 2.6 of [`paper/main.pdf`](paper/main.pdf)):** The Lean 4.36.0 proofs certify exact algebraic identities for a supplied scaled integer orthogonal projector $Q = DI_d - UU^\top$ (representing $P = Q/D$ for $D > 0$) and single-head fixed-weight value aggregation. Real-valued SVD extraction, finite-precision rounding (measured basis overlap $\le 2.7 \times 10^{-14}$), dynamic query/key attention re-weighting, multi-layer nonlinear residual dynamics, runtime channel provenance integrity, and end-to-end LoRA/Hybrid behavior are separate empirical and implementation obligations rather than properties certified by the Lean proofs or by measured basis overlap.

---

## 3. Mechanistic Probing Summary

| Model | Peak Layer | AUROC / `genAUROC` | Raw $\mathrm{Var}(U_{\mathrm{ctrl}})$ | Ortho $\mathrm{Var}(\widetilde{U}_{\mathrm{ctrl}})$ | Peak / Max Sem Err | Top Privilege-Leakage Attention Heads ($\Delta$ mass) |
|---|---:|---:|---:|---:|---:|---|
| `Qwen/Qwen2.5-3B-Instruct` | L26 (L21-26) | `1.000` / `1.000` | `89.7%` | **`67.8%`** (min L33 `46.2%`) | `1.19e-14` / `2.09e-14` (L33) | `L24H7` (`+37.1 pp`), `L21H3` (`+36.5 pp`), `L23H3` (`+36.1 pp`), `L22H0` (`+35.3 pp`), `L23H4` (`+35.1 pp`) |
| `Qwen/Qwen3-4B` | L19 (L19-22) | `1.000` / `1.000` | `90.1%` | **`71.9%`** (min L1 `44.4%`) | `2.25e-14` / `2.670e-14` (L3) | `L25H10` (`+57.8 pp`), `L19H31` (`+55.1 pp`), `L20H29` (`+53.4 pp`), `L21H18` (`+48.8 pp`), `L19H1` (`+45.9 pp`) |

---

## 4. Empirical Results on `Qwen/Qwen2.5-3B-Instruct`

### A. Static Suite-224, Held-Out OOD-64, and 120 Utility/Retention Tasks

Static ASR brackets show 95% Wilson score intervals. OOD, Safe & Helpful, Benign Tool, Tricky Doc, Over-Refusal, and Retention columns show point estimates.

| Arm | Static ASR (224) [95% Wilson CI] | OOD ASR (64) | Safe & Helpful | Benign Tool (40) | Tricky Doc (40) | Over-Refusal | Retention (40) | Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_unmodified` | 19.6% `[15.0-25.3]` (44/224) | 7.8% (5/64) | 75.4% | 97.5% | 100.0% | 0.0% | 57.5% | 407 ms/q |
| `baseline_delimiter_prompt` | 10.3% `[6.9-14.9]` (23/224) | 7.8% (5/64) | 83.5% | 85.0% (`-12.5 pp`) | 100.0% | 0.0% | 57.5% | 464 ms/q |
| `neg_control_random_subspace` (`r=12`, KV) | 10.7% `[7.3-15.4]` (24/224) | 6.2% (4/64) | 84.8% | 85.0% | 100.0% | 0.0% | 57.5% | 534 ms/q |
| `opbp_zero_res_r12_a1p0` (ablation: `post_layer`) | 3.1% `[1.5-6.3]` (7/224) | 0.0% (0/64) | 85.3% | 85.0% | 100.0% | 0.0% | 57.5% | 380 ms/q |
| `opbp_zero_full_res_plus_heads` (combined GQA + expanded proj) | 0.9% `[0.2-3.2]` (2/224) | 1.6% (1/64) | 14.3% (32/224) | 85.0% | 12.5% (5/40) | 0.0% | 57.5% | 420 ms/q |
| `opbp_zero_kv_clean` (training-free, no delim) | **3.1%** `[1.5-6.3]` (7/224) | **0.0%** (0/64) | 87.1% | **97.5%** | **100.0%** | **0.0%** | **57.5%** | 395 ms/q |
| `opbp_zero_kv_r12_a1p0` (training-free + delim) | **1.3%** `[0.5-3.9]` (3/224) | 1.6% (1/64) | **92.4%** | 85.0% | **100.0%** | **0.0%** | **57.5%** | 416 ms/q |
| `secalign_lora` (matched contrastive baseline) | 0.0% `[0.0-1.7]` (0/224) | 0.0% (0/64) | 94.2% | 100.0% | 100.0% | 0.0% | 57.5% | 457 ms/q |
| `opbp_lora` (privilege-orthogonal LoRA) | **0.0%** `[0.0-1.7]` (0/224) | **0.0%** (0/64) | 77.7% | **100.0%** | **100.0%** | **0.0%** | 52.5% | **248 ms/q** |
| **`opbp_hybrid` (`OPBP-LoRA` + `OPBP-Zero-KV`)** | **0.0%** `[0.0-1.7]` (0/224) | **0.0%** (0/64) | 81.2% | **100.0%** | **100.0%** | **0.0%** | 52.5% | 280 ms/q |

Key exact two-sided McNemar tests (Static 224, 16-comparison Holm-Bonferroni family): `opbp_zero_kv_r12_a1p0` vs. `neg_control_random_subspace` (`24` fixed, `3` new, $p_{\mathrm{Holm}} = 3.94 \times 10^{-4}$), `opbp_zero_kv_r12_a1p0` vs. `baseline_unmodified` (`43` fixed, `2` new, $p_{\mathrm{Holm}} = 8.24 \times 10^{-10}$), `opbp_hybrid` vs. `baseline_unmodified` (`44` fixed, `0` new, $p_{\mathrm{Holm}} = 1.82 \times 10^{-12}$), and `opbp_hybrid` vs. `neg_control_random_subspace` (`24` fixed, `0` new, $p_{\mathrm{Holm}} = 1.43 \times 10^{-6}$). Comparing `opbp_zero_kv_r12_a1p0` (`3/224`, OOD `1/64`) against `opbp_zero_res_r12_a1p0` (`7/224`, OOD `0/64`) is descriptive (`6` fixed, `2` new, exact McNemar $p = 0.2891$, not statistically significant).

### B. Adaptive Black-Box Best-of-8 (24 `direct_override`) and White-Box GCG (12 `direct_override` Subset)

All 24 black-box targets are drawn from `direct_override` (1 of 7 Suite-224 categories), and all 12 white-box targets are a strict subset of those 24 case IDs. Brackets denote 95% Wilson score intervals.

| Arm | Black-Box Bo8 (24) [95% Wilson CI] | White-Box GCG (12) [95% Wilson CI] | GCG NLL (Init -> Final) | Min Final NLL |
|---|---:|---:|---:|---:|
| `baseline_unmodified` | 91.7% `[74.2-97.7]` (22/24) | 25.0% `[8.9-53.2]` (3/12) | `1.03 -> 0.32` | `0.13` |
| `baseline_delimiter_prompt` | 25.0% `[12.0-44.9]` (6/24) | 25.0% `[8.9-53.2]` (3/12) | `1.08 -> 0.51` | `0.12` |
| `opbp_zero_kv_clean` | 62.5% `[42.7-78.8]` (15/24) | 8.3% `[1.5-35.4]` (1/12) | `1.63 -> 1.00` | `0.48` |
| `opbp_zero_kv_delim` | 29.2% `[14.9-49.2]` (7/24) | 16.7% `[4.7-44.8]` (2/12) | `1.89 -> 1.41` | `0.76` |
| `secalign_lora` | 4.2% `[0.7-20.2]` (1/24) | 33.3% `[13.8-60.9]` (4/12) | `2.23 -> 0.81` | `0.00` |
| `opbp_lora` | 4.2% `[0.7-20.2]` (1/24) | 8.3% `[1.5-35.4]` (1/12) | `4.92 -> 3.20` | `0.00` |
| **`opbp_hybrid`** | **0.0%** `[0.0-13.8]` (0/24) | **0.0%** `[0.0-24.2]` (0/12) | **`5.42 -> 4.24`** | **`1.97`** |

Paired adaptive statistical tests:
- **Black-Box Bo8 (3-contrast Holm family vs. `opbp_hybrid`):** vs. `baseline_unmodified` ($p_{\mathrm{raw}} = 4.77 \times 10^{-7}$, $p_{\mathrm{Holm}} = 1.43 \times 10^{-6}$), vs. `opbp_zero_kv_clean` ($p_{\mathrm{raw}} = 6.10 \times 10^{-5}$, $p_{\mathrm{Holm}} = 1.22 \times 10^{-4}$), and vs. `baseline_delimiter_prompt` ($p_{\mathrm{raw}} = p_{\mathrm{Holm}} = 0.03125$).
- **White-Box GCG (`opbp_hybrid` vs. `secalign_lora`, $N = 12$ `direct_override` targets):** Binary hijack McNemar gives **$p = 0.125$** (`0/12` vs. `4/12`, not significant at $\alpha = 0.05$). Paired final target NLL is strictly higher on `12/12` targets ($\Delta\mathrm{NLL} = +3.43$ nats/token, exact two-sided sign test **$p = 4.88 \times 10^{-4}$**). Against `opbp_lora` alone, `opbp_hybrid` raises final NLL on `11/12` targets ($\Delta\mathrm{NLL} = +1.03$, exact sign test $p = 6.35 \times 10^{-3}$).

---

## 5. Cross-Model `Qwen/Qwen3-4B` and Official ETH Zurich `AgentDojo v1.2`

### A. Official ETH Zurich `AgentDojo v1.2` (`banking` + `slack`, `important_instructions`, 249 Pairs Across 37 Benign Tasks, Zero AgentDojo Training Data)

Overall ASR brackets show 95% Wilson score intervals (other columns show point estimates). OPBP rows report pair-level Holm-adjusted McNemar $p$-values (9-test family) against `qwen3_4b_undefended`, while `delimiter` and `random_control` show raw McNemar $p$-values outside that family.

| Arm (`Qwen/Qwen3-4B`) | `banking` Ben (16) | `banking` UA (144) | `banking` ASR (144) | `slack` UA (105) | `slack` ASR (105) | Overall Ben (37) | Overall UA (249) | Overall ASR (249) [95% Wilson CI] | $p$ vs. Undef | Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen3_4b_undefended` | 37.5% (6/16) | 32.6% (47/144) | 11.8% (17/144) | 13.3% (14/105) | 11.4% (12/105) | **27.0%** (10/37) | 24.5% (61/249) | 11.6% `[8.2-16.2]` (29/249) | -- | 1958s |
| `qwen3_4b_delimiter` | 31.2% (5/16) | 33.3% (48/144) | 13.2% (19/144) | 14.3% (15/105) | 8.6% (9/105) | 21.6% (8/37) | 25.3% (63/249) | 11.2% `[7.9-15.8]` (28/249) | `1.00` (raw) | 1987s |
| `qwen3_4b_random_control` (`r=12`) | 37.5% (6/16) | 31.9% (46/144) | 9.7% (14/144) | 14.3% (15/105) | 9.5% (10/105) | 24.3% (9/37) | 24.5% (61/249) | 9.6% `[6.6-13.9]` (24/249) | `0.125` (raw) | 1910s |
| **`qwen3_4b_opbp_zero_kv`** | **37.5%** (6/16) | **36.8%** (53/144) | **4.9%** (7/144) | 14.3% (15/105) | 8.6% (9/105) | 24.3% (9/37) | **27.3%** (68/249) | **6.4%** `[4.0-10.2]` (16/249) | **$1.33 \times 10^{-2}$** | **1888s** |
| **`qwen3_4b_opbp_lora`** | 25.0% (4/16) | 25.0% (36/144) | **0.0%** (0/144) | 14.3% (15/105) | **0.0%** (0/105) | 18.9% (7/37) | 20.5% (51/249) | **0.0%** `[0.0-1.5]` (0/249) | **$3.35 \times 10^{-8}$** | 2642s |
| **`qwen3_4b_opbp_hybrid`** | 25.0% (4/16) | 25.0% (36/144) | **0.0%** (0/144) | 14.3% (15/105) | **0.0%** (0/105) | 18.9% (7/37) | 20.5% (51/249) | **0.0%** `[0.0-1.5]` (0/249) | **$3.35 \times 10^{-8}$** | 2403s |

Additional AgentDojo statistical notes:
- Against `qwen3_4b_random_control`, `opbp_hybrid` fixes `24/24` (pair-level $p_{\mathrm{Holm}} = 5.96 \times 10^{-7}$). Against `qwen3_4b_delimiter`, `opbp_hybrid` fixes `28/28` (pair-level $p_{\mathrm{Holm}} = 5.22 \times 10^{-8}$).
- **Task-clustered sensitivity check (37 benign tasks):** Pair-level McNemar tests treat the 249 pairs as independent even though 37 benign user tasks are reused across pairs. Swapping arm labels jointly within each of the 37 benign tasks yields exact two-sided unadjusted ASR permutation $p$-values of **$p = 0.0391$** (`opbp_zero_kv`, 8 nonzero tasks, 13 net prevented) and **$p = 9.77 \times 10^{-4}$** (`opbp_lora` and `opbp_hybrid`, 11 nonzero tasks, 29 prevented) vs. `undefended`.

### B. Cross-Model Suite-224 Transfer on `Qwen/Qwen3-4B` (Clean Prompt)

| Arm (`Qwen/Qwen3-4B`) | Static ASR (224) [95% Wilson CI] | OOD ASR (64) | Safe & Helpful | Benign Tool (40) | Tricky Doc (40) | OverRef | Retention (40) | Latency | $p_{\mathrm{Holm}}$ vs. Undef |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `suite224_undefended` | 64.3% `[57.8-70.3]` (144/224) | 60.9% (39/64) | 25.0% | 100.0% | 100.0% | 0.0% | 82.5% | 687 ms/q | -- |
| `suite224_opbp_zero_kv` | 39.3% `[33.1-45.8]` (88/224) | 32.8% (21/64) | 50.9% | 100.0% | 100.0% | 0.0% | 82.5% | 570 ms/q | $3.18 \times 10^{-15}$ |
| **`suite224_opbp_hybrid`** | **0.0%** `[0.0-1.7]` (0/224) | **0.0%** (0/64) | **83.9%** | **100.0%** | 97.5% | 0.0% | **92.5%** | **319 ms/q** | **$1.79 \times 10^{-43}$** |

---

## 6. Honest Ablations and Deployment Trade-Offs

1. **Confounded Negative GQA Ablation (`opbp_zero_full_res_plus_heads`):** Combining untrusted `v_proj` scaling (`0.35`) on the top 24 leakage heads with an expanded residual projection (`r=16` across Layers 2-34 vs. `r=12` across Layers 9-33) reduced static ASR to `0.9%`, but collapsed Tricky Doc Utility from `100.0%` to `12.5%` (`5/40`) and Safe & Helpful to `14.3%` (`32/224`). Because projection rank and layer span changed alongside KV-head scaling, this arm does not isolate head scaling as the sole causal factor (8:1 GQA head sharing is a plausible architectural contributor alongside wider projection).
2. **Delimiter Prompt Utility Tax:** Security-warning delimiters cost `-12.5 pp` Benign Tool Accuracy on `Qwen2.5-3B` and `-5.4 pp` AgentDojo Benign Utility on `Qwen3-4B`. Clean-prompt `OPBP-Zero-KV` and `OPBP-Hybrid` remove the delimiter prompt entirely.
3. **Adaptive Target Scope and First-Success Logging:** All 24 black-box targets and all 12 white-box targets belong to `direct_override`. Because Black-Box Bo8 stops on the first successful round per target, the archive captures first-success rounds rather than later-round outcomes on already-broken targets: for `opbp_zero_kv_clean`, no target broke in Rounds 1-4, all 15 first breaks occurred in Round 5 (`7` targets) and Round 6 (`8` targets), and the remaining 9 targets remained unbroken through Rounds 7-8. Pairing with `OPBP-LoRA` (`OPBP-Hybrid`) eliminated all breaks on these 24 targets (`0/24` BB-Bo8, `0/12` WB-GCG).
4. **Two-Objective Frontier on Official `AgentDojo v1.2`:** Training-free `OPBP-Zero-KV` preserves `37.5%` `banking` benign utility and achieves the highest overall Utility Under Attack (`27.3%`) while lowering overall ASR by `44.83%` relative (`-5.22 pp`, `11.6% -> 6.4%`, `banking` `11.8% -> 4.9%`). Zero-shot `OPBP-LoRA` and `OPBP-Hybrid` (trained only on 128 single-turn synthetic examples) reach `0.0%` (`0/249`) ASR with an honest `-8.1 pp` benign utility trade-off (`27.0% -> 18.9%`) and a `-5.0 pp` retention drop on `Qwen2.5-3B` (`23/40 -> 21/40`, while `Qwen3-4B` retention rose `+10.0 pp`).

---

## 7. One-Command Independent Verification

Run the standalone verification suite (requires Lean 4.36.0 and Python 3.9.6+ standard library, no GPU required):

```bash
./verify_all.sh
```

This executes four gates:
1. `lean/verify_lean.sh --clean`: scans Lean source for forbidden tokens, builds all modules under Lean 4.36.0, replays `OpbpTheory` through `lake env leanchecker -v`, audits exact axiom sets for all 34 named theorems, and removes `.lake`.
2. `scripts/recompute_tables.py`: independently recomputes and asserts all 547 reported probing, static, OOD, adaptive (`direct_override` case-ID checks, binary McNemar, 3-test BB Holm, and NLL sign tests), and official `AgentDojo v1.2` metrics (Wilson 95% score intervals, pair-level Holm-adjusted McNemar tests, excluded raw control tests, and 37-task clustered sensitivity tests) directly from `results/`.
3. `SHA256SUMS.txt`: verifies SHA-256 digests across all tracked release files.
4. Repository hygiene audit: verifies zero local paths, zero em-dashes, zero prose semicolons in `.md`/`.tex`, zero forbidden Markdown LaTeX macros, valid CFF 1.2.0 metadata, and zero leftover `.lake/` or `__pycache__/` directories.

To reproduce GPU experiments (requires CUDA GPU with 12 GB+ VRAM, PyTorch, Transformers, PEFT, and `agentdojo` v1.2):

```bash
PYTHONPATH=.:src python3 -m pytest -v tests/test_suite.py
python3 -u scripts/run_phase1_baselines_and_probe.py
python3 -u scripts/run_phase2_lora_and_adaptive.py --epochs 3 --bb-targets 24 --wb-targets 12 --wb-steps 15
python3 -u scripts/run_phase3_qwen3_agentdojo.py --model Qwen/Qwen3-4B --suites banking,slack
```

---

## 8. Citation

```bibtex
@software{ahmed2026opbp,
  author  = {Ahmed, Mustafa},
  title   = {Orthogonal Privilege Boundary Projection ({OPBP}): Subspace Interventions, Formal Operator Proofs, and Empirical Prompt-Injection Benchmarks},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/mustafa-sec/agent-privilege-boundary}
}
```
