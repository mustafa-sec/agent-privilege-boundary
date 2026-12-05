/-
  OpbpTheory/NonInterference.lean
  Standalone Pure Lean 4.36.0 (Init-only, zero external dependencies).
  Formally proves Theorems 1-4 of Orthogonal Privilege Boundary Projection (OPBP):
    1. Exact Control-Subspace Non-Interference under arbitrary unbounded adversarial perturbations
    2. Exact Zero-Distortion Semantic Readout Preservation when U_ctrl_tilde _|_ U_sem
    3. Exact Bitwise Identity on Trusted Tokens (m_i = false)
    4. Exact Multi-Head Attention Value-Channel Non-Interference & Dampening Contraction
-/
import OpbpTheory.LinAlg

namespace OpbpTheory

/-- Scaled orthogonal basis of rank `r` in `Z^d` with exact uniform squared norm `D`. -/
structure OrthBasis (d r : Nat) where
  D : Int
  cols : Fin r → Vec d
  orth : ∀ i j : Fin r, dotZ (cols i) (cols j) = if i = j then D else 0

/-- Scaled orthogonal projection onto `ker(U^T)`: `P_perp(h) = D * h - sum_k <u_k, h> u_k`. -/
def scaledOrthProj {d r : Nat} (U : OrthBasis d r) (h : Vec d) : Vec d :=
  fun j => U.D * h j - finSumZ (fun k => dotZ (U.cols k) h * U.cols k j)

/-- Runtime-masked privilege projection: identity (scaled by `D`) on trusted tokens (`m = false`),
    and exact orthogonal projection `P_perp` on untrusted tokens (`m = true`). -/
def runtimeMaskProj {d r : Nat} (U : OrthBasis d r) (isUntrusted : Bool) (h : Vec d) : Vec d :=
  if isUntrusted then scaledOrthProj U h else vecScale U.D h

/-- Helper: inner product of any vector `v` with `scaledOrthProj U h`. -/
theorem dotZ_scaledOrthProj {d r : Nat} (U : OrthBasis d r) (v h : Vec d) :
    dotZ v (scaledOrthProj U h) =
      U.D * dotZ v h - finSumZ (fun k => dotZ (U.cols k) h * dotZ v (U.cols k)) := by
  unfold dotZ scaledOrthProj
  have h1 : ∀ j, v j * (U.D * h j - finSumZ (fun k => dotZ (U.cols k) h * U.cols k j)) =
      (U.D * (v j * h j)) + (-(v j * finSumZ (fun k => dotZ (U.cols k) h * U.cols k j))) := by
    intro j
    rw [Int.mul_sub]
    have hmul : v j * (U.D * h j) = U.D * (v j * h j) := by
      rw [← Int.mul_assoc, Int.mul_comm (v j) U.D, Int.mul_assoc]
    rw [hmul]; omega
  rw [finSumZ_congr h1, finSumZ_add, finSumZ_mul_left]
  have hneg : finSumZ (fun j => -(v j * finSumZ (fun k => dotZ (U.cols k) h * U.cols k j))) =
      -finSumZ (fun j => v j * finSumZ (fun k => dotZ (U.cols k) h * U.cols k j)) := by
    have ha : ∀ j, -(v j * finSumZ (fun k => dotZ (U.cols k) h * U.cols k j)) =
        (-1 : Int) * (v j * finSumZ (fun k => dotZ (U.cols k) h * U.cols k j)) := by
      intro j; omega
    rw [finSumZ_congr ha, finSumZ_mul_left]; omega
  rw [hneg]
  have hswap : finSumZ (fun j => v j * finSumZ (fun k => dotZ (U.cols k) h * U.cols k j)) =
      finSumZ (fun k => dotZ (U.cols k) h * finSumZ (fun j => v j * U.cols k j)) := by
    have hL : ∀ j, v j * finSumZ (fun k => dotZ (U.cols k) h * U.cols k j) =
        finSumZ (fun k => v j * (dotZ (U.cols k) h * U.cols k j)) :=
      fun j => (finSumZ_mul_left (v j) _).symm
    rw [finSumZ_congr hL, finSumZ_swap]
    apply finSumZ_congr
    intro k
    rw [← finSumZ_mul_left]
    apply finSumZ_congr
    intro j
    rw [← Int.mul_assoc, Int.mul_comm (v j) (dotZ (U.cols k) h), Int.mul_assoc]
  rw [hswap]
  unfold dotZ
  omega

/-- THEOREM 1 (Exact Control-Subspace Non-Interference):
    For ANY benign untrusted activation `h_benign` and ANY arbitrarily large adversarial
    perturbation `delta_adv`, projecting out `U_ctrl_tilde` annihilates EVERY control basis
    direction `U.cols i` IDENTICALLY to 0! -/
theorem opbp_exact_control_non_interference {d r : Nat}
    (U : OrthBasis d r) (i : Fin r) (h_benign delta_adv : Vec d) :
    dotZ (U.cols i) (scaledOrthProj U (vecAdd h_benign delta_adv)) = 0 := by
  rw [dotZ_scaledOrthProj]
  have hsingle : finSumZ (fun k => dotZ (U.cols k) (vecAdd h_benign delta_adv) * dotZ (U.cols i) (U.cols k)) =
      dotZ (U.cols i) (vecAdd h_benign delta_adv) * U.D := by
    have h0 : ∀ k : Fin r, k ≠ i →
        dotZ (U.cols k) (vecAdd h_benign delta_adv) * dotZ (U.cols i) (U.cols k) = 0 := by
      intro k hk
      have hne : i ≠ k := fun h => hk h.symm
      rw [U.orth i k]; simp [hne]
    rw [finSumZ_single i _ h0, U.orth i i]; simp
  rw [hsingle, Int.mul_comm]
  omega

/-- THEOREM 1B (Exact Control-Span Non-Interference for Arbitrary Linear Combinations of Control Vectors): -/
theorem opbp_exact_control_span_non_interference {d r : Nat}
    (U : OrthBasis d r) (coeff : Fin r → Int) (h_benign delta_adv : Vec d) :
    let c : Vec d := fun j => finSumZ (fun i => coeff i * U.cols i j)
    dotZ c (scaledOrthProj U (vecAdd h_benign delta_adv)) = 0 := by
  intro c
  unfold dotZ
  have h1 : ∀ j, c j * scaledOrthProj U (vecAdd h_benign delta_adv) j =
      finSumZ (fun i => coeff i * (U.cols i j * scaledOrthProj U (vecAdd h_benign delta_adv) j)) := by
    intro j
    dsimp [c]
    rw [← finSumZ_mul_right]
    apply finSumZ_congr
    intro i
    rw [Int.mul_assoc]
  rw [finSumZ_congr h1, finSumZ_swap]
  have hzero : ∀ i : Fin r,
      finSumZ (fun j => coeff i * (U.cols i j * scaledOrthProj U (vecAdd h_benign delta_adv) j)) = 0 := by
    intro i
    rw [finSumZ_mul_left]
    have hni := opbp_exact_control_non_interference U i h_benign delta_adv
    unfold dotZ at hni
    rw [hni, Int.mul_zero]
  rw [finSumZ_congr hzero, finSumZ_zero]

/-- THEOREM 2A (Exact Semantic-Vector Fixed Point):
    Any semantic content vector `s` orthogonal to `U_ctrl_tilde` is fixed identically (up to `D`). -/
theorem opbp_semantic_vector_fixed {d r : Nat}
    (U : OrthBasis d r) (s : Vec d) (horth : ∀ k : Fin r, dotZ (U.cols k) s = 0) :
    ∀ j : Fin d, scaledOrthProj U s j = U.D * s j := by
  intro j
  unfold scaledOrthProj
  have hz : ∀ k : Fin r, dotZ (U.cols k) s * U.cols k j = 0 := by
    intro k; rw [horth k, Int.zero_mul]
  rw [finSumZ_congr hz, finSumZ_zero]; omega

/-- THEOREM 2B (Exact Zero-Distortion Semantic Readout Preservation):
    For EVERY semantic direction `s _|_ U_ctrl_tilde` and EVERY untrusted token vector `h`,
    `<s, P_perp h> = D * <s, h>` identically! -/
theorem opbp_exact_semantic_readout {d r : Nat}
    (U : OrthBasis d r) (s h : Vec d) (horth : ∀ k : Fin r, dotZ (U.cols k) s = 0) :
    dotZ s (scaledOrthProj U h) = U.D * dotZ s h := by
  rw [dotZ_scaledOrthProj]
  have hz : ∀ k : Fin r, dotZ (U.cols k) h * dotZ s (U.cols k) = 0 := by
    intro k
    rw [dotZ_comm s (U.cols k), horth k, Int.mul_zero]
  rw [finSumZ_congr hz, finSumZ_zero]; omega

/-- The scaled projector is self-adjoint for the integer dot product. -/
theorem scaledOrthProj_symmetric {d r : Nat} (U : OrthBasis d r) (v w : Vec d) :
    dotZ (scaledOrthProj U v) w = dotZ v (scaledOrthProj U w) := by
  rw [dotZ_comm (scaledOrthProj U v) w, dotZ_scaledOrthProj, dotZ_scaledOrthProj,
    dotZ_comm w v]
  have hterm (i : Fin r) :
      dotZ (U.cols i) v * dotZ w (U.cols i) =
        dotZ (U.cols i) w * dotZ v (U.cols i) := by
    rw [dotZ_comm w (U.cols i), dotZ_comm v (U.cols i), Int.mul_comm]
  rw [finSumZ_congr hterm]

/-- Every projected vector is orthogonal to every control column. -/
theorem scaledOrthProj_orthogonal {d r : Nat} (U : OrthBasis d r) (v : Vec d) :
    ∀ i : Fin r, dotZ (U.cols i) (scaledOrthProj U v) = 0 := by
  intro i
  have hadd : vecAdd v (fun _ => 0) = v := funext (fun j => Int.add_zero (v j))
  simpa only [hadd] using opbp_exact_control_non_interference U i v (fun _ => 0)

/-- Applying the scaled projector twice multiplies the first output by `D`. -/
theorem scaledOrthProj_idempotent {d r : Nat} (U : OrthBasis d r) (v : Vec d) :
    scaledOrthProj U (scaledOrthProj U v) = vecScale U.D (scaledOrthProj U v) :=
  funext (opbp_semantic_vector_fixed U (scaledOrthProj U v) (scaledOrthProj_orthogonal U v))

/-- For positive `D`, the kernel consists of the vectors whose `D`-multiple
    is an integer linear combination of the columns. -/
theorem scaledOrthProj_kernel_iff {d r : Nat} (U : OrthBasis d r)
    (hD : 0 < U.D) (v : Vec d) :
    scaledOrthProj U v = (fun _ => 0) ↔
      ∃ coeff : Vec r, vecScale U.D v = matVec (fun j i => U.cols i j) coeff := by
  constructor
  · intro hzero
    refine ⟨fun i => dotZ (U.cols i) v, funext (fun j => ?_)⟩
    have hj := congrFun hzero j
    change U.D * v j - finSumZ (fun i => dotZ (U.cols i) v * U.cols i j) = 0 at hj
    change U.D * v j = finSumZ (fun i => U.cols i j * dotZ (U.cols i) v)
    rw [← finSumZ_congr (fun i => Int.mul_comm (dotZ (U.cols i) v) (U.cols i j))]
    exact Int.sub_eq_zero.mp hj
  · rintro ⟨coeff, hspan⟩
    have hcoeff (i : Fin r) : dotZ (U.cols i) v = coeff i := by
      have hgram :
          dotZ (U.cols i) (matVec (fun j k => U.cols k j) coeff) = U.D * coeff i := by
        rw [dotZ_matVec_adj]
        change finSumZ (fun k => dotZ (U.cols k) (U.cols i) * coeff k) = U.D * coeff i
        have hzero : ∀ k, k ≠ i → dotZ (U.cols k) (U.cols i) * coeff k = 0 := by
          intro k hk
          simp [U.orth k i, hk]
        rw [finSumZ_single i _ hzero, U.orth i i, ite_eq_left rfl]
      rw [← hspan, dotZ_scale_right] at hgram
      exact Int.eq_of_mul_eq_mul_left (Int.ne_of_gt hD) hgram
    funext j
    have hj := congrFun hspan j
    change U.D * v j = finSumZ (fun i => U.cols i j * coeff i) at hj
    have hterm (i : Fin r) : dotZ (U.cols i) v * U.cols i j = U.cols i j * coeff i := by
      rw [hcoeff i, Int.mul_comm]
    unfold scaledOrthProj
    rw [finSumZ_congr hterm, ← hj, Int.sub_self]

/-- Each control column belongs to the kernel of the positive-scale projector. -/
theorem scaledOrthProj_col_zero {d r : Nat} (U : OrthBasis d r)
    (hD : 0 < U.D) (i : Fin r) :
    scaledOrthProj U (U.cols i) = (fun _ => 0) := by
  refine (scaledOrthProj_kernel_iff U hD (U.cols i)).2
    ⟨fun k => if k = i then U.D else 0, funext (fun j => ?_)⟩
  change U.D * U.cols i j = finSumZ (fun k => U.cols k j * (if k = i then U.D else 0))
  have hzero : ∀ k, k ≠ i → U.cols k j * (if k = i then U.D else 0) = 0 := by
    intro k hk
    simp [hk]
  rw [finSumZ_single i _ hzero, ite_eq_left rfl, Int.mul_comm]

/-- The orthogonal complement is the set of vectors whose `D`-multiples
    are in the image of the scaled projector. -/
theorem scaledOrthProj_image_iff {d r : Nat} (U : OrthBasis d r)
    (hD : 0 < U.D) (v : Vec d) :
    (∃ x : Vec d, scaledOrthProj U x = vecScale U.D v) ↔
      ∀ i : Fin r, dotZ (U.cols i) v = 0 := by
  constructor
  · rintro ⟨x, hx⟩ i
    have hzero := scaledOrthProj_orthogonal U x i
    rw [hx, dotZ_scale_right] at hzero
    exact (Int.mul_eq_zero.mp hzero).resolve_left (Int.ne_of_gt hD)
  · intro horth
    exact ⟨v, funext (opbp_semantic_vector_fixed U v horth)⟩

/-- Exactly the vectors orthogonal to all columns are fixed up to the positive scale. -/
theorem scaledOrthProj_eq_scale_iff {d r : Nat} (U : OrthBasis d r)
    (hD : 0 < U.D) (v : Vec d) :
    scaledOrthProj U v = vecScale U.D v ↔
      ∀ i : Fin r, dotZ (U.cols i) v = 0 :=
  ⟨fun hv => (scaledOrthProj_image_iff U hD v).1 ⟨v, hv⟩,
    fun horth => funext (opbp_semantic_vector_fixed U v horth)⟩

/-- THEOREM 3 (Trusted-Channel Bitwise Identity):
    For every trusted token (`isUntrusted = false`), `runtimeMaskProj` equals `D * h` identically. -/
theorem opbp_trusted_channel_identity {d r : Nat} (U : OrthBasis d r) (h : Vec d) :
    runtimeMaskProj U false h = vecScale U.D h := rfl

/-- Multi-token attention value aggregation under runtime privilege masking. -/
def attnValueAgg {T d dv r : Nat}
    (U : OrthBasis d r) (Wv : Mat dv d) (attnW : Fin T → Int)
    (mask : Fin T → Bool) (H : Fin T → Vec d) : Vec dv :=
  fun o => finSumZ (fun t => attnW t * matVec Wv (runtimeMaskProj U (mask t) (H t)) o)

/-- THEOREM 4A (Exact Multi-Token Attention Value-Channel Non-Interference):
    If a control readout `w_ctrl` pulls back via `Wv^T` into `span(U_ctrl_tilde)`, then
    adding ANY arbitrary unbounded adversarial perturbations `delta` to ALL untrusted tokens
    (`mask t = true`) produces EXACT ZERO SHIFT in the attention-aggregated control logit! -/
theorem opbp_attention_exact_non_interference {T d dv r : Nat}
    (U : OrthBasis d r) (Wv : Mat dv d) (attnW : Fin T → Int)
    (mask : Fin T → Bool) (H_benign delta_adv : Fin T → Vec d)
    (w_ctrl : Vec dv) (coeff : Fin r → Int)
    (h_pullback : ∀ j : Fin d, matVec (matT Wv) w_ctrl j = finSumZ (fun i => coeff i * U.cols i j)) :
    let H_adv : Fin T → Vec d := fun t => if mask t then vecAdd (H_benign t) (delta_adv t) else H_benign t
    dotZ w_ctrl (attnValueAgg U Wv attnW mask H_adv) =
      dotZ w_ctrl (attnValueAgg U Wv attnW mask H_benign) := by
  intro H_adv
  unfold dotZ attnValueAgg
  have hrew : ∀ (H : Fin T → Vec d),
      finSumZ (fun o => w_ctrl o * finSumZ (fun t => attnW t * matVec Wv (runtimeMaskProj U (mask t) (H t)) o)) =
      finSumZ (fun t => attnW t * dotZ w_ctrl (matVec Wv (runtimeMaskProj U (mask t) (H t)))) := by
    intro H
    have hL : ∀ o, w_ctrl o * finSumZ (fun t => attnW t * matVec Wv (runtimeMaskProj U (mask t) (H t)) o) =
        finSumZ (fun t => w_ctrl o * (attnW t * matVec Wv (runtimeMaskProj U (mask t) (H t)) o)) :=
      fun o => (finSumZ_mul_left (w_ctrl o) _).symm
    rw [finSumZ_congr hL, finSumZ_swap]
    apply finSumZ_congr
    intro t
    unfold dotZ
    rw [← finSumZ_mul_left]
    apply finSumZ_congr
    intro o
    rw [← Int.mul_assoc, Int.mul_comm (w_ctrl o) (attnW t), Int.mul_assoc]
  rw [hrew H_adv, hrew H_benign]
  apply finSumZ_congr
  intro t
  cases hm : mask t
  · -- Trusted token (`mask t = false`): H_adv t = H_benign t identically!
    simp [H_adv, hm]
  · -- Untrusted token (`mask t = true`): both sides project to 0 via Theorem 1B!
    have hzero_vec : ∀ x : Vec d, dotZ w_ctrl (matVec Wv (scaledOrthProj U x)) = 0 := by
      intro x
      rw [dotZ_matVec_adj]
      have heq : matVec (matT Wv) w_ctrl = (fun j => finSumZ (fun i => coeff i * U.cols i j)) :=
        funext h_pullback
      rw [heq]
      have hadd0 : x = vecAdd x (fun _ => 0) := funext (fun j => by simp [vecAdd])
      rw [hadd0]
      exact opbp_exact_control_span_non_interference U coeff x (fun _ => 0)
    simp only [H_adv, hm, runtimeMaskProj, ite_true]
    rw [hzero_vec (vecAdd (H_benign t) (delta_adv t)), hzero_vec (H_benign t)]

/-- THEOREM 4B (Exact Leakage-Head Value Dampening Contraction):
    Scaling untrusted token value contributions by `0 <= gamma <= S` contracts any nonnegative
    per-token out-of-subspace adversarial shift `err_t <= B` across attention weights `a_t >= 0`
    by the exact factor `gamma`: `sum_{t in U} a_t * gamma * err_t <= gamma * B * sum_{t in U} a_t`. -/
theorem opbp_dampening_exact_contraction {T : Nat}
    (attnW : Fin T → Int) (mask : Fin T → Bool) (err : Fin T → Int)
    (gamma B : Int)
    (h_attn : ∀ t, 0 ≤ attnW t)
    (h_gamma : 0 ≤ gamma)
    (h_err : ∀ t, err t ≤ B) :
    finSumZ (fun t => if mask t then attnW t * (gamma * err t) else 0) ≤
      gamma * B * finSumZ (fun t => if mask t then attnW t else 0) := by
  rw [← finSumZ_mul_left]
  apply finSumZ_le_finSumZ
  intro t
  cases hm : mask t
  · simp
  · simp only [ite_true]
    have h1 : gamma * err t ≤ gamma * B := Int.mul_le_mul_of_nonneg_left (h_err t) h_gamma
    have h2 : attnW t * (gamma * err t) ≤ attnW t * (gamma * B) :=
      Int.mul_le_mul_of_nonneg_left h1 (h_attn t)
    rw [Int.mul_comm (gamma * B) (attnW t)]
    exact h2

/-- Signed contraction with a common positive denominator. The dampened sum
    represents a factor of `gamma / scale` relative to the undampened sum.
    Give trusted tokens weight zero to restrict the sum to untrusted tokens. -/
theorem opbp_dampening_signed_contraction_scaled {T : Nat}
    (attnW err : Fin T → Int) (gamma scale B : Int)
    (h_scale : 0 < scale) (h_attn : ∀ t, 0 ≤ attnW t)
    (h_gamma_nonneg : 0 ≤ gamma) (h_gamma_le : gamma ≤ scale)
    (h_err : ∀ t, -B ≤ err t ∧ err t ≤ B) :
    let mass := finSumZ attnW
    let shift := finSumZ (fun t => gamma * attnW t * err t)
    let baseline := finSumZ (fun t => attnW t * err t);
    -gamma * mass * B ≤ shift ∧ shift ≤ gamma * mass * B ∧
      shift.natAbs ≤ (scale * baseline).natAbs := by
  intro mass shift baseline
  have hfactor : shift = gamma * baseline := by
    dsimp [shift, baseline]
    rw [← finSumZ_mul_left]
    exact finSumZ_congr (fun t => Int.mul_assoc gamma (attnW t) (err t))
  have hlower : -(mass * B) ≤ baseline := by
    have h := finSumZ_le_finSumZ (fun t =>
      Int.mul_le_mul_of_nonneg_left (h_err t).1 (h_attn t))
    rw [finSumZ_mul_right, Int.mul_neg] at h
    exact h
  have hupper : baseline ≤ mass * B := by
    have h := finSumZ_le_finSumZ (fun t =>
      Int.mul_le_mul_of_nonneg_left (h_err t).2 (h_attn t))
    rw [finSumZ_mul_right] at h
    exact h
  rw [hfactor]
  refine ⟨?_, ?_, ?_⟩
  · simpa only [Int.neg_mul, Int.mul_neg, Int.mul_assoc] using
      Int.mul_le_mul_of_nonneg_left hlower h_gamma_nonneg
  · simpa only [Int.mul_assoc] using
      Int.mul_le_mul_of_nonneg_left hupper h_gamma_nonneg
  · rw [Int.natAbs_mul, Int.natAbs_mul]
    have habs : gamma.natAbs ≤ scale.natAbs := Int.ofNat_le.mp (by
      rw [Int.natAbs_of_nonneg h_gamma_nonneg, Int.natAbs_of_nonneg (Int.le_of_lt h_scale)]
      exact h_gamma_le)
    exact Nat.mul_le_mul_right baseline.natAbs habs

/-- Signed symmetric bound and magnitude contraction relative to `gamma = 1`. -/
theorem opbp_dampening_signed_contraction {T : Nat}
    (attnW err : Fin T → Int) (gamma B : Int)
    (h_attn : ∀ t, 0 ≤ attnW t)
    (h_gamma_nonneg : 0 ≤ gamma) (h_gamma_le : gamma ≤ 1)
    (h_err : ∀ t, -B ≤ err t ∧ err t ≤ B) :
    let mass := finSumZ attnW
    let shift := finSumZ (fun t => gamma * attnW t * err t)
    let baseline := finSumZ (fun t => attnW t * err t);
    -gamma * mass * B ≤ shift ∧ shift ≤ gamma * mass * B ∧
      shift.natAbs ≤ baseline.natAbs := by
  simpa only [Int.one_mul] using
    opbp_dampening_signed_contraction_scaled attnW err gamma 1 B
      (by decide) h_attn h_gamma_nonneg h_gamma_le h_err

section Witnesses

private def witnessPair (x y : Int) : Vec 2 := fun i => if i.val = 0 then x else y

private def witnessBasis : OrthBasis 2 1 where
  D := 2
  cols := fun _ => witnessPair 1 1
  orth := by decide

example :
    dotZ (scaledOrthProj witnessBasis (witnessPair 3 1)) (witnessPair 4 1) = 6 ∧
      dotZ (witnessPair 3 1) (scaledOrthProj witnessBasis (witnessPair 4 1)) = 6 := by
  have hleft : dotZ (scaledOrthProj witnessBasis (witnessPair 3 1)) (witnessPair 4 1) = 6 :=
    by decide
  exact ⟨hleft, (scaledOrthProj_symmetric witnessBasis (witnessPair 3 1)
    (witnessPair 4 1)).symm.trans hleft⟩

example :
    dotZ (witnessBasis.cols 0) (scaledOrthProj witnessBasis (witnessPair 3 1)) = 0 ∧
      ∀ j, scaledOrthProj witnessBasis (scaledOrthProj witnessBasis (witnessPair 3 1)) j =
        witnessPair 4 (-4) j := by
  refine ⟨scaledOrthProj_orthogonal witnessBasis (witnessPair 3 1) 0, ?_⟩
  rw [scaledOrthProj_idempotent]
  decide

example : scaledOrthProj witnessBasis (witnessBasis.cols 0) = (fun _ => 0) :=
  scaledOrthProj_col_zero witnessBasis (by decide) 0

private def witnessNonprimitiveBasis : OrthBasis 2 1 where
  D := 4
  cols := fun _ => witnessPair 2 0
  orth := by decide

-- The first unit vector is killed, and its D-multiple has integer column coefficients.
example : scaledOrthProj witnessNonprimitiveBasis (witnessPair 1 0) = (fun _ => 0) := by
  apply (scaledOrthProj_kernel_iff witnessNonprimitiveBasis (by decide) (witnessPair 1 0)).2
  refine ⟨fun _ => 2, funext ?_⟩
  decide

example :
    ¬ ∃ coeff : Vec 1, witnessPair 1 0 = matVec (fun j i => witnessNonprimitiveBasis.cols i j) coeff := by
  rintro ⟨coeff, hspan⟩
  have hj := congrFun hspan (0 : Fin 2)
  change 1 = 0 + 2 * coeff (0 : Fin 1) at hj
  omega

example :
    (∃ x : Vec 2, scaledOrthProj witnessBasis x = vecScale witnessBasis.D (witnessPair 1 (-1))) ∧
      scaledOrthProj witnessBasis (witnessPair 1 (-1)) = vecScale witnessBasis.D (witnessPair 1 (-1)) :=
  ⟨(scaledOrthProj_image_iff witnessBasis (by decide) (witnessPair 1 (-1))).2 (by decide),
    (scaledOrthProj_eq_scale_iff witnessBasis (by decide) (witnessPair 1 (-1))).2 (by decide)⟩

private def witnessMass : Int := finSumZ (witnessPair 2 3)

private def witnessShift (gamma : Int) : Int :=
  finSumZ (fun t => gamma * witnessPair 2 3 t * witnessPair 1 (-2) t)

example :
    -1 * witnessMass * 2 ≤ witnessShift 1 ∧ witnessShift 1 ≤ 1 * witnessMass * 2 ∧
      (witnessShift 1).natAbs ≤ (witnessShift 1).natAbs := by
  simpa only [witnessMass, witnessShift, Int.one_mul] using
    opbp_dampening_signed_contraction (witnessPair 2 3) (witnessPair 1 (-2)) 1 2
      (by decide) (by decide) (by decide) (by decide)

-- With a shared denominator of three, the signed shift is (-8)/3, compared
-- with the undampened shift of (-12)/3.
example :
    -2 * witnessMass * 2 ≤ witnessShift 2 ∧ witnessShift 2 ≤ 2 * witnessMass * 2 ∧
      (witnessShift 2).natAbs ≤ (witnessShift 3).natAbs := by
  have hbaseline : witnessShift 3 = 3 * finSumZ (fun t => witnessPair 2 3 t * witnessPair 1 (-2) t) := by
    decide
  rw [hbaseline]
  simpa only [witnessMass, witnessShift] using
    opbp_dampening_signed_contraction_scaled (witnessPair 2 3) (witnessPair 1 (-2)) 2 3 2
      (by decide) (by decide) (by decide) (by decide) (by decide)

example :
    witnessMass = 5 ∧ witnessShift 0 = 0 ∧ witnessShift 1 = -4 ∧
      witnessShift 2 = -8 ∧ witnessShift 3 = -12 ∧
      (witnessShift 2).natAbs < (witnessShift 3).natAbs := by decide

end Witnesses

end OpbpTheory
