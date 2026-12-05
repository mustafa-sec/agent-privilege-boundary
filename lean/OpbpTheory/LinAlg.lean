/-
  OpbpTheory/LinAlg.lean
  Standalone Pure Lean 4.36.0 (Init-only, zero external dependencies).
  Exact integer finite-dimensional linear algebra, inner products, and exact scaled
  orthogonal projectors over Fin d -> Int.
-/
namespace OpbpTheory

abbrev Vec (d : Nat) := Fin d → Int
abbrev Mat (m n : Nat) := Fin m → Fin n → Int

def finSumAux : (k : Nat) → (Nat → Int) → Int
  | 0, _ => 0
  | k + 1, f => finSumAux k f + f k

def finSumZ {n : Nat} (f : Fin n → Int) : Int :=
  finSumAux n (fun k => if h : k < n then f ⟨k, h⟩ else 0)

theorem finSumAux_congr {k : Nat} {f g : Nat → Int} (h : ∀ i, i < k → f i = g i) :
    finSumAux k f = finSumAux k g := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [finSumAux]
    rw [ih (fun i hi => h i (Nat.lt_succ_of_lt hi)), h k (Nat.lt_succ_self k)]

theorem finSumZ_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    finSumZ f = finSumZ g := by
  unfold finSumZ
  apply finSumAux_congr
  intro i hi
  simp [hi, h ⟨i, hi⟩]

theorem finSumAux_zero (k : Nat) : finSumAux k (fun _ => 0) = 0 := by
  induction k with
  | zero => rfl
  | succ k ih => simp [finSumAux, ih]

theorem finSumZ_zero {n : Nat} : finSumZ (fun (_ : Fin n) => (0 : Int)) = 0 := by
  unfold finSumZ
  have h : ∀ i, i < n → (if h : i < n then (0 : Int) else 0) = 0 := by intro i _; split <;> rfl
  rw [finSumAux_congr h, finSumAux_zero]

theorem finSumAux_add (k : Nat) (f g : Nat → Int) :
    finSumAux k (fun i => f i + g i) = finSumAux k f + finSumAux k g := by
  induction k with
  | zero => simp [finSumAux]
  | succ k ih =>
    simp only [finSumAux, ih]
    omega

theorem finSumZ_add {n : Nat} (f g : Fin n → Int) :
    finSumZ (fun i => f i + g i) = finSumZ f + finSumZ g := by
  unfold finSumZ
  have h : ∀ i, i < n →
      (if h : i < n then f ⟨i, h⟩ + g ⟨i, h⟩ else 0) =
      (if h : i < n then f ⟨i, h⟩ else 0) + (if h : i < n then g ⟨i, h⟩ else 0) := by
    intro i hi; simp [hi]
  rw [finSumAux_congr h, finSumAux_add]

theorem finSumAux_mul_left (k : Nat) (c : Int) (f : Nat → Int) :
    finSumAux k (fun i => c * f i) = c * finSumAux k f := by
  induction k with
  | zero => simp [finSumAux]
  | succ k ih =>
    simp only [finSumAux, ih, Int.mul_add]

theorem finSumZ_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSumZ (fun i => c * f i) = c * finSumZ f := by
  unfold finSumZ
  have h : ∀ i, i < n →
      (if h : i < n then c * f ⟨i, h⟩ else 0) = c * (if h : i < n then f ⟨i, h⟩ else 0) := by
    intro i hi; simp [hi]
  rw [finSumAux_congr h, finSumAux_mul_left]

theorem finSumZ_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSumZ (fun i => f i * c) = finSumZ f * c := by
  have h1 : ∀ i, f i * c = c * f i := fun i => Int.mul_comm (f i) c
  rw [finSumZ_congr h1, finSumZ_mul_left, Int.mul_comm]

theorem finSumZ_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    finSumZ (fun i => finSumZ (fun j => f i j)) = finSumZ (fun j => finSumZ (fun i => f i j)) := by
  unfold finSumZ
  induction m with
  | zero =>
    simp only [finSumAux]
    have h0 : ∀ j, j < n → (if h : j < n then (0 : Int) else 0) = 0 := by intro j hj; simp [hj]
    rw [finSumAux_congr h0, finSumAux_zero]
  | succ m ih =>
    simp only [finSumAux]
    have hlt : m < m + 1 := Nat.lt_succ_self m
    simp only [hlt, dite_true]
    have hpre : finSumAux m (fun k => if hk : k < m + 1 then
        finSumAux n (fun j => if hj : j < n then f ⟨k, hk⟩ ⟨j, hj⟩ else 0) else 0) =
      finSumAux m (fun k => if hk : k < m then
        finSumAux n (fun j => if hj : j < n then f ⟨k, Nat.lt_succ_of_lt hk⟩ ⟨j, hj⟩ else 0) else 0) := by
      apply finSumAux_congr
      intro k hk
      simp [hk, Nat.lt_succ_of_lt hk]
    rw [hpre, ih (fun i j => f ⟨i.val, Nat.lt_succ_of_lt i.isLt⟩ j)]
    rw [← finSumAux_add]
    apply finSumAux_congr
    intro j hj
    simp only [hj, dite_true]
    have hinner : finSumAux m (fun k => if hk : k < m then f ⟨k, Nat.lt_succ_of_lt hk⟩ ⟨j, hj⟩ else 0) =
        finSumAux m (fun k => if hk : k < m + 1 then f ⟨k, hk⟩ ⟨j, hj⟩ else 0) := by
      apply finSumAux_congr
      intro k hk
      simp [hk, Nat.lt_succ_of_lt hk]
    rw [hinner]

theorem finSumZ_single {n : Nat} (idx : Fin n) (f : Fin n → Int)
    (hzero : ∀ i : Fin n, i ≠ idx → f i = 0) :
    finSumZ f = f idx := by
  unfold finSumZ
  suffices ∀ (k : Nat) (hk : k ≤ n),
      finSumAux k (fun i => if hi : i < n then f ⟨i, hi⟩ else 0) =
      if idx.val < k then f idx else 0 by
    have h := this n (Nat.le_refl n)
    simp [idx.isLt] at h
    exact h
  intro k hk
  induction k with
  | zero => simp [finSumAux]
  | succ k ih =>
    simp only [finSumAux]
    rw [ih (Nat.le_of_succ_le hk)]
    have hkn : k < n := hk
    by_cases hlt : idx.val < k
    · have hlt' : idx.val < k + 1 := Nat.lt_succ_of_lt hlt
      have hne : (⟨k, hkn⟩ : Fin n) ≠ idx := by
        intro heq
        have hv : k = idx.val := congrArg Fin.val heq
        omega
      simp [hlt, hlt', hkn, hzero ⟨k, hkn⟩ hne]
    · by_cases heq : idx.val = k
      · have hlt' : idx.val < k + 1 := by omega
        have hfin : (⟨k, hkn⟩ : Fin n) = idx := Fin.ext heq.symm
        simp [hlt, hlt', hkn, hfin]
      · have hlt' : ¬ (idx.val < k + 1) := by omega
        have hne : (⟨k, hkn⟩ : Fin n) ≠ idx := by
          intro h; have hv : k = idx.val := congrArg Fin.val h; omega
        simp [hlt, hlt', hkn, hzero ⟨k, hkn⟩ hne]

def dotZ {d : Nat} (u v : Vec d) : Int :=
  finSumZ (fun i => u i * v i)

def vecAdd {d : Nat} (u v : Vec d) : Vec d := fun i => u i + v i
def vecSub {d : Nat} (u v : Vec d) : Vec d := fun i => u i - v i
def vecScale {d : Nat} (c : Int) (u : Vec d) : Vec d := fun i => c * u i

def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => finSumZ (fun j => A i j * x j)

def matT {m n : Nat} (A : Mat m n) : Mat n m := fun j i => A i j

theorem dotZ_comm {d : Nat} (u v : Vec d) : dotZ u v = dotZ v u := by
  unfold dotZ
  exact finSumZ_congr (fun i => Int.mul_comm (u i) (v i))

theorem dotZ_add_right {d : Nat} (u v w : Vec d) :
    dotZ u (vecAdd v w) = dotZ u v + dotZ u w := by
  unfold dotZ vecAdd
  rw [← finSumZ_add]
  exact finSumZ_congr (fun i => Int.mul_add (u i) (v i) (w i))

theorem dotZ_sub_right {d : Nat} (u v w : Vec d) :
    dotZ u (vecSub v w) = dotZ u v - dotZ u w := by
  unfold dotZ vecSub
  have h : ∀ i, u i * (v i - w i) = u i * v i + (-(u i * w i)) := by
    intro i; rw [Int.mul_sub]; omega
  rw [finSumZ_congr h, finSumZ_add]
  have hneg : finSumZ (fun i => -(u i * w i)) = -finSumZ (fun i => u i * w i) := by
    have h1 : ∀ i, -(u i * w i) = (-1 : Int) * (u i * w i) := by intro i; omega
    rw [finSumZ_congr h1, finSumZ_mul_left]; omega
  rw [hneg]; omega

theorem dotZ_scale_right {d : Nat} (c : Int) (u v : Vec d) :
    dotZ u (vecScale c v) = c * dotZ u v := by
  unfold dotZ vecScale
  rw [← finSumZ_mul_left]
  exact finSumZ_congr (fun i => by rw [← Int.mul_assoc, Int.mul_comm (u i) c, Int.mul_assoc])

theorem dotZ_matVec_adj {m n : Nat} (w : Vec m) (A : Mat m n) (x : Vec n) :
    dotZ w (matVec A x) = dotZ (matVec (matT A) w) x := by
  unfold dotZ matVec matT
  have hL : ∀ i, w i * finSumZ (fun j => A i j * x j) = finSumZ (fun j => w i * (A i j * x j)) :=
    fun i => (finSumZ_mul_left (w i) (fun j => A i j * x j)).symm
  rw [finSumZ_congr hL, finSumZ_swap]
  apply finSumZ_congr
  intro j
  rw [← finSumZ_mul_right]
  exact finSumZ_congr (fun i => by
    rw [Int.mul_comm (A i j) (w i), Int.mul_assoc])

theorem finSumZ_le_finSumZ {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i ≤ g i) :
    finSumZ f ≤ finSumZ g := by
  unfold finSumZ
  suffices ∀ (k : Nat), finSumAux k (fun i => if hi : i < n then f ⟨i, hi⟩ else 0) ≤
      finSumAux k (fun i => if hi : i < n then g ⟨i, hi⟩ else 0) from this n
  intro k
  induction k with
  | zero => simp [finSumAux]
  | succ k ih =>
    simp only [finSumAux]
    by_cases hk : k < n
    · simp only [hk, dite_true]
      have hfg := h ⟨k, hk⟩
      omega
    · simp only [hk, dite_false]
      omega

end OpbpTheory
