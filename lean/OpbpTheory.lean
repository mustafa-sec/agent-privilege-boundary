/-
  OpbpTheory.lean
  Top-level entrypoint and axiom audit for standalone Pure Lean 4.36.0 (Init-only)
  formalization of Orthogonal Privilege Boundary Projection (OPBP).
-/
import OpbpTheory.LinAlg
import OpbpTheory.NonInterference

#print axioms OpbpTheory.opbp_exact_control_non_interference
#print axioms OpbpTheory.opbp_exact_control_span_non_interference
#print axioms OpbpTheory.opbp_semantic_vector_fixed
#print axioms OpbpTheory.opbp_exact_semantic_readout
#print axioms OpbpTheory.opbp_trusted_channel_identity
#print axioms OpbpTheory.opbp_attention_exact_non_interference
#print axioms OpbpTheory.opbp_dampening_exact_contraction
