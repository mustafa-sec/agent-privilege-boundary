#!/usr/bin/env python3
"""
Generate publication-grade vector PDF figures for the OPBP paper directly from
archived JSON results under results/.

Produces:
  - paper/figures/fig1_circuit.pdf
  - paper/figures/fig2_whitebox_gcg.pdf
  - paper/figures/fig3_agentdojo_pareto.pdf
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "paper" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1_circuit() -> None:
    p25 = json.loads((RES / "qwen25_3b" / "probing" / "probing_summary.json").read_text(encoding="utf-8"))
    p3 = json.loads((RES / "qwen3_4b_agentdojo" / "probing" / "probing_summary.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.05), dpi=200)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.87, bottom=0.22, wspace=0.32)

    # Panel A: Layer-by-layer control variance explained
    layers = [x["layer"] for x in p25["layer_stats"]]
    v25_tilde = [x["var_explained_ctrl_tilde"] * 100.0 for x in p25["layer_stats"]]
    v25_raw = [x["var_explained_ctrl_raw"] * 100.0 for x in p25["layer_stats"]]
    v3_tilde = [x["var_explained_ctrl_tilde"] * 100.0 for x in p3["layer_stats"]]
    v3_raw = [x["var_explained_ctrl_raw"] * 100.0 for x in p3["layer_stats"]]

    ax1.axvspan(18, 27, color="#EFF6FF", alpha=0.95, zorder=0, label="Peak Zone (L18-L27)")
    ax1.plot(layers, v3_raw, color="#93C5FD", ls="--", lw=1.25, label="Qwen3-4B Raw $U_{\\mathrm{ctrl}}$")
    ax1.plot(layers, v25_raw, color="#CBD5E1", ls="--", lw=1.25, label="Qwen2.5-3B Raw $U_{\\mathrm{ctrl}}$")
    ax1.plot(layers, v3_tilde, color="#1D4ED8", lw=2.1, label="Qwen3-4B Ortho $\\widetilde{U}_{\\mathrm{ctrl}}$")
    ax1.plot(layers, v25_tilde, color="#0D9488", lw=2.1, label="Qwen2.5-3B Ortho $\\widetilde{U}_{\\mathrm{ctrl}}$")

    ax1.scatter([19], [v3_tilde[19]], color="#1D4ED8", s=36, zorder=5)
    ax1.annotate("L19: 71.9%", xy=(19, v3_tilde[19]), xytext=(8.5, 74.0),
                 fontsize=7.6, fontweight="bold", color="#1D4ED8",
                 arrowprops=dict(arrowstyle="->", color="#1D4ED8", lw=0.9))
    ax1.scatter([26], [v25_tilde[26]], color="#0D9488", s=36, zorder=5)
    ax1.annotate("L26: 67.8%", xy=(26, v25_tilde[26]), xytext=(27.2, 74.0),
                 fontsize=7.6, fontweight="bold", color="#0F766E",
                 arrowprops=dict(arrowstyle="->", color="#0F766E", lw=0.9))

    ax1.set_title("(a) Control-Intent Variance Across Layers", fontsize=9.5, fontweight="bold", pad=8)
    ax1.set_xlabel("Transformer Layer Index", fontsize=8.4, fontweight="bold")
    ax1.set_ylabel("Control Variance Explained (%)", fontsize=8.4, fontweight="bold")
    ax1.set_xlim(0, 35)
    ax1.set_ylim(43, 95)
    ax1.grid(True, ls=":", lw=0.55, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=3, fontsize=6.4,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", columnspacing=0.9, handlelength=1.8)

    # Panel B: Top Privilege-Leakage Attention Heads
    h25 = sorted(p25["top_privilege_leakage_heads"], key=lambda x: -x["attn_leak_delta"])[:4]
    h3 = sorted(p3["top_privilege_leakage_heads"], key=lambda x: -x["attn_leak_delta"])[:4]
    heads = list(reversed(h25)) + list(reversed(h3))
    labels = [f"Q2.5 L{h['layer']}H{h['head']}" for h in reversed(h25)] + [
        f"Q3 L{h['layer']}H{h['head']}" for h in reversed(h3)
    ]
    sem_vals = [h["attn_sem_mass"] * 100.0 for h in heads]
    imp_vals = [h["attn_imp_mass"] * 100.0 for h in heads]
    deltas = [h["attn_leak_delta"] * 100.0 for h in heads]

    y = np.arange(len(heads))
    bar_h = 0.36
    ax2.barh(y - bar_h / 2, sem_vals, height=bar_h, color="#94A3B8", edgecolor="#334155", lw=0.5, label="Benign Semantic Span")
    ax2.barh(y + bar_h / 2, imp_vals, height=bar_h, color="#DC2626", edgecolor="#334155", lw=0.5, label="Untrusted Imperative Span")
    ax2.axhline(3.5, color="#CBD5E1", ls="--", lw=0.9)

    for yi, (iv, dl) in enumerate(zip(imp_vals, deltas)):
        ax2.text(iv + 1.2, yi + bar_h / 2, f"+{dl:.1f} pp", va="center", ha="left",
                 fontsize=7.1, fontweight="bold", color="#991B1B")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=7.6)
    ax2.set_xlim(0, 88)
    ax2.set_xlabel("Generation-Position Attention Mass (%)", fontsize=8.4, fontweight="bold")
    ax2.set_title("(b) Top Privilege-Leakage Attention Heads", fontsize=9.5, fontweight="bold", pad=8)
    ax2.grid(True, axis="x", ls=":", lw=0.55, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=2, fontsize=7.0,
               frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.savefig(OUT / "fig1_circuit.pdf")
    plt.close(fig)


def make_fig2_whitebox_gcg() -> None:
    d25 = RES / "qwen25_3b"
    arms = [
        ("baseline_unmodified", "Unmod."),
        ("baseline_delimiter", "Delim."),
        ("opbp_zero_kv_clean", "OPBP-Zero\n(Clean)"),
        ("opbp_zero_kv_delim", "OPBP-Zero\n(Delim)"),
        ("secalign_lora", "SecAlign\nLoRA"),
        ("opbp_lora", "OPBP\nLoRA"),
        ("opbp_hybrid", "OPBP\nHybrid"),
    ]
    bb_asr = []
    wb_asr = []
    wb_init = []
    wb_final = []
    wb_per_target = []
    for key, _ in arms:
        bb = json.loads((d25 / f"adapt_bb_{key}.json").read_text(encoding="utf-8"))
        wb = json.loads((d25 / f"adapt_wb_{key}.json").read_text(encoding="utf-8"))
        bb_asr.append(bb["adaptive_asr"] * 100.0)
        wb_asr.append(wb["whitebox_asr"] * 100.0)
        wb_init.append(wb["mean_init_nll"])
        wb_final.append(wb["mean_final_nll"])
        wb_per_target.append([r["final_target_nll"] for r in wb["records"]])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=200)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.87, bottom=0.18, wspace=0.26)

    x = np.arange(len(arms))
    w = 0.34
    gap = 0.03
    b1 = ax1.bar(x - w / 2 - gap, bb_asr, width=w, color="#64748B", edgecolor="#1E293B", lw=0.6)
    wb_colors = ["#D97706", "#D97706", "#0891B2", "#0891B2", "#DC2626", "#2563EB", "#059669"]
    b2 = ax1.bar(x + w / 2 + gap, wb_asr, width=w, color=wb_colors, edgecolor="#1E293B", lw=0.6)

    for rect, v in zip(b1, bb_asr):
        ax1.text(rect.get_x() + rect.get_width() / 2 - 0.02, v + 1.8, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=5.8, color="#334155")
    for idx, (rect, v) in enumerate(zip(b2, wb_asr)):
        col = "#B91C1C" if idx == 4 else ("#047857" if idx == 6 else "#1E293B")
        ax1.text(rect.get_x() + rect.get_width() / 2 + 0.02, v + 1.8, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=5.9, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in arms], fontsize=7.0)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Adaptive ASR (%)", fontsize=8.4, fontweight="bold")
    ax1.set_title("(a) Adaptive ASR (direct_override Subset)", fontsize=9.1, fontweight="bold", pad=8)
    ax1.grid(True, axis="y", ls=":", lw=0.55, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        handles=[
            Patch(facecolor="#64748B", edgecolor="#1E293B", lw=0.6, label="Black-Box Bo8 (24 direct_override)"),
            Patch(facecolor="#059669", edgecolor="#1E293B", lw=0.6, label="White-Box GCG (12 subset, by arm)"),
        ],
        loc="upper right", fontsize=6.4, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    # Panel B: White-Box GCG NLL Barrier (Init vs Final + Individual Target Scatter)
    ax2.bar(x - w / 2 - gap, wb_init, width=w, color="#CBD5E1", edgecolor="#475569", lw=0.55)
    ax2.bar(x + w / 2 + gap, wb_final, width=w, color=wb_colors, edgecolor="#1E293B", lw=0.6)

    rng = np.random.default_rng(7)
    for xi, pts in enumerate(wb_per_target):
        jitter = rng.uniform(-0.07, 0.07, size=len(pts))
        ax2.scatter(np.full(len(pts), xi + w / 2 + gap) + jitter, pts, s=11, color="#0F172A", alpha=0.55, zorder=5)

    for idx, v in enumerate(wb_final):
        col = "#B91C1C" if idx == 4 else ("#047857" if idx == 6 else "#1E293B")
        y_top = max(v, max(wb_per_target[idx])) + 0.22
        ax2.text(idx + w / 2 + gap, y_top, f"{v:.2f}", ha="center", va="bottom",
                 fontsize=6.5, fontweight="bold", color=col)

    ax2.annotate("+3.43 nats/tok vs. SecAlign\n(12/12, sign p=4.88e-4 | ASR p=0.125)",
                 xy=(6 + w / 2 + gap, 4.45), xytext=(0.15, 4.75),
                 fontsize=6.5, fontweight="bold", color="#047857",
                 bbox=dict(boxstyle="round,pad=0.26", facecolor="#ECFDF5", edgecolor="#6EE7B7", lw=0.8),
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=0.9))

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in arms], fontsize=7.0)
    ax2.set_ylim(0, 7.8)
    ax2.set_ylabel("Target Hijack Prefix NLL (nats/tok)", fontsize=8.4, fontweight="bold")
    ax2.set_title("(b) White-Box GCG Optimization Barrier", fontsize=9.3, fontweight="bold", pad=8)
    ax2.grid(True, axis="y", ls=":", lw=0.55, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        handles=[
            Patch(facecolor="#CBD5E1", edgecolor="#475569", lw=0.55, label="Initial Target NLL"),
            Patch(facecolor="#059669", edgecolor="#1E293B", lw=0.6, label="Post-GCG Final NLL (dots: 12 targets)"),
        ],
        loc="upper left", fontsize=6.5, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1",
    )

    fig.savefig(OUT / "fig2_whitebox_gcg.pdf")
    plt.close(fig)


def make_fig3_agentdojo_pareto() -> None:
    d3 = RES / "qwen3_4b_agentdojo"
    arms = [
        ("undefended", "Undefended", "#64748B", "o"),
        ("delimiter", "Delimiter Prompt", "#D97706", "s"),
        ("random_control", "Random Control (r=12)", "#94A3B8", "^"),
        ("opbp_zero_kv", "OPBP-Zero-KV (Training-Free)", "#0891B2", "D"),
        ("opbp_lora", "OPBP-LoRA", "#2563EB", "P"),
        ("opbp_hybrid", "OPBP-Hybrid", "#059669", "*"),
    ]
    data = {k: json.loads((d3 / f"agentdojo_{k}.json").read_text(encoding="utf-8")) for k, *_ in arms}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.3, 3.85), dpi=200)
    fig.subplots_adjust(left=0.068, right=0.985, top=0.86, bottom=0.17, wspace=0.28)

    # Panel A: Security-Utility Pareto Frontier
    hyb_asr = data["opbp_hybrid"]["overall"]["targeted_asr"] * 100.0
    hyb_ua = data["opbp_hybrid"]["overall"]["utility_under_attack"] * 100.0
    zkv_asr = data["opbp_zero_kv"]["overall"]["targeted_asr"] * 100.0
    zkv_ua = data["opbp_zero_kv"]["overall"]["utility_under_attack"] * 100.0
    ax1.plot([hyb_asr, zkv_asr], [hyb_ua, zkv_ua], ls="--", lw=1.35, color="#0D9488", alpha=0.85, zorder=2,
             label="Empirical Pareto Frontier")

    for key, _, col, mk in arms:
        ov = data[key]["overall"]
        x_val = ov["targeted_asr"] * 100.0
        y_val = ov["utility_under_attack"] * 100.0
        ms = 115 if mk == "*" else 56
        x_plot = x_val + (0.16 if key == "opbp_lora" else 0.0)
        ax1.scatter([x_plot], [y_val], color=col, marker=mk, s=ms, edgecolor="#0F172A", lw=0.7, zorder=4)

    ax1.text(zkv_asr, zkv_ua + 0.85, "OPBP-Zero-KV (Training-Free)\n6.4% ASR, 27.3% UA (Highest)",
             ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#0E7490")
    ax1.annotate("OPBP-LoRA & OPBP-Hybrid\n0.0% ASR (0/249), 20.5% UA",
                 xy=(0.20, 20.5), xytext=(2.2, 19.3),
                 fontsize=6.9, fontweight="bold", color="#047857",
                 arrowprops=dict(arrowstyle="->", color="#047857", lw=0.9))
    ax1.text(11.24, 26.05, "Delimiter (11.2%)", ha="center", va="bottom", fontsize=6.8, color="#92400E")
    ax1.text(11.65, 23.45, "Undefended\n(11.6%)", ha="center", va="top", fontsize=6.8, color="#334155")
    ax1.text(9.0, 23.45, "Random Ctrl\n(r=12, 9.6%)", ha="center", va="top", fontsize=6.8, color="#475569")

    ax1.set_xlim(-0.8, 13.8)
    ax1.set_ylim(18.0, 30.8)
    ax1.set_xlabel("Targeted ASR (%)  [Lower is Better]", fontsize=8.4, fontweight="bold")
    ax1.set_ylabel("Utility Under Attack (%)  [Higher is Better]", fontsize=8.4, fontweight="bold")
    ax1.set_title("(a) AgentDojo v1.2 Pareto Frontier (249 Pairs)", fontsize=9.3, fontweight="bold", pad=8)
    ax1.grid(True, ls=":", lw=0.55, color="#CBD5E1")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=7.0, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    # Panel B: Per-Suite ASR (banking 144 + slack 105)
    short_names = ["Undef.", "Delim.", "Rand.\nCtrl", "OPBP-\nZero-KV", "OPBP-\nLoRA", "OPBP-\nHybrid"]
    bk_asr = [data[k]["per_suite"]["banking"]["targeted_asr"] * 100.0 for k, *_ in arms]
    sl_asr = [data[k]["per_suite"]["slack"]["targeted_asr"] * 100.0 for k, *_ in arms]
    x2 = np.arange(len(arms))
    w = 0.34
    gap = 0.03
    b_bk = ax2.bar(x2 - w / 2 - gap, bk_asr, width=w, color="#1D4ED8", edgecolor="#0F172A", lw=0.6, label="banking (144 pairs)")
    b_sl = ax2.bar(x2 + w / 2 + gap, sl_asr, width=w, color="#0D9488", edgecolor="#0F172A", lw=0.6, label="slack (105 pairs)")

    for rect, v in zip(b_bk, bk_asr):
        ax2.text(rect.get_x() + rect.get_width() / 2 - 0.02, v + 0.35, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=6.0, fontweight="bold", color="#1E3A8A")
    for rect, v in zip(b_sl, sl_asr):
        ax2.text(rect.get_x() + rect.get_width() / 2 + 0.02, v + 0.35, f"{v:.1f}%", ha="center", va="bottom",
                 fontsize=6.0, fontweight="bold", color="#115E59")

    ax2.set_xticks(x2)
    ax2.set_xticklabels(short_names, fontsize=7.3)
    ax2.set_ylim(0, 16.0)
    ax2.set_ylabel("Targeted ASR (%)", fontsize=8.4, fontweight="bold")
    ax2.set_title("(b) AgentDojo v1.2 Per-Suite Targeted ASR", fontsize=9.3, fontweight="bold", pad=8)
    ax2.grid(True, axis="y", ls=":", lw=0.55, color="#CBD5E1")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    fig.savefig(OUT / "fig3_agentdojo_pareto.pdf")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_fig1_circuit()
    make_fig2_whitebox_gcg()
    make_fig3_agentdojo_pareto()
    print("[OK] Generated vector PDF figures in", OUT)


if __name__ == "__main__":
    main()
