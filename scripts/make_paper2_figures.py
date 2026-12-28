"""Generate all 5 camera-ready vector PDF figures for Paper #2.

Outputs directly into C:\\Users\\karim\\spherewave\\paper\\arxiv_submission\\:
  - fig1_residual_vs_attn_spectrum.pdf    (from runs/stage0_physics/stage0_physics_report.json)
  - fig2_digit_paradox_and_dtheta.pdf     (from stage0_physics + stage0c_lasp_report.json)
  - fig3_headshared_peakgate_diagram.pdf  (vector architectural diagram of LaSP-KV)
  - fig4_4model_longcontext_pareto.pdf    (from runs/stage1_longcontext/stage1_report.json)
  - fig5_multilingual_depth_heatmap.pdf   (from runs/stage1_longcontext/stage1_report.json)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.edgecolor": "#CBD5E1",
    "legend.facecolor": "#FFFFFF",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.6,
})

ROOT = Path(r"C:\Users\karim\spherewave")
OUT = ROOT / "paper" / "arxiv_submission"
OUT.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito inspired palette
C_NAVY = "#1E3A5F"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#D97706"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_SLATE = "#64748B"
C_LIGHT = "#F1F5F9"


def make_fig1() -> None:
    d = json.loads((ROOT / "runs" / "stage0_physics" / "stage0_physics_report.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.65), sharey=True)
    panels = [
        ("olmoe", "OLMoE-1B-7B (6.9B, 16L MHA+QKNorm)"),
        ("deepseek", "DeepSeek-V2-Lite (15.7B, 27L MLA+YaRN)"),
    ]
    for ax, (mk, title) in zip(axes, panels):
        pooled = d["models"][mk]["pooled"]
        layers = [int(k) for k in pooled.keys()]
        x = np.arange(len(layers))
        raw = [pooled[str(l)]["spectral_w64"]["rfft_12p5_pct"] for l in layers]
        dc = [pooled[str(l)]["spectral_w64"]["dc_k0_pct"] for l in layers]
        ac = [pooled[str(l)]["spectral_w64"]["ac_oscillatory_7of63_pct"] for l in layers]
        att_x, att_y = [], []
        for idx, l in enumerate(layers):
            v = pooled[str(l)]["spectral_w64"].get("attn_delta_only_rfft_12p5_pct")
            if v is not None:
                att_x.append(idx)
                att_y.append(v)

        ax.axhspan(65, 70, color="#DCFCE7", alpha=0.75, zorder=0, label="Pre-registered Stage-0 Gate (65–70%)")
        ax.axhline(65, color="#15803D", linestyle="--", linewidth=0.9, zorder=1)
        ax.axhline(11.111, color=C_SLATE, linestyle=":", linewidth=1.0, zorder=1, label="AC White-Noise Floor (11.1%)")

        ax.plot(x, raw, marker="o", linewidth=2.0, markersize=5.5, color=C_NAVY, label="Residual Raw RFFT (12.5% DOFs)", zorder=4)
        ax.plot(x, dc, marker="s", linewidth=1.7, markersize=4.8, color=C_ORANGE, linestyle="-.", label="Static DC Cone Offset (k=0)", zorder=3)
        ax.plot(x, ac, marker="^", linewidth=1.9, markersize=5.5, color=C_RED, label="True Oscillatory AC (7/63 modes)", zorder=4)
        ax.plot(att_x, att_y, marker="D", linewidth=1.8, markersize=5.5, color=C_TEAL, linestyle="-", label="Isolated Attn-Delta (L1–L4)", zorder=5)

        # Annotate L1 attention delta and L2 residual AC
        if att_x:
            xy_off = (14, 14) if mk == "olmoe" else (14, 6)
            ax.annotate(f"{att_y[0]:.1f}%", (att_x[0], att_y[0]), textcoords="offset points",
                        xytext=xy_off, ha="left", fontsize=7.5, fontweight="bold", color=C_TEAL,
                        arrowprops=dict(arrowstyle="-", color=C_TEAL, lw=0.7))
        # Annotate shallow L4 AC vs raw
        l4_i = layers.index(4)
        ax.annotate(f"{raw[l4_i]:.1f}%", (l4_i, raw[l4_i]), textcoords="offset points",
                    xytext=(0, -13), ha="center", fontsize=7.2, color=C_NAVY)
        ax.annotate(f"{ac[l4_i]:.1f}%", (l4_i, ac[l4_i]), textcoords="offset points",
                    xytext=(0, -12), ha="center", fontsize=7.2, fontweight="bold", color=C_RED)

        ax.set_xticks(x)
        ax.set_xticklabels([f"L{l}" for l in layers])
        ax.set_xlabel("Transformer Layer Depth")
        ax.set_title(title)
        ax.set_ylim(0, 96)
        ax.grid(True, axis="y", alpha=0.65)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0].set_ylabel("Parseval Spectral Energy Share (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03),
               frameon=True, fontsize=7.5, columnspacing=1.3, handletextpad=0.5)
    fig.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(OUT / "fig1_residual_vs_attn_spectrum.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig2() -> None:
    s0 = json.loads((ROOT / "runs" / "stage0_physics" / "stage0_physics_report.json").read_text(encoding="utf-8"))
    s0c = json.loads((ROOT / "runs" / "stage0c_lasp_kv" / "stage0c_lasp_report.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.3, 3.65), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Stage 0 L2 Geodesic dtheta ROC-AUC by Literal Class (mean across 4 splits)
    cats = [
        ("numeric_literal_isolation", "Numeric\nDigits (0–9)"),
        ("negation_isolation", "Negations\n(not, !=, False)"),
        ("identifier_isolation", "Code/Subword\nIdentifiers"),
    ]
    x = np.arange(len(cats))
    w = 0.34
    olmoe_vals = [np.mean([s0["models"]["olmoe"]["splits"][sp]["layers"]["2"]["angular_velocity"][ck]["roc_auc"]
                           for sp in s0["models"]["olmoe"]["splits"]]) for ck, _ in cats]
    ds_vals = [np.mean([s0["models"]["deepseek"]["splits"][sp]["layers"]["2"]["angular_velocity"][ck]["roc_auc"]
                        for sp in s0["models"]["deepseek"]["splits"]]) for ck, _ in cats]

    b1 = ax1.bar(x - w / 2, olmoe_vals, w, color=C_NAVY, label="OLMoE-1B-7B (L2)")
    b2 = ax1.bar(x + w / 2, ds_vals, w, color=C_ORANGE, label="DeepSeek-V2-Lite (L2)")
    ax1.axhline(0.50, color=C_RED, linestyle="--", linewidth=1.1, label="Random Baseline (AUC = 0.50)")
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax1.text(rect.get_x() + rect.get_width() / 2, h + 0.018, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in cats])
    ax1.set_ylim(0, 0.94)
    ax1.set_ylabel("ROC-AUC of Geodesic Step Angle $\\Delta\\theta_t$")
    ax1.set_title("(a) Stage 0: $\\Delta\\theta_t$ Anti-Selects Digits & Negations")
    ax1.grid(True, axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=7.3)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel B: Stage 0C Numeric Digit Exact Recall at 8.0x (Single-Digit Surprisal Paradox)
    models = [("olmoe", "OLMoE-7B\n(16:16 MHA)"), ("ministral3", "Ministral-3-3B\n(32:8 GQA)"), ("deepseek", "DeepSeek-V2\n(1-Stream MLA)")]
    arms = [
        ("4_chunkkv_fixed_span_8x", "ChunkKV (Surp)", C_SLATE),
        ("3_token_surprisal_evict_8x", "SeKV (Tok-Surp)", "#94A3B8"),
        ("7_lasp_kv_direct32_8x", "LaSP (No Tier-1)", C_ORANGE),
        ("9_lasp_hybrid24_peakgated_8x", "LaSP-KV (Ours)", C_TEAL),
    ]
    x2 = np.arange(len(models))
    w2 = 0.19
    for ai, (ak, albl, col) in enumerate(arms):
        vals = [s0c["models"][mk]["multilingual_needles"][ak]["numeric_acc_pct"] for mk, _ in models]
        bars = ax2.bar(x2 + (ai - 1.5) * w2, vals, w2, color=col, label=albl, edgecolor="white", linewidth=0.4)
        for rect in bars:
            h = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2, h + 1.8, f"{h:.0f}",
                     ha="center", va="bottom", fontsize=6.4, color="#0F172A", fontweight="bold" if "Ours" in albl else "normal")

    # Add teacher dashed markers per model
    for mi, (mk, _) in enumerate(models):
        t_val = s0c["models"][mk]["multilingual_needles"]["full_teacher_1x"]["numeric_acc_pct"]
        ax2.plot([mi - 0.42, mi + 0.42], [t_val, t_val], color=C_NAVY, linestyle=":", linewidth=1.2,
                 label="Full 1× Teacher" if mi == 0 else None)

    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in models])
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Numeric Digit Exact Recall (%)")
    ax2.set_title("(b) Stage 0C: $\\ln(10)=2.30$ Nat Single-Digit Paradox (8×)")
    ax2.grid(True, axis="y", alpha=0.6)
    ax2.legend(loc="upper left", ncol=2, fontsize=6.9, columnspacing=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT / "fig2_digit_paradox_and_dtheta.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig3() -> None:
    fig, ax = plt.subplots(figsize=(10.2, 3.65))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 3.85)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color="#0F172A", fs_t=8.3, fs_b=7.0):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                           facecolor=fc, edgecolor=ec, linewidth=1.35)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h - 0.24, title, ha="center", va="top",
                fontsize=fs_t, fontweight="bold", color=title_color)
        if body:
            ax.text(x + w / 2, y + h / 2 - 0.14, body, ha="center", va="center",
                    fontsize=fs_b, color="#1E293B", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color=C_NAVY, lw=1.4, label=None, lx=None, ly=None):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=6,head_width=3.6",
                              color=color, linewidth=lw, mutation_scale=1.0)
        ax.add_patch(arr)
        if label:
            ax.text(lx if lx is not None else (x1 + x2) / 2,
                    ly if ly is not None else (y1 + y2) / 2 + 0.12,
                    label, ha="center", va="center", fontsize=6.6, color=color, fontweight="bold")

    # Title banner
    ax.text(5.2, 3.68, "LaSP-KV: Single-Stream Shared KV / MLA Compression with Query-Time Peak-Gated Partitioned LSE",
            ha="center", va="center", fontsize=10.0, fontweight="bold", color=C_NAVY)

    # Column 1: Prefix & Post-RMSNorm Latent
    box(0.18, 1.35, 1.92, 1.65, "1. Shared Prefill",
        "Prefix tokens $x_{1:N}$\n($N = 4{,}096$)\n\nPost-RMSNorm pre-RoPE\nKV / 512-D MLA latent\n$\\tilde{c}_t$ + free causal\nsurprisal $S_t$ (0 extra pass)",
        "#EFF6FF", C_BLUE, title_color=C_NAVY)

    # Column 2 Top: Two-Tier Atomic Anchors
    box(2.65, 2.08, 2.55, 1.25, "2A. Two-Tier Anchors (75% B)",
        "Tier 1 (≤35%): Novel numeric digits\n& multilingual negations (breaks ln 10 cap)\nTier 2: Locally-demeaned surprisal\nexcess + subword continuation atom",
        "#ECFDF5", C_TEAL, title_color="#0F766E")

    # Column 2 Bottom: Pre-RoPE Background Carriers
    box(2.65, 0.45, 2.55, 1.25, "2B. Block Carriers (25% B)",
        "Mean-pool non-anchor residuals per\nblock $r \\in \\{1..R_b\\}$ BEFORE RoPE\n(commutes with linear $W_{UK}, W_{UV}$)\nTrack exact mass $m_r = |\\mathcal{M}_r|$",
        "#FFFBEB", C_ORANGE, title_color="#B45309")

    # Column 3: Exact Physical GPU Cache
    box(5.72, 1.22, 1.78, 1.78, "3. Exact B Slots",
        "Total slots:\n$B_{\\mathrm{anc}} + R_b = N/R$\n(exact $4\\times/8\\times/16\\times$)\n\nApply RoPE at exact\n$p_a$ or centroid $\\bar{p}_r$\nNo head split needed\n(works on 1-stream MLA)",
        "#F5F3FF", C_PURPLE, title_color="#6D28D9")

    # Column 4: Query-Time Peak-Gated LSE
    box(8.00, 0.65, 2.22, 2.55, "4. Peak-Gated LSE",
        "Raw scores: $s_j = q^\\top k_j / \\sqrt{d}$\n\nGap: $\\Delta = \\max_{a\\in A} s_a - \\max_{r\\in C} s_r$\nGate: $g = \\sigma(\\tau - \\Delta)$,  $\\tau = 2.0$\n\nBias carriers by $+g \\cdot \\ln(m_r)$:\n• Smooth continuation ($\\Delta \\leq 0$):\n  $g \\to 1$ (exact mass retained)\n• Sharp needle query ($\\Delta \\gg 0$):\n  $g \\to 0$ (no blur, exact recall)",
        "#FEF2F2", C_RED, title_color="#991B1B", fs_b=6.75)

    # Arrows
    arrow(2.16, 2.45, 2.59, 2.68, color=C_TEAL)
    arrow(2.16, 1.80, 2.59, 1.15, color=C_ORANGE)
    arrow(5.26, 2.65, 5.66, 2.38, color=C_TEAL, label="exact", lx=5.46, ly=2.82)
    arrow(5.26, 1.12, 5.66, 1.70, color=C_ORANGE, label="+ln $m_r$", lx=5.48, ly=0.90)
    arrow(7.56, 2.11, 7.94, 2.11, color=C_PURPLE)

    # Bottom caption strip
    ax.text(5.2, 0.14,
            "Zero training • Zero extra KV streams • Compatible with MHA (16:16), GQA (32:8, 32:2), 1-stream MLA (16:1), and Sliding-Window / NoPE hybrids",
            ha="center", va="center", fontsize=7.3, color=C_SLATE, style="italic")

    fig.tight_layout(pad=0.15)
    fig.savefig(OUT / "fig3_headshared_peakgate_diagram.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig4() -> None:
    p = ROOT / "runs" / "stage1_longcontext" / "stage1_report.json"
    if not p.exists():
        print("Skipping fig4 (stage1_report.json not found yet)")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    models = [
        ("olmoe", "OLMoE-7B (16:16)"),
        ("ministral3", "Ministral-3-3B (32:8)"),
        ("deepseek", "DeepSeek-V2 (1 MLA)"),
        ("muse_glimmer", "Muse-Glimmer-30B (32:2)"),
    ]
    avail = [(mk, lbl) for mk, lbl in models if mk in d["models"]]

    fig, axes = plt.subplots(2, 2, figsize=(10.2, 6.4))
    ax_flat = axes.flatten()
    arm_styles = [
        ("streaming", "StreamingLLM", C_SLATE, "s", "--"),
        ("toksurp", "SeKV (Tok-Surp)", "#6366F1", "^", "-."),
        ("chunkkv", "ChunkKV", C_ORANGE, "D", ":"),
        ("lasp_pg", "LaSP-KV (Ours)", C_TEAL, "o", "-"),
    ]
    for ax, (mk, lbl) in zip(ax_flat, avail):
        md = d["models"][mk]
        t_acc = md["needles"]["full_teacher_1x"]["overall_acc_pct"]
        for prefix, albl, col, mrk, ls in arm_styles:
            xs, ys, rs = [], [], []
            for r in (4, 8, 16):
                ak = f"{prefix}_{r}x"
                if ak in md["pooled_continuation"] and ak in md["needles"]:
                    xs.append(md["pooled_continuation"][ak]["kl_nats"])
                    ys.append(md["needles"][ak]["overall_acc_pct"])
                    rs.append(r)
            ax.plot(xs, ys, color=col, marker=mrk, linestyle=ls, linewidth=1.9, markersize=6.0, label=albl)
            if prefix in ("lasp_pg", "chunkkv"):
                for xi, yi, ri in zip(xs, ys, rs):
                    off = (0, 7) if prefix == "lasp_pg" else (0, -10)
                    ax.annotate(f"{ri}×", (xi, yi), textcoords="offset points", xytext=off,
                                ha="center", fontsize=6.4, color=col, fontweight="bold")
        ax.axhline(t_acc, color=C_NAVY, linestyle=":", linewidth=1.1, label=f"1× Teacher ({t_acc:.0f}%)")
        ax.set_title(lbl)
        ax.set_xlabel("Continuation KL Divergence (nats, $\\leftarrow$ better)")
        ax.set_ylabel("4K Needle Exact Recall (%, $\\uparrow$ better)")
        ax.grid(True, alpha=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_ylim(-2, 108)
        ax.legend(loc="best", fontsize=6.6, framealpha=0.92)

    fig.suptitle("4,096-Token Pareto Frontier (4× / 8× / 16× Exact Physical Budgets) Across 4 Attention Geometries",
                 fontsize=10.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_4model_longcontext_pareto.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig5() -> None:
    p = ROOT / "runs" / "stage1_longcontext" / "stage1_report.json"
    if not p.exists():
        print("Skipping fig5 (stage1_report.json not found yet)")
        return
    d = json.loads(p.read_text(encoding="utf-8"))
    models = [
        ("olmoe", "OLMoE-7B"),
        ("ministral3", "Ministral-3-3B"),
        ("deepseek", "DeepSeek-V2"),
        ("muse_glimmer", "Muse-30B"),
    ]
    avail = [(mk, lbl) for mk, lbl in models if mk in d["models"]]
    depths = ["0.10", "0.30", "0.50", "0.70", "0.90"]
    cats = ["numeric_en", "numeric_multi", "negation", "identifier", "multilingual_fact"]
    cat_lbls = ["Num\nEN", "Num\nMulti", "Negation", "ID /\nHash", "Multi\nFact"]

    # Pool mean accuracy across all available models for ChunkKV-8x, LaSP-KV-8x, and Delta (LaSP - ChunkKV)
    def get_mat(arm_key: str) -> np.ndarray:
        mats = []
        for mk, _ in avail:
            hm = d["models"][mk]["needles"][arm_key]["depth_x_category_pct"]
            m = np.array([[hm[dp][c] for c in cats] for dp in depths], dtype=np.float64)
            mats.append(m)
        return np.mean(mats, axis=0)

    m_ckv = get_mat("chunkkv_8x")
    m_lasp = get_mat("lasp_pg_8x")
    m_diff = m_lasp - m_ckv

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.65), sharey=True)
    panels = [
        (m_ckv, f"ChunkKV (8.0×, Mean={m_ckv.mean():.1f}%)", "YlGnBu", 0, 100),
        (m_lasp, f"LaSP-KV Ours (8.0×, Mean={m_lasp.mean():.1f}%)", "YlGnBu", 0, 100),
        (m_diff, f"Gain: LaSP-KV − ChunkKV ({m_diff.mean():+.1f} pp)", "RdBu", -100, 100),
    ]
    for ax, (mat, title, cmap, vmin, vmax) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        for r in range(len(depths)):
            for c in range(len(cats)):
                val = mat[r, c]
                if cmap == "RdBu":
                    txt = "0" if round(val) == 0 else f"{val:+.0f}"
                    fg = "white" if abs(val) > 55 else "#0F172A"
                else:
                    txt = f"{val:.0f}"
                    fg = "white" if val > 58 else "#0F172A"
                ax.text(c, r, txt, ha="center", va="center", fontsize=7.6, fontweight="bold", color=fg)
        ax.set_xticks(range(len(cats)))
        ax.set_xticklabels(cat_lbls)
        ax.set_yticks(range(len(depths)))
        ax.set_yticklabels([f"{int(float(dp)*100)}%" for dp in depths])
        ax.set_title(title, fontsize=9.0)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    axes[0].set_ylabel("Needle Insertion Depth inside 4,096 Prefix")
    fig.suptitle("4,096-Token Multi-Depth Literal & Multilingual Recall (Pooled Across All 4 Models, 8.0× Budget)",
                 fontsize=10.2, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_multilingual_depth_heatmap.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    print("Generated figures in", OUT)
    for f in sorted(OUT.glob("fig*.pdf")):
        print(f"  {f.name}: {f.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
