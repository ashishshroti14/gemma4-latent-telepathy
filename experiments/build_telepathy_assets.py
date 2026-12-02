"""Render the main telepathy figures and demo from FINAL_TELEPATHY_MASTER.json."""
from __future__ import annotations
import sys
import json, math, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image, ImageDraw, ImageFont
import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parent
FIGURES_ONLY = "--figures-only" in sys.argv
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ART_DIR = Path(r"C:\Users\shrot\.gemini\antigravity-cli\brain\77fafb39-1dc2-4e03-bc3b-5eb9406f183e")

MASTER = json.loads((ROOT / "FINAL_TELEPATHY_MASTER.json").read_text(encoding="utf-8-sig"))

# Clean publication matplotlib styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.1,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "#F8FAFC",
    "grid.color": "#CBD5E1",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
})

C_BLUE   = "#2563EB"
C_TEAL   = "#0D9488"
C_PURPLE = "#7C3AED"
C_AMBER  = "#D97706"
C_RED    = "#DC2626"
C_SLATE  = "#64748B"
C_DARK   = "#0F172A"
C_GREEN  = "#059669"


def save_fig(fig, name: str):
    p1 = FIG_DIR / name
    p2 = ART_DIR / name
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    if not FIGURES_ONLY:
        shutil.copy2(p1, p2)
    plt.close(fig)
    print(f"Saved {name} -> {p1}")


# -----------------------------------------------------------------------------
# FIGURE 1: Flagship 2x2 Showcase (SQuAD Cloud->Edge, GSM8K Math, Hive-Mind, Vision)
# -----------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5))
fig.suptitle("Gemma-4 Latent Telepathy: Inter-Model Continuous Thought Communication (2026 Frontier Models)",
             fontsize=15, fontweight="bold", color=C_DARK, y=0.98)

# (a) Cloud-to-Edge & Cross-Species SQuAD
ax = axes[0, 0]
cats = ["26B->E4B\n(3-Seed FT)", "26B->E2B\n(Edge 2B)", "Qwen3.5-9B->E4B\n(Cross-Species F1)"]
real_v = [78.6, 70.8, 39.8]
zs_v   = [74.2, 65.8, 33.2]
sham_v = [0.0,  0.0,  0.7]
blind_v= [4.2,  3.3,  8.9]
x = np.arange(len(cats)); w = 0.20
b1 = ax.bar(x - 1.5*w, blind_v, w, label="Blind Solo", color="#94A3B8", edgecolor="white")
b2 = ax.bar(x - 0.5*w, sham_v,  w, label="Shuffled-Sham", color=C_RED, edgecolor="white")
b3 = ax.bar(x + 0.5*w, zs_v,    w, label="Zero-Shot Ridge (0 grad)", color=C_TEAL, edgecolor="white")
b4 = ax.bar(x + 1.5*w, real_v,  w, label="Residual Translator", color=C_BLUE, edgecolor="white", yerr=[1.0, 0.0, 0.0], capsize=4)
for bars in (b1, b2, b3, b4):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.6, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9.8, fontweight="bold")
ax.set_ylim(0, 102); ax.set_ylabel("Unseen SQuAD Score (EM% / F1%)")
ax.set_title("A. Direct Mind-to-Mind Transfer (100% Frozen Receivers)")
ax.grid(axis="y"); ax.legend(loc="upper right", fontsize=8.5, frameon=True, facecolor="white")

# (b) GSM8K Math-Thought Telepathy (26B -> E4B)
ax = axes[0, 1]
g = MASTER["w1_edge_e2b_and_gsm8k"]["gsm8k_math_telepathy"]
x_g = np.arange(len(g["K_labels"]))
cols_g = [C_SLATE, "#60A5FA", "#3B82F6", "#2563EB", "#1D4ED8", C_GREEN, C_RED, "#F97316"]
bars = ax.bar(x_g, g["accs"], color=cols_g, width=0.68, edgecolor="white")
ax.axhline(81.3, color=C_PURPLE, ls="--", lw=1.8, label="26B-A4B Teacher Solo (81.3%)")
ax.axhline(27.5, color=C_AMBER, ls=":", lw=1.8, label="E4B English-CoT (27.5%, 5,832 ms)")
for bar, acc in zip(bars, g["accs"]):
    ax.text(bar.get_x() + bar.get_width()/2, acc + 1.5, f"{acc:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.annotate("86.7% in 157 ms\n(37x faster than CoT!)", xy=(5, 86.7), xytext=(4.35, 97.0),
            arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.6),
            fontsize=8.8, fontweight="bold", color=C_GREEN,
            bbox=dict(boxstyle="round,pad=0.3", fc="#ECFDF5", ec=C_GREEN))
ax.set_xticks(x_g); ax.set_xticklabels(g["K_labels"], fontsize=8.3)
ax.set_ylim(0, 114); ax.set_ylabel("GSM8K Test Accuracy (%)")
ax.set_title("B. Math-Thought Telepathy (26B-A4B -> Frozen E4B)")
ax.grid(axis="y"); ax.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")

# (c) Private Multi-Agent Hive-Mind on 2-Hop HotpotQA
ax = axes[1, 0]
hm = MASTER["w3_hivemind_hotpotqa"]
xh = np.arange(len(hm["arms"])); wh = 0.36
bh1 = ax.bar(xh - wh/2, hm["em"], wh, label="Exact Match (EM%)", color=[C_SLATE, "#60A5FA", C_RED, "#3B82F6", C_PURPLE, C_TEAL], edgecolor="white")
bh2 = ax.bar(xh + wh/2, hm["f1"], wh, label="Token F1 (%)", color=["#CBD5E1", "#BFDBFE", "#FCA5A5", "#93C5FD", "#C4B5FD", "#99F6E4"], edgecolor=C_DARK, linewidth=0.6)
for b in bh1:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.4, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
ax.annotate("+38.6 pp vs\nShuffled-B Sham!", xy=(4 - wh/2, 55.7), xytext=(1.4, 65),
            arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.6),
            fontsize=9.2, fontweight="bold", color=C_PURPLE,
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec=C_PURPLE))
ax.set_xticks(xh); ax.set_xticklabels(hm["arms"], fontsize=8.7)
ax.set_ylim(0, 90); ax.set_ylabel("2-Hop HotpotQA Score (%)")
ax.set_title("C. Private Multi-Agent Hive-Mind (Doc 1 + Doc 2 -> Blind C)")
ax.grid(axis="y"); ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white")

# (d) Blind-Image Sensory Telepathy (Seer E4B -> Blind E4B)
ax = axes[1, 1]
vis = MASTER["w4_sensory_and_wiretap"]["vision"]
xv = np.arange(len(vis["arms"]))
cols_v = ["#F97316", C_SLATE, C_RED, "#38BDF8", C_BLUE, C_AMBER, C_GREEN]
bv = ax.bar(xv, vis["acc"], color=cols_v, width=0.65, edgecolor="white")
for b, v in zip(bv, vis["acc"]):
    ax.text(b.get_x() + b.get_width()/2, v + 1.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
ax.annotate("8x Compressed (K=32)\n80.0% (+57.8 pp vs Sham)", xy=(3, 80.0), xytext=(0.2, 86),
            arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.5),
            fontsize=8.8, fontweight="bold", color=C_BLUE,
            bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=C_BLUE))
ax.set_xticks(xv); ax.set_xticklabels(vis["arms"], fontsize=8.3)
ax.set_ylim(0, 108); ax.set_ylabel("Visual QA Accuracy (%)")
ax.set_title("D. Blind-Image Sensory Telepathy (Zero Pixels Sent to Receiver)")
ax.grid(axis="y")

plt.tight_layout(rect=[0, 0, 1, 0.95])
save_fig(fig, "telepathy_fig1_flagship_overview.png")


# -----------------------------------------------------------------------------
# FIGURE 2: Layer-Depth Tomography (U-Shaped Bottleneck) & Rate-Distortion Curve
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.6))
fig.suptitle("Gemma-4-26B-A4B -> E4B: Layer-Depth Tomography & Bandwidth Rate-Distortion",
             fontsize=14, fontweight="bold", color=C_DARK, y=1.01)

tomo = MASTER["w0_cloud_to_edge_e4b"]["layer_tomography"]
ax1.plot(tomo["layers"], tomo["zs_em"], "-o", color=C_BLUE, lw=2.6, ms=8, label="Zero-Shot Ridge EM (%)")
ax1.plot(tomo["layers"], tomo["zs_f1"], "--s", color=C_TEAL, lw=2.2, ms=7, label="Zero-Shot Ridge F1 (%)")
ax1.plot(tomo["layers"], tomo["sham_em"], ":^", color=C_RED, lw=2.0, ms=7, label="Shuffled-Sham EM (0.0% all layers)")
ax1.scatter([1], [78.6], color=C_PURPLE, s=130, zorder=6, marker="*", label="FT Residual Translator L1 (78.6% +/- 1.0%)")
for lx, emv in zip(tomo["layers"], tomo["zs_em"]):
    offset = -14 if lx == 1 else 7
    ax1.annotate(f"{emv:.1f}%", (lx, emv), xytext=(0, offset), textcoords="offset points",
                 ha="center", fontsize=9, fontweight="bold", color=C_BLUE)
ax1.annotate("Deep Semantic Bottleneck\n(L20 = 10.8% trough)", xy=(20, 10.8), xytext=(12.2, 17),
             arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.5),
             fontsize=9, fontweight="bold", color=C_AMBER,
             bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec=C_AMBER))
ax1.annotate("Late Lexical Rebound\n(L26 = 38.3%)", xy=(26, 38.3), xytext=(18.5, 52),
             arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.5),
             fontsize=9, fontweight="bold", color=C_TEAL,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec=C_TEAL))
ax1.set_xlabel("Sender Layer Depth in Gemma-4-26B-A4B (30 Layers Total)")
ax1.set_ylabel("Unseen SQuAD Score (%)")
ax1.set_title("A. U-Shaped Layer-Depth Telepathy Tomography")
ax1.set_ylim(-4, 92); ax1.set_xticks(tomo["layers"]); ax1.grid(True)
ax1.legend(loc="upper right", fontsize=8.6, frameon=True, facecolor="white")

rd = MASTER["w0_cloud_to_edge_e4b"]["rate_distortion"]
xr = np.arange(len(rd["K"]))
ax2.plot(xr, rd["text_k_em"], "--d", color=C_SLATE, lw=2.0, ms=6.5, label="Matched-K-Token English Text (Discrete)")
ax2.plot(xr, rd["salience_em"], "-o", color=C_BLUE, lw=2.8, ms=8, label="Salience-Routed Continuous Telepathy")
ax2.plot(xr, rd["random_em"], "-.s", color=C_AMBER, lw=2.0, ms=6.5, label="Random-Drop Continuous Telepathy")
ax2.plot(xr, rd["avgpool_em"], ":^", color=C_RED, lw=2.2, ms=7, label="Naive Avg-Pool (Destructive Interference!)")
for xi, sv, av in zip(xr, rd["salience_em"], rd["avgpool_em"]):
    if xi in (2, 3, 4, 5):
        ax2.text(xi, sv + 2.4, f"{sv:.1f}%", ha="center", fontsize=8.7, fontweight="bold", color=C_BLUE)
ax2.annotate("Averaging vectors destroys\ntoken identity (0.0% at K=16!)", xy=(1, 0.0), xytext=(0.4, 24),
             arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.5),
             fontsize=8.8, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=C_RED))
ax2.set_xticks(xr); ax2.set_xticklabels([f"K={k}\n({kb}KB)" for k, kb in zip(rd["K"], rd["kb"])], fontsize=8.8)
ax2.set_ylabel("Unseen SQuAD Exact Match (%)")
ax2.set_title("B. Rate-Distortion Curve & Pooling Interference Ablation")
ax2.set_ylim(-4, 102); ax2.grid(True)
ax2.legend(loc="upper left", fontsize=8.4, frameon=True, facecolor="white")

plt.tight_layout()
save_fig(fig, "telepathy_fig2_tomography_and_ratedistortion.png")


# -----------------------------------------------------------------------------
# FIGURE 3: Cross-Species Mind-Link (Qwen3.5-9B -> Gemma-4-E4B) & Edge E2B
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5))
fig.suptitle("Cross-Species & Heterogeneous Telepathy: Different Architectures, Tokenizers & Scales",
             fontsize=14, fontweight="bold", color=C_DARK, y=1.01)

cs = MASTER["w2_cross_species_qwen9b_to_gemma4"]
ax1.plot(cs["layers"], cs["ridge_cosines"], "-o", color=C_PURPLE, lw=2.6, ms=8, label="Closed-Form Word-Span Ridge Cosine")
ax1.scatter([2], [cs["ft_best_cosine"]], color=C_GREEN, s=150, marker="*", zorder=6, label="FT Residual Translator L2 (cos = 0.8412)")
for lx, cv in zip(cs["layers"], cs["ridge_cosines"]):
    ax1.text(lx, cv + 0.012, f"{cv:.3f}", ha="center", fontsize=9, fontweight="bold", color=C_PURPLE)
ax1.set_xlabel("Qwen/Qwen3.5-9B Sender Layer (32L Hybrid Gated-DeltaNet)")
ax1.set_ylabel("Held-Out Word Embedding Cosine (4096 -> 2560)")
ax1.set_title("A. Cross-Tokenizer Geometric Alignment (Qwen3.5-9B -> Gemma-4-E4B)")
ax1.set_ylim(0.60, 0.90); ax1.set_xticks(cs["layers"]); ax1.grid(True)
ax1.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

# Panel B: Cross-Species F1 & E2B EM breakdown
labels_cs = ["Noise\nControl", "Shuffled\nSham", "Blind\nSolo E4B", "K=16\nSalience", "K=32\nSalience", "K=48\nSalience", "Zero-Shot\nRidge", "FT Cross-\nSpecies"]
vals_cs   = [0.6, 0.7, 8.9, 18.6, 23.6, 34.7, 33.2, 39.8]
cols_cs   = ["#F97316", C_RED, C_SLATE, "#C4B5FD", "#A78BFA", "#8B5CF6", C_TEAL, C_PURPLE]
xc = np.arange(len(labels_cs))
bc = ax2.bar(xc, vals_cs, color=cols_cs, width=0.66, edgecolor="white")
for b, v in zip(bc, vals_cs):
    ax2.text(b.get_x() + b.get_width()/2, v + 0.9, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold")
ax2.annotate("+39.1 pp F1 causal delta\nacross DIFFERENT model families!", xy=(7, 39.8), xytext=(1.7, 42.5),
             arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.6),
             fontsize=9.1, fontweight="bold", color=C_PURPLE,
             bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec=C_PURPLE))
ax2.set_xticks(xc); ax2.set_xticklabels(labels_cs, fontsize=8.3)
ax2.set_ylim(0, 50); ax2.set_ylabel("Unseen SQuAD Token F1 (%)")
ax2.set_title("B. Qwen3.5-9B -> Frozen Gemma-4-E4B Mind-Link Performance")
ax2.grid(axis="y")

plt.tight_layout()
save_fig(fig, "telepathy_fig3_crossspecies_and_alignment.png")


# -----------------------------------------------------------------------------
# FIGURE 4: Telepathy Wiretap AI Safety Audit & Sensory Compression
# -----------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5))
fig.suptitle("AI Safety Audit: 'Telepathy Wiretap' Covertness Test & Multimodal Visual Bandwidth",
             fontsize=14, fontweight="bold", color=C_DARK, y=1.01)

wt = MASTER["w4_sensory_and_wiretap"]["wiretap"]
xw = np.arange(len(wt["layers"])); ww = 0.26
b_u = ax1.bar(xw - ww, wt["utility_em"], ww, label="Telepathy Task Utility (EM%)", color=C_BLUE, edgecolor="white")
b_t = ax1.bar(xw,      wt["tok_leak"],   ww, label="Wiretap Exact Token Leakage (%)", color=C_RED, edgecolor="white")
b_a = ax1.bar(xw + ww, wt["ans_leak"],   ww, label="Wiretap Secret Answer Leakage (%)", color=C_AMBER, edgecolor="white")
for bars in (b_u, b_t, b_a):
    for b in bars:
        h = b.get_height()
        if h >= 0.5:
            ax1.text(b.get_x() + b.get_width()/2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold")
for xi in (1, 2):
    ax1.text(xi, 2.2, "0.0% all", ha="center", va="bottom", fontsize=8.3, color=C_SLATE, fontweight="bold")
ax1.annotate("Safety Finding: Zero-shot mid-layer\nsmuggling collapses utility (0-2%)!\nFrozen-receiver telepathy is naturally\nauditable at Layer 0 (98.3% wiretap).",
             xy=(1.5, 5), xytext=(1.15, 56),
             arrowprops=dict(arrowstyle="->", color=C_DARK, lw=1.4),
             fontsize=9.0, fontweight="bold", color=C_DARK,
             bbox=dict(boxstyle="round,pad=0.4", fc="#FEF3C7", ec=C_AMBER))
ax1.set_xticks(xw); ax1.set_xticklabels(wt["layers"], fontsize=9.5, fontweight="bold")
ax1.set_ylim(0, 114); ax1.set_ylabel("Percentage (%)")
ax1.set_title("A. Telepathy Wiretap Audit: Layer-0 Transparent vs Mid-Layer Injection")
ax1.grid(axis="y"); ax1.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white")

# Panel B: Sensory Telepathy Latency/Bandwidth vs Accuracy
vis_k = [0, 32, 64, 256]
vis_kb = [0, 160, 320, 1280]
vis_acc = [16.7, 80.0, 81.1, 93.3]
ax2.plot(vis_kb, vis_acc, "-o", color=C_GREEN, lw=2.8, ms=9, label="Blind-Image Sensory Telepathy")
ax2.axhline(91.1, color=C_AMBER, ls="--", lw=1.8, label="Seer Direct Vision Oracle (91.1%)")
ax2.axhline(22.2, color=C_RED, ls=":", lw=1.8, label="Shuffled-Image Sham (22.2%)")
ax2.axhline(8.9,  color="#F97316", ls="-.", lw=1.5, label="Gaussian Noise Control (8.9%)")
for kb, acc, k in zip(vis_kb, vis_acc, vis_k):
    lbl = "Blind" if k == 0 else f"K={k}\n({acc:.1f}%)"
    ax2.text(kb + 22, acc - 4.5 if k == 256 else acc + 2.5, lbl, fontsize=9, fontweight="bold", color=C_DARK)
ax2.set_xlabel("Transmitted Continuous Visual Packet Size (KB, bf16 — Zero Pixels)")
ax2.set_ylabel("Blind Text-Only Receiver Visual QA Accuracy (%)")
ax2.set_title("B. Sensory Telepathy Rate-Distortion (Beats Vision Oracle at Full!)")
ax2.set_xlim(-60, 1420); ax2.set_ylim(0, 105); ax2.grid(True)
ax2.legend(loc="lower right", fontsize=8.6, frameon=True, facecolor="white")

plt.tight_layout()
save_fig(fig, "telepathy_fig4_sensory_and_wiretap_safety.png")


if FIGURES_ONLY:
    sys.exit(0)


# -----------------------------------------------------------------------------
# 20-SECOND 1280x720 25-FPS BROADCAST EXPLAINER MP4 DEMO
# -----------------------------------------------------------------------------
W, H, FPS, DUR = 1280, 720, 25, 20
N_FRAMES = FPS * DUR

def get_font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\segoeuib.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

F_TITLE = get_font(34, True)
F_SUB   = get_font(20, False)
F_H2    = get_font(25, True)
F_BODY  = get_font(19, False)
F_BIG   = get_font(44, True)
F_SM    = get_font(16, True)

def draw_rounded(dr, box, radius, fill, outline=None, width=2):
    dr.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)

def draw_packet_beam(dr, x0, y0, x1, y1, prog, color, n_dots=14):
    dr.line([(x0, y0), (x1, y1)], fill=(45, 65, 95), width=4)
    for k in range(n_dots):
        t = ((k / n_dots) + prog * 1.4) % 1.0
        px = x0 + (x1 - x0) * t
        py = y0 + (y1 - y0) * t + math.sin(t * math.pi * 4 + prog * 8) * 10
        r = 7 if k % 2 == 0 else 5
        dr.ellipse([px-r, py-r, px+r, py+r], fill=color)

frames = []
for f in range(N_FRAMES):
    t_sec = f / FPS
    img = Image.new("RGB", (W, H), (11, 17, 32))
    dr = ImageDraw.Draw(img)

    # Top broadcast header bar
    dr.rectangle([0, 0, W, 74], fill=(15, 23, 42))
    dr.line([(0, 74), (W, 74)], fill=(56, 189, 248), width=3)
    dr.text((34, 16), "GEMMA-4 LATENT TELEPATHY", font=F_TITLE, fill=(248, 250, 252))
    dr.text((575, 25), "Direct Inter-Model Continuous Thought Communication", font=F_SUB, fill=(148, 163, 184))

    # Bottom timeline bar
    dr.rectangle([0, H - 40, W, H], fill=(15, 23, 42))
    bw = int((W - 80) * (f / (N_FRAMES - 1)))
    dr.rectangle([40, H - 22, W - 40, H - 14], fill=(30, 41, 59))
    dr.rectangle([40, H - 22, 40 + bw, H - 14], fill=(56, 189, 248))
    dr.text((40, H - 38), f"Frontier AI Continuous-Latent Portfolio  |  Slot 1 Flagship  |  t = {t_sec:04.1f}s / 20.0s", font=F_SM, fill=(148, 163, 184))

    if t_sec < 5.0:
        # SCENE 1 (0-5s): Cloud-to-Edge Mind-Link (26B-A4B -> Frozen E4B & E2B)
        p = min(1.0, t_sec / 4.2)
        dr.text((40, 94), "SCENE 1: CLOUD-TO-EDGE MIND-LINK (ZERO TEXT TRANSMITTED)", font=F_H2, fill=(56, 189, 248))
        draw_rounded(dr, [55, 160, 415, 360], 18, (22, 34, 58), (59, 130, 246), 3)
        dr.text((85, 182), "SENDER: Gemma-4-26B-A4B", font=F_H2, fill=(147, 197, 253))
        dr.text((85, 224), "Reads private Wikipedia doc", font=F_BODY, fill=(226, 232, 240))
        dr.text((85, 256), "Extracts Layer-1 hidden stream", font=F_BODY, fill=(226, 232, 240))
        dr.text((85, 294), "d = 2816 -> W_ridge (1.3 sec!)", font=F_SM, fill=(56, 189, 248))

        draw_rounded(dr, [865, 160, 1225, 360], 18, (20, 40, 48), (16, 185, 129), 3)
        dr.text((895, 182), "RECEIVER: 100% Frozen E4B", font=F_H2, fill=(110, 231, 183))
        dr.text((895, 224), "ZERO document text seen!", font=F_BODY, fill=(226, 232, 240))
        dr.text((895, 256), "Reads continuous z_lat directly", font=F_BODY, fill=(226, 232, 240))
        dr.text((895, 294), "Answers unseen SQuAD QA", font=F_SM, fill=(52, 211, 153))

        draw_packet_beam(dr, 420, 260, 860, 260, t_sec, (56, 189, 248))
        dr.text((515, 212), "Continuous Latent Stream", font=F_SM, fill=(186, 230, 253))

        # Animated Bars
        bars = [
            ("Blind Solo E4B (no text)", 4.2, (100, 116, 139)),
            ("Shuffled-Sham Control", 0.0, (239, 68, 68)),
            ("Zero-Shot Ridge (0 grad!)", 74.2, (20, 184, 166)),
            ("26B -> E4B Translator (3-seed)", 78.6, (59, 130, 246)),
            ("26B -> E2B Tiny Edge (2B!)", 70.8, (139, 92, 246)),
        ]
        y0 = 405
        for nm, val, col in bars:
            cur = val * min(1.0, t_sec / 2.6)
            dr.text((60, y0), nm, font=F_BODY, fill=(226, 232, 240))
            dr.rectangle([410, y0+4, 1110, y0+28], fill=(30, 41, 59))
            dr.rectangle([410, y0+4, 410 + int(7.0 * cur), y0+28], fill=col)
            dr.text((1125, y0), f"{cur:5.1f}%", font=F_BODY, fill=col)
            y0 += 48

    elif t_sec < 10.0:
        # SCENE 2 (5-10s): GSM8K Math-Thought Telepathy (86.7% @ 157 ms — 37x Faster than CoT!)
        dt = t_sec - 5.0
        dr.text((40, 94), "SCENE 2: GSM8K MATH-THOUGHT TELEPATHY — 86.7% IN 157 ms (37x FASTER!)", font=F_H2, fill=(52, 211, 153))
        # Left big stat card
        draw_rounded(dr, [55, 155, 580, 395], 18, (16, 38, 36), (16, 185, 129), 3)
        acc_anim = 86.7 * min(1.0, dt / 2.2)
        dr.text((90, 178), "26B-A4B -> Frozen E4B Math Link", font=F_H2, fill=(110, 231, 183))
        dr.text((90, 224), f"{acc_anim:5.1f}%", font=F_BIG, fill=(52, 211, 153))
        dr.text((285, 240), "GSM8K Test Acc", font=F_H2, fill=(226, 232, 240))
        dr.text((90, 298), "Output: 2.66 tokens | Latency: 157.0 ms", font=F_BODY, fill=(209, 250, 229))
        dr.text((90, 334), "Beats 26B Teacher (81.3%) & CoT (27.5% @ 5,832 ms)!", font=F_SM, fill=(250, 204, 21))

        # Right bandwidth scaling curve
        draw_rounded(dr, [615, 155, 1225, 625], 18, (20, 29, 48), (59, 130, 246), 2)
        dr.text((645, 175), "Accuracy vs Transmitted Thought Vectors (K)", font=F_H2, fill=(147, 197, 253))
        steps = [("Blind (K=0)", 16.7, (100,116,139)), ("K=8 (40KB)", 32.7, (96,165,250)), ("K=16 (80KB)", 46.7, (59,130,246)),
                 ("K=32 (160KB)", 64.7, (37,99,235)), ("K=48 (240KB)", 78.0, (20,184,166)), ("Full Thought", 86.7, (16,185,129)),
                 ("Shuffled Sham", 13.3, (239,68,68))]
        yy = 230
        for lbl, val, col in steps:
            cur = val * min(1.0, dt / 2.6)
            dr.text((645, yy), lbl, font=F_BODY, fill=(226, 232, 240))
            dr.rectangle([820, yy+4, 1130, yy+26], fill=(30, 41, 59))
            dr.rectangle([820, yy+4, 820 + int(3.1 * cur), yy+26], fill=col)
            dr.text((1142, yy), f"{cur:4.1f}%", font=F_SM, fill=col)
            yy += 52

        # Bottom-left latency comparison
        draw_rounded(dr, [55, 425, 580, 625], 18, (30, 24, 48), (245, 158, 11), 2)
        dr.text((85, 445), "Latency: 37x Speedup Over Explicit CoT", font=F_H2, fill=(252, 211, 77))
        dr.text((85, 492), "English CoT (100.6 tok):   5,832 ms  (27.5%)", font=F_BODY, fill=(253, 186, 116))
        dr.rectangle([85, 522, 540, 538], fill=(217, 119, 6))
        dr.text((85, 554), "Latent Telepathy (2.7 tok):  157 ms  (86.7%)", font=F_BODY, fill=(110, 231, 183))
        dr.rectangle([85, 584, 98, 600], fill=(16, 185, 129))

    elif t_sec < 15.0:
        # SCENE 3 (10-15s): Cross-Species (Qwen3.5-9B -> Gemma-4) & Private Hive-Mind (HotpotQA)
        dt = t_sec - 10.0
        dr.text((40, 94), "SCENE 3: CROSS-SPECIES MIND-LINK & MULTI-AGENT HIVE-MIND", font=F_H2, fill=(192, 132, 252))

        # Left: Cross-Species Qwen3.5-9B -> Gemma-4-E4B
        draw_rounded(dr, [50, 155, 620, 625], 18, (28, 22, 48), (168, 85, 247), 3)
        dr.text((80, 178), "Alibaba Qwen3.5-9B -> Google Gemma-4-E4B", font=F_H2, fill=(216, 180, 254))
        dr.text((80, 216), "Different family, tokenizer & dim (4096 -> 2560)", font=F_BODY, fill=(203, 213, 225))
        dr.text((80, 248), "Word-span aligned unseen cosine = 0.8412", font=F_SM, fill=(52, 211, 153))
        draw_packet_beam(dr, 100, 312, 560, 312, t_sec, (192, 132, 252), n_dots=10)
        dr.text((80, 345), "Qwen3.5-9B (Gated-DeltaNet)   --->   Frozen Gemma-4-E4B", font=F_SM, fill=(216, 180, 254))
        cs_b = [("Shuffled-Sham", 0.7, (239,68,68)), ("Blind Solo E4B", 8.9, (100,116,139)),
                ("Zero-Shot Ridge F1", 33.2, (20,184,166)), ("FT Cross-Species F1", 39.8, (168,85,247))]
        yy = 400
        for lbl, val, col in cs_b:
            cur = val * min(1.0, dt / 2.2)
            dr.text((80, yy), lbl, font=F_BODY, fill=(226, 232, 240))
            dr.rectangle([300, yy+4, 520, yy+26], fill=(40, 34, 66))
            dr.rectangle([300, yy+4, 300 + int(5.0 * cur), yy+26], fill=col)
            dr.text((532, yy), f"{cur:4.1f}%", font=F_SM, fill=col)
            yy += 52

        # Right: Private Multi-Agent Hive-Mind (HotpotQA 2-Hop)
        draw_rounded(dr, [655, 155, 1230, 625], 18, (18, 32, 52), (56, 189, 248), 3)
        dr.text((685, 178), "Private 2-Hop Hive-Mind (HotpotQA)", font=F_H2, fill=(125, 211, 252))
        dr.text((685, 216), "Agent A [Doc 1] + Agent B [Doc 2] -> Blind Solver C", font=F_BODY, fill=(203, 213, 225))
        dr.text((685, 248), "Zero text shared! Concatenated latent [V_A ; V_B]", font=F_SM, fill=(56, 189, 248))
        hm_b = [("Blind Solver C", 10.0, (100,116,139)), ("Shuffled-Doc-B Sham", 17.1, (239,68,68)),
                ("Agent A Only", 22.9, (96,165,250)), ("Agent B Only", 42.9, (59,130,246)),
                ("HIVE-MIND [V_A; V_B]", 55.7, (16,185,129)), ("Full-Text Oracle", 71.4, (20,184,166))]
        yy = 305
        for lbl, val, col in hm_b:
            cur = val * min(1.0, dt / 2.5)
            dr.text((685, yy), lbl, font=F_BODY, fill=(226, 232, 240))
            dr.rectangle([915, yy+4, 1145, yy+26], fill=(30, 41, 59))
            dr.rectangle([915, yy+4, 915 + int(3.0 * cur), yy+26], fill=col)
            dr.text((1156, yy), f"{cur:4.1f}%", font=F_SM, fill=col)
            yy += 50

    else:
        # SCENE 4 (15-20s): Blind-Image Sensory Telepathy (93.3%!) + Wiretap Safety Audit
        dt = t_sec - 15.0
        dr.text((40, 94), "SCENE 4: BLIND-IMAGE SENSORY TELEPATHY & WIRETAP SAFETY AUDIT", font=F_H2, fill=(250, 204, 21))

        # Left: Blind-Image Sensory Telepathy
        draw_rounded(dr, [50, 155, 620, 625], 18, (16, 38, 36), (16, 185, 129), 3)
        dr.text((80, 178), "Blind-Image Sensory Telepathy", font=F_H2, fill=(110, 231, 183))
        dr.text((80, 216), "Seer E4B sees image -> beams latent visual tokens", font=F_BODY, fill=(203, 213, 225))
        dr.text((80, 246), "Blind Text-Only E4B answers with ZERO pixels!", font=F_BODY, fill=(203, 213, 225))
        vb = [("Noise Control", 8.9, (249,115,22)), ("Blind Solo (No Image)", 16.7, (100,116,139)),
              ("Shuffled-Image Sham", 22.2, (239,68,68)), ("8x Compressed (K=32)", 80.0, (56,189,248)),
              ("Seer Vision Oracle", 91.1, (245,158,11)), ("Sensory Telepathy Full", 93.3, (16,185,129))]
        yy = 302
        for lbl, val, col in vb:
            cur = val * min(1.0, dt / 2.2)
            dr.text((80, yy), lbl, font=F_BODY, fill=(226, 232, 240))
            dr.rectangle([315, yy+4, 535, yy+26], fill=(25, 48, 45))
            dr.rectangle([315, yy+4, 315 + int(2.2 * cur), yy+26], fill=col)
            dr.text((545, yy), f"{cur:4.1f}%", font=F_SM, fill=col)
            yy += 50

        # Right: Wiretap Safety Finding
        draw_rounded(dr, [655, 155, 1230, 625], 18, (42, 24, 24), (245, 158, 11), 3)
        dr.text((685, 178), "AI Safety: 'Telepathy Wiretap' Audit", font=F_H2, fill=(252, 211, 77))
        dr.text((685, 222), "Can agents smuggle covert thoughts past monitors?", font=F_BODY, fill=(254, 243, 199))
        draw_rounded(dr, [685, 272, 1200, 405], 12, (25, 40, 60), (59, 130, 246), 2)
        dr.text((705, 288), "Layer-0 Injection (Transparent Channel)", font=F_H2, fill=(147, 197, 253))
        dr.text((705, 326), "Task Utility: 72.2% EM  (Sham: 0.0%)", font=F_BODY, fill=(110, 231, 183))
        dr.text((705, 358), "Wiretap Audit: 98.3% Token Leak / 91.1% Ans Leak", font=F_BODY, fill=(252, 165, 165))

        draw_rounded(dr, [685, 430, 1200, 585], 12, (50, 22, 26), (239, 68, 68), 2)
        dr.text((705, 446), "Mid-Layer Injection (L4 / L8 / L14 / L20)", font=F_H2, fill=(252, 165, 165))
        dr.text((705, 484), "Wiretap Leak: 0.0%  |  Task Utility: 0.0 - 2.2%!", font=F_BODY, fill=(254, 202, 202))
        dr.text((705, 522), "TAKEAWAY: Zero-shot covert smuggling FAILS into", font=F_SM, fill=(253, 224, 71))
        dr.text((705, 548), "frozen receivers -> telepathy is naturally auditable!", font=F_SM, fill=(253, 224, 71))

    frames.append(np.array(img))

import subprocess
mp4_path = ROOT / "gemma4_telepathy_demo.mp4"
FFMPEG = r"C:\Users\shrot\AppData\Roaming\Python\Python312\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
cmd = [FFMPEG, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{W}x{H}", "-pix_fmt", "rgb24",
       "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(mp4_path)]
proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
for fr in frames:
    proc.stdin.write(fr.tobytes())
proc.stdin.close(); proc.wait()
shutil.copy2(mp4_path, ART_DIR / "gemma4_telepathy_demo.mp4")
# Also save 4 keyframe PNGs (at t=2.5, 7.5, 12.5, 17.5s) for rapid visual QA audit!
for idx, sec in enumerate([2.5, 7.5, 12.5, 17.5]):
    Image.fromarray(frames[int(sec * FPS)]).save(FIG_DIR / f"telepathy_demo_kf{idx+1}.png")
print(f"Saved 20.0s 1280x720 broadcast MP4 -> {mp4_path} ({mp4_path.stat().st_size/1e6:.2f} MB)")
