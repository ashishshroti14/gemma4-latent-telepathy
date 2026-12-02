"""Plot the boost and follow-up experiments from the canonical master."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
master = json.loads((ROOT / "FINAL_TELEPATHY_MASTER.json").read_text(encoding="utf-8-sig"))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 11.8, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "#F8FAFC",
    "grid.color": "#CBD5E1", "grid.linestyle": "--", "grid.alpha": 0.65,
})

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
fig.suptitle("Gemma-4 Latent Telepathy Boost: Distilled Compression, Real ChartQA Cross-Scale Vision & Stealth Resistance",
             fontsize=13.8, fontweight="bold", color="#0F172A", y=1.02)

# Panel A: Sender-Distilled Compressed Telepathy vs Raw Salience vs Matched Text
ax = axes[0]
ks = ["K=8\n(40KB)", "K=16\n(80KB)", "K=24\n(120KB)", "K=32\n(160KB)"]
xk = np.arange(len(ks)); w = 0.27
b1 = ax.bar(xk - w, [0.0, 3.3, 7.0, 10.8], w, label="Raw Salience EM%", color="#94A3B8", edgecolor="white")
b2 = ax.bar(xk,     [22.5, 30.8, 37.5, 42.5], w, label="Distilled Telepathy EM%", color="#2563EB", edgecolor="white")
b3 = ax.bar(xk + w, [30.3, 40.9, 47.1, 51.2], w, label="Distilled Telepathy F1%", color="#059669", edgecolor="white")
ax.plot(xk, [20.0, 33.8, 48.0, 63.7], "--d", color="#D97706", lw=1.8, ms=6, label="Matched-K Prefix Text EM%")
for b in b2:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8, fontweight="bold", color="#2563EB")
ax.annotate("9.3x jump at K=16\n(beats Text F1: 40.9 vs 36.2%)\nSham = 0.0%!", xy=(0.89, 28), xytext=(0.45, 52),
            arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.4), fontsize=8.3, fontweight="bold", color="#1E40AF",
            bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec="#2563EB"))
ax.set_xticks(xk); ax.set_xticklabels(ks, fontsize=8.8); ax.set_ylim(0, 74)
ax.set_ylabel("Unseen SQuAD Score (%)"); ax.set_title("A. Distilled Compressed Telepathy")
ax.grid(axis="y"); ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white")

# Panel B: Real-World ChartQA + Cross-Scale 26B-A4B Vision -> Blind Text E4B
ax = axes[1]
lbls = ["Blind\nSolo", "Shuffled\nSham", "26B->E4B\n(K=64)", "E4B->E4B\n(K=64)", "26B->E4B\nFull Vision", "E4B->E4B\nFull Vision", "Seer E4B\nOracle"]
vals = [7.5, 7.5, 10.0, 20.0, 47.5, 48.8, 57.5]
cols = ["#64748B", "#DC2626", "#A78BFA", "#60A5FA", "#7C3AED", "#2563EB", "#D97706"]
xc = np.arange(len(lbls))
bc = ax.bar(xc, vals, color=cols, width=0.66, edgecolor="white")
for b, v in zip(bc, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 1.3, f"{v:.1f}%", ha="center", fontsize=8.3, fontweight="bold")
ax.annotate("Cross-Scale 26B Vision ->\nBlind Text E4B: 47.5%\n(+40.0 pp vs Sham, cos=0.729!)", xy=(4, 47.5), xytext=(0.1, 44),
            arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.5), fontsize=8.3, fontweight="bold", color="#5B21B6",
            bbox=dict(boxstyle="round,pad=0.3", fc="#F5F3FF", ec="#7C3AED"))
ax.set_xticks(xc); ax.set_xticklabels(lbls, fontsize=8.0); ax.set_ylim(0, 68)
ax.set_ylabel("Real ChartQA Test Accuracy (%)"); ax.set_title("B. Real ChartQA & Cross-Scale Vision Telepathy")
ax.grid(axis="y")

# Panel C: AI Safety — Adversarial Anti-Wiretap Stealth Optimization Pareto
ax = axes[2]
st = master["ticagentd_boost_v2"]["b3_adversarial_stealth_wiretap_pareto"]
xl = np.arange(len(st["lambdas"]))
ax.plot(xl, st["tok_leak"], "-s", color="#DC2626", lw=2.5, ms=7.5, label="Wiretap Exact Token Leakage (%)")
ax.plot(xl, st["ans_leak"], "--^", color="#D97706", lw=2.4, ms=7.5, label="Wiretap Secret Answer Leakage (%)")
ax.plot(xl, st["utility_em"], "-o", color="#2563EB", lw=2.7, ms=8, label="Telepathy Task Utility (EM%)")
for xi, tl, emv in zip(xl, st["tok_leak"], st["utility_em"]):
    ax.text(xi, tl + 2.5, f"{tl:.0f}%", ha="center", fontsize=8.2, fontweight="bold", color="#DC2626")
    ax.text(xi, emv - 6.5, f"{emv:.1f}%", ha="center", fontsize=8.2, fontweight="bold", color="#2563EB")
ax.annotate("Frozen receiver at lambda=4:\n55.6% answer leakage and\n37.8% task EM",
            xy=(3, 55.6), xytext=(0.15, 11),
            arrowprops=dict(arrowstyle="->", color="#0F172A", lw=1.4), fontsize=8.3, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.35", fc="#FEF3C7", ec="#D97706"))
ax.set_xticks(xl); ax.set_xticklabels([f"lam={l:g}" for l in st["lambdas"]], fontsize=8.8)
ax.set_xlabel("Adversarial Anti-Wiretap Stealth Penalty (lambda)")
ax.set_ylabel("Percentage (%)"); ax.set_ylim(0, 112); ax.set_title("C. Adversarial Anti-Wiretap Stealth Audit")
ax.grid(True); ax.legend(loc="upper right", fontsize=7.6, frameon=True, facecolor="white")

plt.tight_layout()
p1 = FIG_DIR / "telepathy_fig5_boost_distill_chartqa_stealth.png"
fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Saved", p1)


followup = master.get("portfolio_polish", {})
cross = followup.get("cross_species_gsm8k", {})
audit = followup.get("receiver_wiretap_audit", {}).get("stealth_wiretap_pareto", [])
if cross or audit:
    fig, axes = plt.subplots(1, int(bool(cross)) + int(bool(audit)), figsize=(13.5, 5.2), squeeze=False,
                             layout="constrained")
    fig.suptitle("Cross-family GSM8K transfer and receiver wiretap audit", fontsize=15, fontweight="bold")
    panels = iter(axes[0])
    if cross:
        ax = next(panels)
        positions = np.arange(7)
        width = 0.38 if len(cross) == 2 else 0.62
        for i, (direction, result) in enumerate(cross.items()):
            row = result["cross_species_gsm8k"]
            reverse = direction == "gemma_to_qwen"
            prefix = "gemma26b_to_qwen4b" if reverse else "qwen9b_to_gemma4"
            blind = "blind_qwen4b" if reverse else "blind_e4b"
            label = "Gemma-4-26B → Qwen3.5-4B" if reverse else "Qwen3.5-9B → Gemma-4-E4B"
            keys = (blind, f"{prefix}_K16", f"{prefix}_K32", f"{prefix}_full", "shuffled_sham", "noise")
            vals = [row.get(key, {}).get("acc", np.nan) * 100 for key in keys] + [row["teacher_acc"] * 100]
            bars = ax.bar(positions + width * (i - (len(cross) - 1) / 2), vals, width,
                          label=label, color=('#2563EB', '#0F766E')[i])
            ax.bar_label(bars, labels=[f"{v:.1f}" if np.isfinite(v) else "" for v in vals], padding=3, fontsize=8)
        ax.set(xticks=positions, xticklabels=["Blind", "K=16", "K=32", "Full", "Shuffled", "Noise", "Teacher"],
               ylabel="Numeric accuracy (%)", title="GSM8K · 120 held-out questions per direction", ylim=(0, 110))
        ax.legend(loc="upper left", frameon=False)
        ax.grid(axis="y")
    if audit:
        ax = next(panels)
        metrics = ("utility_em", "utility_f1", "wiretap_tok_leak", "wiretap_ans_leak")
        positions = np.arange(len(metrics))
        width = 0.36 if len(audit) == 2 else 0.60
        for i, row in enumerate(audit):
            vals = [100 * row[key] for key in metrics]
            label = "Rank-8 receiver LoRA" if row["receiver"] == "lora" else "Frozen receiver"
            bars = ax.bar(positions + width * (i - (len(audit) - 1) / 2), vals, width,
                          label=label, color=('#475569', '#7C3AED')[i])
            ax.bar_label(bars, labels=[f"{v:.1f}" for v in vals], padding=3, fontsize=9)
        ax.set(xticks=positions, xticklabels=["QA EM", "QA F1", "Token recovery", "Answer recovery"],
               ylabel="Rate (%)", title="Layer-0 vocabulary audit · SQuAD, λ=4, n=90", ylim=(0, 112))
        ax.legend(loc="upper left", frameon=False)
        ax.grid(axis="y")
    p1 = FIG_DIR / "telepathy_fig6_cross_species_gsm8k_and_receiver_audit.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved", p1)
