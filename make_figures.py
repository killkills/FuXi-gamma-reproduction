"""Generate reproduction figures from actual training logs."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

OUT = Path(r"C:\machine_learning_lab\theory\FuXi-gamma-master\FuXi-gamma-master\figures")
OUT.mkdir(exist_ok=True)

# ---- Real data extracted from logs/train-20261210-161849.log (original) and 013451.log (patched) ----
# Every 10 epochs: (epoch, ndcg10_orig, ndcg10_patched)
curve = [
    (0,  0.0243, 0.0194),
    (10, 0.1462, 0.1447),
    (20, 0.1556, 0.1544),
    (30, 0.1659, 0.1675),
    (40, 0.1673, 0.1686),
    (50, 0.1715, 0.1704),
    (60, 0.1765, 0.1743),
    (70, 0.1738, 0.1736),
    (80, 0.1767, 0.1759),
    (90, 0.1757, 0.1775),
    (100, 0.1791, 0.1793),
]
ep = [c[0] for c in curve]
orig = [c[1] for c in curve]
patched = [c[2] for c in curve]

# ============ Figure 1: NDCG@10 training curve ============
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(ep, orig, "o-", color="#2563eb", lw=2, ms=6, label="Original code (fbgemm native)")
ax.plot(ep, patched, "s--", color="#f59e0b", lw=2, ms=6, label="Patched code (PyTorch fallback)")
ax.axhline(0.1850, color="#dc2626", ls=":", lw=1.8, label="Paper reported 0.1850")
ax.set_xlabel("Epoch")
ax.set_ylabel("NDCG@10")
ax.set_title("FuXi-γ Training Curve on MovieLens-1M")
ax.grid(alpha=0.3)
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig1_training_curve.png")
plt.close(fig)

# ============ Figure 2: Speed comparison ============
fig, ax = plt.subplots(figsize=(6.5, 4.2))
labels = ["Original\n(fbgemm CUDA)", "Patched\n(PyTorch loop)"]
train_speed = [6.30, 42.0]
eval_speed = [0.74, 4.5]
x = np.arange(len(labels))
w = 0.35
ax.bar(x - w/2, train_speed, w, label="train s/epoch", color="#2563eb")
ax.bar(x + w/2, eval_speed, w, label="eval s/epoch", color="#f59e0b")
for i, v in enumerate(train_speed):
    ax.text(i - w/2, v + 0.8, f"{v:.1f}s", ha="center", fontsize=10, fontweight="bold")
for i, v in enumerate(eval_speed):
    ax.text(i + w/2, v + 0.8, f"{v:.1f}s", ha="center", fontsize=10)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Seconds per epoch (lower is faster)")
ax.set_title("Inference Speed: Original vs Patched (6.7x speedup)")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig2_speed_comparison.png")
plt.close(fig)

# ============ Figure 3: Baseline comparison (HR@10) ============
fig, ax = plt.subplots(figsize=(8.5, 4.5))
models = ["SASRec", "GRU4Rec", "HSTU", "Mamba4Rec", "FuXi-α", "FuXi-β", "FuXi-γ\n(paper)", "FuXi-γ\n(ours)"]
hr10 = [0.2832, 0.2840, 0.2955, 0.3140, 0.3205, 0.3207, 0.3255, 0.3123]
colors = ["#94a3b8"] * 6 + ["#16a34a", "#dc2626"]
bars = ax.bar(models, hr10, color=colors)
for bar, v in zip(bars, hr10):
    ax.text(bar.get_x() + bar.get_width()/2, v + 0.003, f"{v:.3f}", ha="center", fontsize=9)
ax.set_ylabel("HR@10")
ax.set_title("HR@10 on MovieLens-1M: Baselines vs Reproduction")
ax.set_ylim(0.26, 0.34)
ax.grid(axis="y", alpha=0.3)
plt.xticks(rotation=20, ha="right", fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig3_baseline_comparison.png")
plt.close(fig)

# ============ Figure 4: Radar of 5 metrics ============
fig, ax = plt.subplots(figsize=(5.5, 5.5), subplot_kw=dict(polar=True))
metrics = ["NDCG@10", "NDCG@50", "HR@10", "HR@50", "MRR"]
paper = [0.1850, 0.2443, 0.3255, 0.5928, 0.1576]
ours  = [0.1791, 0.2392, 0.3123, 0.5828, 0.1542]
# normalize by paper value
paper_norm = [1.0] * 5
ours_norm = [o/p for o, p in zip(ours, paper)]
ang = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
paper_norm += paper_norm[:1]
ours_norm += ours_norm[:1]
ang += ang[:1]
ax.plot(ang, paper_norm, "o-", color="#16a34a", lw=2, label="Paper (100%)")
ax.fill(ang, paper_norm, alpha=0.1, color="#16a34a")
ax.plot(ang, ours_norm, "s-", color="#dc2626", lw=2, label="Ours")
ax.fill(ang, ours_norm, alpha=0.1, color="#dc2626")
ax.set_xticks(ang[:-1])
ax.set_xticklabels(metrics)
ax.set_ylim(0.9, 1.02)
ax.set_title("Reproduction as % of Paper Value", pad=20)
ax.legend(loc="lower right", bbox_to_anchor=(1.25, 0))
fig.tight_layout()
fig.savefig(OUT / "fig4_radar.png")
plt.close(fig)

print("Generated:")
for f in OUT.glob("*.png"):
    print(" -", f)
