"""Training curve from the real train.log (normalised MSE, train vs val).
Font size 22, dpi 500.  NOTE: the model was trained with MSE loss; this plots
the actual logged train/val normalised MSE, not Huber (no Huber data exists)."""
import os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out")
log = open(os.path.join(OUT, "train.log")).read()

pat = re.compile(r"epoch\s+(\d+)\s+train\s+([\d.]+)\s+val\s+([\d.]+)\s+best\s+([\d.]+)")
ep, tr, va = [], [], []
for m in pat.finditer(log):
    ep.append(int(m.group(1))); tr.append(float(m.group(2))); va.append(float(m.group(3)))
best_ep = ep[va.index(min(va))]; best_va = min(va)
print(f"parsed {len(ep)} epochs; best val {best_va:.4f} @ epoch {best_ep}")

FS = 22
plt.rcParams.update({"font.size": FS, "axes.linewidth": 1.2, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(8.0, 6.2))
ax.plot(ep, tr, lw=2.2, color="#2c6fbb", label="train")
ax.plot(ep, va, lw=2.2, color="#d1622b", label="validation")
ax.axvline(best_ep, ls="--", lw=1.5, color="0.5")
ax.scatter([best_ep], [best_va], s=90, color="#d1622b", zorder=5,
           edgecolors="k", linewidths=1.0)
ax.annotate(f"best\nepoch {best_ep}\nMSE {best_va:.3f}",
            xy=(best_ep, best_va), xytext=(best_ep + 6, best_va + 0.06),
            fontsize=FS - 2,
            arrowprops=dict(arrowstyle="->", color="0.4", lw=1.3))
ax.set_xlabel("epoch", fontsize=FS)
ax.set_ylabel("normalised MSE loss", fontsize=FS)
ax.set_title("CGCNN multi-task training", fontsize=FS)
ax.tick_params(labelsize=FS, width=1.2, length=5)
ax.legend(fontsize=FS, frameon=False)
ax.set_ylim(0, max(max(tr), max(va)) * 1.05)
fig.tight_layout()
fp = os.path.join(OUT, "training_curve.png")
fig.savefig(fp, dpi=500); plt.close(fig)
print("wrote", fp)
