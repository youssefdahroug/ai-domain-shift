"""Render the 1280x860 dark demo card from results.json."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.load(open("results.json"))
BG, FG, DIM = "#0d1117", "#c9d1d9", "#8b949e"
plt.rcParams.update({"font.family": "DejaVu Sans Mono", "text.color": FG,
                     "axes.labelcolor": FG, "xtick.color": DIM, "ytick.color": DIM,
                     "axes.edgecolor": "#30363d"})

steps = [
    ("MNIST test (same domain)", R["mnist_test"], "#8b949e"),
    ("USPS, naive pipeline", R["usps_source_only"], "#f85149"),
    ("+ per-image standardise", R["usps_standardised"], "#d29922"),
    ("+ MNIST framing", R["usps_aligned_stretched"], "#58a6ff"),
    ("+ pseudo-labels (unlabelled)", R["usps_pseudo_labelled"], "#3fb950"),
    ("USPS with labels (ceiling)", R["usps_supervised"], "#8b949e"),
]

fig = plt.figure(figsize=(12.8, 8.6), dpi=100, facecolor=BG)
fig.text(0.045, 0.945, "DAY 21  |  98% ON MNIST, 17% ON REAL SCANS", fontsize=25,
         weight="bold", color="#ffffff")
fig.text(0.045, 0.895, "one CNN trained on MNIST, tested on USPS envelope digits - the weights never change",
         fontsize=13, color=DIM)

ax = fig.add_axes([0.40, 0.345, 0.55, 0.52])
ax.set_facecolor("#11161d")
labels = [s[0] for s in steps][::-1]
vals = [s[1] * 100 for s in steps][::-1]
cols = [s[2] for s in steps][::-1]
y = np.arange(len(labels))
bars = ax.barh(y, vals, color=cols, height=0.62)
for b, v in zip(bars, vals):
    ax.text(v + 1.2, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center",
            fontsize=13.5, color="#ffffff")
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=11.5)
ax.set_xlim(0, 108)
ax.set_xlabel("accuracy (%) - USPS test is 2,007 digits; top bar is MNIST for reference", fontsize=11)
ax.grid(axis="x", color="#21262d", lw=0.8); ax.set_axisbelow(True)
ax.tick_params(axis="x", labelsize=10)

fig.text(0.045, 0.225, "Same weights, same 10 classes. Nothing about the model changed.", fontsize=14,
         color="#ffffff", weight="bold")
fig.text(0.045, 0.168, "Naive resize: 17.0%.  Crop to the ink, scale to 20x20, centre in 28x28: 85.5%.", fontsize=13,
         color="#58a6ff", weight="bold")
fig.text(0.045, 0.111, "Pseudo-labels from 7,291 unlabelled USPS scans: 92.0%.  With real labels: 95.9%.", fontsize=13,
         color="#3fb950", weight="bold")
fig.text(0.045, 0.045, "github.com/youssefdahroug/ai-domain-shift", fontsize=11.5, color=DIM)

fig.savefig("demo.png", facecolor=BG)
print("wrote demo.png")
