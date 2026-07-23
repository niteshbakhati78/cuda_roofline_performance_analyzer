import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
csv_path  = base_dir / "results" / "jetson_nano_results.csv"
plot_path = base_dir / "plots"  / "roofline_plot.png"

os.makedirs(base_dir / "plots", exist_ok=True)

df      = pd.read_csv(csv_path)
plot_df = df[df["performance"] > 0].copy()

# ---------------------------------------------------------------------------
# Hardware ceilings — Jetson Nano (Maxwell, 128 CUDA cores)
# ---------------------------------------------------------------------------
# Achieved bandwidth: computed from bytes_moved / time for vector_add.
# Not taken from the performance column, which is now uniformly GFLOPS for all kernels.
bw_row = plot_df[plot_df["kernel"] == "vector_add"]
if not bw_row.empty:
    peak_bandwidth_gbs = (float(bw_row["bytes_moved"].values[0]) /
                          (float(bw_row["time_ms"].values[0]) / 1000.0) / 1e9)
else:
    peak_bandwidth_gbs = 13.99

# Peak FP32 GFLOPS: Jetson Nano spec sheet (128 cores × 2 FLOPs × 921 MHz).
# No FMA microbenchmark run yet — this is an upper bound, real achieved will be lower.
peak_gflops = 236.0

ridge_ai = peak_gflops / peak_bandwidth_gbs   # FLOPs/Byte at the roofline knee

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(11, 7))

# Roofline envelope: min(BW × AI, peak GFLOPS)
ai_range = np.logspace(-2, 3, 1000)
roofline  = np.minimum(peak_bandwidth_gbs * ai_range, peak_gflops)
ax.plot(ai_range, roofline, color="red", linewidth=2, label="Roofline ceiling")

# Dashed segments to make the two regions obvious
ax.plot(ai_range[ai_range <= ridge_ai],
        peak_bandwidth_gbs * ai_range[ai_range <= ridge_ai],
        color="red", linewidth=2, linestyle="-")
ax.axhline(y=peak_gflops, color="red", linewidth=1.5, linestyle=":", alpha=0.6)

# Ridge point
ax.axvline(x=ridge_ai, color="red", linestyle="--", linewidth=1, alpha=0.5)
ax.text(ridge_ai * 1.08, peak_gflops * 0.55,
        f"Ridge\n{ridge_ai:.1f} FLOPs/B",
        color="red", fontsize=8, alpha=0.85, va="center")

# Bandwidth ceiling label (placed on the diagonal segment)
label_ai = 0.03
ax.text(label_ai, peak_bandwidth_gbs * label_ai * 2.5,
        f"BW ceiling: {peak_bandwidth_gbs:.1f} GB/s\n(measured, vector_add)",
        color="red", fontsize=7.5, alpha=0.85)

# Compute ceiling label
ax.text(ridge_ai * 1.7, peak_gflops * 1.12,
        f"Compute ceiling: {peak_gflops:.0f} GFLOPS (spec, unmeasured)",
        color="red", fontsize=7.5, alpha=0.85)

# ---------------------------------------------------------------------------
# Data points
# ---------------------------------------------------------------------------
ax.scatter(plot_df["arithmetic_intensity"], plot_df["performance"],
           s=110, zorder=5, color="steelblue")

for _, row in plot_df.iterrows():
    ax.annotate(
        row["kernel"],
        (row["arithmetic_intensity"], row["performance"]),
        textcoords="offset points",
        xytext=(6, 4),
        fontsize=8
    )

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Arithmetic Intensity (FLOPs/Byte)", fontsize=11)
ax.set_ylabel("Performance (GB/s or GFLOPS)", fontsize=11)
ax.set_title("CUDA Roofline — Jetson Nano (Maxwell, 128 CUDA cores)", fontsize=12)
ax.grid(True, which="both", linestyle="--", alpha=0.4)
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(str(plot_path), dpi=200, bbox_inches="tight")

print(f"Saved plot to {plot_path}")
print(f"Measured BW ceiling : {peak_bandwidth_gbs:.2f} GB/s")
print(f"Spec compute ceiling: {peak_gflops:.0f} GFLOPS")
print(f"Ridge point         : {ridge_ai:.1f} FLOPs/Byte")
print()
print("Bound classification (against ridge):")
for _, row in plot_df.iterrows():
    ai   = row["arithmetic_intensity"]
    side = "compute-bound" if ai > ridge_ai else "memory-bound"
    print(f"  {row['kernel']:<22} AI={ai:.2f}  -> {side}")
