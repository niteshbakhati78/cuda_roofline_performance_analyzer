import os
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

base_dir = Path(__file__).resolve().parent.parent
csv_path = base_dir / "results" / "jetson_nano_results.csv"
plot_path = base_dir / "plots" / "roofline_plot.png"

# Make sure plots/ exists
os.makedirs(base_dir / "plots", exist_ok=True)

df = pd.read_csv(csv_path)

plot_df = df[df["performance"] > 0].copy()

plt.figure(figsize=(8, 6))
plt.scatter(plot_df["arithmetic_intensity"], plot_df["performance"], s=100)

for _, row in plot_df.iterrows():
    plt.annotate(
        row["kernel"],
        (row["arithmetic_intensity"], row["performance"]),
        textcoords="offset points",
        xytext=(5, 5)
    )

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Arithmetic Intensity (FLOPs/Byte)")
plt.ylabel("Performance (GB/s or GFLOPS)")
plt.title("CUDA Roofline Performance Analysis")
plt.grid(True, which="both", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(str(plot_path), dpi=200)

print(f"Saved plot to {plot_path}")