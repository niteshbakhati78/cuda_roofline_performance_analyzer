##collect_results.py
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CSV_PATH = RESULTS_DIR / "jetson_nano_results.csv"

def load_json(name: str):
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    with open(path,
    "r") as f:
        return json.load(f)

rows = []

vector_add = load_json("vector_add.json")
reduction = load_json("reduction.json")
matmul_tiled = load_json("matmul_tiled.json")
matmul_compare = load_json("matmul_compare.json")

if vector_add:
    rows.append({
        "kernel": vector_add[
            "kernel"
        ],
        "metric": vector_add[
            "metric"
        ],
        "time_ms": vector_add[
            "time_ms"
        ],
        "performance": vector_add[
            "performance"
        ],
        "flops": vector_add[
            "flops"
        ],
        "bytes_moved": vector_add[
            "bytes_moved"
        ],
        "arithmetic_intensity": vector_add[
            "arithmetic_intensity"
        ],
        "speedup": "",
        "bound": "memory-bound",
        "platform": "jetson_nano"
    })

if reduction:
    rows.append({
        "kernel": reduction[
            "kernel"
        ],
        "metric": reduction[
            "metric"
        ],
        "time_ms": reduction[
            "time_ms"
        ],
        "performance": reduction[
            "performance"
        ],
        "flops": reduction[
            "flops"
        ],
        "bytes_moved": reduction[
            "bytes_moved"
        ],
        "arithmetic_intensity": reduction[
            "arithmetic_intensity"
        ],
        "speedup": "",
        "bound": "memory/sync-bound",
        "platform": "jetson_nano"
    })

if matmul_compare:
    n = float(matmul_compare[
        "matrix_size"
    ])
    tile_size = float(matmul_compare[
        "tile_size"
    ])

    # Naive matmul analytical model
    naive_flops = 2.0 * n * n * n
    naive_bytes = (2.0 * n * n * n + n * n) * 4.0
    naive_ai = naive_flops / naive_bytes

    rows.append({
        "kernel": "matmul_naive",
        "metric": "GFLOPS",
        "time_ms": matmul_compare[
            "naive_time_ms"
        ],
        "performance": matmul_compare[
            "naive_gflops"
        ],
        "flops": naive_flops,
        "bytes_moved": naive_bytes,
        "arithmetic_intensity": naive_ai,
        "speedup": "",
        "bound": "memory-bound / under-optimized",
        "platform": "jetson_nano"
    })

    # Prefer standalone tiled JSON if available; otherwise derive from compare JSON
    if matmul_tiled:
        rows.append({
        "kernel": "matmul_tiled",
        "metric": matmul_tiled[
            "metric"
        ],
        "time_ms": matmul_tiled[
            "time_ms"
        ],
        "performance": matmul_tiled[
            "performance"
        ],
        "flops": matmul_tiled[
            "flops"
        ],
        "bytes_moved": matmul_tiled[
            "bytes_moved"
        ],
        "arithmetic_intensity": matmul_tiled[
            "arithmetic_intensity"
        ],
        "speedup": matmul_compare[
            "speedup"
        ],
        "bound": "closer-to-compute-bound",
        "platform": "jetson_nano"
    })
    else:
        tiled_flops = 2.0 * n * n * n
        tiled_bytes = ((2.0 * n * n * n) / tile_size + n * n) * 4.0
        tiled_ai = tiled_flops / tiled_bytes

        rows.append({
        "kernel": "matmul_tiled",
        "metric": "GFLOPS",
        "time_ms": matmul_compare[
            "tiled_time_ms"
        ],
        "performance": matmul_compare[
            "tiled_gflops"
        ],
        "flops": tiled_flops,
        "bytes_moved": tiled_bytes,
        "arithmetic_intensity": tiled_ai,
        "speedup": matmul_compare[
            "speedup"
        ],
        "bound": "closer-to-compute-bound",
        "platform": "jetson_nano"
    })

CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(CSV_PATH,
    "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
        "kernel",
        "metric",
        "time_ms",
        "performance",
        "flops",
        "bytes_moved",
        "arithmetic_intensity",
        "speedup",
        "bound",
        "platform"
    ]
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote CSV to: {CSV_PATH}")