"""Modal GPU entrypoint for System Zero streaming commitment cliffs experiments.

Usage:
    modal run modal_run.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import modal

app = modal.App("system-zero-reflex-cliffs")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=4.46.0,<5.0.0",
        "accelerate>=0.33.0",
        "numpy>=1.26.0",
        "scipy>=1.12.0",
        "pandas>=2.2.0",
        "scikit-learn>=1.4.0",
    )
    .add_local_dir("src", remote_path="/root/project/src")
)


@app.function(
    image=image,
    gpu="A10G",
    timeout=1800,
    memory=32768,
)
def run_gpu_experiment() -> Dict[str, str]:
    import sys

    sys.path.insert(0, "/root/project")
    from src.experiment import run_full_experiment

    out_dir = "/tmp/system_zero_results"
    run_full_experiment(output_dir=out_dir)

    files = {}
    for fname in ["experiment_results.json", "threejs_trajectories.json", "pareto_summary.csv"]:
        files[fname] = (Path(out_dir) / fname).read_text()
    return files


@app.local_entrypoint()
def main() -> None:
    print("Launching System Zero GPU experiment on Modal (A10G)...")
    files = run_gpu_experiment.remote()
    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)
    for fname, content in files.items():
        (res_dir / fname).write_text(content)
        print(f"Saved results/{fname} ({len(content):,} bytes)")

    summary = json.loads(files["experiment_results.json"])
    print(f"\nDone! GPU={summary['meta']['device']} | Runtime={summary['meta']['runtime_seconds']}s")
