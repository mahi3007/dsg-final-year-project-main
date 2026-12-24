"""Run the corrected 4-arm UA-DSG-CTTA experimental suite, generate plots and PDF report."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ua_dsg_ctta.data import RESULTS_DIR, load_experiment_config
from ua_dsg_ctta.pdf_report import generate_run_results_pdf, plot_suite_figures
from ua_dsg_ctta.runner import run_profile_suite


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", default="cpu_pilot", choices=["cpu_pilot", "full_gpu"])
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    cfg = load_experiment_config()
    run_dir = RESULTS_DIR / cfg["profiles"][args.profile]["run_id"]
    suite = run_profile_suite(profile_name=args.profile, use_cache=not args.no_cache)
    plot_suite_figures(suite, run_dir)
    pdf_path = generate_run_results_pdf(run_dir)
    print(f"\nCOMPLETE [{args.profile}] in {(time.time() - t0)/60:.2f} min -> {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
